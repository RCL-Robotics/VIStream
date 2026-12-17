/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include <ros/ros.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CompressedImage.h>
#include <sensor_msgs/Imu.h>

#include <chrono>
#include <cstdlib>
#include <sys/stat.h>
#include <memory>
#include <stdexcept>
#include <thread>

#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "ros/ROS1Visualizer.h"
#include "ros/SerialFramePrefetch.h"
#include "ros/SerialImageDecoder.h"
#include "utils/BoundedFramePrefetch.h"

using namespace ov_msckf;

std::shared_ptr<VioManager> sys;
std::shared_ptr<ROS1Visualizer> viz;

// Helper: extract a sensor_msgs::Image::ConstPtr from a bag message that may be
// either Image or CompressedImage.
static sensor_msgs::Image::ConstPtr extract_image_msg(const rosbag::MessageInstance &msg) {
  // Fast path: already raw Image
  sensor_msgs::Image::ConstPtr img = msg.instantiate<sensor_msgs::Image>();
  if (img != nullptr) {
    return materialize_serial_image(img, sensor_msgs::CompressedImage::ConstPtr());
  }
  // Compressed path: decode directly to the MONO8 tracker input.
  sensor_msgs::CompressedImage::ConstPtr cimg = msg.instantiate<sensor_msgs::CompressedImage>();
  if (cimg == nullptr) {
    return nullptr;
  }
  try {
    sensor_msgs::Image::ConstPtr output =
        materialize_serial_image(sensor_msgs::Image::ConstPtr(), cimg);
    if (output == nullptr)
      PRINT_ERROR(RED "[SERIAL]: compressed image decode returned no pixels\n" RESET);
    return output;
  } catch (const cv::Exception &e) {
    PRINT_ERROR(RED "[SERIAL]: OpenCV mono materialization failed: %s\n" RESET, e.what());
    return nullptr;
  }
}

// Main function
int main(int argc, char **argv) {

  // Redirect stdout/stderr to the log file
  const std::string log_path = "output/vio_log.ans";

  // Create output directory if needed (the log below is written into it)
  ::mkdir("output", 0777);

  // Force color output to preserve ANSI color codes in log file
  setenv("FORCE_COLOR", "1", 1);
  setenv("CLICOLOR_FORCE", "1", 1);

  // Redirect both stdout and stderr to log file
  if (freopen(log_path.c_str(), "w", stdout) == nullptr)
    perror("[SERIAL]: unable to open the log file");
  dup2(fileno(stdout), fileno(stderr));  // Redirect stderr to stdout

  // Ensure we have a path, if the user passes it then we should use it
  std::string config_path = "unset_path_to_config.yaml";
  if (argc > 1) {
    config_path = argv[1];
  }

  // Launch our ros node
  ros::init(argc, argv, "vistream_estimator");
  auto nh = std::make_shared<ros::NodeHandle>("~");
  nh->param<std::string>("config_path", config_path, config_path);

  // Load the config
  auto parser = std::make_shared<ov_core::YamlParser>(config_path);
  parser->set_node_handler(nh);

  // Verbosity
  std::string verbosity = "INFO";
  parser->parse_config("verbosity", verbosity);
  ov_core::Printer::setPrintLevel(verbosity);
  // Load the state estimate file path
  std::string filepath_est = "estimate.txt";
  parser->parse_config("filepath_est", filepath_est);
  nh->setParam("filepath_est", filepath_est);
  
  // Create our VIO system
  VioManagerOptions params;
  params.print_and_load(parser);
  if (params.state_options.num_cameras != 1) {
    PRINT_ERROR(RED "[SERIAL]: only one camera is supported\n" RESET);
    return EXIT_FAILURE;
  }
  sys = std::make_shared<VioManager>(params);
  viz = std::make_shared<ROS1Visualizer>(nh, sys, true);

  // Ensure we read in all parameters required
  if (!parser->successful()) {
    PRINT_ERROR(RED "[SERIAL]: unable to parse all parameters, please fix\n" RESET);
    std::exit(EXIT_FAILURE);
  }

  //===================================================================================
  //===================================================================================
  //===================================================================================

  // Our imu topic
  std::string topic_imu;
  nh->param<std::string>("topic_imu", topic_imu, "/imu0");
  parser->parse_external("relative_config_imu", "imu0", "rostopic", topic_imu);
  PRINT_DEBUG("[SERIAL]: imu: %s\n", topic_imu.c_str());

  // Our camera topic
  std::string topic_camera;
  nh->param<std::string>("topic_camera0", topic_camera, "/cam0/image_raw");
  parser->parse_external("relative_config_imucam", "cam0", "rostopic", topic_camera);
  PRINT_DEBUG("[SERIAL]: cam: %s\n", topic_camera.c_str());

  // Location of the ROS bag we want to read in
  std::string path_to_bag;
  if (!nh->getParam("path_bag", path_to_bag) || path_to_bag.empty()) {
    PRINT_ERROR(RED "[SERIAL]: the path_bag parameter is required\n" RESET);
    return EXIT_FAILURE;
  }
  PRINT_DEBUG("[SERIAL]: ros bag path is: %s\n", path_to_bag.c_str());

  // Get our start location and how much of the bag we want to play
  // Make the bag duration < 0 to just process to the end of the bag
  double bag_start, bag_durr;
  nh->param<double>("bag_start", bag_start, 0);
  nh->param<double>("bag_durr", bag_durr, -1);
  PRINT_DEBUG("[SERIAL]: bag start: %.1f\n", bag_start);
  PRINT_DEBUG("[SERIAL]: bag duration: %.1f\n", bag_durr);

  // Real-time playback factor (0 = disabled, 1.0 = real-time, 2.0 = 2x speed)
  double bag_realtime_factor = 0.0;
  parser->parse_config("bag_realtime_factor", bag_realtime_factor, false);
  nh->param<double>("bag_realtime_factor", bag_realtime_factor, bag_realtime_factor);
  PRINT_DEBUG("[SERIAL]: realtime factor: %.1f\n", bag_realtime_factor);

  // A live estimator never receives its data faster than real time. Without this option the wall time spent
  // before initialization (the initializer's model inferences block this loop) is replayed afterwards as fast as
  // possible, and the Depth answers of that stretch are late. With it, the replay clock restarts at initialization.
  bool bag_realtime_exclude_initialization = false;
  parser->parse_config("bag_realtime_exclude_initialization", bag_realtime_exclude_initialization, false);
  nh->param<bool>("bag_realtime_exclude_initialization", bag_realtime_exclude_initialization,
                  bag_realtime_exclude_initialization);
  PRINT_DEBUG("[SERIAL]: realtime clock excludes initialization: %d\n", (int)bag_realtime_exclude_initialization);

  //===================================================================================
  //===================================================================================
  //===================================================================================

  // Load rosbag here, and find messages we can play
  rosbag::Bag bag;
  bag.open(path_to_bag, rosbag::bagmode::Read);

  // We should load the bag as a view
  // Here we go from beginning of the bag to the end of the bag
  rosbag::View view_full;
  rosbag::View view;

  // Start a few seconds in from the full view time
  // If we have a negative duration then use the full bag length
  view_full.addQuery(bag);
  ros::Time time_init = view_full.getBeginTime();
  time_init += ros::Duration(bag_start);
  ros::Time time_finish = (bag_durr < 0) ? view_full.getEndTime() : time_init + ros::Duration(bag_durr);
  PRINT_DEBUG("time start = %.6f\n", time_init.toSec());
  PRINT_DEBUG("time end   = %.6f\n", time_finish.toSec());
  view.addQuery(bag, time_init, time_finish);

  // Check to make sure we have data to play
  if (view.size() == 0) {
    PRINT_ERROR(RED "[SERIAL]: No messages to play on specified topics.  Exiting.\n" RESET);
    ros::shutdown();
    return EXIT_FAILURE;
  }

  // We going to loop through and collect a list of all messages
  // This is done so we can access arbitrary points in the bag
  // NOTE: if we instantiate messages here, this requires the whole bag to be read
  // NOTE: thus we just check the topic which allows us to quickly loop through the index
  // NOTE: see this PR https://github.com/ros/ros_comm/issues/117
  double max_camera_time = -1;
  std::vector<rosbag::MessageInstance> msgs;
  for (const rosbag::MessageInstance &msg : view) {
    if (!ros::ok())
      break;
    if (msg.getTopic() == topic_imu) {
      msgs.push_back(msg);
    }
    if (msg.getTopic() == topic_camera) {
      msgs.push_back(msg);
      max_camera_time = std::max(max_camera_time, msg.getTime().toSec());
    }
  }
  PRINT_DEBUG("[SERIAL]: total of %zu messages!\n", msgs.size());

  // Monocular input decodes the next frames ahead of the estimator once it is initialized.
  // rosbag chunk decompression must not share a Bag with the IMU reader.
  rosbag::Bag prefetch_bag;
  std::unique_ptr<rosbag::View> prefetch_view;
  std::vector<rosbag::MessageInstance> prefetch_messages;
  struct PreparedFrame { ros::Time bag_time; sensor_msgs::ImageConstPtr image; };
  std::unique_ptr<BoundedFramePrefetch<PreparedFrame>> prefetch;
  const auto start_prefetch = [&](size_t first_frame_index) {
    const ros::Time first_frame_time = msgs.at(first_frame_index).getTime();
    prefetch_bag.open(path_to_bag, rosbag::bagmode::Read);
    prefetch_view.reset(new rosbag::View(prefetch_bag, rosbag::TopicQuery(topic_camera), first_frame_time, time_finish));
    prefetch_messages = serial_camera_tail(msgs, first_frame_index, *prefetch_view);
    prefetch.reset(new BoundedFramePrefetch<PreparedFrame>(prefetch_messages.size(), [&](size_t index) {
      const auto &message = prefetch_messages.at(index);
      auto image = extract_image_msg(message);
      if (!image)
        throw std::runtime_error("invalid camera image");
      return PreparedFrame{message.getTime(), image};
    }));
  };

  //===================================================================================
  //===================================================================================
  //===================================================================================

  // Loop through our message array, and lets process them
  // For real-time playback - track cumulative time from start
  auto wall_start = std::chrono::steady_clock::now();
  ros::Time bag_start_time = msgs.at(0).getTime();
  // Whether the system was initialized before the previous message was processed
  bool initialized_before_previous = false;

  for (int m = 0; m < (int)msgs.size(); m++) {

    // End once we reach the last time, or skip if before beginning time (shouldn't happen)
    if (!ros::ok() || msgs.at(m).getTime() > time_finish || msgs.at(m).getTime().toSec() > max_camera_time)
      break;
    if (msgs.at(m).getTime() < time_init)
      continue;

    // Real-time playback with catch-up mode
    if (bag_realtime_factor > 0) {
      ros::Time current_msg_time = msgs.at(m).getTime();
      double bag_elapsed = (current_msg_time - bag_start_time).toSec();
      auto actual_wall = std::chrono::steady_clock::now() - wall_start;

      // Normal target time (1x speed)
      auto target_wall_normal = std::chrono::duration<double>(bag_elapsed / bag_realtime_factor);
      // Catch-up target time (2x speed)
      auto target_wall_catchup = std::chrono::duration<double>(bag_elapsed / (bag_realtime_factor * 2.0));

      // The delay of a message handled before initialization is not carried over
      if (bag_realtime_exclude_initialization && !initialized_before_previous && actual_wall > target_wall_normal) {
        const auto delay = std::chrono::duration_cast<std::chrono::steady_clock::duration>(actual_wall - target_wall_normal);
        wall_start += delay;
        actual_wall -= delay;
      }
      initialized_before_previous = sys->initialized();

      if (actual_wall < target_wall_normal) {
        // Ahead of normal progress, wait to maintain set speed
        std::this_thread::sleep_for(target_wall_normal - actual_wall);
      } else if (actual_wall < target_wall_catchup) {
        // Behind but within catch-up range, catch up at 2x set speed
        std::this_thread::sleep_for(target_wall_catchup - actual_wall);
      }
      // else: Too far behind (beyond 2x speed range), don't wait
    }

    // IMU processing
    if (msgs.at(m).getTopic() == topic_imu) {
      viz->callback_inertial(msgs.at(m).instantiate<sensor_msgs::Imu>());
      // After a reset, show RESET for 1 s and shift wall_start so the replay does not try to catch up
      if (sys->consume_reset_event()) {
        PRINT_INFO(CYAN "[SERIAL]: Reset detected, sleeping 1 second\n" RESET);
        std::this_thread::sleep_for(std::chrono::seconds(1));
        wall_start += std::chrono::seconds(1);
      }
    }

    // Camera processing (monocular)
    if (msgs.at(m).getTopic() == topic_camera) {
      sensor_msgs::ImageConstPtr image;
      if (prefetch || sys->initialized()) {
        try {
          if (!prefetch)
            start_prefetch(m);
          PreparedFrame frame;
          if (!prefetch->next(frame) || frame.bag_time != msgs.at(m).getTime())
            throw std::runtime_error("prefetch frame ordering mismatch");
          image = std::move(frame.image);
        } catch (const std::exception &e) {
          PRINT_ERROR(RED "[SERIAL]: frame prefetch failed: %s\n" RESET, e.what());
          if (prefetch)
            prefetch->close();
          viz->shutdown_workers();
          return EXIT_FAILURE;
        }
      } else {
        image = extract_image_msg(msgs.at(m));
      }
      viz->callback_monocular(image, 0);
    }
  }

  // Final visualization
  if (prefetch)
    prefetch->close();
  viz->shutdown_workers();
  viz->visualize_final();
  // Keep the publisher alive while ROS drains the final asynchronous state messages.
  std::this_thread::sleep_for(std::chrono::seconds(1));
  fflush(stdout);
  fflush(stderr);
  _exit(0);
  // Done!
  return EXIT_SUCCESS;
}
