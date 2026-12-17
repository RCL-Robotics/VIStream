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

#ifndef OV_MSCKF_ROS1VISUALIZER_H
#define OV_MSCKF_ROS1VISUALIZER_H

#include <geometry_msgs/PoseStamped.h>
#include <image_transport/image_transport.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <std_msgs/Float64MultiArray.h>
#include <tf/transform_broadcaster.h>

#include <cstdint>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include <Eigen/Eigen>
#include <boost/date_time/posix_time/posix_time.hpp>
#include <boost/filesystem.hpp>
#include <cv_bridge/cv_bridge.h>

namespace ov_core {
class YamlParser;
struct CameraData;
} // namespace ov_core

namespace ov_msckf {

class VioManager;
class CameraUpdateScheduler;

/**
 * @brief Helper class that will publish results onto the ROS framework.
 *
 * Also saves the current total state to file.
 * We visualize the following things:
 * - State of the system on TF, pose message, and path
 * - Image of our tracker
 * - The optimizer's landmarks
 */
class ROS1Visualizer {

public:
  /**
   * @brief Default constructor
   * @param nh ROS node handler
   * @param app Core estimator manager
   * @param preserve_reset_event Leave reset notification for the serial bag runner
   */
  ROS1Visualizer(std::shared_ptr<ros::NodeHandle> nh, std::shared_ptr<VioManager> app, bool preserve_reset_event = false);

  /// Stops background workers before releasing visualization resources.
  ~ROS1Visualizer();

  /// Stop camera and image workers. Safe to call repeatedly.
  void shutdown_workers();

  /**
   * @brief Will visualize the system if we have new things
   */
  void visualize();

  /**
   * @brief Will publish our odometry message for the current timestep.
   * This will take the current state estimate and get the propagated pose to the desired time.
   * This can be used to get pose estimates on systems which require high frequency pose estimates.
   */
  void visualize_odometry(double timestamp);

  /**
   * @brief After the run has ended, print results
   */
  void visualize_final();

  /// Callback for inertial information
  void callback_inertial(const sensor_msgs::Imu::ConstPtr &msg);

  /// Callback for monocular cameras information
  void callback_monocular(const sensor_msgs::ImageConstPtr &msg0, int cam_id0);


protected:
  /// Publish the current state
  void publish_state();

  /// Publish Pose-derived Depth scale records produced since the previous call.
  void publish_pose_depth_scale();

  /// Publish the Depth scale states of the inference frames in the window after each update.
  void publish_depth_scale();

  /// Publish the active tracking image
  void publish_images();

  /// Publish processed camera images (after undistortion and downsampling)
  void publish_processed_camera_images(const ov_core::CameraData &cam_msg);

  /// Publish current features
  void publish_features();

  /// Queue a camera measurement and wake the camera update scheduler.
  void queue_camera_measurement(ov_core::CameraData message);

  /// Reuse an immutable zero-valued mask for cameras without segmentation.
  cv::Mat zero_camera_mask(int camera_id, const cv::Size &size);

  /// Process all camera measurements older than the supplied IMU timestamp.
  void process_camera_queue(double imu_timestamp);

  /// Global node handler
  std::shared_ptr<ros::NodeHandle> _nh;

  /// Core application of the filter system
  std::shared_ptr<VioManager> _app;

  // Our publishers
  image_transport::Publisher it_pub_tracks;
  std::vector<image_transport::Publisher> it_pub_raw_camera;
  ros::Publisher pub_pathimu;
  ros::Publisher pub_pose_imu;
  ros::Publisher pub_vistream_output_state;
  /// Reconstruction-only Pose-derived Depth scale, one record per model prediction with a pose.
  ros::Publisher pub_vistream_pose_depth_scale;
  ros::Publisher pub_vistream_depth_scale;
  ros::Publisher pub_points_msckf;
  std::shared_ptr<tf::TransformBroadcaster> mTfBr;

  // For path viz
  unsigned int poses_seq_imu = 0;
  std::map<double, geometry_msgs::PoseStamped> optimizer_poses_imu;

  // Start and end timestamps
  bool start_time_set = false;
  boost::posix_time::ptime rT1, rT2;

  /// Queue up camera measurements sorted by time and trigger once we have
  /// exactly one IMU measurement with timestamp newer than the camera measurement
  /// This also handles out-of-order camera measurements, which is rare, but
  /// a nice feature to have for general robustness to bad camera drivers.
  std::deque<ov_core::CameraData> camera_queue;
  std::mutex camera_queue_mtx;
  std::unique_ptr<CameraUpdateScheduler> camera_update_scheduler;
  double camera_processing_resume_after_imu = -1.0;
  bool preserve_reset_event = false;

  // Serialize all estimator access across IMU and camera callbacks.
  std::mutex estimator_mtx;

  std::mutex mask_cache_mtx;
  std::vector<cv::Mat> zero_camera_masks;

  // Shut the camera update scheduler down once
  std::once_flag workers_shutdown_once;

  // Last camera message timestamps we have received (mapped by cam id)
  std::map<int, double> camera_last_timestamp;

  // Last timestamp we visualized at
  uint64_t last_visualization_optimizer_revision = 0;
  double last_visualization_timestamp_image = 0;

  // Reset detection
  bool was_initialized = false;
  bool vistream_initial_window_published = false;

  // TF publishing switches
  bool publish_global2imu_tf = true;
  bool publish_calibration_tf = true;

  // File of the state estimate (TUM format)
  std::ofstream of_state_est;
};

} // namespace ov_msckf

#endif // OV_MSCKF_ROS1VISUALIZER_H
