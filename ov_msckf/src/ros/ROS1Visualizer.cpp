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

#include "ROS1Visualizer.h"

#include "core/VioManager.h"
#include "ros/CameraUpdateScheduler.h"
#include "ros/ROSVisualizerHelper.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "update/OptimizerStateView.h"
#include "utils/print.h"
#include "utils/sensor_data.h"
#include <sensor_msgs/image_encodings.h>

#include <chrono>
#include <cmath>
#include <exception>
#include <limits>

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

namespace {

bool valid_propagated_pose(const Eigen::Matrix<double, 13, 1> &state) {
  return state.block<7, 1>(0, 0).allFinite() && std::abs(state.block<4, 1>(0, 0).norm() - 1.0) <= 1e-6;
}

} // namespace

ROS1Visualizer::ROS1Visualizer(std::shared_ptr<ros::NodeHandle> nh, std::shared_ptr<VioManager> app, bool preserve_reset_event)
    : _nh(nh), _app(app), preserve_reset_event(preserve_reset_event) {

  // Setup our transform broadcaster
  mTfBr = std::make_shared<tf::TransformBroadcaster>();

  // Create image transport
  image_transport::ImageTransport it(*_nh);

  // Setup pose and path publisher
  pub_pose_imu = nh->advertise<geometry_msgs::PoseStamped>("pose_imu", 2);
  PRINT_DEBUG("Publishing: %s\n", pub_pose_imu.getTopic().c_str());
  // Initialization publishes the complete optimizer window in one callback,
  // so this queue must be larger than the configured initialization window.
  pub_vistream_output_state = nh->advertise<std_msgs::Float64MultiArray>("vistream_output_state", 1000);
  PRINT_DEBUG("Publishing: %s\n", pub_vistream_output_state.getTopic().c_str());
  pub_vistream_pose_depth_scale = nh->advertise<std_msgs::Float64MultiArray>("vistream_pose_depth_scale", 1000);
  PRINT_DEBUG("Publishing: %s\n", pub_vistream_pose_depth_scale.getTopic().c_str());
  pub_vistream_depth_scale = nh->advertise<std_msgs::Float64MultiArray>("vistream_depth_scale", 1000);
  PRINT_DEBUG("Publishing: %s\n", pub_vistream_depth_scale.getTopic().c_str());
  pub_pathimu = nh->advertise<nav_msgs::Path>("pathimu", 2);
  PRINT_DEBUG("Publishing: %s\n", pub_pathimu.getTopic().c_str());

  // 3D points publishing
  pub_points_msckf = nh->advertise<sensor_msgs::PointCloud2>("points_msckf", 2);
  PRINT_DEBUG("Publishing: %s\n", pub_points_msckf.getTopic().c_str());

  // Our tracking image
  it_pub_tracks = it.advertise("trackhist", 2);
  PRINT_DEBUG("Publishing: %s\n", it_pub_tracks.getTopic().c_str());

  // Raw camera image publishers
  int num_cameras = _app->get_params().state_options.num_cameras;
  it_pub_raw_camera.resize(num_cameras);
  zero_camera_masks.resize(num_cameras);
  for (int cam_id = 0; cam_id < num_cameras; ++cam_id) {
    std::string raw_topic = "camera_raw/cam" + std::to_string(cam_id);
    it_pub_raw_camera.at(cam_id) = it.advertise(raw_topic, 2);
    PRINT_DEBUG("Publishing: %s\n", it_pub_raw_camera.at(cam_id).getTopic().c_str());
  }

  // option to enable publishing of global to IMU transformation
  nh->param<bool>("publish_global_to_imu_tf", publish_global2imu_tf, true);
  nh->param<bool>("publish_calibration_tf", publish_calibration_tf, true);

  // Open the state estimate file and create folders as needed
  {
    std::string filepath_est;
    nh->param<std::string>("filepath_est", filepath_est, "estimate.txt");

    // If it exists, then delete it
    if (boost::filesystem::exists(filepath_est))
      boost::filesystem::remove(filepath_est);

    // Create folder path to this location if not exists
    boost::filesystem::create_directories(boost::filesystem::path(filepath_est.c_str()).parent_path());

    // Open the files
    of_state_est.open(filepath_est.c_str());
    of_state_est << "# timestamp(s) tx ty tz qx qy qz qw" << std::endl;
    // Pass the estimate stream to VioManager (which forwards it to the initializer).
    _app->set_initialization_logstreams(&of_state_est);
  }

  camera_update_scheduler = std::make_unique<CameraUpdateScheduler>(
      [this](double imu_timestamp) { process_camera_queue(imu_timestamp); },
      [](const std::string &message) { PRINT_ERROR("Camera update exception: %s\n", message.c_str()); });

  // Set callback for processed camera images
  _app->set_processed_camera_callback([this](const ov_core::CameraData &processed_msg) {
    this->publish_processed_camera_images(processed_msg);
  });
}

ROS1Visualizer::~ROS1Visualizer() { shutdown_workers(); }

void ROS1Visualizer::shutdown_workers() {
  std::call_once(workers_shutdown_once, [this] {
    camera_update_scheduler->shutdown();
    _app->set_processed_camera_callback({});
  });
}

void ROS1Visualizer::visualize() {

  // Return if we have already visualized
  {
    const std::shared_ptr<const OptimizerStateView> optimizer_view = _app->get_optimizer_state_view();
    const uint64_t optimizer_revision = optimizer_view == nullptr ? 0 : optimizer_view->revision;
    if (last_visualization_optimizer_revision == optimizer_revision && _app->initialized())
      return;
    last_visualization_optimizer_revision = optimizer_revision;
  }

  // Detect reset: was initialized but now not
  if (was_initialized && !_app->initialized()) {
    PRINT_INFO("[VIZ]: Reset detected, clearing paths\n");
    optimizer_poses_imu.clear();
    vistream_initial_window_published = false;
    // Publish empty paths to clear rviz
    nav_msgs::Path empty_path;
    empty_path.header.stamp = ros::Time::now();
    empty_path.header.frame_id = "global";
    pub_pathimu.publish(empty_path);
    // Publish empty point clouds to clear rviz
    std::vector<Eigen::Vector3d> empty_feats;
    sensor_msgs::PointCloud2 empty_cloud = ROSVisualizerHelper::get_ros_pointcloud(empty_feats);
    pub_points_msckf.publish(empty_cloud);
  }
  was_initialized = _app->initialized();

  // publish current image
  publish_images();

  // Return if we have not inited
  if (!_app->initialized())
    return;

  // Save the start time of this dataset
  if (!start_time_set) {
    rT1 = boost::posix_time::microsec_clock::local_time();
    start_time_set = true;
  }

  // publish state
  publish_state();

  // publish points
  publish_features();

  // Save the state estimate
  {
    const VioManager::OutputSnapshot output = _app->get_output_snapshot();
    if (!output.valid)
      return;
    ROSVisualizerHelper::save_state_to_file(output.state, of_state_est, &output.current);
  }
}

void ROS1Visualizer::visualize_odometry(double timestamp) {

  // Return if we have not inited
  if (!_app->initialized())
    return;

  if (!publish_global2imu_tf && !publish_calibration_tf)
    return;

  // Get fast propagate state at the desired timestamp
  const VioManager::OutputPropagationSnapshot output = _app->get_output_propagation_snapshot();
  std::shared_ptr<State> state = output.state;
  Eigen::Matrix<double, 13, 1> state_plus = Eigen::Matrix<double, 13, 1>::Zero();
  if (!_app->get_propagator()->fast_state_propagate(state, timestamp, state_plus))
    return;
  if (!valid_propagated_pose(state_plus))
    return;
  // Publish our transform on TF
  // NOTE: since we use JPL we have an implicit conversion to Hamilton when we publish
  // NOTE: a rotation from GtoI in JPL has the same xyzw as a ItoG Hamilton rotation
  if (publish_global2imu_tf) {
    auto odom_pose = std::make_shared<ov_type::PoseJPL>();
    odom_pose->set_value(state_plus.block(0, 0, 7, 1));
    tf::StampedTransform trans = ROSVisualizerHelper::get_stamped_transform_from_pose(odom_pose, false);
    trans.frame_id_ = "global";
    trans.child_frame_id_ = "imu";
    mTfBr->sendTransform(trans);
  }

  // Loop through each camera calibration and publish it
  if (publish_calibration_tf) {
    for (const auto &calib : state->_calib_IMUtoCAM) {
      tf::StampedTransform trans_calib = ROSVisualizerHelper::get_stamped_transform_from_pose(calib.second, true);
      trans_calib.frame_id_ = "imu";
      trans_calib.child_frame_id_ = "cam" + std::to_string(calib.first);
      mTfBr->sendTransform(trans_calib);
    }
  }
}

void ROS1Visualizer::visualize_final() {

  // Print the total time
  rT2 = boost::posix_time::microsec_clock::local_time();
  PRINT_INFO(REDPURPLE "TIME: %.3f seconds\n\n" RESET, (rT2 - rT1).total_microseconds() * 1e-6);
}

void ROS1Visualizer::callback_inertial(const sensor_msgs::Imu::ConstPtr &msg) {

  // convert into correct format
  ov_core::ImuData message;
  message.timestamp = msg->header.stamp.toSec();
  message.wm << msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z;
  message.am << msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z;

  {
    std::lock_guard<std::mutex> lock(estimator_mtx);
    _app->feed_measurement_imu(message);
    visualize_odometry(message.timestamp);
  }

  camera_update_scheduler->update_imu_watermark(message.timestamp);
}

void ROS1Visualizer::process_camera_queue(double imu_timestamp) {

  if (imu_timestamp <= camera_processing_resume_after_imu)
    return;

  if (preserve_reset_event) {
    std::lock_guard<std::mutex> lock(estimator_mtx);
    if (_app->has_reset_pending())
      return;
  }

  // Keep the queue locked while updating to preserve the original subscriber backpressure.
  std::lock_guard<std::mutex> lck(camera_queue_mtx);
  auto params = _app->get_params();
  size_t num_unique_cameras = (params.state_options.num_cameras == 2) ? 1 : params.state_options.num_cameras;
  std::map<int, bool> unique_cam_ids;
  for (const auto &queued_message : camera_queue) {
    unique_cam_ids[queued_message.sensor_ids.at(0)] = true;
  }
  if (unique_cam_ids.size() != num_unique_cameras)
    return;

  double timestamp_imu_inC = 0.0;
  {
    std::lock_guard<std::mutex> lock(estimator_mtx);
    timestamp_imu_inC = imu_timestamp - _app->get_state()->_calib_dt_CAMtoIMU->value()(0);
  }

  while (!camera_queue.empty() && camera_queue.front().timestamp < timestamp_imu_inC) {
    auto rT0_1 = boost::posix_time::microsec_clock::local_time();
    double update_dt = 100.0 * (timestamp_imu_inC - camera_queue.front().timestamp);
    bool reset_triggered = false;
    {
      std::lock_guard<std::mutex> lock(estimator_mtx);
      bool reset_was_pending = _app->has_reset_pending();
      _app->feed_measurement_camera(camera_queue.front());
      visualize();
      reset_triggered = !reset_was_pending && _app->has_reset_pending();
      if (reset_triggered && !preserve_reset_event)
        _app->consume_reset_event();
    }
    camera_queue.pop_front();
    if (reset_triggered) {
      camera_processing_resume_after_imu = imu_timestamp;
      break;
    }
    auto rT0_2 = boost::posix_time::microsec_clock::local_time();
    double time_total = (rT0_2 - rT0_1).total_microseconds() * 1e-6;
    PRINT_DEBUG(BLUE "[TIME]: %.4f seconds total (%.1f hz, %.2f ms behind)\n" RESET, time_total, 1.0 / time_total, update_dt);
  }
}

void ROS1Visualizer::queue_camera_measurement(ov_core::CameraData message) {
  {
    std::lock_guard<std::mutex> lck(camera_queue_mtx);
    camera_queue.push_back(std::move(message));
    std::sort(camera_queue.begin(), camera_queue.end());
  }
  camera_update_scheduler->notify_camera();
}

cv::Mat ROS1Visualizer::zero_camera_mask(int camera_id, const cv::Size &size) {
  if (camera_id < 0 || static_cast<size_t>(camera_id) >= zero_camera_masks.size())
    return cv::Mat::zeros(size, CV_8UC1);
  std::lock_guard<std::mutex> lock(mask_cache_mtx);
  cv::Mat &mask = zero_camera_masks.at(static_cast<size_t>(camera_id));
  if (mask.empty() || mask.size() != size)
    mask = cv::Mat::zeros(size, CV_8UC1);
  return mask;
}

void ROS1Visualizer::callback_monocular(const sensor_msgs::ImageConstPtr &msg0, int cam_id0) {

  // Check if we should drop this image
  double timestamp = msg0->header.stamp.toSec();
  double time_delta = 1.0 / _app->get_params().track_frequency;
  {
    std::lock_guard<std::mutex> lck(camera_queue_mtx);
    if (camera_last_timestamp.find(cam_id0) != camera_last_timestamp.end() && timestamp < camera_last_timestamp.at(cam_id0) + time_delta)
      return;
    camera_last_timestamp[cam_id0] = timestamp;
  }

  // Get the image
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvShare(msg0, sensor_msgs::image_encodings::MONO8);
  } catch (cv_bridge::Exception &e) {
    PRINT_ERROR("cv_bridge exception: %s", e.what());
    return;
  }

  // Create the measurement
  ov_core::CameraData message;
  message.timestamp = cv_ptr->header.stamp.toSec();
  message.sensor_ids.push_back(cam_id0);
  message.images.push_back(cv_ptr->image.clone());

  // An empty (all-zero) mask: every pixel may hold a feature
  message.masks.push_back(zero_camera_mask(cam_id0, cv_ptr->image.size()));

  queue_camera_measurement(std::move(message));
}

void ROS1Visualizer::publish_pose_depth_scale() {
  // Drain unconditionally so records cannot accumulate without a subscriber.
  const std::vector<StreamPoseDepthScaleRecord> records = _app->take_pose_depth_scale_records();
  if (pub_vistream_pose_depth_scale.getNumSubscribers() == 0)
    return;
  const VioManagerOptions &params = _app->get_params();
  for (const StreamPoseDepthScaleRecord &record : records) {
    std_msgs::Float64MultiArray message;
    message.layout.dim.resize(1);
    message.layout.dim[0].label =
        "vistream.pose-depth-scale.v1:timestamp_camera,model_session_epoch,window_intervals,"
        "minimum_vio_displacement_m,step_available,vio_displacement_m,model_displacement,step_admissible,"
        "window_admissible_steps,window_scale,applied_scale,applied_valid,decision";
    message.layout.dim[0].size = 13;
    message.layout.dim[0].stride = 13;
    message.data = {record.timestamp,
                    static_cast<double>(record.session_epoch),
                    static_cast<double>(params.opt_pose_depth_scale_window_intervals),
                    params.opt_pose_depth_scale_minimum_vio_displacement_m,
                    record.step_available ? 1.0 : 0.0,
                    record.vio_displacement_m,
                    record.model_displacement,
                    record.step_admissible ? 1.0 : 0.0,
                    static_cast<double>(record.window_admissible_steps),
                    record.window_scale,
                    record.applied_scale,
                    record.applied_valid ? 1.0 : 0.0,
                    static_cast<double>(static_cast<int>(record.decision))};
    pub_vistream_pose_depth_scale.publish(message);
  }
}

void ROS1Visualizer::publish_depth_scale() {
  // Drain unconditionally so records cannot accumulate without a subscriber.
  const std::vector<StreamDepthScaleRecord> records = _app->take_depth_scale_records();
  if (pub_vistream_depth_scale.getNumSubscribers() == 0)
    return;
  for (const StreamDepthScaleRecord &record : records) {
    std_msgs::Float64MultiArray message;
    message.layout.dim.resize(1);
    message.layout.dim[0].label =
        "vistream.depth-scale.v1:timestamp_camera,chunk_id,newest_timestamp,log_scale,scale,landmarks,observed,updates";
    message.layout.dim[0].size = 8;
    message.layout.dim[0].stride = 8;
    message.data = {record.timestamp,
                    static_cast<double>(record.chunk_id),
                    record.newest_timestamp,
                    record.log_scale,
                    std::exp(record.log_scale),
                    static_cast<double>(record.landmarks),
                    record.observed ? 1.0 : 0.0,
                    static_cast<double>(record.updates)};
    pub_vistream_depth_scale.publish(message);
  }
}

void ROS1Visualizer::publish_state() {
  publish_pose_depth_scale();
  publish_depth_scale();

  // Get the current state
  const VioManager::OutputSnapshot output = _app->get_output_snapshot();
  if (!output.valid)
    return;
  std::shared_ptr<State> state = output.state;
  const std::shared_ptr<const OptimizerStateView> optimizer_view = output.optimizer_view;

  // We want to publish in the IMU clock frame
  // The timestamp in the state will be the last camera time
  double t_ItoC = state->_calib_dt_CAMtoIMU->value()(0);
  double pose_timestamp = state->_timestamp;
  Eigen::Vector4d pose_quaternion = output.current.q_GtoI;
  Eigen::Vector3d pose_position = output.current.p_IinG;
  if (optimizer_view != nullptr && !optimizer_view->empty()) {
    const OptimizerFrameState &newest_frame = optimizer_view->frames.back();
    pose_timestamp = newest_frame.timestamp;
    pose_quaternion = newest_frame.q_GtoI;
    pose_position = newest_frame.p_IinG;
  }
  double timestamp_inI = pose_timestamp + t_ItoC;

  geometry_msgs::PoseStamped poseIinMMean;
  poseIinMMean.header.stamp = ros::Time(timestamp_inI);
  poseIinMMean.header.seq = poses_seq_imu;
  poseIinMMean.header.frame_id = "global";
  poseIinMMean.pose.orientation.x = pose_quaternion(0);
  poseIinMMean.pose.orientation.y = pose_quaternion(1);
  poseIinMMean.pose.orientation.z = pose_quaternion(2);
  poseIinMMean.pose.orientation.w = pose_quaternion(3);
  poseIinMMean.pose.position.x = pose_position(0);
  poseIinMMean.pose.position.y = pose_position(1);
  poseIinMMean.pose.position.z = pose_position(2);
  if (pub_pose_imu.getNumSubscribers() != 0)
    pub_pose_imu.publish(poseIinMMean);

  // Stable algorithm-output record used by the canonical *.vistream.h5 packer.
  // Layout v1 (36 doubles): timestamp_camera, timestamp_imu, q_GtoI_xyzw, p_IinG_m,
  // v_IinG_mps, bg_radps, ba_mps2, model_to_metric, scale_valid,
  // T_G_C row-major.  T_G_C translation is already metric and must never be
  // multiplied by model_to_metric during depth materialization.
  if (pub_vistream_output_state.getNumSubscribers() != 0 && state->_calib_IMUtoCAM.count(0) != 0) {
    const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(0)->Rot();
    const Eigen::Vector3d p_IinC = state->_calib_IMUtoCAM.at(0)->pos();
    const auto publish_output_record = [&](const OptimizerFrameState &frame) {
      const Eigen::Matrix3d R_GtoC = R_ItoC * quat_2_Rot(frame.q_GtoI);
      Eigen::Matrix4d T_G_C = Eigen::Matrix4d::Identity();
      T_G_C.block<3, 3>(0, 0) = R_GtoC.transpose();
      T_G_C.block<3, 1>(0, 3) = frame.p_IinG - R_GtoC.transpose() * p_IinC;

      std_msgs::Float64MultiArray output_state;
      output_state.layout.dim.resize(1);
      output_state.layout.dim[0].label =
          "vistream.output-state.v1:timestamp_camera,timestamp_imu,q_GtoI_xyzw,p_IinG_m,v_IinG_mps,bg_radps,ba_mps2,"
          "model_to_metric,model_to_metric_valid,T_G_C_row_major";
      output_state.layout.dim[0].size = 36;
      output_state.layout.dim[0].stride = 36;
      output_state.data.reserve(36);
      output_state.data.push_back(frame.timestamp);
      output_state.data.push_back(frame.timestamp + t_ItoC);
      for (int index = 0; index < 4; ++index)
        output_state.data.push_back(frame.q_GtoI(index));
      for (int index = 0; index < 3; ++index)
        output_state.data.push_back(frame.p_IinG(index));
      for (int index = 0; index < 3; ++index)
        output_state.data.push_back(frame.v_IinG(index));
      for (int index = 0; index < 3; ++index)
        output_state.data.push_back(frame.bias_g(index));
      for (int index = 0; index < 3; ++index)
        output_state.data.push_back(frame.bias_a(index));
      output_state.data.push_back(output.model_to_metric_valid
                                      ? output.model_to_metric
                                      : std::numeric_limits<double>::quiet_NaN());
      output_state.data.push_back(output.model_to_metric_valid ? 1.0 : 0.0);
      for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col)
          output_state.data.push_back(T_G_C(row, col));
      }
      pub_vistream_output_state.publish(output_state);
    };
    if (!vistream_initial_window_published &&
        (!output.initialization_frames.empty() || (optimizer_view != nullptr && !optimizer_view->empty()))) {
      for (const OptimizerFrameState &frame : output.initialization_frames)
        publish_output_record(frame);
      // Publish retained post-solve states after the initializer states. The
      // packer deliberately keeps the last record for duplicate timestamps.
      if (optimizer_view != nullptr) {
        for (const OptimizerFrameState &frame : optimizer_view->frames)
          publish_output_record(frame);
      }
      vistream_initial_window_published = true;
    } else {
      publish_output_record(output.current);
    }
  }

  //=========================================================
  //=========================================================

  {
    if (optimizer_view != nullptr) {
      for (const OptimizerFrameState &frame : optimizer_view->frames) {
        geometry_msgs::PoseStamped pose;
        pose.header.stamp = ros::Time(frame.timestamp + t_ItoC);
        pose.header.seq = poses_seq_imu;
        pose.header.frame_id = "global";
        pose.pose.orientation.x = frame.q_GtoI(0);
        pose.pose.orientation.y = frame.q_GtoI(1);
        pose.pose.orientation.z = frame.q_GtoI(2);
        pose.pose.orientation.w = frame.q_GtoI(3);
        pose.pose.position.x = frame.p_IinG(0);
        pose.pose.position.y = frame.p_IinG(1);
        pose.pose.position.z = frame.p_IinG(2);
        optimizer_poses_imu[frame.timestamp] = pose;
      }
    }
  }

  if (pub_pathimu.getNumSubscribers() != 0) {
    // Create our path (imu). Keep history above even without a subscriber so a
    // late subscriber receives the complete path on the next update.
    nav_msgs::Path arrIMU;
    arrIMU.header.stamp = ros::Time::now();
    arrIMU.header.seq = poses_seq_imu;
    arrIMU.header.frame_id = "global";
    const size_t stride = std::floor((double)optimizer_poses_imu.size() / 16384.0) + 1;
    size_t index = 0;
    for (const auto &entry : optimizer_poses_imu) {
      if (index++ % stride == 0)
        arrIMU.poses.push_back(entry.second);
    }
    pub_pathimu.publish(arrIMU);
  }

  // Move them forward in time
  poses_seq_imu++;
}

void ROS1Visualizer::publish_processed_camera_images(const ov_core::CameraData &cam_msg) {

  if (it_pub_raw_camera.empty())
    return;

  for (size_t idx = 0; idx < cam_msg.images.size(); idx++) {
    int cam_id = (idx < cam_msg.sensor_ids.size()) ? cam_msg.sensor_ids.at(idx) : static_cast<int>(idx);
    if (cam_id < 0 || cam_id >= static_cast<int>(it_pub_raw_camera.size()))
      continue;
    if (it_pub_raw_camera.at(cam_id).getNumSubscribers() == 0)
      continue;
    const cv::Mat &image = cam_msg.images.at(idx);
    if (image.empty())
      continue;

    std_msgs::Header header;
    header.stamp = ros::Time(cam_msg.timestamp);
    header.frame_id = "cam" + std::to_string(cam_id);

    std::string encoding = sensor_msgs::image_encodings::MONO8;
    if (image.type() == CV_8UC3) {
      encoding = sensor_msgs::image_encodings::BGR8;
    } else if (image.type() == CV_8UC4) {
      encoding = sensor_msgs::image_encodings::BGRA8;
    }
    sensor_msgs::ImagePtr msg = cv_bridge::CvImage(header, encoding, image).toImageMsg();
    it_pub_raw_camera.at(cam_id).publish(msg);
  }
}

void ROS1Visualizer::publish_images() {

  // Return if we have already visualized
  if (_app->get_state() == nullptr)
    return;
  if (last_visualization_timestamp_image == _app->get_state()->_timestamp && _app->initialized())
    return;
  last_visualization_timestamp_image = _app->get_state()->_timestamp;

  // Check if we have subscribers
  if (it_pub_tracks.getNumSubscribers() == 0)
    return;

  // Get our image of history tracks
  cv::Mat img_history = _app->get_historical_viz_image();
  if (img_history.empty())
    return;

  // Scale up for better visibility in rviz
  double scale_factor = _app->get_params().viz_image_scale;
  cv::resize(img_history, img_history, cv::Size(), scale_factor, scale_factor, cv::INTER_LINEAR);

  // Create our message
  std_msgs::Header header;
  header.stamp = ros::Time::now();
  header.frame_id = "cam0";
  sensor_msgs::ImagePtr exl_msg = cv_bridge::CvImage(header, "bgr8", img_history).toImageMsg();

  // Publish
  it_pub_tracks.publish(exl_msg);
}

void ROS1Visualizer::publish_features() {

  // Check if we have subscribers
  if (pub_points_msckf.getNumSubscribers() == 0)
    return;

  // Get our good MSCKF features
  std::vector<Eigen::Vector3d> feats_msckf = _app->get_good_features_MSCKF();
  sensor_msgs::PointCloud2 cloud = ROSVisualizerHelper::get_ros_pointcloud(feats_msckf);
  pub_points_msckf.publish(cloud);
}
