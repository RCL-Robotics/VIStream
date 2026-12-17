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

#include "FF3DInitializer.h"

#include "ceres/Factor_GenericPrior.h"
#include "ceres/Factor_ImageReprojCalib.h"
#include "ceres/Factor_ImuCPIv1.h"
#include "ceres/Factor_PointCloudScale.h"
#include "ceres/State_JPLQuatLocal.h"
#include "ff3d/RansacGatePolicy.h"
#include "ff3d/RansacCandidate.h"
#include "ff3d/RansacSeed.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <random>
#include <set>
#include <boost/filesystem.hpp>

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "types/IMU.h"
#include "types/Landmark.h"
#include "types/PoseJPL.h"
#include "types/Vec.h"
#include "utils/colors.h"
#include "utils/print.h"
#include "utils/FF3DModelSession.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"
#include "utils/helper.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <boost/filesystem.hpp>
#include <opencv2/core/eigen.hpp>
#include <cmath>
#include <exception>
#include <mutex>
#include <unordered_set>
#include <limits>
#include <ros/ros.h>
#include <sensor_msgs/point_cloud2_iterator.h>
using namespace ov_core;
using namespace ov_type;
using namespace ov_init;

FF3DInitializer::FF3DInitializer(const InertialInitializerOptions &params_, std::shared_ptr<ov_core::FeatureDatabase> db,
                                 std::shared_ptr<std::vector<ov_core::ImuData>> imu_data_)
    : params(params_), _db(db), imu_data(imu_data_) {

  params.validate_ff3d_warmup_options();

  min_num_meas_to_optimize = static_cast<int>(params.init_window_time);
  min_valid_features = 8;
  size_pointcloud_scale = 1;
  size_velocity = 3;
  size_gravity = 3;
  size_pose_scale = 0;
  system_size = size_pointcloud_scale + size_pose_scale + 3 + 3;
  // Initialize ROS communication for FF3D data
  if (ros::isInitialized()) {
      ros_node_ = std::make_shared<ros::NodeHandle>();
      // Requests are commands, not state. Latching would replay a stale initialization batch when
      // the inference node reconnects and corrupt a stateful HorizonStream session.
      ff3d_request_pub_ = ros_node_->advertise<std_msgs::Float64MultiArray>(ff3d_request_topic_, 1, false);
      ff3d_reset_epoch_pub_ = ros_node_->advertise<std_msgs::UInt64>(ff3d_reset_epoch_topic_, 1, false);
      ff3d_reset_epoch_ack_sub_ =
          ros_node_->subscribe(ff3d_reset_epoch_ack_topic_, 1, &FF3DInitializer::ff3dResetEpochAckCallback, this);
      ff3d_request_terminal_sub_ =
          ros_node_->subscribe(ff3d_request_terminal_topic_, 10, &FF3DInitializer::ff3dRequestTerminalCallback, this);
      ff3d_pointcloud_sub_ = ros_node_->subscribe(ff3d_pointcloud_topic_, 10, &FF3DInitializer::ff3dPointcloudCallback, this);
      ff3d_camera_sub_ = ros_node_->subscribe(ff3d_pose_topic_, 10, &FF3DInitializer::ff3dCameraCallback, this);
      ros_topics_ready_ = true;
  } else {
    ros_topics_ready_ = false;
    PRINT_WARNING(YELLOW "[INIT]: ROS not initialized, FF3D data acquisition disabled!\n" RESET);
  }
}

bool FF3DInitializer::initialize(std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &_features_SLAM,
                                 InitializationMetrics &metrics, FF3DInitializationAttemptSnapshot &attempt_snapshot) {
  // Increment attempt count at entry point
  metrics.attempt_count++;
  PRINT_INFO(BOLDCYAN "\n========== [INIT] attempt #%d (model=%s) ==========\n" RESET,
             metrics.attempt_count,
             "POINT3D");

  return initialize_pointcloud(_features_SLAM, metrics, attempt_snapshot);
}

uint32_t FF3DInitializer::get_model_session_epoch() const {
  std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
  return ff3d_model_session_epoch_;
}

bool FF3DInitializer::initialize_pointcloud(std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &_features_SLAM,
                                            InitializationMetrics &metrics, FF3DInitializationAttemptSnapshot &attempt_snapshot) {
  p_I0inG.setZero();
  // Clear trajectory data for this attempt (but keep attempt statistics)
  metrics.nonlinear_traj.clear();
  metrics.ff3d_traj.clear();
  metrics.linear_scale = 0.0;
  metrics.nonlinear_scales.clear();
  metrics.ransac_inlier_ratio = -1.0;
  features_point3d_c0_.clear();
  // Reset pointcloud normalization scale for this attempt
  pointcloud_norm_scale_ = 1.0f;
  // Get the newest and oldest timestamps we will try to initialize between!
  double newest_cam_time = -1;
  for (auto const &feat : _db->get_internal_data()) {
    for (auto const &camtimepair : feat.second->timestamps) {
      for (auto const &time : camtimepair.second) {
        newest_cam_time = std::max(newest_cam_time, time);
      }
    }
  }
  double oldest_time = newest_cam_time - params.init_window_time;
  if (newest_cam_time < 0 || oldest_time < 0) {
    return false;
  }

  // Remove all measurements that are older than our initialization window
  // Then we will try to use all features that are in the feature database!
  _db->cleanup_measurements(oldest_time);
  bool have_old_imu_readings = false;
  auto it_imu = imu_data->begin();
  while (it_imu != imu_data->end() && it_imu->timestamp < oldest_time + params.calib_camimu_dt) {
    have_old_imu_readings = true;
    it_imu = imu_data->erase(it_imu);
  }
  // Feature count check
  if (_db->get_internal_data().size() < 0.75 * params.init_max_features) {
    PRINT_WARNING(RED "[INIT]: only %zu valid features of required (%.0f thresh)!!\n" RESET, _db->get_internal_data().size(),
                  0.95 * params.init_max_features);
    metrics.record_failure(InitFailureReason::NOT_ENOUGH_FEATURES);
    return false;
  }
  if (imu_data->size() < 2 || !have_old_imu_readings) {
    return false;
  }

  // Record first attempt time AFTER the data-sufficiency gate. Only attempts that actually
  // have enough IMU history to proceed count as the "first real attempt". This makes the
  // metric reflect the *struggle* time after data is sufficient, not the IMU accumulation wait.
  if (metrics.first_attempt_oldest_time < 0) {
    metrics.first_attempt_oldest_time = oldest_time;
  }

  // Now we will make a copy of our features here
  // We do this to ensure that the feature database can continue to have new
  // measurements appended to it in an async-manor so this initialization
  // can be performed in a secondary thread while feature tracking is still performed.
  std::unordered_map<size_t, std::shared_ptr<Feature>> features;
  for (const auto &feat : _db->get_internal_data()) {
    auto feat_new = std::make_shared<Feature>();
    feat_new->featid = feat.second->featid;
    feat_new->uvs = feat.second->uvs;
    feat_new->uvs_norm = feat.second->uvs_norm;
    feat_new->timestamps = feat.second->timestamps;
    features.insert({feat.first, feat_new});
  }

  // Validation information for features/camera pose we can use
  bool have_stereo = false;
  std::map<size_t, int> map_features_num_meas;      // feature_id -> number of measurements for each feature
  int measurements_size = 0;
  double oldest_camera_time = INFINITY;
  std::map<double, bool> map_camera_times;          // timestamp -> whether this camera frame is used for initialization
  std::map<size_t, bool> map_camera_ids;

  // Validate features and collect camera poses; only use features visible in the first frame
  if (!select_features_and_keyframes_firstanchored(features, newest_cam_time, have_stereo,
                                   map_features_num_meas, measurements_size, oldest_camera_time,
                                   map_camera_times, map_camera_ids)) {
    metrics.record_failure(InitFailureReason::NOT_ENOUGH_FEATURES);
    return false;
  }
  // IMU-Preintegraion
  // map_camera_cpi_I0toIi: Ii w.r.t I0, used in linear system
  // map_camera_cpi_IitoIi1: Ii+1 w.r.t Ii, used in MLE optimization
  std::map<double, std::shared_ptr<ov_core::CpiV1>> map_camera_cpi_I0toIi, map_camera_cpi_IitoIi1;
  if (!compute_camera_imu_preintegration(map_camera_times,
                                          /*oldest*/ oldest_camera_time,
                                          params.init_bias_g,
                                          params.init_bias_a,
                                          imu_data,
                                          map_camera_cpi_I0toIi,
                                          map_camera_cpi_IitoIi1)) {
    metrics.record_failure(InitFailureReason::DATA_LOAD_FAILED);
    return false;
  }
  
  if (!load_ff3d_data(map_camera_times, oldest_camera_time)) {
    metrics.record_failure(InitFailureReason::DATA_LOAD_FAILED);
    return false;
  }

  // Invalidate non-finite, zero-length, and non-positive-confidence points.
  int total_filtered = 0;
  for (auto &entry : ff3d_point3d_data) {
    total_filtered += invalidate_degenerate_pointcloud_samples(entry.second);
  }
  PRINT_INFO(CYAN "[INIT]: Invalidated %d pointcloud samples in %zu frames\n" RESET,
             total_filtered, ff3d_point3d_data.size());

  // Make sure we have enough measurements to fully constrain the system
  if (measurements_size < system_size) {
    PRINT_WARNING(YELLOW "[INIT]: not enough feature measurements (%d meas vs %d state size)!\n" RESET, measurements_size, system_size);
    metrics.record_failure(InitFailureReason::NOT_ENOUGH_FEATURES);
    return false;
  }

  // Loop through each feature observation and append it!
  // State ordering is: [scale, velocity, gravity]
  Eigen::VectorXd x_hat = Eigen::VectorXd::Zero(system_size);
  Eigen::Vector3d v_I0inI0 = Eigen::Vector3d::Zero();
  Eigen::Vector3d gravity_inI0 = Eigen::Vector3d::Zero();

  // Sampled points of the linear system
  std::map<double, std::vector<Eigen::Vector2d>> sampled_pixels_per_time;
  std::map<double, std::vector<Eigen::Vector3d>> sampled_points_per_time;
  std::map<double, std::vector<float>> sampled_confidences_per_time;

  // Use member variables to store first frame 3D information for each feature
  if (!build_and_solve_linear_system_pointcloud(features,
                                      map_features_num_meas,
                                      map_camera_times,
                                      map_camera_cpi_I0toIi,
                                      oldest_camera_time,
                                      measurements_size,
                                      x_hat, v_I0inI0, gravity_inI0, metrics,
                                      sampled_pixels_per_time, sampled_points_per_time, sampled_confidences_per_time)) {
    // failure reason already recorded inside the function
    return false;
  }

  // Recover state in global frame
  std::map<double, Eigen::VectorXd> ori_GtoIi, pos_IiinG, vel_IiinG;
  std::map<size_t, Eigen::Vector3d> features_inG;
  if (!recover_states_in_global(features, map_features_num_meas, map_camera_times,
                                map_camera_cpi_I0toIi, x_hat, v_I0inI0, gravity_inI0,
                                ori_GtoIi, pos_IiinG, vel_IiinG, features_inG)) {
    metrics.record_failure(InitFailureReason::NOT_ENOUGH_FEATURES);
    return false;
  }

  // ======================================================
  // Nonlinear optimization
  // ======================================================

  FF3DInitializationAttemptSnapshot successful_snapshot;
  PRINT_INFO(CYAN "[INIT]: Running feature-based nonlinear optimization...\n" RESET);
  if (!run_nonlinear_optimization_with_feature(map_camera_times,
                                  map_camera_cpi_IitoIi1,
                                  ori_GtoIi, pos_IiinG, vel_IiinG,
                                  params.init_bias_g, params.init_bias_a,
                                  features, map_features_num_meas, features_inG,
                                  map_camera_ids,
                                  /*newest*/ newest_cam_time,
                                  /*oldest*/ oldest_camera_time,
                                  _features_SLAM,
                                  metrics, successful_snapshot.feature_observations_used)) {
    // failure reason already recorded inside the function
    return false;
  }

  attempt_snapshot = std::move(successful_snapshot);

  // Record success time for statistics
  metrics.success_oldest_time = oldest_camera_time;
  return true;
}

bool FF3DInitializer::load_ff3d_data(const std::map<double, bool> &map_camera_times, double oldest_camera_time) {
  try {
    params.validate_ff3d_request_frame_count(map_camera_times.size());
  } catch (const std::invalid_argument &error) {
    PRINT_ERROR(RED "[INIT]: refusing model request: %s\n" RESET, error.what());
    return false;
  }
  // Use ROS communication to get FF3D data
  if (!ros_topics_ready_) {
    PRINT_ERROR(RED "[INIT]: ROS topics not ready, cannot load FF3D data\n" RESET);
    return false;
  }
  {
    std::vector<double> requested_times;
    ff3d_point3d_data.clear();
    ff3d_camera_data.clear();
    for (const auto &timepair : map_camera_times) {
      if (ff3d_point3d_data.find(timepair.first) == ff3d_point3d_data.end()) {
        requested_times.push_back(timepair.first);
      }
    }
    if (!requested_times.empty()) {
      std::unordered_set<double> requested_set(requested_times.begin(), requested_times.end());
      {
        std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
        // Close the receive filter until reset establishes the model session.
        ff3d_requested_timestamps_.clear();
        ff3d_received_pointclouds_.clear();
        ff3d_received_cameras_.clear();
        ff3d_received_terminal_success_.clear();
        ff3d_point_intensity_.clear();
      }
      {
        uint32_t request_session_epoch = 0;
        ros::WallRate wait_rate(200);
        ros::WallTime publish_start = ros::WallTime::now();
        while (ros::ok() &&
               (ff3d_request_pub_.getNumSubscribers() == 0 ||
                ff3d_request_terminal_sub_.getNumPublishers() == 0 ||
                ff3d_reset_epoch_pub_.getNumSubscribers() == 0 ||
                ff3d_reset_epoch_ack_sub_.getNumPublishers() == 0) &&
               (ros::WallTime::now() - publish_start).toSec() < 0.5) {
          ros::spinOnce();
          wait_rate.sleep();
        }
        if (ff3d_request_pub_.getNumSubscribers() == 0) {
          PRINT_ERROR(RED "[INIT]: request topic has no subscriber; refusing model request\n" RESET);
          return false;
        }
        // The acknowledged reset below selects a non-zero session, which requires the request terminal.
        if (ff3d_request_terminal_sub_.getNumPublishers() == 0) {
          PRINT_ERROR(RED "[INIT]: request terminal topic is unavailable for an acknowledged model session\n" RESET);
          return false;
        }
        const bool reset_barrier_connected = ff3d_reset_epoch_pub_.getNumSubscribers() > 0 &&
                                             ff3d_reset_epoch_ack_sub_.getNumPublishers() > 0;
        if (!reset_barrier_connected) {
          PRINT_ERROR(RED "[INIT]: acknowledged reset topics are unavailable; refusing model request\n" RESET);
          return false;
        }
        // Keep initializer uint32 epochs disjoint from the runtime client's low range. Randomizing the
        // process-local starting point prevents a restarted client from systematically colliding with an
        // ACK retained by a long-running server; subsequent epochs remain monotonic within this process.
        static std::atomic<uint32_t> next_initializer_reset_index(
            ov_core::random_ff3d_model_session_epoch(true) & 0x7fffffffU);
        const uint32_t reset_epoch = 0x80000000U |
                                     (next_initializer_reset_index.fetch_add(
                                          1, std::memory_order_relaxed) &
                                      0x7fffffffU);
        {
          std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
          ff3d_awaited_reset_epoch_ = reset_epoch;
          ff3d_awaited_reset_epoch_acknowledged_ = false;
        }
        std_msgs::UInt64 reset_msg;
        reset_msg.data = reset_epoch;
        ff3d_reset_epoch_pub_.publish(reset_msg);

        const ros::WallTime reset_deadline = ros::WallTime::now() + ros::WallDuration(params.init_ff3d_wait_timeout);
        bool reset_acknowledged = false;
        while (ros::ok() && ros::WallTime::now() < reset_deadline) {
          {
            std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
            reset_acknowledged = ff3d_awaited_reset_epoch_ == reset_epoch &&
                                 ff3d_awaited_reset_epoch_acknowledged_;
          }
          if (reset_acknowledged)
            break;
          ros::spinOnce();
          wait_rate.sleep();
        }
        if (!reset_acknowledged) {
          PRINT_ERROR(RED "[INIT]: reset barrier epoch=%llu was not acknowledged; refusing model request\n" RESET,
                      static_cast<unsigned long long>(reset_epoch));
          return false;
        }
        {
          std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
          ff3d_model_session_epoch_ = reset_epoch;
          ff3d_awaited_reset_epoch_ = 0;
          ff3d_awaited_reset_epoch_acknowledged_ = false;
        }
        request_session_epoch = reset_epoch;
        PRINT_INFO(BLUE "[INIT]: reset barrier epoch=%llu acknowledged\n" RESET,
                   static_cast<unsigned long long>(reset_epoch));

        {
          std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
          ff3d_expected_session_epoch_ = request_session_epoch;
          ff3d_requested_timestamps_ = requested_set;
          ff3d_received_pointclouds_.clear();
          ff3d_received_cameras_.clear();
          ff3d_received_terminal_success_.clear();
        }

        // Record inference start time
        ros::WallTime inference_start = ros::WallTime::now();

        // The initializer consumes exactly the warm-up population. Keep the
        // existing reset/terminal barrier, but never append a continuation request.
        const std::vector<std::vector<double>> request_batches{requested_times};

        size_t expected_received = 0;
        bool all_batches_complete = true;
        for (size_t batch_index = 0; batch_index < request_batches.size(); ++batch_index) {
          const std::vector<double> &batch = request_batches[batch_index];
          expected_received += batch.size();

          std_msgs::Float64MultiArray request_msg;
          // Internal VIStream protocol: data_offset carries the uint32 model session.
          request_msg.layout.data_offset = request_session_epoch;
          request_msg.data.assign(batch.begin(), batch.end());
          PRINT_INFO(CYAN "[INIT]: publishing model request batch %zu/%zu with %zu frame(s), cumulative=%zu/%zu\n" RESET,
                     batch_index + 1, request_batches.size(), batch.size(), expected_received, requested_set.size());
          ff3d_request_pub_.publish(request_msg);

          const double wait_timeout_sec = params.init_ff3d_wait_timeout;
          ros::WallTime wait_start = ros::WallTime::now();
          bool batch_complete = false;
          bool batch_terminal_failed = false;
          while (ros::ok()) {
            {
              std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
              const bool payload_ready = ff3d_received_pointclouds_.size() >= expected_received;
              bool terminal_ready = true;
              for (double batch_timestamp : batch) {
                const auto terminal = ff3d_received_terminal_success_.find(batch_timestamp);
                if (terminal == ff3d_received_terminal_success_.end()) {
                  terminal_ready = false;
                } else if (!terminal->second) {
                  batch_terminal_failed = true;
                }
              }
              batch_complete = payload_ready && terminal_ready && !batch_terminal_failed;
            }
            if (batch_complete || batch_terminal_failed ||
                (ros::WallTime::now() - wait_start).toSec() > wait_timeout_sec) {
              break;
            }
            ros::spinOnce();
            wait_rate.sleep();
          }
          if (batch_terminal_failed) {
            PRINT_WARNING(YELLOW "[INIT]: model request batch %zu/%zu reached a failed server terminal\n" RESET,
                          batch_index + 1, request_batches.size());
            all_batches_complete = false;
            break;
          }
          if (!batch_complete) {
            PRINT_WARNING(YELLOW "[INIT]: model request batch %zu/%zu timed out after %.3f sec\n" RESET,
                          batch_index + 1, request_batches.size(), wait_timeout_sec);
            all_batches_complete = false;
            break;
          }
        }

        PRINT_DEBUG("[INIT]: model round-trip (request->completion): %.4f sec for %zu frames\n",
                    (ros::WallTime::now() - inference_start).toSec(), requested_set.size());
        if (!all_batches_complete) {
          std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
          ff3d_requested_timestamps_.clear();
          ff3d_received_pointclouds_.clear();
          ff3d_received_cameras_.clear();
          ff3d_received_terminal_success_.clear();
          ff3d_point_intensity_.clear();
          return false;
        }
      }
      ros::spinOnce();

      std::map<double, cv::Mat> received_pt_copy;
      std::map<double, FF3DCameraData> received_cm_copy;
      {
        std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
        received_pt_copy = ff3d_received_pointclouds_;
        received_cm_copy = ff3d_received_cameras_;
        ff3d_requested_timestamps_.clear();
        ff3d_received_pointclouds_.clear();
        ff3d_received_cameras_.clear();
        ff3d_received_terminal_success_.clear();
      }

      for (const auto &entry : received_pt_copy) {
        ff3d_point3d_data[entry.first] = entry.second.clone();
      }
      for (const auto &entry : received_cm_copy) {
        ff3d_camera_data[entry.first] = entry.second;
      }
      if (received_pt_copy.size() != requested_set.size()) {
        PRINT_WARNING(YELLOW "[INIT]: received %zu/%zu pointcloud frames via ROS topics\n" RESET,
                      received_pt_copy.size(), requested_set.size());
      }
    }
  }

  // Validate data availability
  if (ff3d_point3d_data.empty()) {
    PRINT_ERROR(RED "[INIT]: no FF3D pointcloud data available\n" RESET);
    return false;
  }

  // Use pointer for code reuse (only for pointcloud timestamp validation)
  const std::map<double, cv::Mat> *ff3d_data = &ff3d_point3d_data;
  const char *data_name = "pointcloud";

  // Validate timestamp matching with tolerance
  for (const auto &timepair : map_camera_times) {
    auto it = ff3d_data->lower_bound(timepair.first);
    bool matched = false;

    if (it != ff3d_data->end() && std::abs(it->first - timepair.first) <= 1e-3) {
      matched = true;
    } else if (it != ff3d_data->begin()) {
      auto prev_it = std::prev(it);
      if (std::abs(prev_it->first - timepair.first) <= 1e-3) {
        matched = true;
      }
    }
    if (!matched) {
      double candidate_time = (it == ff3d_data->end())
                                  ? ff3d_data->empty() ? std::numeric_limits<double>::quiet_NaN()
                                                       : ff3d_data->rbegin()->first
                                  : it->first;
      PRINT_ERROR(RED "[INIT]: FF3D %s timestamp mismatch, camera=%.6f, closest_ff3d=%.6f\n" RESET,
                  data_name, timepair.first, candidate_time);
      return false;
    }
  }

  auto ff3d_oldest_it = ff3d_data->lower_bound(oldest_camera_time);
  if (ff3d_oldest_it == ff3d_data->end() ||
      std::abs(ff3d_oldest_it->first - oldest_camera_time) > 1e-2) {
    double reported_time = (ff3d_oldest_it == ff3d_data->end())
                               ? ff3d_data->rbegin()->first
                               : ff3d_oldest_it->first;
    PRINT_ERROR(RED "[INIT]: oldest_camera_time = %.6f, closest_ff3d_%s_time = %.6f\n" RESET,
                oldest_camera_time, data_name, reported_time);
    return false;
  }
  return true;
}

void FF3DInitializer::ff3dResetEpochAckCallback(const std_msgs::UInt64ConstPtr &msg) {
  if (!msg || msg->data == 0 || msg->data > 0xffffffffULL)
    return;
  std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
  if (ff3d_awaited_reset_epoch_ != 0 && msg->data == ff3d_awaited_reset_epoch_)
    ff3d_awaited_reset_epoch_acknowledged_ = true;
}

void FF3DInitializer::ff3dRequestTerminalCallback(const std_msgs::Float64MultiArrayConstPtr &msg) {
  if (!msg || msg->data.empty() || msg->data.size() % 2 != 0)
    return;

  std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
  if (msg->layout.data_offset != ff3d_expected_session_epoch_ || ff3d_requested_timestamps_.empty())
    return;
  for (size_t index = 0; index < msg->data.size(); index += 2) {
    const double timestamp = msg->data[index];
    const double status = msg->data[index + 1];
    if (!std::isfinite(timestamp) || !std::isfinite(status) || (status != 0.0 && status != 1.0))
      continue;
    for (double requested_timestamp : ff3d_requested_timestamps_) {
      if (std::abs(requested_timestamp - timestamp) < 1e-6) {
        ff3d_received_terminal_success_[requested_timestamp] = status == 1.0;
        break;
      }
    }
  }
}

void FF3DInitializer::ff3dPointcloudCallback(const sensor_msgs::PointCloud2ConstPtr &msg) {
  if (!msg) {
    return;
  }
  double timestamp_ros = msg->header.stamp.toSec();

  // Snap to matching requested timestamp within 1us tolerance (defends against
  // ~1ns drift from Python rospy.Time.from_sec truncation vs C++ round). After
  // snapping we store under the ORIGINAL requested timestamp so downstream
  // .find/.at keyed by map_camera_times work.
  bool accept_message = false;
  double matched_ts = timestamp_ros;
  uint32_t message_session_epoch = 0;
  if (!ov_core::parse_ff3d_model_session_frame_id(msg->header.frame_id, message_session_epoch))
    return;
  {
    std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
    if (message_session_epoch != ff3d_expected_session_epoch_) {
      accept_message = false;
    } else if (!ff3d_requested_timestamps_.empty()) {
      for (double rt : ff3d_requested_timestamps_) {
        if (std::abs(rt - timestamp_ros) < 1e-6) {
          accept_message = true;
          matched_ts = rt;
          break;
        }
      }
    }
  }
  if (!accept_message || msg->height == 0 || msg->width == 0)
    return;

  const auto plan_it = params.ff3d_preprocess_plans.find(0);
  if (plan_it == params.ff3d_preprocess_plans.end()) {
    PRINT_WARNING(YELLOW "[INIT]: dropping point cloud because cam0 has no preprocessing plan\n" RESET);
    return;
  }
  const cv::Size expected_size = plan_it->second.output_size();
  if (msg->width != static_cast<uint32_t>(expected_size.width) || msg->height != static_cast<uint32_t>(expected_size.height)) {
    PRINT_WARNING(YELLOW "[INIT]: dropping point cloud with grid %ux%u; expected %dx%d\n" RESET, msg->width, msg->height,
                  expected_size.width, expected_size.height);
    return;
  }

  // Check if confidence and intensity fields exist
  bool has_confidence = false;
  bool has_intensity = false;
  for (const auto &field : msg->fields) {
    if (field.name == "confidence") {
      has_confidence = true;
    } else if (field.name == "intensity") {
      has_intensity = true;
    }
  }

  sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");

  // Create CV_32FC4 organized point cloud: [x, y, z, confidence]
  cv::Mat organized(msg->height, msg->width, CV_32FC4);

  // Create CV_8UC1 intensity image (if intensity field exists)
  cv::Mat intensity_mat;
  if (has_intensity) {
    intensity_mat = cv::Mat(msg->height, msg->width, CV_8UC1);
  }

  if (has_confidence) {
    sensor_msgs::PointCloud2ConstIterator<float> iter_conf(*msg, "confidence");

    if (has_intensity) {
      sensor_msgs::PointCloud2ConstIterator<uint8_t> iter_intensity(*msg, "intensity");
      for (uint32_t v = 0; v < msg->height; ++v) {
        for (uint32_t u = 0; u < msg->width; ++u, ++iter_x, ++iter_y, ++iter_z, ++iter_conf, ++iter_intensity) {
          organized.at<cv::Vec4f>(v, u) = cv::Vec4f(*iter_x, *iter_y, *iter_z, *iter_conf);
          intensity_mat.at<uint8_t>(v, u) = *iter_intensity;
        }
      }
    } else {
      for (uint32_t v = 0; v < msg->height; ++v) {
        for (uint32_t u = 0; u < msg->width; ++u, ++iter_x, ++iter_y, ++iter_z, ++iter_conf) {
          organized.at<cv::Vec4f>(v, u) = cv::Vec4f(*iter_x, *iter_y, *iter_z, *iter_conf);
        }
      }
    }
  } else {
    // No confidence channel (the model node drops it on a shape mismatch): use confidence 1.0
    for (uint32_t v = 0; v < msg->height; ++v) {
      for (uint32_t u = 0; u < msg->width; ++u, ++iter_x, ++iter_y, ++iter_z) {
        organized.at<cv::Vec4f>(v, u) = cv::Vec4f(*iter_x, *iter_y, *iter_z, 1.0f);
      }
    }
  }

  {
    std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
    // Point-cloud parsing is intentionally outside the mutex. Revalidate the
    // session and armed timestamp so a concurrent reset cannot commit stale data.
    bool request_still_current = message_session_epoch == ff3d_expected_session_epoch_;
    if (request_still_current && !ff3d_requested_timestamps_.empty()) {
      request_still_current = ff3d_requested_timestamps_.count(matched_ts) != 0;
    } else if (request_still_current) {
      request_still_current = false;
    }
    if (!request_still_current)
      return;
    ff3d_received_pointclouds_[matched_ts] = organized;
    if (has_intensity) {
      ff3d_point_intensity_[matched_ts] = intensity_mat;
    }
    PRINT_INFO("[INIT] PointcloudCallback: received timestamp=%.6f (drift=%.2e), size=%dx%d, has_conf=%d, has_intensity=%d, buffer size=%zu\n",
               matched_ts, matched_ts - timestamp_ros, msg->width, msg->height, has_confidence, has_intensity, ff3d_received_pointclouds_.size());
  }
}

void FF3DInitializer::ff3dCameraCallback(const std_msgs::Float64MultiArrayConstPtr &msg) {
  if (!msg) {
    return;
  }

  // Message format: each frame has 17 doubles
  // [timestamp(1), R(9), t(3), intrinsic(4)] = 1+9+3+4 = 17
  const size_t frame_size = 17;
  if (msg->data.size() % frame_size != 0) {
    PRINT_WARNING(YELLOW "[INIT] CameraCallback: invalid message size %zu (not multiple of %zu)\n" RESET,
                  msg->data.size(), frame_size);
    return;
  }

  size_t num_frames = msg->data.size() / frame_size;
  std::lock_guard<std::mutex> lock(ff3d_ros_mutex_);
  if (msg->layout.data_offset != ff3d_expected_session_epoch_ || ff3d_requested_timestamps_.empty())
    return;

  size_t accepted_count = 0;
  for (size_t i = 0; i < num_frames; i++) {
    size_t offset = i * frame_size;

    // Parse timestamp first for filtering
    double timestamp = msg->data[offset + 0];

    // Filter by requested timestamps with tolerance (defends against ~1ns FP drift)
    bool accept_frame = ff3d_requested_timestamps_.empty();
    double matched_timestamp = timestamp;
    if (!accept_frame) {
      for (double rt : ff3d_requested_timestamps_) {
        if (std::abs(rt - timestamp) < 1e-6) {
          accept_frame = true;
          matched_timestamp = rt;
          break;
        }
      }
    }
    if (!accept_frame) {
      continue;
    }

    // Extract rotation matrix (row-major)
    Eigen::Matrix3d R;
    R << msg->data[offset + 1], msg->data[offset + 2], msg->data[offset + 3],
         msg->data[offset + 4], msg->data[offset + 5], msg->data[offset + 6],
         msg->data[offset + 7], msg->data[offset + 8], msg->data[offset + 9];

    // Extract translation
    Eigen::Vector3d t;
    t << msg->data[offset + 10], msg->data[offset + 11], msg->data[offset + 12];

    // Extract intrinsic [fx, fy, cx, cy]
    Eigen::Vector4d intrinsic;
    intrinsic << msg->data[offset + 13], msg->data[offset + 14],
                 msg->data[offset + 15], msg->data[offset + 16];

    // FF3D outputs world-to-camera extrinsic [R|t]: P_cam = R * P_world + t
    // Convert to camera-in-world convention: p_CiinC0 = -R^T * t
    // Convert R (R_C0toCi) to JPL quaternion
    Eigen::Vector4d quat = ov_core::rot_2_quat(R);
    Eigen::Vector3d p_CiinC0 = -R.transpose() * t;

    FF3DCameraData camera_data;
    camera_data.quat = quat;
    camera_data.pos = p_CiinC0;
    camera_data.intrinsic = intrinsic;

    ff3d_received_cameras_[matched_timestamp] = camera_data;
    accepted_count++;
  }

  PRINT_INFO("[INIT] CameraCallback: accepted %zu/%zu camera poses, buffer size=%zu\n",
             accepted_count, num_frames, ff3d_received_cameras_.size());
}

// IMU integretion + preintegration
bool FF3DInitializer::compute_camera_imu_preintegration(
    const std::map<double, bool> &map_camera_times,
    double oldest_camera_time,
    const Eigen::Vector3d &gyroscope_bias,
    const Eigen::Vector3d &accelerometer_bias,
    const std::shared_ptr<std::vector<ov_core::ImuData>> &imu_data,
    std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
    std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_IitoIi1) {
  // map_camera_cpi_I0toIi: Ii w.r.t I0, used in linear system
  // map_camera_cpi_IitoIi1: Ii+1 w.r.t Ii, used in MLE optimization
  assert(!map_camera_times.empty());

  // Check that we have some angular velocity / orientation change
  double newest_cam_time = map_camera_times.rbegin()->first;
  double accel_inI_norm = 0.0;
  double theta_inI_norm = 0.0;
  double time0_in_imu = oldest_camera_time + params.calib_camimu_dt;
  double time1_in_imu = newest_cam_time + params.calib_camimu_dt;
  std::vector<ov_core::ImuData> readings = InitializerHelper::select_imu_readings(*imu_data, time0_in_imu, time1_in_imu);
  assert(readings.size() > 2);
  for (size_t k = 0; k < readings.size() - 1; k++) {
    auto imu0 = readings.at(k);
    auto imu1 = readings.at(k + 1);
    double dt = imu1.timestamp - imu0.timestamp;
    Eigen::Vector3d wm = 0.5 * (imu0.wm + imu1.wm) - gyroscope_bias;
    Eigen::Vector3d am = 0.5 * (imu0.am + imu1.am) - accelerometer_bias;
    theta_inI_norm += (-wm * dt).norm();
    accel_inI_norm += am.norm();
  }
  accel_inI_norm /= (double)(readings.size() - 1);
  if (180.0 / M_PI * theta_inI_norm < params.init_min_deg) {
    PRINT_WARNING(YELLOW "[INIT]: gyroscope only %.2f degree change (%.2f thresh)\n" RESET, 180.0 / M_PI * theta_inI_norm,
                  params.init_min_deg);
    return false;
  }
  PRINT_DEBUG("[INIT]: |theta_I| = %.4f deg and |accel| = %.4f\n", 180.0 / M_PI * theta_inI_norm, accel_inI_norm);


  double last_camera_timestamp = 0.0;

  for (auto const &timepair : map_camera_times) {

    double current_time = timepair.first;
    // No preintegration at the first timestamp
    if (current_time == oldest_camera_time) {
      map_camera_cpi_I0toIi.insert({current_time, nullptr});
      map_camera_cpi_IitoIi1.insert({current_time, nullptr});
      last_camera_timestamp = current_time;
      continue;
    }

    // I0 -> Ii imu mechanism for linear system
    double cpiI0toIi1_time0_in_imu = oldest_camera_time + params.calib_camimu_dt;
    double cpiI0toIi1_time1_in_imu = current_time      + params.calib_camimu_dt;
    auto cpiI0toIi1 = std::make_shared<ov_core::CpiV1>(params.sigma_w, params.sigma_wb,
                                                       params.sigma_a, params.sigma_ab, true);
    cpiI0toIi1->setLinearizationPoints(gyroscope_bias, accelerometer_bias);
    std::vector<ov_core::ImuData> cpiI0toIi1_readings =
        InitializerHelper::select_imu_readings(*imu_data, cpiI0toIi1_time0_in_imu, cpiI0toIi1_time1_in_imu);
    if (cpiI0toIi1_readings.size() < 2) {
      PRINT_DEBUG(YELLOW "[INIT]: camera %.2f in has %zu IMU readings!\n" RESET,
                  (cpiI0toIi1_time1_in_imu - cpiI0toIi1_time0_in_imu), cpiI0toIi1_readings.size());
      return false;
    }
    double cpiI0toIi1_dt_imu = cpiI0toIi1_readings.at(cpiI0toIi1_readings.size() - 1).timestamp - cpiI0toIi1_readings.at(0).timestamp;
    if (std::abs(cpiI0toIi1_dt_imu - (cpiI0toIi1_time1_in_imu - cpiI0toIi1_time0_in_imu)) > 0.01) {
      PRINT_DEBUG(YELLOW "[INIT]: camera IMU was only propagated %.3f of %.3f\n" RESET,
                  cpiI0toIi1_dt_imu, (cpiI0toIi1_time1_in_imu - cpiI0toIi1_time0_in_imu));
      return false;
    }
    for (size_t k = 0; k < cpiI0toIi1_readings.size() - 1; k++) {
      auto imu0 = cpiI0toIi1_readings.at(k);
      auto imu1 = cpiI0toIi1_readings.at(k + 1);
      cpiI0toIi1->feed_IMU(imu0.timestamp, imu1.timestamp, imu0.wm, imu0.am, imu1.wm, imu1.am);
    }

    // Ii -> Ii+1 preintegration for nonlinear system 
    double cpiIitoIi1_time0_in_imu = last_camera_timestamp + params.calib_camimu_dt;
    double cpiIitoIi1_time1_in_imu = current_time         + params.calib_camimu_dt;
    auto cpiIitoIi1 = std::make_shared<ov_core::CpiV1>(params.sigma_w, params.sigma_wb,
                                                       params.sigma_a, params.sigma_ab, true);
    cpiIitoIi1->setLinearizationPoints(gyroscope_bias, accelerometer_bias);
    std::vector<ov_core::ImuData> cpiIitoIi1_readings =
        InitializerHelper::select_imu_readings(*imu_data, cpiIitoIi1_time0_in_imu, cpiIitoIi1_time1_in_imu);
    if (cpiIitoIi1_readings.size() < 2) {
      PRINT_DEBUG(YELLOW "[INIT]: camera %.2f in has %zu IMU readings!\n" RESET,
                  (cpiIitoIi1_time1_in_imu - cpiIitoIi1_time0_in_imu), cpiIitoIi1_readings.size());
      return false;
    }
    double cpiIitoIi1_dt_imu = cpiIitoIi1_readings.at(cpiIitoIi1_readings.size() - 1).timestamp - cpiIitoIi1_readings.at(0).timestamp;

    if (std::abs(cpiIitoIi1_dt_imu - (cpiIitoIi1_time1_in_imu - cpiIitoIi1_time0_in_imu)) > 0.01) {
      PRINT_DEBUG(YELLOW "[INIT]: camera IMU was only propagated %.3f of %.3f\n" RESET,
                  cpiIitoIi1_dt_imu, (cpiIitoIi1_time1_in_imu - cpiIitoIi1_time0_in_imu));
      return false;
    }
    for (size_t k = 0; k < cpiIitoIi1_readings.size() - 1; k++) {
      auto imu0 = cpiIitoIi1_readings.at(k);
      auto imu1 = cpiIitoIi1_readings.at(k + 1);
      cpiIitoIi1->feed_IMU(imu0.timestamp, imu1.timestamp, imu0.wm, imu0.am, imu1.wm, imu1.am);
    }

    // store
    map_camera_cpi_I0toIi.insert({current_time, cpiI0toIi1});
    map_camera_cpi_IitoIi1.insert({current_time, cpiIitoIi1});
    last_camera_timestamp = current_time;
  }

  return true;
}

bool FF3DInitializer::recover_states_in_global(
    const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
    const std::map<size_t, int> &map_features_num_meas,
    const std::map<double, bool> &map_camera_times,
    const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
    const Eigen::VectorXd &x_hat,
    const Eigen::Vector3d &v_I0inI0,
    const Eigen::Vector3d &gravity_inI0,
    std::map<double, Eigen::VectorXd> &ori_GtoIi,
    std::map<double, Eigen::VectorXd> &pos_IiinG,
    std::map<double, Eigen::VectorXd> &vel_IiinG,
    std::map<size_t, Eigen::Vector3d> &features_inG) {

  // ======================================================
  // ======================================================

  // 1. Extract imu state elements, recover state in the first IMU frame
  std::map<double, Eigen::VectorXd> ori_I0toIi, pos_IiinI0, vel_IiinI0;
  for (auto const &timepair : map_camera_times) {

    // Timestamp of this pose
    double time = timepair.first;

    // Get our CPI integration values
    double DT = 0.0;
    Eigen::MatrixXd R_I0toIk = Eigen::MatrixXd::Identity(3, 3);
    Eigen::MatrixXd alpha_I0toIk = Eigen::MatrixXd::Zero(3, 1);
    Eigen::MatrixXd beta_I0toIk = Eigen::MatrixXd::Zero(3, 1);
    if (map_camera_cpi_I0toIi.find(time) != map_camera_cpi_I0toIi.end() && map_camera_cpi_I0toIi.at(time) != nullptr) {
      auto cpi = map_camera_cpi_I0toIi.at(time);
      DT = cpi->DT;
      R_I0toIk = cpi->R_k2tau;
      alpha_I0toIk = cpi->alpha_tau;
      beta_I0toIk = cpi->beta_tau;
    }

    // Integrate to get the relative to the current timestamp
    Eigen::Vector3d p_IkinI0 = v_I0inI0 * DT - 0.5 * gravity_inI0 * DT * DT + alpha_I0toIk;
    Eigen::Vector3d v_IkinI0 = v_I0inI0 - gravity_inI0 * DT + beta_I0toIk;

    // Record the values all transformed to the I0 frame
    ori_I0toIi.insert({time, rot_2_quat(R_I0toIk)});
    pos_IiinI0.insert({time, p_IkinI0});
    vel_IiinI0.insert({time, v_IkinI0});
  }
  
  // 2. Recover the features in the first IMU frame
  count_valid_features = 0;
  std::map<size_t, Eigen::Vector3d> features_inI0;
  // Compute features from the linear point-cloud scale
  const double scale_pointcloud = x_hat(0) > 0.5 ? x_hat(0) : 3.0;
  for (auto const &feat : features) {
    // Safety check: ensure feature exists in measurement map
    // This can happen if feature was not visible in first frame or was filtered out earlier
    if (map_features_num_meas.find(feat.first) == map_features_num_meas.end()) {
      continue;
    }
    if (map_features_num_meas.at(feat.first) < min_num_meas_to_optimize)
      continue;
    // Get camera extrinsics
    size_t cam_id = feat.second->timestamps.begin()->first;
    Eigen::Vector4d q_ItoC = params.camera_extrinsics.at(cam_id).block(0, 0, 4, 1);
    Eigen::Vector3d p_IinC = params.camera_extrinsics.at(cam_id).block(4, 0, 3, 1);
    Eigen::Matrix3d R_ItoC = quat_2_Rot(q_ItoC);

    // Get 3D information and compute p_FinC0/p_FinI0
    Eigen::Vector3d point3d_c0 = Eigen::Vector3d::Zero();
    if (!get_pFinC0(feat.second, point3d_c0)) {
      continue;
    }
    // Scaled version
    const Eigen::Vector3d p_FinC0 = scale_pointcloud * point3d_c0;
    const Eigen::Vector3d p_FinI0 = R_ItoC.transpose() * p_FinC0 - R_ItoC.transpose() * p_IinC;
    // check if in front of camera
    if (p_FinC0(2) > 0) {
      // This cache is per initialization attempt and must follow the
      // feature value selected for this attempt.
      features_point3d_c0_[feat.first] = point3d_c0;
      features_inI0.insert({feat.first, p_FinI0});
      count_valid_features++;
    }
  }
  if (count_valid_features < min_valid_features) {
    PRINT_ERROR(YELLOW "[INIT]: not enough features for our mle (%d < %d)!\n" RESET, count_valid_features, min_valid_features);
    return false;
  }
  // 3. Convert our states to be a gravity aligned global frame of reference
  // Here we say that the I0 frame is at 0,0,0 and shared the global origin
  InitializerHelper::gram_schmidt(gravity_inI0, R_GtoI0);
  Eigen::Vector4d q_GtoI0 = rot_2_quat(R_GtoI0);
  for (auto const &timepair : map_camera_times) {
    ori_GtoIi[timepair.first] = quat_multiply(ori_I0toIi.at(timepair.first), q_GtoI0);
    pos_IiinG[timepair.first] = R_GtoI0.transpose() * pos_IiinI0.at(timepair.first);
    vel_IiinG[timepair.first] = R_GtoI0.transpose() * vel_IiinI0.at(timepair.first);
  }
  for (auto const &feat : features_inI0) {
    features_inG[feat.first] = R_GtoI0.transpose() * feat.second;
  }
  return true;
}
// Linear System Solving
bool FF3DInitializer::build_and_solve_linear_system_pointcloud(
    const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
    const std::map<size_t, int> &map_features_num_meas,
    const std::map<double, bool> &map_camera_times,
    const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
    double oldest_camera_time,
    int measurements_size,
    Eigen::VectorXd &x_hat,
    Eigen::Vector3d &v_I0inI0,
    Eigen::Vector3d &gravity_inI0,
    InitializationMetrics &metrics,
    std::map<double, std::vector<Eigen::Vector2d>> &sampled_pixels_per_time,
    std::map<double, std::vector<Eigen::Vector3d>> &sampled_points_per_time,
    std::map<double, std::vector<float>> &sampled_confidences_per_time) {

  // Only use monocular
  size_t cam_id = features.begin()->second->timestamps.begin()->first;
  Eigen::Vector4d q_ItoC = params.camera_extrinsics.at(cam_id).block(0, 0, 4, 1);
  Eigen::Vector3d p_IinC = params.camera_extrinsics.at(cam_id).block(4, 0, 3, 1);
  Eigen::Matrix3d R_ItoC = quat_2_Rot(q_ItoC);

  // Step 1: Collect all valid sampled points per timestamp (now output parameters)
  int total_valid_points = 0;

  for (const auto &timepair : map_camera_times) {

    if (!timepair.second)
      continue;
    double time = timepair.first;
    // Skip the first timestamp (oldest_camera_time)
    if (time == oldest_camera_time) continue;
    std::vector<Eigen::Vector2d> frame_pixels;
    std::vector<Eigen::Vector3d> frame_points;
    std::vector<float> frame_confidences;
    if (!samlpe_pointcloud(time, frame_pixels, frame_points, frame_confidences)) {
      PRINT_WARNING(YELLOW "[INIT]: failed to sample FF3D pointcloud at time %.6f\n" RESET, time);
      continue;
    }

    // Store sampled data and count valid points
    sampled_pixels_per_time[time] = frame_pixels;
    sampled_points_per_time[time] = frame_points;
    sampled_confidences_per_time[time] = frame_confidences;
    total_valid_points += frame_pixels.size();

    // Debug: check sampled points statistics for this frame
    if (frame_points.size() > 0) {
      double avg_depth = 0.0;
      for (const auto &pt : frame_points) {
        avg_depth += pt(2);
      }
      avg_depth /= frame_points.size();
      PRINT_DEBUG("[INIT]: Frame %.6f - Sampled %zu points, avg depth=%.2fm\n", time, frame_points.size(), avg_depth);
    }
  }

  PRINT_INFO("[INIT]: Total valid points = %d across %zu frames\n", total_valid_points, sampled_pixels_per_time.size());

  // Reject if total valid points is less than min(expected/2, 50)
  int expected_total_points = params.init_ff3d_points_per_frame * params.init_num_pose;
  int min_required_points = std::min(expected_total_points / 2, 50);
  if (total_valid_points < min_required_points) {
    PRINT_WARNING(YELLOW "[INIT]: Not enough valid points: %d < %d (min of %d/2 and 50)\n" RESET,
                  total_valid_points, min_required_points, expected_total_points);
    metrics.record_failure(InitFailureReason::NOT_ENOUGH_POINTS);
    return false;
  }

  // Step 2: Build complete A and b matrices first
  int actual_measurements_size = total_valid_points * 2;
  Eigen::MatrixXd A_full = Eigen::MatrixXd::Zero(actual_measurements_size, system_size);
  Eigen::VectorXd b_full = Eigen::VectorXd::Zero(actual_measurements_size);

  // Record row index ranges for each timestamp (for RANSAC)
  std::map<double, std::pair<int, int>> timestamp_row_ranges;  // timestamp -> (start_row, end_row) for point cloud constraints
  int index_meas = 0;

  for (const auto &timepair : sampled_pixels_per_time) {
    double time = timepair.first;
    const std::vector<Eigen::Vector2d> &frame_pixels = timepair.second;
    const std::vector<Eigen::Vector3d> &frame_points = sampled_points_per_time.at(time);
    const std::vector<float> &frame_confidences = sampled_confidences_per_time.at(time);

    // Build linear system for this frame's points
    Eigen::MatrixXd A_frame;
    Eigen::VectorXd b_frame;
    int num_meas = build_linear_system_from_points(time, frame_pixels, frame_points, frame_confidences, cam_id, R_ItoC, p_IinC, map_camera_cpi_I0toIi,
                                                   system_size, A_frame, b_frame);

    // Copy to global A and b
    if (num_meas > 0) {
      A_full.block(index_meas, 0, num_meas, A_full.cols()) = A_frame;
      b_full.segment(index_meas, num_meas) = b_frame;
      index_meas += num_meas;
      timestamp_row_ranges[time] = {index_meas - num_meas, index_meas};

    }
  }
  PRINT_DEBUG("[INIT]: Built full A (%dx%d) and b (%d)\n",
              A_full.rows(), A_full.cols(), b_full.rows());

  // Solve the linear system robustly with RANSAC over the point-cloud constraints
  // Strategy: sample points from every timestamp
  int num_sample_timestamps = (int)timestamp_row_ranges.size();
  int points_per_timestamp = (params.init_ff3d_ransac_min_sample_size > 0)
                                 ? params.init_ff3d_ransac_min_sample_size
                                 : 3;

  if (num_sample_timestamps == 0) {
    PRINT_ERROR(RED "[INIT]: Not enough timestamps for RANSAC (%d)\n" RESET,
                num_sample_timestamps);
    metrics.record_failure(InitFailureReason::LINEAR_RANSAC_FAILED);
    return false;
  }

  // Collect all timestamps for sampling (from point cloud constraints)
  std::vector<double> all_timestamps;
  for (const auto &entry : timestamp_row_ranges) {
    all_timestamps.push_back(entry.first);
  }

  PRINT_DEBUG("[INIT]: RANSAC with %d timestamps, sampling up to %d points each timestamp\n",
              (int)all_timestamps.size(), points_per_timestamp);

  // RANSAC main loop
  int best_inlier_count = 0;
  std::vector<int> best_inlier_point_rows;
  Eigen::VectorXd best_x_hat;
  Eigen::Vector3d best_v_I0inI0, best_gravity_inI0;

  const std::uint32_t ransac_seed = ff3d_ransac_resolve_seed(params.init_ff3d_ransac_seed);
  PRINT_INFO("[INIT]: RANSAC actual seed: %llu (%s)\n", static_cast<unsigned long long>(ransac_seed),
             params.init_ff3d_ransac_seed >= 0 ? "configured" : "random");
  std::mt19937 gen(ransac_seed);
  for (int iter = 0; iter < params.init_ff3d_ransac_max_iterations; iter++) {
    // Step 1: For each timestamp, randomly select points and collect their first rows
    std::vector<int> sampled_point_rows;  // stores only the first row (even row) of each sampled point from point cloud

    for (double ts : all_timestamps) {
      // Sample point cloud constraints if available
      if (timestamp_row_ranges.count(ts)) {
        const auto &pixels = sampled_pixels_per_time.at(ts);
        const auto &row_range = timestamp_row_ranges.at(ts);
        int num_points = pixels.size();

        if (num_points > 0) {
          std::uniform_int_distribution<> point_dis(0, num_points - 1);
          std::set<int> sampled_point_indices;

          int points_to_sample = std::min(points_per_timestamp, num_points);
          while ((int)sampled_point_indices.size() < points_to_sample) {
            int point_idx = point_dis(gen);
            if (sampled_point_indices.find(point_idx) == sampled_point_indices.end()) {
              sampled_point_indices.insert(point_idx);
              // Store only the first row (base_row) for each point
              int base_row = row_range.first + point_idx * 2;
              sampled_point_rows.push_back(base_row);
            }
          }
        }
      }
    }

    if (sampled_point_rows.empty()) {
      continue; // No valid samples
    }

    // Step 2: Build and solve A_sample and b_sample by extracting both rows for each sampled point
    int sample_measurements_size = sampled_point_rows.size() * 2;
    Eigen::MatrixXd A_sample = Eigen::MatrixXd::Zero(sample_measurements_size, system_size);
    Eigen::VectorXd b_sample = Eigen::VectorXd::Zero(sample_measurements_size);

    int sample_idx = 0;

    // Add point cloud constraints
    for (int i = 0; i < (int)sampled_point_rows.size(); i++) {
      int base_row = sampled_point_rows[i];  // first row of the point
      A_sample.row(sample_idx) = A_full.row(base_row);
      A_sample.row(sample_idx + 1) = A_full.row(base_row + 1);
      b_sample(sample_idx) = b_full(base_row);
      b_sample(sample_idx + 1) = b_full(base_row + 1);
      sample_idx += 2;
    }

    // Solve with constraint
    Eigen::VectorXd x_hat_temp = Eigen::VectorXd::Zero(system_size);;
    Eigen::Vector3d v_temp, g_temp;
    if (!LLSsolver_with_gravity_constraint(A_sample, b_sample, x_hat_temp, v_temp, g_temp)) {
      continue;  // Solve failed, try next iteration
    }

    if (!ff3d_ransac_candidate_is_scoreable(x_hat_temp, v_temp, g_temp)) {
      continue;
    }

    // Step 3: Compute inliers on all point cloud constraints
    std::vector<int> inlier_point_rows;  // stores only the first row (even row) of each inlier point from point cloud
    int total_points = 0;

    // Compute point cloud inliers
    for (double ts : all_timestamps) {
      if (!timestamp_row_ranges.count(ts)) continue;

      const auto &row_range = timestamp_row_ranges.at(ts);
      const auto &pixels = sampled_pixels_per_time.at(ts);
      const auto &confidences = sampled_confidences_per_time.at(ts);
      int num_points = pixels.size();
      total_points += num_points;

      for (int point_idx = 0; point_idx < num_points; point_idx++) {
        // Each point has 2 rows (base_row and base_row+1)
        int base_row = row_range.first + point_idx * 2;
        Eigen::VectorXd A_row_u = A_full.row(base_row);
        Eigen::VectorXd A_row_v = A_full.row(base_row + 1);
        double b_u = b_full(base_row);
        double b_v = b_full(base_row + 1);

        // Compute residual for this point
        double residual_u = A_row_u.dot(x_hat_temp) - b_u;
        double residual_v = A_row_v.dot(x_hat_temp) - b_v;
        if (point_idx < (int)confidences.size() && confidences[point_idx] > 0.0f) {
          double weight = std::sqrt(confidences[point_idx]);
          if (weight > 0.0) {
            residual_u /= weight;
            residual_v /= weight;
          }
        }
        double error = std::sqrt(residual_u * residual_u + residual_v * residual_v);

        if (error < params.init_ff3d_ransac_inlier_threshold) {
          inlier_point_rows.push_back(base_row);  // only store the first row (even index)
        }
      }
    }

    int inlier_point_count = inlier_point_rows.size();

    // Update best model
    if (inlier_point_count > best_inlier_count) {
      best_inlier_count = inlier_point_count;
      best_inlier_point_rows = inlier_point_rows;
      best_x_hat = x_hat_temp;
      best_v_I0inI0 = v_temp;
      best_gravity_inI0 = g_temp;
    }

    // Early termination if inlier ratio is very high
    if ((double)best_inlier_count / total_points > 0.95) {
      PRINT_DEBUG("[INIT]: RANSAC early termination at iter %d\n", iter);
      break;
    }
  }

  // Check if RANSAC succeeded
  int total_points_count = total_valid_points;
  double inlier_ratio = (double)best_inlier_count / total_points_count;
  metrics.ransac_inlier_ratio = inlier_ratio;
  PRINT_INFO("[INIT]: RANSAC finished: %d/%d point inliers (%.2f%%)\n", best_inlier_count, total_points_count,
             inlier_ratio * 100.0);

  if (!ff3d_ransac_inlier_ratio_admissible(inlier_ratio, params.init_ff3d_ransac_min_inlier_ratio)) {
    PRINT_ERROR(RED "[INIT]: RANSAC failed: inlier ratio %.4f is below the admissible %.4f threshold\n" RESET,
                inlier_ratio, params.init_ff3d_ransac_min_inlier_ratio);
    metrics.record_failure(InitFailureReason::LINEAR_RANSAC_FAILED);
    return false;
  }

  // Refine with all inliers (extract both rows for each inlier point)
  int inlier_measurements_size = best_inlier_point_rows.size() * 2;
  Eigen::MatrixXd A_inliers = Eigen::MatrixXd::Zero(inlier_measurements_size, system_size);
  Eigen::VectorXd b_inliers = Eigen::VectorXd::Zero(inlier_measurements_size);

  int inlier_idx = 0;

  // Add point cloud inliers
  for (int i = 0; i < (int)best_inlier_point_rows.size(); i++) {
    int base_row = best_inlier_point_rows[i];  // first row of the point
    A_inliers.row(inlier_idx) = A_full.row(base_row);
    A_inliers.row(inlier_idx + 1) = A_full.row(base_row + 1);
    b_inliers(inlier_idx) = b_full(base_row);
    b_inliers(inlier_idx + 1) = b_full(base_row + 1);
    inlier_idx += 2;
  }

  // Final solve with inliers
  if (!LLSsolver_with_gravity_constraint(A_inliers, b_inliers, x_hat, v_I0inI0, gravity_inI0)) {
    PRINT_ERROR(RED "[INIT]: Final solve with inliers failed\n" RESET);
    metrics.record_failure(InitFailureReason::LINEAR_SYSTEM_FAILED);
    return false;
  }

  // Remove outliers from sampled data (so nonlinear optimization only uses inliers)
  std::set<int> inlier_row_set(best_inlier_point_rows.begin(), best_inlier_point_rows.end());
  int total_removed = 0;

  for (auto &ts_entry : sampled_pixels_per_time) {
    double ts = ts_entry.first;
    if (!timestamp_row_ranges.count(ts)) continue;

    const auto &row_range = timestamp_row_ranges.at(ts);
    std::vector<Eigen::Vector2d> filtered_pixels;
    std::vector<Eigen::Vector3d> filtered_points;
    std::vector<float> filtered_confidences;

    auto &pixels = ts_entry.second;
    auto &points = sampled_points_per_time.at(ts);
    auto &confidences = sampled_confidences_per_time.at(ts);

    for (size_t i = 0; i < pixels.size(); i++) {
      int base_row = row_range.first + i * 2;
      if (inlier_row_set.count(base_row)) {
        filtered_pixels.push_back(pixels[i]);
        filtered_points.push_back(points[i]);
        filtered_confidences.push_back(confidences[i]);
      }
    }

    total_removed += pixels.size() - filtered_pixels.size();
    pixels = filtered_pixels;
    points = filtered_points;
    confidences = filtered_confidences;
  }

  PRINT_INFO("[INIT]: Removed %d outlier points after RANSAC\n", total_removed);

  // Posterior analysis of LLS
  Eigen::VectorXd residual = A_full * x_hat - b_full;
  double residual_norm = residual.norm();
  double residual_max = residual.cwiseAbs().maxCoeff();
  double residual_mean = residual.cwiseAbs().mean();
  double residual_std = std::sqrt((residual.array() - residual.mean()).square().sum() / residual.size());
  PRINT_INFO("[INIT]: Post-solve residual | norm=%.6e | max=%.6e | mean=%.6e | std=%.6e\n",
              residual_norm, residual_max, residual_mean, residual_std);
  metrics.linear_avg_residual = residual_mean;

  // Check linear residual threshold
  if (params.init_ff3d_max_linear_avg_residual > 0 && residual_mean > params.init_ff3d_max_linear_avg_residual) {
    PRINT_WARNING(YELLOW "[INIT]: high linear residual: %.6e > threshold=%.2f\n" RESET,
                  residual_mean, params.init_ff3d_max_linear_avg_residual);
    metrics.record_failure(InitFailureReason::HIGH_LINEAR_RESIDUAL);
    return false;
  }

  // A non-positive point-cloud scale is only reported: the nonlinear stage starts from its magnitude
  if (x_hat(0) <= 0) {
    PRINT_WARNING("[INIT]: negative scale, scale = %.6f <= 0\n", x_hat(0));
  }
  // Check gravity magnitude to see if converged
  double init_max_grav_difference = 1e-3;
  if (std::abs(gravity_inI0.norm() - params.gravity_mag) > init_max_grav_difference) {
    PRINT_WARNING(YELLOW "[INIT]: gravity did not converge (%.3f > %.3f)\n" RESET,
                  std::abs(gravity_inI0.norm() - params.gravity_mag), init_max_grav_difference);
    return false;
  }

  PRINT_INFO("[INIT]: State estimation results:\n");
  PRINT_INFO("  - Point cloud scale (normalized): %.6f\n", x_hat(0));
  PRINT_INFO("[INIT]: velocity in I0 was %.3f,%.3f,%.3f and |v| = %.4f\n",
             v_I0inI0(0), v_I0inI0(1), v_I0inI0(2), v_I0inI0.norm());

  PRINT_INFO("[INIT]: gravity in I0 was %.3f,%.3f,%.3f and |g| = %.4f\n",
             gravity_inI0(0), gravity_inI0(1), gravity_inI0(2), gravity_inI0.norm());

  // Save scale from linear system solution
  // Note: x_hat(0) is in normalized space; convert to original space for metrics
  // Original scale = normalized_scale * pointcloud_norm_scale_
  // (since p_norm = p_orig * norm_scale, and p_world = p_norm * s_norm = p_orig * s_orig)
  if (pointcloud_norm_scale_ != 1.0f) {
    metrics.linear_scale = x_hat(0) * pointcloud_norm_scale_;
    PRINT_INFO("[INIT] Scale converted to original space: norm_scale=%.3f, "
               "normalized_scale=%.6f, original_scale=%.6f\n",
               pointcloud_norm_scale_, x_hat(0), metrics.linear_scale);
  } else {
    metrics.linear_scale = x_hat(0);
  }
  metrics.pointcloud_norm_scale = pointcloud_norm_scale_;
  metrics.num_points_used = total_valid_points;

  return true;
}


bool FF3DInitializer::run_nonlinear_optimization_with_feature(
    const std::map<double, bool> &map_camera_times,
    const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_IitoIi1,
    const std::map<double, Eigen::VectorXd> &ori_GtoIi,
    const std::map<double, Eigen::VectorXd> &pos_IiinG,
    const std::map<double, Eigen::VectorXd> &vel_IiinG,
    const Eigen::Vector3d &gyroscope_bias,
    const Eigen::Vector3d &accelerometer_bias,
    const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
    const std::map<size_t,int> &map_features_num_meas,
    const std::map<size_t, Eigen::Vector3d> &features_inG,
    const std::map<size_t, bool> &map_camera_ids,
    double newest_cam_time,
    double oldest_camera_time,
    std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &_features_SLAM,
    InitializationMetrics &metrics,
    std::map<size_t, std::vector<InitializedObservationKey>> &feature_observations_used) {

  // Ceres problem stuff
  // NOTE: By default the problem takes ownership of the memory
  ceres::Problem problem;

  // Our system states (map from time to index)
  std::map<double, int> map_states;
  std::vector<double *> ceres_vars_ori;
  std::vector<double *> ceres_vars_pos;
  std::vector<double *> ceres_vars_vel;
  std::vector<double *> ceres_vars_bias_g;
  std::vector<double *> ceres_vars_bias_a;

  // Feature states (3dof p_FinG)
  std::map<size_t, int> map_features;
  std::vector<double *> ceres_vars_feat;

  // Setup extrinsic calibration q_ItoC, p_IinC (map from camera id to index)
  std::map<size_t, int> map_calib_cam2imu;
  std::vector<double *> ceres_vars_calib_cam2imu_ori;
  std::vector<double *> ceres_vars_calib_cam2imu_pos;

  // Setup intrinsic calibration focal, center, distortion (map from camera id to index)
  std::map<size_t, int> map_calib_cam;
  std::vector<double *> ceres_vars_calib_cam_intrinsics;

  // Global scale state for the point cloud constraint
  double *ceres_var_global_scale = nullptr;

  Eigen::Vector3d gravity;
  gravity << 0.0, 0.0, params.gravity_mag;
  // Helper lambda that will free any memory we have allocated
  auto free_state_memory = [&]() {
    for (auto ptr : ceres_vars_ori) delete[] ptr;
    for (auto ptr : ceres_vars_pos) delete[] ptr;
    for (auto ptr : ceres_vars_vel) delete[] ptr;
    for (auto ptr : ceres_vars_bias_g) delete[] ptr;
    for (auto ptr : ceres_vars_bias_a) delete[] ptr;
    for (auto ptr : ceres_vars_feat) delete[] ptr;
    for (auto ptr : ceres_vars_calib_cam2imu_ori) delete[] ptr;
    for (auto ptr : ceres_vars_calib_cam2imu_pos) delete[] ptr;
    for (auto ptr : ceres_vars_calib_cam_intrinsics) delete[] ptr;
    if (ceres_var_global_scale != nullptr) delete[] ceres_var_global_scale;
  };

  // Set the optimization settings
  // NOTE: We use dense schur since after eliminating features we have a dense problem
  // NOTE: http://ceres-solver.org/solving_faqs.html#solving
  ceres::Solver::Options options;
  options.linear_solver_type = ceres::DENSE_SCHUR;
  options.trust_region_strategy_type = ceres::DOGLEG;
  options.num_threads = params.init_mle_max_threads;
  options.max_solver_time_in_seconds = params.init_mle_max_time;
  options.max_num_iterations = params.init_mle_max_iter;
  options.function_tolerance = 1e-5;
  options.gradient_tolerance = 1e-4 * options.function_tolerance;

  // Loop through each CPI integration and add its measurement to the problem
  double timestamp_k = -1;
  for (auto const &timepair : map_camera_times) {

    // Get our predicted state at the requested camera timestep
    double timestamp_k1 = timepair.first;
    std::shared_ptr<ov_core::CpiV1> cpi = map_camera_cpi_IitoIi1.at(timestamp_k1);
    Eigen::Matrix<double, 16, 1> state_k1;
    state_k1.block(0, 0, 4, 1) = ori_GtoIi.at(timestamp_k1);
    state_k1.block(4, 0, 3, 1) = pos_IiinG.at(timestamp_k1);
    state_k1.block(7, 0, 3, 1) = vel_IiinG.at(timestamp_k1);
    state_k1.block(10, 0, 3, 1) = gyroscope_bias;
    state_k1.block(13, 0, 3, 1) = accelerometer_bias;

    // ================================================================
    //  ADDING GRAPH STATE / ESTIMATES!
    // ================================================================

    // Load our state variables into our allocated state pointers
    auto *var_ori = new double[4];
    for (int j = 0; j < 4; j++) {
      var_ori[j] = state_k1(0 + j, 0);
    }
    auto *var_pos = new double[3];
    auto *var_vel = new double[3];
    auto *var_bias_g = new double[3];
    auto *var_bias_a = new double[3];
    for (int j = 0; j < 3; j++) {
      var_pos[j] = state_k1(4 + j, 0);
      var_vel[j] = state_k1(7 + j, 0);
      var_bias_g[j] = state_k1(10 + j, 0);
      var_bias_a[j] = state_k1(13 + j, 0);
    }

    // Now actually create the parameter block in the ceres problem
    auto ceres_jplquat = new State_JPLQuatLocal();
    problem.AddParameterBlock(var_ori, 4, ceres_jplquat);
    problem.AddParameterBlock(var_pos, 3);
    problem.AddParameterBlock(var_vel, 3);
    problem.AddParameterBlock(var_bias_g, 3);
    problem.AddParameterBlock(var_bias_a, 3);

    // Fix this first ever pose to constrain the problem
    // NOTE: If we don't do this, then the problem won't be full rank
    // NOTE: Since init is over a small window, we are likely to be degenerate
    // NOTE: Thus we need to fix these parameters
    if (map_states.empty()) {

      // Construct state and prior
      Eigen::MatrixXd x_lin = Eigen::MatrixXd::Zero(13, 1);
      for (int j = 0; j < 4; j++) {
        x_lin(0 + j) = var_ori[j];
      }
      for (int j = 0; j < 3; j++) {
        x_lin(4 + j) = var_pos[j];
        x_lin(7 + j) = var_bias_g[j];
        x_lin(10 + j) = var_bias_a[j];
      }
      Eigen::MatrixXd prior_grad = Eigen::MatrixXd::Zero(10, 1);
      Eigen::MatrixXd prior_Info = Eigen::MatrixXd::Identity(10, 10);
      prior_Info.block(0, 0, 4, 4) *= 1.0 / std::pow(1e-5, 2); // 4dof unobservable yaw and position
      prior_Info.block(4, 4, 3, 3) *= 1.0 / std::pow(0.05, 2); // bias_g prior
      prior_Info.block(7, 7, 3, 3) *= 1.0 / std::pow(0.10, 2); // bias_a prior

      // Construct state type and ceres parameter pointers
      std::vector<std::string> x_types;
      std::vector<double *> factor_params;
      factor_params.push_back(var_ori);
      x_types.emplace_back("quat_yaw");
      factor_params.push_back(var_pos);
      x_types.emplace_back("vec3");
      factor_params.push_back(var_bias_g);
      x_types.emplace_back("vec3");
      factor_params.push_back(var_bias_a);
      x_types.emplace_back("vec3");

      // Append it to the problem
      auto *factor_prior = new Factor_GenericPrior(x_lin, x_types, prior_Info, prior_grad);
      problem.AddResidualBlock(factor_prior, nullptr, factor_params);
    }

    // Append to our historical vector of states
    map_states.insert({timestamp_k1, (int)ceres_vars_ori.size()});
    ceres_vars_ori.push_back(var_ori);
    ceres_vars_pos.push_back(var_pos);
    ceres_vars_vel.push_back(var_vel);
    ceres_vars_bias_g.push_back(var_bias_g);
    ceres_vars_bias_a.push_back(var_bias_a);

    // ================================================================
    //  ADDING GRAPH FACTORS!
    // ================================================================

    // Append the new IMU factor
    if (cpi != nullptr) {
      assert(timestamp_k != -1);
      auto state_k_it = map_states.find(timestamp_k);
      auto state_k1_it = map_states.find(timestamp_k1);
      if (state_k_it == map_states.end() || state_k1_it == map_states.end()) {
        timestamp_k = timestamp_k1;
        continue;
      }
      int idx_k = state_k_it->second;
      int idx_k1 = state_k1_it->second;
      std::vector<double *> factor_params;
      factor_params.push_back(ceres_vars_ori.at(idx_k));
      factor_params.push_back(ceres_vars_bias_g.at(idx_k));
      factor_params.push_back(ceres_vars_vel.at(idx_k));
      factor_params.push_back(ceres_vars_bias_a.at(idx_k));
      factor_params.push_back(ceres_vars_pos.at(idx_k));
      factor_params.push_back(ceres_vars_ori.at(idx_k1));
      factor_params.push_back(ceres_vars_bias_g.at(idx_k1));
      factor_params.push_back(ceres_vars_vel.at(idx_k1));
      factor_params.push_back(ceres_vars_bias_a.at(idx_k1));
      factor_params.push_back(ceres_vars_pos.at(idx_k1));
      auto *factor_imu = new Factor_ImuCPIv1(cpi->DT, gravity, cpi->alpha_tau, cpi->beta_tau, cpi->q_k2tau, cpi->b_a_lin, cpi->b_w_lin,
                                             cpi->J_q, cpi->J_b, cpi->J_a, cpi->H_b, cpi->H_a, cpi->P_meas);
      problem.AddResidualBlock(factor_imu, nullptr, factor_params);
    }

    // Move time forward
    timestamp_k = timestamp_k1;
  }

  // First make sure we have calibration states added
  for (auto const &idpair : map_camera_ids) {
    size_t cam_id = idpair.first;
    if (map_calib_cam2imu.find(cam_id) == map_calib_cam2imu.end()) {
      auto *var_calib_ori = new double[4];
      for (int j = 0; j < 4; j++) {
        var_calib_ori[j] = params.camera_extrinsics.at(cam_id)(0 + j, 0);
      }
      auto *var_calib_pos = new double[3];
      for (int j = 0; j < 3; j++) {
        var_calib_pos[j] = params.camera_extrinsics.at(cam_id)(4 + j, 0);
      }
      auto ceres_calib_jplquat = new State_JPLQuatLocal();
      problem.AddParameterBlock(var_calib_ori, 4, ceres_calib_jplquat);
      problem.AddParameterBlock(var_calib_pos, 3);
      map_calib_cam2imu.insert({cam_id, (int)ceres_vars_calib_cam2imu_ori.size()});
      ceres_vars_calib_cam2imu_ori.push_back(var_calib_ori);
      ceres_vars_calib_cam2imu_pos.push_back(var_calib_pos);

      // Construct state and prior
      Eigen::MatrixXd x_lin = Eigen::MatrixXd::Zero(7, 1);
      for (int j = 0; j < 4; j++) {
        x_lin(0 + j) = var_calib_ori[j];
      }
      for (int j = 0; j < 3; j++) {
        x_lin(4 + j) = var_calib_pos[j];
      }
      Eigen::MatrixXd prior_grad = Eigen::MatrixXd::Zero(6, 1);
      Eigen::MatrixXd prior_Info = Eigen::MatrixXd::Identity(6, 6);
      prior_Info.block(0, 0, 3, 3) *= 1.0 / std::pow(0.001, 2);
      prior_Info.block(3, 3, 3, 3) *= 1.0 / std::pow(0.01, 2);

      // Construct state type and ceres parameter pointers
      std::vector<std::string> x_types;
      std::vector<double *> factor_params;
      factor_params.push_back(var_calib_ori);
      x_types.emplace_back("quat");
      factor_params.push_back(var_calib_pos);
      x_types.emplace_back("vec3");
      auto *factor_prior = new Factor_GenericPrior(x_lin, x_types, prior_Info, prior_grad);
      problem.AddResidualBlock(factor_prior, nullptr, factor_params);
      problem.SetParameterBlockConstant(var_calib_ori);
      problem.SetParameterBlockConstant(var_calib_pos);
    }
    if (map_calib_cam.find(cam_id) == map_calib_cam.end()) {
      auto *var_calib_cam = new double[8];
      for (int j = 0; j < 8; j++) {
        var_calib_cam[j] = params.camera_intrinsics.at(cam_id)->get_value()(j, 0);
      }
      problem.AddParameterBlock(var_calib_cam, 8);
      map_calib_cam.insert({cam_id, (int)ceres_vars_calib_cam_intrinsics.size()});
      ceres_vars_calib_cam_intrinsics.push_back(var_calib_cam);

      // Construct state and prior
      Eigen::MatrixXd x_lin = Eigen::MatrixXd::Zero(8, 1);
      for (int j = 0; j < 8; j++) {
        x_lin(0 + j) = var_calib_cam[j];
      }
      Eigen::MatrixXd prior_grad = Eigen::MatrixXd::Zero(8, 1);
      Eigen::MatrixXd prior_Info = Eigen::MatrixXd::Identity(8, 8);
      prior_Info.block(0, 0, 4, 4) *= 1.0 / std::pow(1.0, 2);
      prior_Info.block(4, 4, 4, 4) *= 1.0 / std::pow(0.005, 2);

      // Construct state type and ceres parameter pointers
      std::vector<std::string> x_types;
      std::vector<double *> factor_params;
      factor_params.push_back(var_calib_cam);
      x_types.emplace_back("vec8");
      auto *factor_prior = new Factor_GenericPrior(x_lin, x_types, prior_Info, prior_grad);
      problem.AddResidualBlock(factor_prior, nullptr, factor_params);
      problem.SetParameterBlockConstant(var_calib_cam);
    }
  }
  assert(map_calib_cam2imu.size() == map_calib_cam.size());

  // Initialize scale parameters for point cloud constraint. The feature
  // landmarks were seeded by the linear point-cloud solution, so starting the auxiliary
  // scale at an unrelated hard-coded value creates a large artificial residual.
  if (!features_point3d_c0_.empty()) {
    double scale_target = metrics.linear_scale / std::max(static_cast<double>(pointcloud_norm_scale_), 1e-12);
    if (!std::isfinite(scale_target) || std::abs(scale_target) < 1e-5) {
      scale_target = 1.0;
    }
    // A positive (softplus) parameterization cannot represent the sign ambiguity of the
    // linear solve. Use its magnitude as the nonlinear initial guess.
    scale_target = std::max(std::abs(scale_target), 2e-5);

    const double shifted_target = std::max(scale_target - 1e-5, 1e-12);
    const double scale_init = shifted_target > 20.0 ? shifted_target : std::log(std::expm1(shifted_target));
    PRINT_INFO("[INIT]: Pointcloud scale initialized from the linear solve: target=%.6f, parameter=%.6f\n",
               scale_target, scale_init);

    // A single shared scale
    ceres_var_global_scale = new double[1];
    ceres_var_global_scale[0] = scale_init;
    problem.AddParameterBlock(ceres_var_global_scale, 1);
  }

  // Then, append new feature observations factors seen from all cameras
  for (auto const &feat : features) {
    // Skip features that don't have enough measurements
    auto meas_it = map_features_num_meas.find(feat.first);
    if (meas_it == map_features_num_meas.end() || meas_it->second < min_num_meas_to_optimize)
      continue;
    // Features can be removed if behind the camera!
    if (features_inG.find(feat.first) == features_inG.end())
      continue;
    // Finally loop through each raw uv observation and append it as a factor
    for (auto const &camtime : feat.second->timestamps) {

      // Get our ids and if the camera is a fisheye or not
      size_t feat_id = feat.first;
      size_t cam_id = camtime.first;
      bool is_fisheye = (std::dynamic_pointer_cast<ov_core::CamEqui>(params.camera_intrinsics.at(cam_id)) != nullptr);

      // Loop through each observation
      for (size_t i = 0; i < camtime.second.size(); i++) {

        // Skip measurements we don't have poses for
        double time = feat.second->timestamps.at(cam_id).at(i);
        if (map_camera_times.find(time) == map_camera_times.end())
          continue;

        // Our measurement
        Eigen::Vector2d uv_raw = feat.second->uvs.at(cam_id).at(i).block(0, 0, 2, 1).cast<double>();

        // If we don't have the feature state we should create that parameter block
        // The initial guess of the features are the scaled feature map from the SFM
        if (map_features.find(feat_id) == map_features.end()) {
          auto feat_inG_it = features_inG.find(feat_id);
          if (feat_inG_it == features_inG.end()) {
            continue;
          }
          auto *var_feat = new double[3];
          for (int j = 0; j < 3; j++) {
            var_feat[j] = feat_inG_it->second(j);
          }
          problem.AddParameterBlock(var_feat, 3);
          map_features.insert({feat_id, (int)ceres_vars_feat.size()});
          ceres_vars_feat.push_back(var_feat);
        }

        // Then lets add the factors
        auto state_idx_it = map_states.find(time);
        auto feat_idx_it = map_features.find(feat_id);
        auto calib_ori_it = map_calib_cam2imu.find(cam_id);
        auto calib_int_it = map_calib_cam.find(cam_id);
        if (state_idx_it == map_states.end() || feat_idx_it == map_features.end() || calib_ori_it == map_calib_cam2imu.end() ||
            calib_int_it == map_calib_cam.end()) {
          continue;
        }
        int state_idx = state_idx_it->second;
        int feat_idx = feat_idx_it->second;
        int calib_idx = calib_ori_it->second;
        int calib_int_idx = calib_int_it->second;
        std::vector<double *> factor_params;
        factor_params.push_back(ceres_vars_ori.at(state_idx));
        factor_params.push_back(ceres_vars_pos.at(state_idx));
        factor_params.push_back(ceres_vars_feat.at(feat_idx));
        factor_params.push_back(ceres_vars_calib_cam2imu_ori.at(calib_idx));
        factor_params.push_back(ceres_vars_calib_cam2imu_pos.at(calib_idx));
        factor_params.push_back(ceres_vars_calib_cam_intrinsics.at(calib_int_idx));
        auto *factor_pinhole = new Factor_ImageReprojCalib(uv_raw, params.sigma_pix, is_fisheye);
        ceres::LossFunction *loss_function = new ceres::CauchyLoss(1.0);
        problem.AddResidualBlock(factor_pinhole, loss_function, factor_params);
        InitializedObservationKey key;
        key.camera_id = cam_id;
        key.timestamp_cam = time;
        feature_observations_used[feat_id].push_back(key);
      }
    }
  }

  // Add point cloud scale constraints
  if (ceres_var_global_scale != nullptr) {
    // Compute transformation from C0 to G frame
    // v_G = R_I0toG * R_CtoI * v_C = R_GtoI0^T * R_ItoC^T * v_C
    // So: R_C0toG = R_GtoI0^T * R_ItoC^T
    // t_C0toG = -R_C0toG * p_IinC (translation offset from extrinsics)
    size_t cam_id = map_camera_ids.begin()->first;
    Eigen::Vector4d q_ItoC = params.camera_extrinsics.at(cam_id).block(0, 0, 4, 1);
    Eigen::Vector3d p_IinC = params.camera_extrinsics.at(cam_id).block(4, 0, 3, 1);
    Eigen::Matrix3d R_ItoC = quat_2_Rot(q_ItoC);
    Eigen::Matrix3d R_C0toG = R_GtoI0.transpose() * R_ItoC.transpose();
    Eigen::Vector3d t_C0toG = -R_C0toG * p_IinC;

    int pc_count = 0;
    for (auto const &featpair : map_features) {
      size_t feat_id = featpair.first;
      int feat_idx = featpair.second;

      auto c0_it = features_point3d_c0_.find(feat_id);
      if (c0_it == features_point3d_c0_.end())
        continue;

      std::vector<double *> factor_params;
      factor_params.push_back(ceres_vars_feat.at(feat_idx));
      factor_params.push_back(ceres_var_global_scale);

      auto *factor =
          new Factor_PointCloudScale(c0_it->second, R_C0toG, t_C0toG,
                                     params.init_ff3d_feature_pc_constraint_weight);
      problem.AddResidualBlock(factor, new ceres::CauchyLoss(1.0), factor_params);
      pc_count++;
    }
    PRINT_INFO("[INIT]: Added %d point cloud scale constraints (weight=%.2f)\n",
               pc_count, params.init_ff3d_feature_pc_constraint_weight);
  }

  assert(ceres_vars_ori.size() == ceres_vars_bias_g.size());
  assert(ceres_vars_ori.size() == ceres_vars_vel.size());
  assert(ceres_vars_ori.size() == ceres_vars_bias_a.size());
  assert(ceres_vars_ori.size() == ceres_vars_pos.size());

  // Optimize the ceres graph
  ceres::Solver::Summary summary;
  ceres::Solve(options, &problem, &summary);
  PRINT_INFO("[INIT]: %d iterations | %zu states, %zu feats (%zu valid) | %d param and %d res | cost %.4e => %.4e\n",
             (int)summary.iterations.size(), map_states.size(), map_features.size(), count_valid_features, summary.num_parameters,
             summary.num_residuals, summary.initial_cost, summary.final_cost);
  PRINT_DEBUG("[INIT]: %s\n", summary.message.c_str());

  // Return if we have failed!
  if (params.init_mle_max_iter != 0 && summary.termination_type != ceres::CONVERGENCE) {
    PRINT_WARNING(YELLOW "[INIT]: opt failed: %s!\n" RESET, summary.message.c_str());
    metrics.record_failure(InitFailureReason::NONLINEAR_NOT_CONVERGED);
    free_state_memory();
    return false;
  }

  // Record average residual
  if (summary.num_residuals > 0) {
    metrics.nonlinear_avg_residual = summary.final_cost / summary.num_residuals;
    PRINT_DEBUG("[INIT]: avg_residual=%.4f\n", metrics.nonlinear_avg_residual);
  }

  // Store the optimized shared scale (softplus parameterization) for all frames
  if (ceres_var_global_scale != nullptr) {
    const double s_param = ceres_var_global_scale[0];
    const double global_scale = std::log1p(std::exp(-std::abs(s_param))) + std::max(s_param, 0.0) + 1e-5;
    PRINT_INFO("[INIT]: Optimized global scale = %.4f\n", global_scale);
    for (auto const &statepair : map_states) {
      metrics.nonlinear_scales[statepair.first] = global_scale;
    }
  }

  // Helper function to get the IMU pose value from our ceres problem
  auto get_pose = [&](double timestamp) {
    Eigen::VectorXd state_imu = Eigen::VectorXd::Zero(16);
    for (int i = 0; i < 4; i++) {
      state_imu(0 + i) = ceres_vars_ori[map_states[timestamp]][i];
    }
    for (int i = 0; i < 3; i++) {
      state_imu(4 + i) = ceres_vars_pos[map_states[timestamp]][i];
      state_imu(7 + i) = ceres_vars_vel[map_states[timestamp]][i];
      state_imu(10 + i) = ceres_vars_bias_g[map_states[timestamp]][i];
      state_imu(13 + i) = ceres_vars_bias_a[map_states[timestamp]][i];
    }
    return state_imu;
  };

  assert(map_states.find(newest_cam_time) != map_states.end());

  // Append features as SLAM features!
  for (auto const &featpair : map_features) {
    Eigen::Vector3d feature;
    feature << ceres_vars_feat[featpair.second][0], ceres_vars_feat[featpair.second][1], ceres_vars_feat[featpair.second][2];
    auto slam_it = _features_SLAM.find(featpair.first);
    if (slam_it == _features_SLAM.end()) {
      auto _feature = std::make_shared<ov_type::Landmark>(3);
      _feature->_featid = featpair.first;
      _feature->_feat_representation = LandmarkRepresentation::Representation::GLOBAL_3D;
      _feature->set_from_xyz(feature);
      _features_SLAM.insert({featpair.first, _feature});
    } else {
      slam_it->second->_featid = featpair.first;
      slam_it->second->_feat_representation = LandmarkRepresentation::Representation::GLOBAL_3D;
      slam_it->second->set_from_xyz(feature);
    }
  }

  // Fill metrics with nonlinear optimization results
  // Use map_states and ceres variables to populate nonlinear_traj with full IMU state
  for (const auto &statepair : map_states) {
    auto imu_state = std::make_shared<ov_type::IMU>();

    // Get full IMU state including velocity and biases from optimization results
    Eigen::VectorXd state_vec = get_pose(statepair.first);

    imu_state->set_value(state_vec);

    metrics.nonlinear_traj[statepair.first] = imu_state;
  }
  for (const auto &pose_pair : ff3d_camera_data) {
    double timestamp = pose_pair.first;
    auto data = pose_pair.second;

    auto imu_state = std::make_shared<ov_type::IMU>();

    Eigen::VectorXd state_vec = Eigen::VectorXd::Zero(16);
    state_vec.block<4,1>(0,0) = data.quat;  // orientation (qx, qy, qz, qw in JPL)
    state_vec.block<3,1>(4,0) = data.pos;  // position

    imu_state->set_value(state_vec);

    metrics.ff3d_traj[timestamp] = imu_state;
  }
  if (!map_states.empty()) {
    const double anchor_timestamp = map_states.begin()->first;
    const int anchor_state_index = map_states.begin()->second;
    Eigen::Vector4d optimized_q_GtoI0;
    for (int index = 0; index < 4; ++index) {
      optimized_q_GtoI0(index) = ceres_vars_ori.at(anchor_state_index)[index];
    }
    R_GtoI0 = quat_2_Rot(optimized_q_GtoI0);
    p_I0inG = get_pose(anchor_timestamp).segment<3>(4) - get_pose(newest_cam_time).segment<3>(4);
  }
  free_state_memory();
  return true;
}

int FF3DInitializer::invalidate_degenerate_pointcloud_samples(cv::Mat &pointcloud) {
  // Validate input
  if (pointcloud.empty() || pointcloud.type() != CV_32FC4) {
    PRINT_ERROR(RED "[INIT]: Invalid pointcloud for filtering (must be CV_32FC4)\n" RESET);
    return 0;
  }

  int filtered_count = 0;
  const int rows = pointcloud.rows;
  const int cols = pointcloud.cols;

  // Loop through all pixels
  for (int v = 0; v < rows; ++v) {
    for (int u = 0; u < cols; ++u) {
      cv::Vec4f &point = pointcloud.at<cv::Vec4f>(v, u);

      const bool invalid_geometry = !std::isfinite(point[0]) || !std::isfinite(point[1]) ||
                                    !std::isfinite(point[2]) || !std::isfinite(point[3]) ||
                                    point[0] * point[0] + point[1] * point[1] + point[2] * point[2] <= 1e-12f;

      // Confidence is also the validity flag used by all downstream samplers.
      if (invalid_geometry || point[3] <= 0.0f) {
        // Mark as invalid by setting 4th channel to 0
        point[3] = 0.0f;
        filtered_count++;
      }
    }
  }

  return filtered_count;
}

bool FF3DInitializer::get_point3d(double timestamp, double u, double v, Eigen::Vector3f &point3d, float *confidence) {
  if (ff3d_point3d_data.empty()) {
    return false;
  }

  // Find the closest timestamp in the data
  auto it = ff3d_point3d_data.lower_bound(timestamp);
  double closest_timestamp;

  if (it == ff3d_point3d_data.end()) {
    it = std::prev(ff3d_point3d_data.end());
    closest_timestamp = it->first;
  } else if (it != ff3d_point3d_data.begin()) {
    auto prev_it = std::prev(it);
    if (std::abs(timestamp - prev_it->first) < std::abs(timestamp - it->first))
      it = prev_it;
    closest_timestamp = it->first;
  } else {
    closest_timestamp = it->first;
  }

  // Check if the time difference is too large (threshold: 0.1 seconds)
  const double time_threshold = 0.1;
  if (std::abs(timestamp - closest_timestamp) > time_threshold) {
    return false;
  }

  const cv::Mat &point3d_image = it->second;

  // Check if input is effectively an integer (no interpolation needed)
  int u0 = (int)std::floor(u);
  int v0 = (int)std::floor(v);
  double du = u - u0;
  double dv = v - v0;

  // If input is integer or very close to integer, use direct lookup
  if (du < 1e-6 && dv < 1e-6) {
    if (u0 < 0 || v0 < 0 || u0 >= point3d_image.cols || v0 >= point3d_image.rows) {
      return false;
    }
    cv::Vec4f pt4d = point3d_image.at<cv::Vec4f>(v0, u0);
    if (pt4d[3] == 0.0f) {
      return false;
    }
    point3d = Eigen::Vector3f(pt4d[0], pt4d[1], pt4d[2]);
    if (confidence != nullptr) {
      *confidence = pt4d[3];
    }
    return true;
  }

  // Bilinear interpolation for sub-pixel coordinates
  int u1 = u0 + 1;
  int v1 = v0 + 1;

  // Boundary check for all 4 corners
  if (u0 < 0 || v0 < 0 || u1 >= point3d_image.cols || v1 >= point3d_image.rows) {
    return false;
  }

  // Get the 4 corner points [x, y, z, confidence]
  cv::Vec4f pt00 = point3d_image.at<cv::Vec4f>(v0, u0);
  cv::Vec4f pt01 = point3d_image.at<cv::Vec4f>(v0, u1);
  cv::Vec4f pt10 = point3d_image.at<cv::Vec4f>(v1, u0);
  cv::Vec4f pt11 = point3d_image.at<cv::Vec4f>(v1, u1);

  // Check if all 4 corners are valid (confidence > 0)
  bool valid00 = (pt00[3] > 0.0f);
  bool valid01 = (pt01[3] > 0.0f);
  bool valid10 = (pt10[3] > 0.0f);
  bool valid11 = (pt11[3] > 0.0f);

  if (valid00 && valid01 && valid10 && valid11) {
    // All corners valid: bilinear interpolation
    double w00 = (1.0 - du) * (1.0 - dv);
    double w01 = du * (1.0 - dv);
    double w10 = (1.0 - du) * dv;
    double w11 = du * dv;

    point3d = Eigen::Vector3f(
        w00 * pt00[0] + w01 * pt01[0] + w10 * pt10[0] + w11 * pt11[0],
        w00 * pt00[1] + w01 * pt01[1] + w10 * pt10[1] + w11 * pt11[1],
        w00 * pt00[2] + w01 * pt01[2] + w10 * pt10[2] + w11 * pt11[2]);

    if (confidence != nullptr) {
      *confidence = w00 * pt00[3] + w01 * pt01[3] + w10 * pt10[3] + w11 * pt11[3];
    }
    return true;
  }

  // Fallback: use nearest valid neighbor
  int u_nearest = (int)std::round(u);
  int v_nearest = (int)std::round(v);
  u_nearest = std::max(0, std::min(u_nearest, point3d_image.cols - 1));
  v_nearest = std::max(0, std::min(v_nearest, point3d_image.rows - 1));

  cv::Vec4f pt_nearest = point3d_image.at<cv::Vec4f>(v_nearest, u_nearest);
  if (pt_nearest[3] == 0.0f) {
    return false;
  }

  point3d = Eigen::Vector3f(pt_nearest[0], pt_nearest[1], pt_nearest[2]);
  if (confidence != nullptr) {
    *confidence = pt_nearest[3];
  }
  return true;
}
int FF3DInitializer::build_linear_system_from_points(
    double timestamp,
    const std::vector<Eigen::Vector2d> &frame_pixels,
    const std::vector<Eigen::Vector3d> &frame_points,
    const std::vector<float> &frame_confidences,
    size_t cam_id,
    const Eigen::Matrix3d &R_ItoC,
    const Eigen::Vector3d &p_IinC,
    const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
    int system_size,
    Eigen::MatrixXd &A,
    Eigen::VectorXd &b) {

  // Validate input
  if (frame_pixels.size() != frame_points.size() || frame_pixels.size() != frame_confidences.size()) {
    PRINT_ERROR(RED "[INIT]: frame_pixels, frame_points, and frame_confidences size mismatch!\n" RESET);
    return 0;
  }

  if (frame_pixels.empty()) {
    return 0;
  }

  // Initialize output matrices
  int measurements_size = frame_pixels.size() * 2;  // Each point contributes 2 measurements
  A = Eigen::MatrixXd::Zero(measurements_size, system_size);
  b = Eigen::VectorXd::Zero(measurements_size);

  // Get preintegration values for this timestamp
  double DT = 0.0;
  Eigen::MatrixXd R_I0toIk = Eigen::MatrixXd::Identity(3, 3);
  Eigen::MatrixXd alpha_I0toIk = Eigen::MatrixXd::Zero(3, 1);
  if (map_camera_cpi_I0toIi.count(timestamp) && map_camera_cpi_I0toIi.at(timestamp) != nullptr) {
    DT          = map_camera_cpi_I0toIi.at(timestamp)->DT;
    R_I0toIk    = map_camera_cpi_I0toIi.at(timestamp)->R_k2tau;
    alpha_I0toIk= map_camera_cpi_I0toIi.at(timestamp)->alpha_tau;
  }

  // Loop through all points
  int index_meas = 0;
  for (int i = 0; i < (int)frame_pixels.size(); i++) {
    auto uv = frame_pixels[i];
    auto point3d_c0 = frame_points[i];

    // Use FF3D intrinsics for normalization if available, otherwise use config intrinsics
    Eigen::Vector2d uv_norm;
    if (ff3d_camera_data.count(timestamp)) {
      const auto &ff3d_cam = ff3d_camera_data.at(timestamp);
      // FF3D assumes pinhole model (no distortion), directly compute normalized coordinates
      // uv_norm = [(u - cx) / fx, (v - cy) / fy]
      double fx = ff3d_cam.intrinsic(0);
      double fy = ff3d_cam.intrinsic(1);
      double cx = ff3d_cam.intrinsic(2);
      double cy = ff3d_cam.intrinsic(3);
      uv_norm(0) = (uv(0) - cx) / fx;
      uv_norm(1) = (uv(1) - cy) / fy;
    } else {
      // Fallback to config intrinsics with distortion handling
      uv_norm = params.camera_intrinsics.at(cam_id)->undistort_d(uv);
    }

    // Create the linear system based on the feature reprojection
    // [ 1 0 -u ] p_FinCi = [ 0 ]
    // [ 0 1 -v ]           [ 0 ]
    // where
    // p_FinCi = R_ItoC * R_I0toIk * (p_FinI0 - p_IiinI0) + p_IinC
    //         = R_ItoC * R_I0toIk * (p_FinI0 - v_I0inI0 * dt - 0.5 * grav_inI0 * dt^2 - alpha) + p_IinC
    // Substituting in p_FinI0 = s * R_CtoI * [u, v, 1] - R_ItoC^T*p_IinC
    // AKA p_FinI0 = s * bearing - R_ItoC^T*p_IinC
    Eigen::MatrixXd H_proj = Eigen::MatrixXd::Zero(2, 3);
    H_proj << 1, 0, -uv_norm(0),
              0, 1, -uv_norm(1);
    Eigen::MatrixXd Y  = H_proj * R_ItoC * R_I0toIk;
    Eigen::MatrixXd H_i = Eigen::MatrixXd::Zero(2, system_size);
    Eigen::MatrixXd b_i = Y * alpha_I0toIk - H_proj * p_IinC + Y * R_ItoC.transpose() * p_IinC;
    H_i.block(0, 0, 2, 1) =  Y * R_ItoC.transpose() * point3d_c0; // s 2x1
    // velocity
    H_i.block(0, size_pointcloud_scale + size_pose_scale, 2, 3) = -DT * Y; // vel 2x3
    // gravity
    H_i.block(0, size_pointcloud_scale + size_pose_scale + size_velocity, 2, 3) = 0.5 * DT * DT * Y;

    // Apply confidence weighting (sqrt for information matrix weighting)
    float weight = std::sqrt(frame_confidences[i]);
    A.block(index_meas, 0, 2, A.cols()) = H_i * weight;
    b.block(index_meas, 0, 2, 1)        = b_i * weight;
    index_meas += 2;
  }

  return measurements_size;
}

bool FF3DInitializer::LLSsolver_with_gravity_constraint(
    const Eigen::MatrixXd &A,
    const Eigen::VectorXd &b,
    Eigen::VectorXd &x_hat,
    Eigen::Vector3d &v_I0inI0,
    Eigen::Vector3d &gravity_inI0) {

  const int size_gravity = 3;
  Eigen::MatrixXd A1 = A.block(0, 0, A.rows(), A.cols() - size_gravity);
  Eigen::MatrixXd A2 = A.block(0, A.cols() - size_gravity, A.rows(), size_gravity);
  Eigen::MatrixXd A1A1_inv =
      (A1.transpose() * A1).llt().solve(Eigen::MatrixXd::Identity(A1.cols(), A1.cols()));
  Eigen::MatrixXd Temp = A2.transpose() *
                         (Eigen::MatrixXd::Identity(A1.rows(), A1.rows()) - A1 * A1A1_inv * A1.transpose());
  Eigen::MatrixXd D = Temp * A2;
  Eigen::MatrixXd d = Temp * b;

  Eigen::Matrix<double, 7, 1> coeff = InitializerHelper::compute_dongsi_coeff(D, d, params.gravity_mag);
  // Create companion matrix of our polynomial
  // https://en.wikipedia.org/wiki/Companion_matrix
  assert(coeff(0) == 1);
  Eigen::Matrix<double, 6, 6> companion_matrix = Eigen::Matrix<double, 6, 6>::Zero(coeff.rows() - 1, coeff.rows() - 1);
  companion_matrix.diagonal(-1).setOnes();
  companion_matrix.col(companion_matrix.cols() - 1) = -coeff.reverse().head(coeff.rows() - 1);
  Eigen::JacobiSVD<Eigen::Matrix<double, 6, 6>> svd0(companion_matrix);
  if (svd0.rank() != companion_matrix.rows()) {
    PRINT_ERROR(RED "[INIT]: eigenvalue decomposition not full rank!!\n" RESET);
    return false;
  }
  // Find its eigenvalues (can be complex)
  Eigen::EigenSolver<Eigen::Matrix<double, 6, 6>> solver(companion_matrix, false);
  if (solver.info() != Eigen::Success) {
    PRINT_ERROR(RED "[INIT]: failed to compute the eigenvalue decomposition!!\n" RESET);
    return false;
  }
  // Find the smallest real eigenvalue
  // NOTE: we find the one that gives us minimal constraint cost
  // NOTE: not sure if the best, but one that gives the correct mag should be good?
  bool lambda_found = false;
  double lambda_min = -1, cost_min = INFINITY;
  Eigen::MatrixXd I_dd = Eigen::MatrixXd::Identity(D.rows(), D.rows());
  for (int i = 0; i < solver.eigenvalues().size(); i++) {
    auto val = solver.eigenvalues()(i);
    if (val.imag() == 0) {
      double lambda = val.real();
      Eigen::MatrixXd D_lambdaI_inv = (D - lambda * I_dd).llt().solve(I_dd);
      Eigen::VectorXd state_grav = D_lambdaI_inv * d;
      double cost = std::abs(state_grav.norm() - params.gravity_mag);
      if (!lambda_found || cost < cost_min) {
        lambda_found = true; lambda_min = lambda; cost_min = cost;
      }
    }
  }
  if (!lambda_found) {
    PRINT_ERROR(RED "[INIT]: failed to find a real eigenvalue!!!\n" RESET);
    return false;
  }

  // Recover our gravity from the constraint!
  // Eigen::MatrixXd D_lambdaI_inv = (D - lambda_min * I_dd).inverse();
  Eigen::MatrixXd D_lambdaI_inv = (D - lambda_min * I_dd).llt().solve(I_dd);
  Eigen::VectorXd state_grav = D_lambdaI_inv * d;
  Eigen::VectorXd state_scale_vel =
      -A1A1_inv * A1.transpose() * A2 * state_grav + A1A1_inv * A1.transpose() * b;
  // Overwrite our state: [scale, velocity, gravity]
  x_hat.setZero();
  x_hat.block(0, 0, size_pointcloud_scale + size_pose_scale + size_velocity, 1) = state_scale_vel;
  x_hat.block(size_pointcloud_scale + size_pose_scale + size_velocity, 0, 3, 1) = state_grav;
  v_I0inI0 = x_hat.block(size_pointcloud_scale + size_pose_scale, 0, 3, 1);
  gravity_inI0 = state_grav;

  return true;
}

bool FF3DInitializer::samlpe_pointcloud(
    double timestamp,
    std::vector<Eigen::Vector2d> &pixels_uv,
    std::vector<Eigen::Vector3d> &points_3d,
    std::vector<float> &confidences) {

  pixels_uv.clear();
  points_3d.clear();
  confidences.clear();

  if (ff3d_point3d_data.empty()) {
    return false;
  }

  auto it = ff3d_point3d_data.lower_bound(timestamp);
  if (it == ff3d_point3d_data.end()) {
    it = std::prev(ff3d_point3d_data.end());
  } else if (it != ff3d_point3d_data.begin()) {
    auto prev_it = std::prev(it);
    if (std::abs(timestamp - prev_it->first) < std::abs(timestamp - it->first)) {
      it = prev_it;
    }
  }

  const double closest_timestamp = it->first;
  constexpr double kTimeThreshold = 0.1;
  if (std::abs(timestamp - closest_timestamp) > kTimeThreshold) {
    return false;
  }

  const cv::Mat &pointcloud = it->second;
  const int rows = pointcloud.rows;
  const int cols = pointcloud.cols;
  const int desired_samples = params.init_ff3d_points_per_frame;

  const int grid_cols = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(desired_samples))));
  const int grid_rows = static_cast<int>(std::ceil(static_cast<double>(desired_samples) / grid_cols));

  const int stride_u = static_cast<int>(std::round(static_cast<double>(cols) / grid_cols));
  const int stride_v = static_cast<int>(std::round(static_cast<double>(rows) / grid_rows));

  for (int v = stride_v / 2; v < rows && static_cast<int>(pixels_uv.size()) < desired_samples; v += stride_v) {
    for (int u = stride_u / 2; u < cols && static_cast<int>(pixels_uv.size()) < desired_samples; u += stride_u) {
      // === NEW: Select point with highest confidence in patch ===
      // Define patch boundaries
      const int patch_u_start = std::max(0, u - stride_u / 2);
      const int patch_u_end = std::min(cols, u + stride_u / 2 + 1);
      const int patch_v_start = std::max(0, v - stride_v / 2);
      const int patch_v_end = std::min(rows, v + stride_v / 2 + 1);

      // Find point with highest confidence in this patch
      Eigen::Vector3f best_point3d;
      float best_confidence = -std::numeric_limits<float>::infinity();
      int best_u = -1, best_v = -1;
      bool found = false;

      for (int pv = patch_v_start; pv < patch_v_end; ++pv) {
        for (int pu = patch_u_start; pu < patch_u_end; ++pu) {
          Eigen::Vector3f point3d_f;
          float confidence_f = 0.0f;
          if (get_point3d(timestamp, pu, pv, point3d_f, &confidence_f)) {
            if (confidence_f > best_confidence) {
              best_confidence = confidence_f;
              best_point3d = point3d_f;
              best_u = pu;
              best_v = pv;
              found = true;
            }
          }
        }
      }

      if (!found) {
        continue;
      }

      pixels_uv.emplace_back(static_cast<double>(best_u), static_cast<double>(best_v));
      points_3d.emplace_back(best_point3d.cast<double>());
      confidences.emplace_back(best_confidence);
    }
  }

  return !pixels_uv.empty();
}

bool FF3DInitializer::select_features_and_keyframes_firstanchored(const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
                                                             double newest_cam_time, bool &have_stereo,
                                                             std::map<size_t, int> &map_features_num_meas, int &measurements_size,
                                                             double &oldest_camera_time, std::map<double, bool> &map_camera_times,
                                                             std::map<size_t, bool> &map_camera_ids) {
  // Selects features anchored in the first frame (used by the shared-scale point-cloud constraint landmark graph)
  const int min_num_meas_to_optimize = (int)params.init_window_time;
  const int min_valid_features = 8;
  count_valid_features = 0;

  // Initialize camera times with newest frame
  map_camera_times[newest_cam_time] = true;

  // First, find the first frame timestamp
  double first_frame_time = INFINITY;
  for (auto const &feat : features) {
    for (auto const &camtime : feat.second->timestamps) {
      for (double time : camtime.second) {
        first_frame_time = std::min(first_frame_time, time);
      }
    }
  }

  if (first_frame_time == INFINITY) {
    return false; // No features found
  }

  oldest_camera_time = first_frame_time;

  double pose_dt_avg = params.init_window_time / (double)(params.init_num_pose + 1);
  for (auto const &feat : features) {
    // Check if this feature is visible in the first frame
    bool visible_in_first_frame = false;
    for (auto const &camtime : feat.second->timestamps) {
      for (double time : camtime.second) {
        if (std::abs(time - first_frame_time) < 1e-6) {  // tolerance for time comparison
          visible_in_first_frame = true;
          break;
        }
      }
      if (visible_in_first_frame) break;
    }

    // Skip features not visible in first frame
    if (!visible_in_first_frame) {
      continue;
    }

    // Loop through each timestamp and make sure it is a valid pose
    std::vector<double> times;
    std::map<size_t, bool> camids;
    for (auto const &camtime : feat.second->timestamps) {
      for (double time : camtime.second) {
        double time_dt = INFINITY;
        for (auto const &tmp : map_camera_times) {
          time_dt = std::min(time_dt, std::abs(time - tmp.first));
        }
        for (auto const &tmp : times) {
          time_dt = std::min(time_dt, std::abs(time - tmp));
        }
        // either this pose is a new one at the desired frequency
        // or it is a timestamp that we already have, thus can use for free
        if (time_dt >= pose_dt_avg || time_dt == 0.0) {
          times.push_back(time);
          camids[camtime.first] = true;
        }
      }
    }

    // This isn't a feature we should use if there are not enough measurements
    map_features_num_meas[feat.first] = (int)times.size();
    if (map_features_num_meas[feat.first] < min_num_meas_to_optimize)
      continue;

    // If we have enough measurements we should append this feature!
    for (auto const &tmp : times) {
      map_camera_times[tmp] = true;
      measurements_size += 2;
    }
    for (auto const &tmp : camids) {
      map_camera_ids[tmp.first] = true;
    }
    if (camids.size() > 1) {
      have_stereo = true;
    }
    count_valid_features++;
  }

  if ((int)map_camera_times.size() < params.init_num_pose) {
    PRINT_WARNING(RED "[INIT]: only %zu first-frame features of required %d!!\n" RESET, count_valid_features, min_valid_features);
    return false;
  }
  if (count_valid_features < min_valid_features) {
    PRINT_WARNING(RED "[INIT]: only %zu first-frame features of required %d!!\n" RESET, count_valid_features, min_valid_features);
    return false;
  }

  // Truncate to exactly init_num_pose frames if we have more
  // Keep oldest and newest, select uniformly from the rest
  if ((int)map_camera_times.size() > params.init_num_pose) {
    std::vector<double> all_times;
    for (const auto &t : map_camera_times) {
      all_times.push_back(t.first);
    }
    std::sort(all_times.begin(), all_times.end());

    // Select init_num_pose times uniformly (always include first and last)
    std::set<double> selected_times;
    selected_times.insert(all_times.front()); // oldest
    selected_times.insert(all_times.back());  // newest

    // Uniformly select remaining frames
    int remaining = params.init_num_pose - 2;
    if (remaining > 0 && all_times.size() > 2) {
      double step = (double)(all_times.size() - 1) / (params.init_num_pose - 1);
      for (int i = 1; i <= remaining; i++) {
        int idx = (int)std::round(i * step);
        idx = std::min(idx, (int)all_times.size() - 2);
        idx = std::max(idx, 1);
        selected_times.insert(all_times[idx]);
      }
    }

    // Rebuild map_camera_times with only selected times
    std::map<double, bool> new_map_camera_times;
    for (double t : selected_times) {
      new_map_camera_times[t] = true;
    }
    map_camera_times = new_map_camera_times;
    oldest_camera_time = all_times.front();
  }

  return true;
}

bool FF3DInitializer::get_pFinC0(const std::shared_ptr<ov_core::Feature> &feat,
                                Eigen::Vector3d &features_point3d_c0_) {
  // The model pointcloud is produced for camera 0. Never associate a
  // measurement from another camera with its pixel grid.
  const auto timestamps_it = feat->timestamps.find(0);
  const auto uvs_it = feat->uvs.find(0);
  if (timestamps_it == feat->timestamps.end() || uvs_it == feat->uvs.end() ||
      timestamps_it->second.empty() || timestamps_it->second.size() != uvs_it->second.size()) {
    return false;
  }

  const auto oldest_it = std::min_element(timestamps_it->second.begin(), timestamps_it->second.end());
  const size_t index = static_cast<size_t>(std::distance(timestamps_it->second.begin(), oldest_it));
  const Eigen::Vector2f uv = uvs_it->second.at(index).block<2, 1>(0, 0);
  Eigen::Vector3f point3d;
  if (!get_point3d(*oldest_it, uv(0), uv(1), point3d)) {
    return false;
  }
  features_point3d_c0_ = point3d.cast<double>();
  return true;
}
