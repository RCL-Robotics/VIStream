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

#include "FF3DStreamClient.h"

#include <chrono>
#include <cmath>
#include <exception>
#include <utility>

#include <sensor_msgs/point_cloud2_iterator.h>

#include "utils/colors.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/FF3DModelSession.h"

using namespace ov_msckf;

FF3DStreamClient::FF3DStreamClient(const cv::Size &pointcloud_size) : pointcloud_size_(pointcloud_size) {
  next_reset_epoch_ = ov_core::random_ff3d_model_session_epoch(false);
  if (!ros::isInitialized()) {
    PRINT_WARNING(YELLOW "[FF3D-STREAM]: ROS not initialized; stream client disabled\n" RESET);
    ros_ready_ = false;
    return;
  }
  nh_ = std::make_shared<ros::NodeHandle>();
  nh_->setCallbackQueue(&queue_); // our subscribers deliver onto our private queue

  // Requests are commands. Never latch them: replaying a stale timestamp after a subscriber reconnect
  // would advance a stateful inference backend twice.
  request_pub_ = nh_->advertise<std_msgs::Float64MultiArray>(request_topic_, 1, false);
  reset_epoch_pub_ = nh_->advertise<std_msgs::UInt64>(reset_epoch_topic_, 1, false);
  pc_sub_ = nh_->subscribe(pc_topic_, 10, &FF3DStreamClient::pointcloudCallback, this);
  cam_sub_ = nh_->subscribe(pose_topic_, 10, &FF3DStreamClient::cameraCallback, this);
  depth_sub_ = nh_->subscribe(depth_topic_, 10, &FF3DStreamClient::depthCallback, this);
  request_terminal_sub_ =
      nh_->subscribe(request_terminal_topic_, 10, &FF3DStreamClient::requestTerminalCallback, this);
  reset_epoch_ack_sub_ = nh_->subscribe(reset_epoch_ack_topic_, 1, &FF3DStreamClient::resetEpochAckCallback, this);
  ros_ready_ = true;
  PRINT_INFO(GREEN "[FF3D-STREAM]: stream client ready (request=%s)\n" RESET, request_topic_.c_str());
}

FF3DStreamClient::~FF3DStreamClient() { stop_async(); }

bool FF3DStreamClient::match_requested(double ts_in, double &matched) const {
  uint64_t ignored_generation = 0;
  uint32_t ignored_session_epoch = 0;
  return match_requested(ts_in, matched, ignored_generation, ignored_session_epoch);
}

bool FF3DStreamClient::match_requested(double ts_in, double &matched, uint64_t &generation,
                                       uint32_t &session_epoch) const {
  // Caller must hold mtx_. Drop anything we are not currently awaiting (avoids unbounded buffering).
  for (double rt : requested_) {
    if (std::abs(rt - ts_in) < 1e-6) {
      const auto generation_it = request_generations_.find(rt);
      if (generation_it == request_generations_.end())
        continue;
      const auto session_it = request_session_epochs_.find(rt);
      if (session_it == request_session_epochs_.end())
        continue;
      matched = rt;
      generation = generation_it->second;
      session_epoch = session_it->second;
      return true;
    }
  }
  return false;
}

bool FF3DStreamClient::reset_model_barrier(double timeout_sec) {
  if (!std::isfinite(timeout_sec) || timeout_sec <= 0.0) {
    PRINT_ERROR(RED "[FF3D-STREAM]: reset barrier requires a finite positive timeout\n" RESET);
    return false;
  }

  // Serialize against thread construction/submission and cancel the local transaction. The epoch
  // reset protocol independently invalidates queued server work and drains any active handler before
  // ACK, so local cancellation cannot let an old request reappear in the new session.
  std::lock_guard<std::mutex> lifecycle_lock(async_lifecycle_mtx_);
  {
    std::lock_guard<std::mutex> lock(async_mtx_);
    if (++async_generation_ == 0)
      ++async_generation_;
    async_pending_ = false;
    async_completion_ready_ = false;
    async_completion_success_ = false;
    async_completion_ = KeyframeResult();
  }

  if (!ros_ready_)
    return false;

  {
    std::lock_guard<std::mutex> lock(mtx_);
    model_resetting_ = true;
  }

  const ros::WallTime deadline = ros::WallTime::now() + ros::WallDuration(timeout_sec);
  // Wait for a generation-canceled worker to leave its local request loop. The external handler is drained by the acknowledged server reset below.
  std::unique_lock<std::mutex> execution_lock(request_execution_mtx_, std::defer_lock);
  while (ros::ok() && ros::WallTime::now() < deadline && !execution_lock.try_lock())
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (!execution_lock.owns_lock()) {
    PRINT_ERROR(RED "[FF3D-STREAM]: reset barrier could not serialize local request execution; client remains closed\n" RESET);
    return false;
  }

  uint64_t reset_epoch = 0;
  queue_.disable();
  {
    std::lock_guard<std::mutex> queue_lock(queue_pump_mtx_);
    {
      std::lock_guard<std::mutex> lock(mtx_);
      submitted_.clear();
      requested_.clear();
      request_generations_.clear();
      request_session_epochs_.clear();
          recv_pc_.clear();
      recv_pc_has_confidence_.clear();
      recv_intensity_.clear();
      recv_depth_.clear();
      recv_terminal_success_.clear();
      recv_cam_.clear();
      awaited_reset_epoch_acknowledged_ = false;
      reset_epoch = next_reset_epoch_++;
      if (next_reset_epoch_ == 0 || next_reset_epoch_ > 0x7fffffffU)
        next_reset_epoch_ = 1;
      awaited_reset_epoch_ = static_cast<uint32_t>(reset_epoch);
    }
    queue_.clear();
  }
  queue_.enable();

  while (ros::ok() &&
         (reset_epoch_pub_.getNumSubscribers() == 0 || reset_epoch_ack_sub_.getNumPublishers() == 0) &&
         ros::WallTime::now() < deadline)
    pump_callback_queue(0.002);

  if (!ros::ok() || reset_epoch_pub_.getNumSubscribers() == 0 ||
      reset_epoch_ack_sub_.getNumPublishers() == 0) {
    PRINT_ERROR(RED "[FF3D-STREAM]: reset barrier epoch=%llu topics are not connected; client remains closed\n" RESET,
                static_cast<unsigned long long>(reset_epoch));
    return false;
  }

  std_msgs::UInt64 reset_message;
  reset_message.data = reset_epoch;
  reset_epoch_pub_.publish(reset_message);

  while (ros::ok() && ros::WallTime::now() < deadline) {
    pump_callback_queue(0.002);
    std::lock_guard<std::mutex> lock(mtx_);
    if (awaited_reset_epoch_ == reset_epoch && awaited_reset_epoch_acknowledged_) {
      active_session_epoch_ = static_cast<uint32_t>(reset_epoch);
      awaited_reset_epoch_ = 0;
      awaited_reset_epoch_acknowledged_ = false;
      model_resetting_ = false;
      PRINT_INFO(BLUE "[FF3D-STREAM]: reset barrier epoch=%llu acknowledged\n" RESET,
                 static_cast<unsigned long long>(reset_epoch));
      return true;
    }
  }

  PRINT_ERROR(RED "[FF3D-STREAM]: reset barrier epoch=%llu timed out after %.2fs; client remains closed\n" RESET,
              static_cast<unsigned long long>(reset_epoch), timeout_sec);
  return false;
}

bool FF3DStreamClient::adopt_model_session_epoch(uint32_t session_epoch) {
  if (!ros_ready_ || session_epoch == 0)
    return false;

  std::lock_guard<std::mutex> lifecycle_lock(async_lifecycle_mtx_);
  std::lock_guard<std::mutex> async_lock(async_mtx_);
  if (async_stopping_ || async_pending_ || async_running_ || async_completion_ready_)
    return false;

  std::lock_guard<std::mutex> lock(mtx_);
  submitted_.clear();
  requested_.clear();
  request_generations_.clear();
  request_session_epochs_.clear();
  recv_pc_.clear();
  recv_pc_has_confidence_.clear();
  recv_intensity_.clear();
  recv_depth_.clear();
  recv_terminal_success_.clear();
  recv_cam_.clear();
  active_session_epoch_ = session_epoch;
  awaited_reset_epoch_ = 0;
  awaited_reset_epoch_acknowledged_ = false;
  model_resetting_ = false;
  PRINT_INFO(BLUE "[FF3D-STREAM]: adopted initializer model session epoch=%u\n" RESET, session_epoch);
  return true;
}

bool FF3DStreamClient::begin_keyframe_request(double timestamp) {
  std::lock_guard<std::mutex> lock(mtx_);
  if (model_resetting_)
    return false;
  if (!submitted_.insert(timestamp).second)
    return false;
  requested_.insert(timestamp);
  request_generations_[timestamp] = next_request_generation_++;
  request_session_epochs_[timestamp] = active_session_epoch_;
  if (next_request_generation_ == 0)
    next_request_generation_ = 1;
  recv_pc_.erase(timestamp);
  recv_pc_has_confidence_.erase(timestamp);
  recv_intensity_.erase(timestamp);
  recv_depth_.erase(timestamp);
  recv_terminal_success_.erase(timestamp);
  recv_cam_.erase(timestamp);
  return true;
}

void FF3DStreamClient::clear_keyframe_request_locked(double timestamp) {
  // Caller must hold mtx_. Keep submitted_ as a session tombstone so abandonment never republishes.
  requested_.erase(timestamp);
  request_generations_.erase(timestamp);
  request_session_epochs_.erase(timestamp);
  recv_pc_.erase(timestamp);
  recv_pc_has_confidence_.erase(timestamp);
  recv_intensity_.erase(timestamp);
  recv_depth_.erase(timestamp);
  recv_terminal_success_.erase(timestamp);
  recv_cam_.erase(timestamp);
}

void FF3DStreamClient::abandon_keyframe(double timestamp) {
  // Cancel a matching async slot first. If the worker is already running, leave async_running_ true
  // until it has actually unwound so another submission cannot overlap it.
  {
    std::lock_guard<std::mutex> lock(async_mtx_);
    const bool matches_request = (async_pending_ || async_running_) && async_request_.timestamp == timestamp;
    const bool matches_completion = async_completion_ready_ && async_completion_.timestamp == timestamp;
    if (matches_request || matches_completion) {
      if (++async_generation_ == 0)
        ++async_generation_;
      if (matches_request)
        async_pending_ = false;
      if (matches_completion) {
        async_completion_ready_ = false;
        async_completion_ = KeyframeResult();
      }
    }
  }

  std::lock_guard<std::mutex> lock(mtx_);
  clear_keyframe_request_locked(timestamp);
}

bool FF3DStreamClient::request_keyframe_impl(double timestamp, double timeout_sec, bool need_depth, bool need_pointcloud, bool need_pose,
                                             KeyframeResult &out, uint64_t async_generation) {
  if (!ros_ready_)
    return false;

  const bool terminal_publisher_available = request_terminal_sub_.getNumPublishers() > 0;

  bool first_submission = false;
  uint64_t request_generation = 0;
  uint32_t request_session_epoch = 0;
  const auto prepare_request = [&]() {
    first_submission = begin_keyframe_request(timestamp);
    std::lock_guard<std::mutex> lock(mtx_);
    const auto generation_it = request_generations_.find(timestamp);
    if (generation_it == request_generations_.end()) {
      if (!first_submission && !model_resetting_)
        PRINT_WARNING(YELLOW "[FF3D-STREAM]: refusing to republish completed/abandoned keyframe %.6f\n" RESET, timestamp);
      return false;
    }
    const auto session_it = request_session_epochs_.find(timestamp);
    if (session_it == request_session_epochs_.end())
      return false;
    request_generation = generation_it->second;
    request_session_epoch = session_it->second;
    // Every request waits for the server terminal, which proves the server released its
    // capacity-one admission slot before the next command is published.
    if (first_submission && !terminal_publisher_available) {
      // Nothing has been published yet, so fully roll back registration and
      // permit a later retry after the mandatory terminal topic connects.
      submitted_.erase(timestamp);
      clear_keyframe_request_locked(timestamp);
      PRINT_WARNING(YELLOW "[FF3D-STREAM]: refusing request %.6f in session %u; "
                           "server terminal topic is not connected\n" RESET,
                    timestamp, request_session_epoch);
      return false;
    }
    if (first_submission) {
      std_msgs::Float64MultiArray req;
      // Internal VIStream protocol: data_offset carries the uint32 model session.
      req.layout.data_offset = request_session_epoch;
      req.data.push_back(timestamp);
      request_pub_.publish(req);
    }
    return true;
  };

  {
    // Hold async_mtx_ through first publication. reset/abandon can therefore only cancel before the
    // request is registered, or after its command has been published (and then suppress completion).
    std::lock_guard<std::mutex> async_lock(async_mtx_);
    if (async_stopping_ || !async_running_ || async_generation_ != async_generation ||
        async_request_.generation != async_generation)
      return false;
    if (!prepare_request())
      return false;
  }

  // Block-poll our private callback queue until all requested outputs arrive (or timeout)
  ros::WallTime start = ros::WallTime::now();
  bool ok = false;
  bool canceled = false;
  bool remote_terminal_failure = false;
  while (ros::ok()) {
    if (!async_request_current(async_generation)) {
      canceled = true;
      break;
    }

    pump_callback_queue(0.002);
    {
      std::lock_guard<std::mutex> lock(mtx_);
      const auto generation_it = request_generations_.find(timestamp);
      if (generation_it == request_generations_.end() || generation_it->second != request_generation) {
        canceled = true;
        break;
      }
      bool d_ok = !need_depth || recv_depth_.count(timestamp);
      bool p_ok = !need_pointcloud || recv_pc_.count(timestamp);
      bool c_ok = !need_pose || recv_cam_.count(timestamp);
      const auto terminal_it = recv_terminal_success_.find(timestamp);
      const bool terminal_received = terminal_it != recv_terminal_success_.end();
      const bool terminal_succeeded = terminal_received && terminal_it->second;
      if (terminal_received && !terminal_succeeded) {
        remote_terminal_failure = true;
        break;
      }
      if (d_ok && p_ok && c_ok && terminal_succeeded) {
        ok = true;
        break;
      }
    }
    if ((ros::WallTime::now() - start).toSec() > timeout_sec)
      break;
  }

  // Collect whatever arrived. A timeout keeps both the pending marker and partial data; the async
  // manager abandons a failed completion and never consumes these partial fields.
  {
    std::lock_guard<std::mutex> lock(mtx_);
    out = KeyframeResult();
    out.timestamp = timestamp;
    out.model_session_epoch = request_session_epoch;
    const auto generation_it = request_generations_.find(timestamp);
    const bool request_is_current = generation_it != request_generations_.end() && generation_it->second == request_generation;
    if (!request_is_current) {
      ok = false;
      canceled = true;
    } else {
      auto itd = recv_depth_.find(timestamp);
      if (itd != recv_depth_.end()) {
        out.has_depth = true;
        out.depth = itd->second;
      }
      auto itp = recv_pc_.find(timestamp);
      if (itp != recv_pc_.end()) {
        out.has_pointcloud = true;
        out.pointcloud = itp->second;
        auto itc = recv_pc_has_confidence_.find(timestamp);
        out.pointcloud_has_confidence = itc != recv_pc_has_confidence_.end() && itc->second;
      }
      auto iti = recv_intensity_.find(timestamp);
      if (iti != recv_intensity_.end())
        out.intensity = iti->second;
      auto itc = recv_cam_.find(timestamp);
      if (itc != recv_cam_.end()) {
        out.has_pose = true;
        out.quat = itc->second.quat;
        out.pos = itc->second.pos;
        out.intrinsic = itc->second.intrinsic;
      }
      if (ok || remote_terminal_failure)
        clear_keyframe_request_locked(timestamp);
    }
  }

  if (remote_terminal_failure) {
    PRINT_WARNING(YELLOW "[FF3D-STREAM]: keyframe %.6f reached a failed/incomplete server terminal\n" RESET,
                  timestamp);
  } else if (!ok && !canceled) {
    PRINT_WARNING(YELLOW "[FF3D-STREAM]: keyframe %.6f still pending after %.2fs (%s)\n" RESET, timestamp, timeout_sec,
                  first_submission ? "submitted once" : "poll only");
  }
  return ok;
}

bool FF3DStreamClient::submit_keyframe_async(double timestamp, double timeout_sec, bool need_depth, bool need_pointcloud,
                                             bool need_pose) {
  if (!ros_ready_)
    return false;
  if (request_terminal_sub_.getNumPublishers() == 0) {
    PRINT_WARNING(YELLOW "[FF3D-STREAM]: refusing async request %.6f; server terminal topic is not connected\n" RESET,
                  timestamp);
    return false;
  }

  std::lock_guard<std::mutex> lifecycle_lock(async_lifecycle_mtx_);
  std::lock_guard<std::mutex> lock(async_mtx_);
  if (async_stopping_ || async_pending_ || async_running_ || async_completion_ready_)
    return false;
  {
    std::lock_guard<std::mutex> request_lock(mtx_);
    if (model_resetting_ || active_session_epoch_ == 0 ||
        (submitted_.count(timestamp) != 0 && requested_.count(timestamp) == 0))
      return false;
  }

  if (!async_worker_.joinable()) {
    try {
      async_worker_ = std::thread(&FF3DStreamClient::async_worker_loop, this);
    } catch (const std::exception &error) {
      PRINT_ERROR(RED "[FF3D-STREAM]: failed to start async worker: %s\n" RESET, error.what());
      return false;
    }
  }

  if (++async_generation_ == 0)
    ++async_generation_;
  async_request_.timestamp = timestamp;
  async_request_.timeout_sec = timeout_sec;
  async_request_.need_depth = need_depth;
  async_request_.need_pointcloud = need_pointcloud;
  async_request_.need_pose = need_pose;
  async_request_.generation = async_generation_;
  async_pending_ = true;
  return true;
}

bool FF3DStreamClient::try_take_keyframe_result(KeyframeResult &out, bool &success) {
  std::lock_guard<std::mutex> lock(async_mtx_);
  if (!async_completion_ready_)
    return false;
  out = std::move(async_completion_);
  success = async_completion_success_;
  async_completion_ = KeyframeResult();
  async_completion_ready_ = false;
  async_completion_success_ = false;
  return true;
}

bool FF3DStreamClient::async_keyframe_busy() const {
  std::lock_guard<std::mutex> lock(async_mtx_);
  return async_pending_ || async_running_ || async_completion_ready_;
}

bool FF3DStreamClient::async_request_current(uint64_t generation) const {
  std::lock_guard<std::mutex> lock(async_mtx_);
  return !async_stopping_ && async_running_ && async_generation_ == generation && async_request_.generation == generation;
}

void FF3DStreamClient::pump_callback_queue(double timeout_sec) {
  std::lock_guard<std::mutex> queue_lock(queue_pump_mtx_);
  queue_.callAvailable(ros::WallDuration(timeout_sec));
}

void FF3DStreamClient::async_worker_loop() {
  while (true) {
    AsyncRequest request;
    {
      std::lock_guard<std::mutex> lock(async_mtx_);
      if (async_stopping_)
        return;
      if (async_pending_) {
        request = async_request_;
        async_pending_ = false;
        async_running_ = true;
      }
    }

    if (request.generation != 0) {
      KeyframeResult result;
      result.timestamp = request.timestamp;
      bool success = false;

      // A reset barrier may already own request execution. Wait cooperatively so
      // abandon/reset/stop can cancel this slot.
      std::unique_lock<std::mutex> execution_lock(request_execution_mtx_, std::defer_lock);
      while (!execution_lock.try_lock() && async_request_current(request.generation))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

      if (execution_lock.owns_lock() && async_request_current(request.generation)) {
        try {
          success = request_keyframe_impl(request.timestamp, request.timeout_sec, request.need_depth, request.need_pointcloud,
                                          request.need_pose, result, request.generation);
        } catch (const std::exception &error) {
          PRINT_ERROR(RED "[FF3D-STREAM]: async request %.6f failed: %s\n" RESET, request.timestamp, error.what());
        } catch (...) {
          PRINT_ERROR(RED "[FF3D-STREAM]: async request %.6f failed with an unknown exception\n" RESET, request.timestamp);
        }
      }
      result.timestamp = request.timestamp;

      {
        std::lock_guard<std::mutex> lock(async_mtx_);
        if (async_running_ && async_request_.generation == request.generation) {
          const bool publish_completion = !async_stopping_ && async_generation_ == request.generation;
          async_running_ = false;
          if (publish_completion) {
            async_completion_ = std::move(result);
            async_completion_success_ = success;
            async_completion_ready_ = true;
          }
        }
      }
      continue;
    }

    // Once async mode has been used, this worker owns idle pumping of the private queue. A try-lock
    // avoids competing with a reset barrier, which pumps the same queue.
    std::unique_lock<std::mutex> execution_lock(request_execution_mtx_, std::try_to_lock);
    if (!execution_lock.owns_lock()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    try {
      pump_callback_queue(0.002);
    } catch (const std::exception &error) {
      PRINT_ERROR(RED "[FF3D-STREAM]: async callback pump failed: %s\n" RESET, error.what());
    } catch (...) {
      PRINT_ERROR(RED "[FF3D-STREAM]: async callback pump failed with an unknown exception\n" RESET);
    }
    // Give a reset barrier waiting on request_execution_mtx_ an acquisition window.
    execution_lock.unlock();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

void FF3DStreamClient::stop_async() {
  std::lock_guard<std::mutex> lifecycle_lock(async_lifecycle_mtx_);
  double active_timestamp = -1.0;
  bool has_active_request = false;
  {
    std::lock_guard<std::mutex> lock(async_mtx_);
    if (!async_stopping_) {
      async_stopping_ = true;
      if (++async_generation_ == 0)
        ++async_generation_;
    }
    has_active_request = async_pending_ || async_running_;
    if (has_active_request)
      active_timestamp = async_request_.timestamp;
    async_pending_ = false;
    async_completion_ready_ = false;
    async_completion_success_ = false;
    async_completion_ = KeyframeResult();
  }

  if (has_active_request) {
    std::lock_guard<std::mutex> lock(mtx_);
    clear_keyframe_request_locked(active_timestamp);
  }

  if (async_worker_.joinable()) {
    if (async_worker_.get_id() == std::this_thread::get_id()) {
      PRINT_ERROR(RED "[FF3D-STREAM]: stop_async cannot join its own worker thread\n" RESET);
      return;
    }
    async_worker_.join();
  }
}

//==================================================================================================
// Subscriber callbacks (parsing mirrors FF3DInitializer's proven format handling)
//==================================================================================================
void FF3DStreamClient::pointcloudCallback(const sensor_msgs::PointCloud2ConstPtr &msg) {
  if (!msg || msg->height == 0 || msg->width == 0)
    return;
  if (msg->width != static_cast<uint32_t>(pointcloud_size_.width) || msg->height != static_cast<uint32_t>(pointcloud_size_.height)) {
    PRINT_WARNING(YELLOW "[FF3D-STREAM]: dropping point cloud with grid %ux%u; expected %dx%d\n" RESET, msg->width, msg->height,
                  pointcloud_size_.width, pointcloud_size_.height);
    return;
  }
  double ts_in = msg->header.stamp.toSec();
  double matched;
  uint64_t request_generation = 0;
  uint32_t request_session_epoch = 0;
  uint32_t message_session_epoch = 0;
  if (!ov_core::parse_ff3d_model_session_frame_id(msg->header.frame_id, message_session_epoch))
    return;
  {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!match_requested(ts_in, matched, request_generation, request_session_epoch) ||
        message_session_epoch != request_session_epoch)
      return;
  }

  bool has_confidence = false, has_intensity = false;
  for (const auto &field : msg->fields) {
    if (field.name == "confidence")
      has_confidence = true;
    else if (field.name == "intensity")
      has_intensity = true;
  }

  sensor_msgs::PointCloud2ConstIterator<float> iter_x(*msg, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(*msg, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(*msg, "z");
  cv::Mat organized(msg->height, msg->width, CV_32FC4);
  cv::Mat intensity_mat;
  if (has_intensity)
    intensity_mat = cv::Mat(msg->height, msg->width, CV_8UC1);

  if (has_confidence) {
    sensor_msgs::PointCloud2ConstIterator<float> iter_conf(*msg, "confidence");
    if (has_intensity) {
      sensor_msgs::PointCloud2ConstIterator<uint8_t> iter_int(*msg, "intensity");
      for (uint32_t v = 0; v < msg->height; ++v)
        for (uint32_t u = 0; u < msg->width; ++u, ++iter_x, ++iter_y, ++iter_z, ++iter_conf, ++iter_int) {
          organized.at<cv::Vec4f>(v, u) = cv::Vec4f(*iter_x, *iter_y, *iter_z, *iter_conf);
          intensity_mat.at<uint8_t>(v, u) = *iter_int;
        }
    } else {
      for (uint32_t v = 0; v < msg->height; ++v)
        for (uint32_t u = 0; u < msg->width; ++u, ++iter_x, ++iter_y, ++iter_z, ++iter_conf)
          organized.at<cv::Vec4f>(v, u) = cv::Vec4f(*iter_x, *iter_y, *iter_z, *iter_conf);
    }
  } else {
    for (uint32_t v = 0; v < msg->height; ++v)
      for (uint32_t u = 0; u < msg->width; ++u, ++iter_x, ++iter_y, ++iter_z)
        organized.at<cv::Vec4f>(v, u) = cv::Vec4f(*iter_x, *iter_y, *iter_z, 1.0f);
  }

  std::lock_guard<std::mutex> lock(mtx_);
  const auto generation_it = request_generations_.find(matched);
  const auto session_it = request_session_epochs_.find(matched);
  if (generation_it == request_generations_.end() || generation_it->second != request_generation ||
      session_it == request_session_epochs_.end() || session_it->second != request_session_epoch)
    return;
  recv_pc_[matched] = organized;
  recv_pc_has_confidence_[matched] = has_confidence;
  if (has_intensity)
    recv_intensity_[matched] = intensity_mat;
}

void FF3DStreamClient::cameraCallback(const std_msgs::Float64MultiArrayConstPtr &msg) {
  if (!msg)
    return;
  const size_t frame_size = 17; // [ts, R(9), t(3), fx, fy, cx, cy]
  if (msg->data.size() % frame_size != 0)
    return;
  size_t num_frames = msg->data.size() / frame_size;
  const uint32_t message_session_epoch = msg->layout.data_offset;

  std::lock_guard<std::mutex> lck(mtx_);
  for (size_t i = 0; i < num_frames; i++) {
    size_t off = i * frame_size;
    double ts_in = msg->data[off + 0];
    double matched;
    uint64_t request_generation = 0;
    uint32_t request_session_epoch = 0;
    if (!match_requested(ts_in, matched, request_generation, request_session_epoch) ||
        message_session_epoch != request_session_epoch)
      continue;

    Eigen::Matrix3d R;
    R << msg->data[off + 1], msg->data[off + 2], msg->data[off + 3], msg->data[off + 4], msg->data[off + 5], msg->data[off + 6],
        msg->data[off + 7], msg->data[off + 8], msg->data[off + 9];
    Eigen::Vector3d t(msg->data[off + 10], msg->data[off + 11], msg->data[off + 12]);
    Eigen::Vector4d intrinsic(msg->data[off + 13], msg->data[off + 14], msg->data[off + 15], msg->data[off + 16]);

    // FF3D world-to-camera [R|t] -> camera-in-world: q = R_C0toCi (JPL), p_CiinC0 = -R^T t
    CamData cd;
    cd.quat = ov_core::rot_2_quat(R);
    cd.pos = -R.transpose() * t;
    cd.intrinsic = intrinsic;
    recv_cam_[matched] = cd;
  }
}

void FF3DStreamClient::depthCallback(const sensor_msgs::ImageConstPtr &msg) {
  if (!msg || msg->encoding != "32FC2")
    return;
  double ts_in = msg->header.stamp.toSec();
  double matched;
  cv::Mat depth_with_conf(msg->height, msg->width, CV_32FC2, const_cast<uint8_t *>(msg->data.data()));
  std::lock_guard<std::mutex> lck(mtx_);
  uint64_t request_generation = 0;
  uint32_t request_session_epoch = 0;
  uint32_t message_session_epoch = 0;
  if (!ov_core::parse_ff3d_model_session_frame_id(msg->header.frame_id, message_session_epoch))
    return;
  if (!match_requested(ts_in, matched, request_generation, request_session_epoch) ||
      message_session_epoch != request_session_epoch)
    return;
  recv_depth_[matched] = depth_with_conf.clone();
}

void FF3DStreamClient::requestTerminalCallback(const std_msgs::Float64MultiArrayConstPtr &msg) {
  if (!msg || msg->data.empty() || msg->data.size() % 2 != 0)
    return;
  const uint32_t message_session_epoch = msg->layout.data_offset;

  std::lock_guard<std::mutex> lock(mtx_);
  for (size_t index = 0; index < msg->data.size(); index += 2) {
    const double timestamp = msg->data[index];
    const double status = msg->data[index + 1];
    if (!std::isfinite(timestamp) || !std::isfinite(status) || (status != 0.0 && status != 1.0))
      continue;
    double matched = -1.0;
    uint64_t request_generation = 0;
    uint32_t request_session_epoch = 0;
    if (!match_requested(timestamp, matched, request_generation, request_session_epoch) ||
        message_session_epoch != request_session_epoch)
      continue;
    recv_terminal_success_[matched] = status == 1.0;
  }
}

void FF3DStreamClient::resetEpochAckCallback(const std_msgs::UInt64ConstPtr &msg) {
  if (!msg || msg->data == 0 || msg->data > 0xffffffffULL)
    return;
  std::lock_guard<std::mutex> lock(mtx_);
  if (awaited_reset_epoch_ != 0 && msg->data == awaited_reset_epoch_)
    awaited_reset_epoch_acknowledged_ = true;
}
