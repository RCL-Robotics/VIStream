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

#ifndef OV_MSCKF_FF3D_STREAM_CLIENT_H
#define OV_MSCKF_FF3D_STREAM_CLIENT_H

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <Eigen/Eigen>
#include <opencv2/core.hpp>

#include <ros/callback_queue.h>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/UInt64.h>

#include "utils/ff3d_topics.h"

namespace ov_msckf {

/// One keyframe's returned 3D data (whatever the model produced), keyed by the matched timestamp.
/// Kept at namespace scope so non-ROS manager declarations can forward-declare the result type.
struct FF3DStreamKeyframeResult {
  double timestamp = -1;
  uint32_t model_session_epoch = 0;
  bool has_depth = false;
  cv::Mat depth; ///< CV_32FC2 [depth, confidence]
  bool has_pointcloud = false;
  cv::Mat pointcloud; ///< CV_32FC4 [x, y, z, confidence]
  bool pointcloud_has_confidence = false;
  cv::Mat intensity; ///< CV_8UC1 (empty if not provided)
  bool has_pose = false;
  Eigen::Vector4d quat = Eigen::Vector4d(0, 0, 0, 1); ///< JPL [qx,qy,qz,qw], R_C0toCi
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();       ///< p_CiinC0
  Eigen::Vector4d intrinsic = Eigen::Vector4d::Zero(); ///< [fx, fy, cx, cy]
};

/**
 * @brief Streaming request/response client to the external 3D-inference node (HorizonStream).
 *
 * Reuses the proven `/ff3d/` ROS protocol that FF3DInitializer uses during initialization.
 * The successful FF3D initialization request owns HorizonStream warm-up and establishes the persistent
 * model session. Afterwards this client submits one C++-selected timestamp at a time.
 *
 * Protocol (model-agnostic; topic names defined in ov_core/src/utils/ff3d_topics.h):
 *   publish  /ff3d/request_timestamps  (Float64MultiArray: list of timestamps)
 *   publish  /ff3d/reset_epoch         (UInt64: reset and acknowledge only after GPU work drains)
 *   receive  /ff3d/reset_ack_epoch     (UInt64: completed reset epoch)
 *   receive  /ff3d/pointcloud          (PointCloud2: CV_32FC4 [x,y,z,conf] + optional intensity)
 *   receive  /ff3d/depth               (Image 32FC2: [depth, confidence])
 *   receive  /ff3d/poses               (Float64MultiArray: 17 doubles/frame [ts,R9,t3,fx,fy,cx,cy])
 *   receive  /ff3d/request_terminal    (Float64MultiArray: [timestamp, success] pairs)
 *
 * Requests/poses/terminals carry the model session in MultiArray data_offset. PointCloud2/Image
 * carry it in the internal frame_id tag `cam<index>;session=<uint32>` because rospy owns Header.seq.
 * A plain `cam<index>` remains accepted only as legacy session zero.
 *
 * The image stream itself is NOT forwarded by C++ — the Python node subscribes to the camera topic
 * directly and buffers frames; we only send timestamps and receive 3D results (matched by timestamp).
 *
 * Threading: a DEDICATED ros::CallbackQueue is used so the capacity-one worker operates independently
 * of the global spinner. Only timestamps present in the
 * pending request set are buffered; everything else is dropped to avoid unbounded growth during a
 * long run. The worker performs transport only; graph mutation stays on the manager thread.
 */
class FF3DStreamClient {

public:
  using KeyframeResult = FF3DStreamKeyframeResult;

  explicit FF3DStreamClient(const cv::Size &pointcloud_size);
  ~FF3DStreamClient();

  FF3DStreamClient(const FF3DStreamClient &) = delete;
  FF3DStreamClient &operator=(const FF3DStreamClient &) = delete;

  /// True if ROS is initialized and the pub/sub were created
  bool ready() const { return ros_ready_; }

  /// Cancel local async work, request an epoch-tagged remote reset, and wait until the server confirms
  /// that any active GPU call has drained and model state is clear. On timeout, the client remains
  /// fail-closed (`model_resetting_` stays true) and rejects later requests.
  bool reset_model_barrier(double timeout_sec);

  /// Continue the acknowledged model session created by the initializer without resetting its
  /// stateful warmup cache. The runtime client echoes this epoch on every request and accepts only
  /// outputs tagged with the same session.
  bool adopt_model_session_epoch(uint32_t session_epoch);

  /// Submit one non-blocking request to the lazily-created worker. The worker publishes the timestamp once,
  /// then waits until the requested output(s) and the server's tagged terminal arrive; the terminal proves
  /// the server released its capacity-one admission slot. There is deliberately no internal
  /// queue: submission fails while a request is pending/running or a completion has not been taken.
  /// A finite timeout is a transport watchdog; timeout completions are failures and partial payloads
  /// must not be injected into the optimizer.
  bool submit_keyframe_async(double timestamp, double timeout_sec, bool need_depth, bool need_pointcloud, bool need_pose);

  /// Atomically take the worker's single completion. Each completion can be taken exactly once.
  /// `success` is true when all requested outputs and a successful terminal arrived; `out` may contain partial data
  /// when it is false and always retains the originally submitted timestamp.
  bool try_take_keyframe_result(KeyframeResult &out, bool &success);

  /// True while the capacity-one async slot is pending, running, or holding an untaken completion.
  bool async_keyframe_busy() const;

  /// Permanently stop accepting async work, cancel any active request, and join the worker. Idempotent.
  void stop_async();

  /// Forget a timed-out or discarded request. A late result is ignored, but the timestamp is never republished.
  /// Also generation-cancels an async request/completion for the same timestamp.
  void abandon_keyframe(double timestamp);

protected:
  void pointcloudCallback(const sensor_msgs::PointCloud2ConstPtr &msg);
  void cameraCallback(const std_msgs::Float64MultiArrayConstPtr &msg);
  void depthCallback(const sensor_msgs::ImageConstPtr &msg);
  void requestTerminalCallback(const std_msgs::Float64MultiArrayConstPtr &msg);
  void resetEpochAckCallback(const std_msgs::UInt64ConstPtr &msg);

  /// Snap a received timestamp to a pending request (1us tolerance); returns false if not awaited.
  bool match_requested(double ts_in, double &matched) const;

  /// Match and capture the request generation so a slow callback cannot write after reset/abandon.
  bool match_requested(double ts_in, double &matched, uint64_t &generation, uint32_t &session_epoch) const;

  /// Register a request and clear stale buffers. Returns true only for the first submission.
  bool begin_keyframe_request(double timestamp);

  /// Shared implementation; a non-zero async generation makes the wait cooperatively cancellable.
  bool request_keyframe_impl(double timestamp, double timeout_sec, bool need_depth, bool need_pointcloud, bool need_pose,
                             KeyframeResult &out, uint64_t async_generation);

  bool async_request_current(uint64_t generation) const;
  void async_worker_loop();
  void pump_callback_queue(double timeout_sec);
  void clear_keyframe_request_locked(double timestamp);

  std::shared_ptr<ros::NodeHandle> nh_;
  ros::CallbackQueue queue_; ///< dedicated queue so blocking waits don't fight the global spinner
  ros::Publisher request_pub_, reset_epoch_pub_;
  ros::Subscriber pc_sub_, cam_sub_, depth_sub_, request_terminal_sub_, reset_epoch_ack_sub_;
  bool ros_ready_ = false;

  mutable std::mutex mtx_;
  std::unordered_set<double> submitted_; ///< session tombstones: a timestamp is published at most once
  std::unordered_set<double> requested_; ///< timestamps we are currently awaiting (1us match)
  std::map<double, uint64_t> request_generations_; ///< protects cache writes across abandon/reset/reuse
  std::map<double, uint32_t> request_session_epochs_; ///< rejects cross-topic outputs from old model sessions
  uint64_t next_request_generation_ = 1;
  uint32_t next_reset_epoch_ = 1; ///< constructor seeds the runtime-owned [1, 0x7fffffff] range
  uint32_t active_session_epoch_ = 0;
  uint32_t awaited_reset_epoch_ = 0;
  bool awaited_reset_epoch_acknowledged_ = false;
  bool model_resetting_ = false;
  std::map<double, cv::Mat> recv_pc_;
  std::map<double, bool> recv_pc_has_confidence_;
  std::map<double, cv::Mat> recv_intensity_;
  std::map<double, cv::Mat> recv_depth_;
  std::map<double, bool> recv_terminal_success_;
  struct CamData {
    Eigen::Vector4d quat;
    Eigen::Vector3d pos;
    Eigen::Vector4d intrinsic;
  };
  std::map<double, CamData> recv_cam_;

  struct AsyncRequest {
    double timestamp = -1.0;
    double timeout_sec = 0.0;
    bool need_depth = false;
    bool need_pointcloud = false;
    bool need_pose = false;
    uint64_t generation = 0;
  };

  mutable std::mutex async_mtx_;
  std::mutex async_lifecycle_mtx_; ///< serializes thread construction/join
  std::thread async_worker_;
  bool async_stopping_ = false;
  bool async_pending_ = false;
  bool async_running_ = false;
  bool async_completion_ready_ = false;
  bool async_completion_success_ = false;
  uint64_t async_generation_ = 0;
  AsyncRequest async_request_;
  KeyframeResult async_completion_;

  std::mutex request_execution_mtx_; ///< serializes worker request execution and reset barriers
  std::mutex queue_pump_mtx_;        ///< serializes private CallbackQueue pumping and reset barriers

  cv::Size pointcloud_size_;

  const std::string request_topic_ = ov_core::ff3d_topics::kRequestTimestamps;
  const std::string reset_epoch_topic_ = ov_core::ff3d_topics::kResetEpoch;
  const std::string reset_epoch_ack_topic_ = ov_core::ff3d_topics::kResetAckEpoch;
  const std::string pc_topic_ = ov_core::ff3d_topics::kPointcloud;
  const std::string pose_topic_ = ov_core::ff3d_topics::kPoses;
  const std::string depth_topic_ = ov_core::ff3d_topics::kDepth;
  const std::string request_terminal_topic_ = ov_core::ff3d_topics::kRequestTerminal;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FF3D_STREAM_CLIENT_H
