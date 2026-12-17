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

#ifndef OV_MSCKF_VIOMANAGER_H
#define OV_MSCKF_VIOMANAGER_H

#include <Eigen/StdVector>
#include <algorithm>
#include <atomic>
#include <boost/filesystem.hpp>
#include <chrono>
#include <cstdint>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "VioManagerOptions.h"
#include "update/OptimizerStateView.h"
#include "update/StreamModelChunkFrame.h"
#include "update/StreamPoseDepthScale.h"
#include "update/StreamModelInferenceScheduler.h"
#include "update/StreamVinsKeyframeSelector.h"

namespace ov_core {
struct ImuData;
struct CameraData;
class TrackBase;
class FeatureDatabase;
} // namespace ov_core
namespace ov_init {
class InertialInitializer;
struct InitializationResult;
} // namespace ov_init

namespace ov_msckf {

class State;
class UpdaterOptimize;
class FF3DStreamClient;
struct FF3DStreamKeyframeResult;
class Propagator;

/**
 * @brief Core class that manages the entire system
 *
 * This class contains the state, the front end, the initializer, and the sliding-window optimizer.
 * We feed in measurements into this class and send them to their respective algorithms.
 * If we have measurements to propagate or update with, this class will call on our state to do that.
 */
class VioManager {

public:
  /**
   * @brief Default constructor, will load all configuration variables
   * @param params_ Parameters loaded from either ROS or CMDLINE
   */
  VioManager(VioManagerOptions &params_);

  ~VioManager();

  /**
   * @brief Feed function for inertial data
   * @param message Contains our timestamp and inertial information
   */
  void feed_measurement_imu(const ov_core::ImuData &message);

  /**
   * @brief Feed function for camera measurements
   * @param message Contains our timestamp, images, and camera ids
   */
  void feed_measurement_camera(const ov_core::CameraData &message) { track_image_and_update(message); }

  /// If we are initialized or not
  bool initialized() { return is_initialized_vio && timelastupdate != -1; }

  /// Query whether a reset event is pending (does not clear the flag)
  bool has_reset_pending() const { return did_reset_for_serial; }

  /// Consume the reset event: returns true and clears the flag if a reset occurred
  bool consume_reset_event() {
    bool val = did_reset_for_serial;
    did_reset_for_serial = false;
    return val;
  }

  /// Accessor for current system parameters
  VioManagerOptions get_params() { return params; }

  /// Accessor to get the current state
  std::shared_ptr<State> get_state() {
    std::lock_guard<std::mutex> lock(optimizer_updater_mtx_);
    return state;
  }

  /// Accessor to get the current propagator
  std::shared_ptr<Propagator> get_propagator() { return propagator; }

  /// Immutable optimizer-owned fixed-lag state for history readers and visualization.
  std::shared_ptr<const OptimizerStateView> get_optimizer_state_view() const;

  struct OutputSnapshot {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    std::shared_ptr<State> state;
    std::shared_ptr<const OptimizerStateView> optimizer_view;
    OptimizerStateView::FrameVector initialization_frames;
    OptimizerFrameState current;
    double model_to_metric = 1.0;
    bool model_to_metric_valid = false;
    bool valid = false;
  };

  /// Atomically snapshot the raw estimator owner and optimizer-owned output means.
  OutputSnapshot get_output_snapshot() const;

  /// Drain the Pose-derived Depth scale records produced since the previous call (publication side).
  std::vector<StreamPoseDepthScaleRecord> take_pose_depth_scale_records();

  /// Drain the Depth scale state records produced since the previous call (publication side).
  std::vector<StreamDepthScaleRecord> take_depth_scale_records();

  struct OutputPropagationSnapshot {
    std::shared_ptr<State> state;
  };

  /// Lightweight state snapshot for high-rate IMU propagation.
  OutputPropagationSnapshot get_output_propagation_snapshot() const;

  /// Set the initialization log stream that receives the "# Est Traj" marker.
  void set_initialization_logstreams(std::ofstream *of_est);

  /// Get a nice visualization image of what tracks we have
  cv::Mat get_historical_viz_image();

  /// Returns 3d features used in the last update in global frame
  std::vector<Eigen::Vector3d> get_good_features_MSCKF();

  /// Callback for processed camera images (after undistortion and downsampling)
  void set_processed_camera_callback(std::function<void(const ov_core::CameraData&)> callback) {
    processed_camera_callback = callback;
  }

protected:
  /**
   * @brief Given a new set of camera images, this will track them.
   *
   * If we are having stereo tracking, we should call stereo tracking functions.
   * Otherwise we will try to track on each of the images passed.
   *
   * @param message Contains our timestamp, images, and camera ids
   */
  void track_image_and_update(const ov_core::CameraData &message);

  /// Run one VINS-style optimizer slot: propagate the mean, append the state, solve, and slide.
  void do_optimizer_propagate_update(const ov_core::CameraData &message);

  /**
   * @brief This function will try to initialize the state.
   *
   * This should call on our initializer and try to init the state.
   * In the future we should call the structure-from-motion code from here.
   * This function could also be repurposed to re-initialize the system after failure.
   *
   * @param message Contains our timestamp, images, and camera ids
   * @return True if we have successfully initialized
   */
  bool try_to_initialize(const ov_core::CameraData &message);

  /// Reset the entire estimator and re-enter initialization
  void reset_system(double timestamp);

  /// Invalidate detached optimizer-initialization workers without reusing a boolean completion flag.
  void advance_initialization_epoch();

  /// Atomically install and validate a detached optimizer initialization result on the camera thread.
  bool commit_optimizer_initialization_result(const ov_init::InitializationResult &result, const ov_core::CameraData &message,
                                               std::string *diagnostic);

  /// Construct one fully configured optimizer instance for both the live session and detached candidates.
  std::shared_ptr<UpdaterOptimize> make_configured_optimizer_updater(bool detached_candidate = false);

  /// Manager parameters
  VioManagerOptions params;

  /// Our master state object :D
  std::shared_ptr<State> state;

  /// Propagator of our state
  std::shared_ptr<Propagator> propagator;

  /// Our sparse KLT feature tracker
  std::shared_ptr<ov_core::TrackBase> trackFEATS;

  /// Virtual-pinhole observations used by FF3D initialization, keyed by the raw tracker's feature IDs.
  std::shared_ptr<ov_core::FeatureDatabase> optimizer_init_feature_database_;

  /// State initializer
  std::shared_ptr<ov_init::InertialInitializer> initializer;

  /// Boolean if we are initialized or not
  bool is_initialized_vio = false;

  /// Sliding-window optimization backend; owns its full fixed-lag window.
  std::shared_ptr<UpdaterOptimize> updaterOPTIMIZE;
  mutable std::mutex optimizer_updater_mtx_;
  /// Full accepted initialization solution retained for the first canonical output publication.
  OptimizerStateView::FrameVector vistream_initialization_output_frames_;

  /// Streaming 3D-inference client for the model observations (created with the optimization backend).
  std::shared_ptr<FF3DStreamClient> ff3d_stream_;
  /// True once the point-cloud anchor, scale, and intrinsics of the model session are installed.
  bool pointcloud_context_installed_ = false;
  /// Delayed VINS-Mono decision state for the 10 Hz optimization graph.
  std::shared_ptr<StreamVinsKeyframeSelector> stream_keyframe_selector_;
  /// Sensor-time gate applied only after a Stream keyframe is confirmed retained.
  std::shared_ptr<StreamModelInferenceScheduler> stream_model_inference_scheduler_;
  StreamVinsCandidateCadence stream_candidate_cadence_;
  double previous_stream_candidate_time_ = -1.0;
  std::set<double> stream_requested_model_times_;
  struct StreamAsyncModelRequest {
    double timestamp = -1.0;
    uint64_t source_sequence = 0;
    StreamVinsKeyframeSelector::FeatureMap feature_snapshot;
    std::chrono::steady_clock::time_point submitted_at;
    bool freshness_expired_reported = false;
    bool valid = false;

    void clear() {
      timestamp = -1.0;
      source_sequence = 0;
      feature_snapshot.clear();
      submitted_at = std::chrono::steady_clock::time_point();
      freshness_expired_reported = false;
      valid = false;
    }
  };
  /// Monotonic optimizer-camera sequence. The newest initialization frame is sequence zero.
  uint64_t stream_optimizer_sequence_ = 0;
  uint64_t previous_stream_candidate_sequence_ = 0;
  StreamAsyncModelRequest stream_async_active_request_;
  StreamAsyncModelRequest stream_async_pending_request_;
  uint64_t stream_async_submitted_count_ = 0;
  uint64_t stream_async_completed_count_ = 0;
  uint64_t stream_async_applied_count_ = 0;
  uint64_t stream_async_klt_only_count_ = 0;
  uint64_t stream_async_dropped_count_ = 0;
  uint64_t stream_async_pending_replaced_count_ = 0;
  /// Model frame of the session: the initialization anchor that model points and poses are expressed in.
  StreamModelChunkFrame stream_model_chunk_frame_;
  /// Reconstruction-only Pose-derived Depth scale. The manager thread advances it; the publisher drains records.
  StreamPoseDepthScale pose_depth_scale_;
  std::mutex pose_depth_scale_records_mtx_;
  std::vector<StreamPoseDepthScaleRecord> pose_depth_scale_records_;
  /// Depth scale states of the inference frames in the window, one record per state and update (manager thread).
  std::mutex depth_scale_records_mtx_;
  std::vector<StreamDepthScaleRecord> depth_scale_records_;
  void record_depth_scales(const std::shared_ptr<const OptimizerStateView> &view);

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
  enum class PointcloudApplyOutcome { APPLIED, KLT_ONLY, FAILED };

  /// Apply an already-complete model result on the camera/optimizer thread.
  PointcloudApplyOutcome apply_pointcloud_observation(const StreamAsyncModelRequest &request,
                                                      const FF3DStreamKeyframeResult &result);

  /// Advance the reconstruction-only Pose-derived Depth scale with one model result that carries a pose.
  void record_pose_depth_scale(double timestamp, const FF3DStreamKeyframeResult &result);

  /// Latest-wins admission for the one unsent asynchronous request slot.
  void offer_async_pointcloud_request(StreamAsyncModelRequest request);

  /// Drain one completion, dispatch one pending request, and inject only a fresh active-frame result.
  void advance_async_pointcloud_pipeline(double current_timestamp, uint64_t current_sequence,
                                         double marginalization_target,
                                         const std::shared_ptr<const OptimizerStateView> &solve_view);

  /// Retire an unsent request; an active request is drained rather than replaced mid-GPU call.
  void retire_async_pointcloud_request(double timestamp);
#endif

  /// Clear manager-owned async metadata and counters for a new model/estimator session.
  void clear_async_pointcloud_requests();

  /// Build a value-only request, including the source-frame feature snapshot used for depth sampling.
  StreamAsyncModelRequest make_async_pointcloud_request(double timestamp, uint64_t source_sequence) const;

  /// Read-only preview of whether a camera timestamp is the next optimizer-candidate frame.
  bool stream_candidate_due(double timestamp) const;

  /// Keep full-rate KLT tracking but admit optimization graph states at the configured frequency.
  bool admit_stream_candidate(double timestamp);

  /// Snapshot normalized cam0 KLT coordinates for the delayed keyframe decision.
  StreamVinsKeyframeSelector::FeatureMap stream_feature_snapshot(double timestamp) const;

  /// Project the raw tracker's latest normalized observations into the initializer camera domain.
  void mirror_optimizer_initialization_features(double timestamp);

  /// Features per camera the raw tracker extracts before initialization (see init_max_features_in_model_view).
  int initialization_tracker_features() const;

  /// Guards the camera metadata queued while the detached initializer runs
  std::mutex camera_queue_init_mtx;

  struct OptimizerInitializationCandidate {
    uint64_t epoch = 0;
    double timestamp = -1.0;
    std::vector<int> sensor_ids;
  };
  /// Value-only camera metadata accumulated while a detached optimizer initializer is running.
  std::vector<OptimizerInitializationCandidate> optimizer_initialization_candidates_;

  // Per-frame timing (debug log only)
  boost::posix_time::ptime rT1, rT2, rT3, rT4, rT5, rT6, rT7;

  /// Callback for processed camera images (after undistortion and downsampling)
  std::function<void(const ov_core::CameraData&)> processed_camera_callback;

  // Track how much distance we have traveled
  double timelastupdate = -1;
  double distance = 0;

  // Startup time of the filter
  double startup_time = -1;

  // Last timestamp we triggered a system reset

  struct OptimizerInitializationCompletion {
    uint64_t epoch = 0;
    bool success = false;
    std::shared_ptr<const ov_init::InitializationResult> result;
    std::string diagnostic;
    double elapsed_seconds = 0.0;
  };

  struct OptimizerInitializationAsyncState {
    std::atomic<uint64_t> epoch{1};
    std::atomic<uint64_t> running_epoch{0};
    std::atomic<uint64_t> imu_retention_epoch{0};
    std::mutex completion_mutex;
    std::shared_ptr<const OptimizerInitializationCompletion> completion;
  };

  /// Shared independently of VioManager lifetime so detached workers never dereference `this`.
  std::shared_ptr<OptimizerInitializationAsyncState> optimizer_initialization_async_ =
      std::make_shared<OptimizerInitializationAsyncState>();

  // Reset flags for the display overlay and the serial runner
  bool did_reset = false;
  bool did_reset_for_serial = false;

  // Good features that where used in the last update (used in visualization)
  std::vector<Eigen::Vector3d> good_features_MSCKF;

  // Initialization log stream (saved to restore after reset)
  std::ofstream *init_of_state_est = nullptr;
};

} // namespace ov_msckf

#endif // OV_MSCKF_VIOMANAGER_H
