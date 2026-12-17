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

#ifndef OV_MSCKF_UPDATER_OPTIMIZE_H
#define OV_MSCKF_UPDATER_OPTIMIZE_H

#include <Eigen/Eigen>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "utils/quat_ops.h"
#include "utils/pointcloud_sim3.h"
#include "utils/sensor_data.h"

#include "MarginInfo.h"
#include "OptimizerStateView.h"
#include "StreamRelativeTranslationBuffer.h"
#include "StreamDepthScaleTypes.h"
#include "StreamVinsKeyframeSelector.h"
#include "UpdaterOptions.h"

namespace ov_core {
class CpiV1;
class Feature;
} // namespace ov_core

namespace ov_init {
struct InitializationResult;
} // namespace ov_init

namespace ov_msckf {

class State;

/**
 * @brief Optimization-based sliding-window fixed-lag smoother, the estimator's update backend.
 *
 * The optimizer structure is ported from VINS-Mono; the IMU, reprojection, and prior factors are OpenVINS' own:
 *   - ov_init::Factor_ImuCPIv1        (IMU continuous-preintegration constraint between clones)
 *   - Factor_ImageReprojAnchoredInverseDepth (raw-pixel reprojection of an anchored inverse-depth landmark)
 *   - ov_init::Factor_GenericPrior     (marginalization prior, emitted by MarginInfo)
 *   - ov_init::State_JPLQuatLocal      (JPL quaternion local parameterization)
 *
 * State propagation reuses OpenVINS types, while the actual estimator is a VINS-Mono-style sliding
 * factor graph. The optimization backend writes state means only. This class keeps a PERSISTENT 15-local-DOF
 * parameter block per graph state and a persistent marginalization prior (MarginInfo). Each update:
 *   1. sync persistent blocks against the live clone window (alloc new, free vanished, seed);
 *   2. triangulate features for initial guesses;
 *   3. solve a Ceres problem = [prior] + [IMU factors] + [visual factors];
 *   4. write the optimized window means back into State;
 *   5. apply the delayed keyframe decision: either Schur-complement the oldest state and all factors
 *      touching it, or remove the second-newest state from the existing prior only.
 *
 * Features use optimizer-owned persistent blocks in host-anchored scalar inverse depth. MARGIN_OLD
 * eliminates the landmark from the prior, but the optimized value remains the initial value of the same
 * logical track after the window slides. A removed host is reanchored to the earliest surviving
 * observation for either slide policy. FeatureDatabase owns
 * measurements; this class owns landmark values, anchors, and generations.
 */
class UpdaterOptimize {

public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  UpdaterOptimize(UpdaterOptions &options, double gravity_mag, double sigma_w, double sigma_wb, double sigma_a, double sigma_ab);

  ~UpdaterOptimize();

  struct ImuBufferSnapshot {
    std::vector<ov_core::ImuData> samples;
  };

  struct PointcloudContextSnapshot {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    double anchor_timestamp = -1.0;
    bool anchor_set = false;
    Eigen::Matrix3d R_GtoI0 = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_I0inG = Eigen::Vector3d::Zero();
    ov_core::PointcloudModelAnchor model_anchor;
    bool scale_initialized = false;
    double metric_scale = 1.0;
    bool intrinsics_set = false;
    Eigen::Matrix<double, 8, 1> intrinsics = Eigen::Matrix<double, 8, 1>::Zero();
    bool fisheye = false;
  };

  /// Store an incoming IMU reading (own buffer, used to build preintegration factors)
  void feed_imu(const ov_core::ImuData &message, double oldest_time = -1);

  /// Return a deep, non-draining value snapshot of the persistent IMU buffer.
  ImuBufferSnapshot imu_buffer_snapshot() const;

  /// Load an IMU value snapshot into a detached, otherwise-empty optimizer candidate.
  bool load_imu_buffer_snapshot(ImuBufferSnapshot snapshot, std::string *diagnostic = nullptr);

  /// Merge a later non-draining IMU snapshot into an installed candidate without losing its existing samples.
  bool merge_imu_buffer_snapshot(ImuBufferSnapshot snapshot, std::string *diagnostic = nullptr);

  /// Seed a detached candidate so every subsequently published view revision is newer than the live view.
  bool seed_optimizer_state_revision(uint64_t revision, std::string *diagnostic = nullptr);

  /// Keep failures from a disposable candidate distinct from failures of the authoritative live graph.
  void set_detached_candidate_diagnostics(bool detached) { detached_candidate_diagnostics_ = detached; }

  /// Return the current model anchor, scale state, and intrinsics. Point-cloud observations and
  /// marginalization-prior ownership are deliberately excluded.
  PointcloudContextSnapshot pointcloud_context_snapshot() const;


  /// Optimize the sliding window using the given features and write the result into State.
  void update(std::shared_ptr<State> state, std::vector<std::shared_ptr<ov_core::Feature>> &feature_vec);

  /// Maximum Ceres iterations per update
  int max_iterations = 15;
  /// Maximum Ceres solve wall-time per update in seconds
  double max_solver_time = 0.08;
  /// VINS-Mono reserves part of the nominal solve budget for MARGIN_OLD processing.
  /// A value of 1.0 keeps the full budget; VINS-Mono uses 4.0 / 5.0.
  double marginalize_old_solver_time_ratio = 1.0;
  /// Number of Ceres solver threads
  int num_threads = 16;

  struct MarginalizationResult {
    StreamVinsMarginalization mode = StreamVinsMarginalization::MARGIN_OLD;
    double timestamp = -1.0;
    std::vector<size_t> retired_feature_ids;
  };

  struct RetainedWindowGrowthResult {
    size_t old_capacity = 0;
    size_t new_capacity = 0;
  };

  /// Queue the exact graph state selected by the delayed VINS-Mono decision.
  bool queue_marginalization(StreamVinsMarginalization mode, double timestamp) {
    if (!pending_marginalizations_.empty() || pending_retained_window_growth_ || !ready_marginalizations_.empty() ||
        !ready_retained_window_growths_.empty() || !marginalized_states_pending_commit_.empty())
      return false;
    MarginalizationResult request;
    request.mode = mode;
    request.timestamp = timestamp;
    pending_marginalizations_.push_back(std::move(request));
    return true;
  }

  /// Return and clear the exact graph states whose information was transferred to the persistent prior.
  std::vector<MarginalizationResult> consume_marginalization_results() {
    std::vector<MarginalizationResult> results;
    results.swap(ready_marginalizations_);
    return results;
  }

  size_t pending_marginalization_count() const { return pending_marginalizations_.size(); }

  /// Queue one transactional N -> N+1 retained-window growth after an incoming state has been appended.
  bool queue_retained_window_growth(std::string *diagnostic = nullptr);

  /// Return and clear a successful retained-window growth. No graph state is physically removed.
  std::vector<RetainedWindowGrowthResult> consume_retained_window_growth_results() {
    std::vector<RetainedWindowGrowthResult> results;
    results.swap(ready_retained_window_growths_);
    return results;
  }

  size_t pending_window_action_count() const {
    return pending_marginalizations_.size() + (pending_retained_window_growth_ ? 1 : 0);
  }

  bool window_transaction_idle() const {
    return pending_marginalizations_.empty() && !pending_retained_window_growth_ && ready_marginalizations_.empty() &&
           ready_retained_window_growths_.empty() && marginalized_states_pending_commit_.empty();
  }

  struct LandmarkSnapshot {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    size_t feature_id = 0;
    uint64_t generation = 0;
    Eigen::Vector3d xyz = Eigen::Vector3d::Zero();
  };

  /// Return the optimizer-owned active landmark values for visualization and tests.
  std::vector<LandmarkSnapshot> landmark_snapshot() const;

  /// Retire DB-confirmed feature generations after a successful slide.
  void retire_landmarks(const std::vector<size_t> &feature_ids);

  size_t active_landmark_count() const;
  size_t last_triangulated_landmark_count() const { return last_triangulated_landmark_count_; }

  std::shared_ptr<const OptimizerStateView> optimizer_state_view() const {
    return std::atomic_load_explicit(&optimizer_state_view_, std::memory_order_acquire);
  }

  /// A broken IMU chain or repeatedly failed Schur step cannot be repaired by growing the window.
  bool graph_reset_required() const { return graph_reset_required_; }
  const std::string &graph_reset_reason() const { return graph_reset_reason_; }

  /// Clear all persistent window, prior, IMU, point-cloud, anchor, and scale state.
  void reset();

  /// Validate and materialize a complete initializer graph without mutating the live optimizer.
  /// The initial graph retains every solve state while it is at or below the runtime target; an
  /// exactly-one-state overfull graph is retained at the target so its first solve can slide once.
  bool stage_initialization(const ov_init::InitializationResult &result, size_t runtime_retained_state_target,
                            std::string *diagnostic = nullptr);

  /// Whether a validated initializer graph is ready for an atomic live-graph handoff.
  bool has_staged_initialization() const;

  /// Install the validated graph using swaps/assignments only, then atomically publish its state view.
  /// This is a no-op when no graph is staged.
  void commit_staged_initialization();

  /// Append one propagated full state to the optimizer-owned window. Historical states are never
  /// reconstructed from State::_clones_IMU.
  bool append_state(double timestamp, const Eigen::Vector4d &q_GtoI, const Eigen::Vector3d &p_IinG,
                    const Eigen::Vector3d &v_IinG, const Eigen::Vector3d &bg, const Eigen::Vector3d &ba,
                    std::string *diagnostic = nullptr);

  /// Erase a state only after its successful Schur step and the caller's DB/host transaction commit.
  bool commit_marginalized_state(double timestamp, std::string *diagnostic = nullptr);

  size_t active_state_count() const { return win.size(); }
  size_t retained_state_capacity() const { return retained_state_capacity_; }

  //=== Model observation configuration, set from VioManagerOptions. Model factors stay in the live solve
  //    and are discarded at MARGIN_OLD: the persistent prior holds sensor information only. ===
  double scale_sigma_pix = 1.0;
  /// Lower bound of the metric scale block while the scale random walk is active.
  double scale_minimum = 1e-4;
  /// Random walk of the log shared scale between consecutive solves: standard deviation of its change per
  /// square-root second (0 disables). See Factor_ScaleDynamics.h.
  double scale_random_walk_sigma = 0.0;
  /// Standard deviation of the log shared scale when it is (re)initialized (0 disables). When positive, the random
  /// walk becomes the process model of a filter that carries the variance of the log scale from solve to solve
  /// (ScaleFilterStep in Factor_ScaleDynamics.h), so the prior is wide after initialization and narrows with every
  /// solve that observes the scale.
  double scale_filter_initial_sigma = 0.0;
  /// Standard deviation of the log shared scale that the scale filter credits to one window of model factors.
  double scale_filter_measurement_sigma = 0.03;
  /// Depth scale state: one log Depth scale per inference frame from the camera-local model depth at
  /// the frame's landmarks, solved inside the main solve. Linked to the shared metric scale above; never folded into
  /// the prior. See StreamDepthScaleTypes.h.
  DepthScaleOptions depth_scale;
  /// The window-shared C0-internal rotation/translation correction before the fixed nominal C0 -> Ca transform;
  /// the scale block is its Sim(3) scale component.
  double pointcloud_sim3_rotation_prior_weight = 820.701588;
  /// Information in inverse square metres on s*d_delta, not inverse square model units on d_delta.
  double pointcloud_sim3_translation_prior_weight = 100.0;
  /// Pose Constraint: camera-local two-pose displacement; reuses the global scale, never the fixed anchor or Sim3 Delta.
  double model_relative_translation_weight = 1.0;
  /// Residual in model units, whitened by sigma_model; the weight multiplies 1 / sigma_model^2.
  double model_relative_translation_sigma_model = 0.03;
  double model_relative_translation_robust_loss_delta = 1.0;
  double model_relative_translation_maximum_interval = 1.0;
  double model_relative_translation_minimum_displacement_m = 0.05;
  double dense_reprojection_weight = 1.0;
  /// Online camera-IMU time-offset correction: KLT factors see host and target poses moved by delta
  /// (Factor_ImageReprojAnchoredInverseDepthTd). delta is relative to the nominal offset that places the
  /// IMU preintegration intervals; it has a zero-mean Gaussian prior and symmetric bounds.
  bool time_offset_online_enabled = false;
  double time_offset_prior_sigma = 0.02;
  double time_offset_max_abs = 0.03;
  /// Online camera intrinsics in the KLT factors: the raw-camera intrinsics block is optimized with a
  /// per-solve Gaussian prior around the configured values (sigmas: focal, centre in px; distortion).
  bool camera_intrinsics_online_enabled = false;
  double camera_intrinsics_prior_sigma_focal = 5.0;
  double camera_intrinsics_prior_sigma_center = 5.0;
  double camera_intrinsics_prior_sigma_distortion = 0.01;
  /// Online camera-IMU extrinsics: q_ItoC and p_IinC are optimized with a per-solve Gaussian prior around
  /// the configured values (rotation sigma in rad, translation sigma in m).
  bool camera_extrinsics_online_enabled = false;
  double camera_extrinsics_prior_sigma_rotation = 0.01;
  double camera_extrinsics_prior_sigma_translation = 0.01;
  /// Current online correction delta (seconds), 0 when disabled.
  double time_offset_correction() const { return td_param_[0]; }
  /// Yaw (rad) of the global z rotation that maps the oldest body orientation after a solve back to its
  /// orientation before it: argmax_psi trace(Rz(psi)^T * before * after^T), defined for any body orientation.
  static double global_gauge_restore_yaw(const Eigen::Matrix3d &body_to_global_before,
                                         const Eigen::Matrix3d &body_to_global_after);
  double dense_reprojection_robust_loss_delta = 1.0;
  double shared_reprojection_weight = 1.0;
  double shared_reprojection_robust_loss_delta = 1.0;

  /// One sampled observation: pixel + raw C0 point + confidence. No nominal anchor pre-transform in the Sim3 path.
  struct PointObs {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector2d uv = Eigen::Vector2d::Zero();
    Eigen::Vector3d p_c0 = Eigen::Vector3d::Zero();
    double conf = 1.0;
  };
  using PointObsVector = std::vector<PointObs, Eigen::aligned_allocator<PointObs>>;

  /// Record the current model-anchor IMU pose in the estimator global frame.
  void set_anchor(const Eigen::Matrix3d &R_GtoI0, const Eigen::Vector3d &p_I0inG) {
    set_anchor(R_GtoI0, p_I0inG, win.empty() ? -1.0 : win.begin()->first);
  }
  void set_anchor(const Eigen::Matrix3d &R_GtoI0, const Eigen::Vector3d &p_I0inG, double anchor_timestamp) {
    R_GtoI0_ = R_GtoI0;
    p_I0inG_ = p_I0inG;
    pointcloud_anchor_timestamp_ = anchor_timestamp;
    anchor_set_ = true;
  }
  bool anchor_set() const { return anchor_set_; }

  /// Seed the persistent scale from VI initialization (metric/model units).
  void set_scale_initial_guess(double scale);

  /// Admit one raw cam0 model pose after transport freshness/session checks, on the optimizer thread.
  /// Both endpoints must still be live. Pair admission never snapshots optimized VIO poses.
  bool record_model_relative_translation_pose(double timestamp, uint32_t session_epoch,
                                               const Eigen::Matrix3d &R_C0toC, const Eigen::Vector3d &p_CinC0,
                                               std::string *diagnostic = nullptr);
  size_t pending_model_relative_translations() const { return relative_translations_.observations().size(); }
  size_t last_model_relative_translation_factor_count() const { return last_relative_translation_factor_count_; }
  size_t last_marginalized_relative_translation_factor_count() const { return last_marginalized_relative_translation_factor_count_; }
  size_t last_discarded_relative_translation_factor_count() const { return last_discarded_relative_translation_factor_count_; }

  /// Feed independent grid observations of one model keyframe. Pruned with the clone window.
  void set_keyframe_pc_obs(double timestamp, PointObsVector obs) {
    if (std::isfinite(timestamp))
      kf_obs_[timestamp] = std::move(obs);
  }

  /// Store at most one raw model depth sample per feature and keyframe (Depth scale state only).
  bool set_feature_depth_sample(double timestamp, size_t feature_id, const StreamDepthSample &sample) {
    if (!std::isfinite(timestamp))
      return false;
    StreamDepthSample stored = sample;
    stored.timestamp = timestamp;
    auto &samples = depth_samples_[feature_id];
    const bool duplicate = std::any_of(samples.begin(), samples.end(), [timestamp](const auto &entry) {
      return std::abs(entry.timestamp - timestamp) < 1e-6;
    });
    if (duplicate)
      return false;
    samples.push_back(stored);
    return true;
  }

  /// Diagnostics exposed for integration tests and runtime monitoring.
  size_t pending_feature_depth_tracks() const { return depth_samples_.size(); }
  size_t last_dense_factor_count() const { return last_dense_factor_count_; }
  size_t last_klt_reprojection_factor_count() const { return last_klt_reprojection_factor_count_; }
  size_t last_marginalized_visual_factor_count() const { return last_marginalized_visual_factor_count_; }
  size_t last_marginalized_klt_factor_count() const { return last_marginalized_klt_factor_count_; }
  size_t last_marginalized_model_factor_count() const { return last_marginalized_model_factor_count_; }
  size_t last_discarded_model_factor_count() const { return last_discarded_model_factor_count_; }
  size_t last_eligible_klt_track_count() const { return last_eligible_klt_track_count_; }
  double last_solver_time_budget() const { return last_solver_time_budget_; }
  size_t last_solver_iteration_count() const { return last_solver_iteration_count_; }
  const std::string &last_solver_termination() const { return last_solver_termination_; }
  double last_solver_wall_time() const { return last_solver_wall_time_; }
  size_t last_solver_attempted_step_count() const { return last_solver_attempted_step_count_; }
  int last_solver_successful_step_count() const { return last_solver_successful_step_count_; }
  int last_solver_unsuccessful_step_count() const { return last_solver_unsuccessful_step_count_; }
  const std::string &last_solver_action() const { return last_solver_action_; }
  const std::string &last_solver_stop_reason() const { return last_solver_stop_reason_; }
  const std::string &last_solver_summary_message() const { return last_solver_summary_message_; }
  bool last_marginalization_attempted() const { return last_marginalization_attempted_; }
  double last_marginalization_wall_time() const { return last_marginalization_wall_time_; }
  bool last_marginalization_success() const { return last_marginalization_success_; }
  const std::string &last_marginalization_reason() const { return last_marginalization_reason_; }
  double last_marginalization_target_timestamp() const { return last_marginalization_target_timestamp_; }
  /// Metric scale fixed at initialization; the Pose Constraint uses it for its admission baseline.
  double initial_metric_scale() const { return initial_metric_scale_; }
  size_t active_depth_scale_state_count() const { return depth_scale_states_.size(); }
  size_t last_depth_scale_factor_count() const { return last_depth_scale_factor_count_; }
  size_t last_depth_scale_link_factor_count() const { return last_depth_scale_link_factor_count_; }
  /// Standard deviation of the scale random walk applied in the latest solve; NaN when none was applied.
  double last_scale_random_walk_sigma() const { return last_scale_random_walk_sigma_; }
  /// Standard deviation of the log shared scale kept by the scale filter; NaN before its first update.
  double scale_filter_sigma() const {
    return std::isfinite(scale_random_walk_time_) ? std::sqrt(scale_filter_variance_) : std::numeric_limits<double>::quiet_NaN();
  }
  size_t last_depth_scale_frame_count() const { return last_depth_scale_frame_count_; }
  Eigen::Matrix3d pointcloud_sim3_delta_rotation() const {
    return ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(sim3_delta_q_));
  }
  Eigen::Vector3d pointcloud_sim3_delta_translation_model_units() const {
    return Eigen::Map<const Eigen::Vector3d>(sim3_delta_d_);
  }
  size_t prune_feature_pc_obs(const std::unordered_set<size_t> &active_feature_ids);

  /// Intrinsics matching the point-cloud pixels: the model/preprocessed (virtual pinhole) intrinsics
  /// [fx,fy,cx,cy,k1..k4], NOT the original camera intrinsics. The sampled uv live in this image.
  /// The IMU->camera extrinsic is unchanged (same physical camera), so the factor still uses state calib.
  void set_pc_intrinsics(const Eigen::Matrix<double, 8, 1> &cam_vals, bool fisheye) {
    pc_cam_vals_ = cam_vals;
    pc_fisheye_ = fisheye;
    pc_intr_set_ = true;
  }

protected:
  /// Persistent per-clone parameter blocks (stable addresses across frames). Order matches the
  /// IMU error-state: ori (JPL quat, 4), pos (3), vel (3), bias_g (3), bias_a (3).
  struct CloneBlocks {
    double ori[4];
    double pos[3];
    double vel[3];
    double bg[3];
    double ba[3];
  };

  /// Persistent per-camera (constant) calibration blocks
  struct CalibBlocks {
    double ori[4]; // q_ItoC
    double pos[3]; // p_IinC
    double cam[8]; // [fx fy cx cy k1 k2 k3 k4]
    double cam_nominal[8]; // configured intrinsics, the centre of the online-intrinsics prior
    double ori_nominal[4]; // configured q_ItoC, the centre of the online-extrinsics prior
    double pos_nominal[3]; // configured p_IinC
    bool fisheye = false;
  };

  struct KltObservation {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    size_t camera_id = 0;
    double timestamp = -1.0;
    Eigen::Vector2d uv = Eigen::Vector2d::Zero();
    Eigen::Vector2d uv_norm = Eigen::Vector2d::Zero();
  };
  using KltObservationVector = std::vector<KltObservation, Eigen::aligned_allocator<KltObservation>>;
  using KltObservationCache = std::unordered_map<const ov_core::Feature *, KltObservationVector>;

  struct MarginalizationContext {
    const std::vector<std::shared_ptr<ov_core::Feature>> *features = nullptr;
    const std::unordered_map<size_t, double *> *feature_blocks = nullptr;
    const KltObservationCache *klt_observations = nullptr;
    bool pointcloud_ready = false;
  };

  /// Return the usable raw KLT observations of one feature in the active graph.
  static KltObservationVector collect_active_klt_observations(const ov_core::Feature &feature,
                                                              const std::vector<double> &active_times,
                                                              const std::unordered_set<size_t> &active_camera_ids);

  /// Materialize each feature's active raw KLT observations exactly once for one optimizer update.
  /// The resulting cache is immutable at every solve, validation, and marginalization consumer.
  static KltObservationCache build_active_klt_observation_cache(
      const std::vector<std::shared_ptr<ov_core::Feature>> &features, const std::vector<double> &active_times,
      const std::unordered_set<size_t> &active_camera_ids);

  /// Whether a collected KLT track contains a measurement at the requested graph timestamp.
  static bool klt_observations_touch_timestamp(const KltObservationVector &observations, double timestamp);

  /// Live-factor admission: any two raw active observations, including same-time observations from
  /// different cameras.
  static bool klt_track_is_usable(const KltObservationVector &observations) { return observations.size() >= 2; }

  /// Unknown-landmark initialization gate: two observations, at least three clones, and a first
  /// observation before the newest two solve-window states.
  static bool klt_track_is_initializable(const KltObservationVector &observations, const std::vector<double> &clonetimes);

  /// MARGIN_OLD consumes a usable live-selected raw KLT track exactly when it observes the removed
  /// state. The defensive usability check keeps the helper safe when called outside feature-block
  /// construction.
  static bool klt_track_should_marginalize(const KltObservationVector &observations, double timestamp) {
    return klt_track_is_usable(observations) && klt_observations_touch_timestamp(observations, timestamp);
  }

  /// Return the Ceres budget for the currently queued window action. VINS-Mono shortens only
  /// MARGIN_OLD solves; MARGIN_SECOND_NEW, retained-window growth, and action-free solves use the
  /// nominal max_solver_time.
  double pending_action_solver_time_budget() const;
  std::string pending_action_name() const;

  enum class LandmarkStatus { COLLECTING, ACTIVE, FAILED };

  struct LandmarkBlocks {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    size_t feature_id = 0;
    uint64_t generation = 0;
    double xyz[3] = {0.0, 0.0, 0.0};
    double inverse_depth[1] = {0.0};
    Eigen::Vector3d anchor_bearing = Eigen::Vector3d(0.0, 0.0, 1.0);
    double anchor_timestamp = -1.0;
    size_t anchor_camera_id = 0;
    bool inverse_depth_initialized = false;
    LandmarkStatus status = LandmarkStatus::COLLECTING;
    bool initialized = false;
    double first_seen = -1.0;
    double last_seen = -1.0;
    size_t triangulation_attempts = 0;
  };

  struct PendingInitializationGraph;

  /// Initialize one unknown landmark with the linear SVD triangulation of VINS-Mono.
  bool initialize_landmark_vins(const ov_core::Feature &feature, const KltObservationVector &observations,
                                const std::vector<double> &clonetimes, LandmarkBlocks &landmark);

  /// Convert between the inverse-depth chart and the global XYZ compatibility representation.
  bool landmark_global_position(const LandmarkBlocks &landmark, Eigen::Vector3d &global_position) const;
  bool initialize_inverse_depth_from_global(LandmarkBlocks &landmark,
                                            const KltObservation &anchor_observation,
                                            const Eigen::Vector3d &global_position);
  bool reanchor_inverse_depth_landmark(LandmarkBlocks &landmark,
                                       const KltObservation &new_anchor);
  std::vector<size_t> reanchor_landmarks_after_state_marginalization(
      double removed_timestamp,
      const std::vector<std::shared_ptr<ov_core::Feature>> &features,
      const KltObservationCache &observation_cache);

  /// Construct the selected reprojection factor and its parameter list. The exact host self
  /// observation is intentionally omitted because its residual and all Jacobians are identically zero.
  bool is_inverse_depth_host_observation(const LandmarkBlocks &landmark,
                                         const KltObservation &observation) const;
  ceres::CostFunction *make_landmark_reprojection_factor(
      LandmarkBlocks &landmark, const KltObservation &observation, double pixel_sigma,
      std::vector<double *> &parameters) const;

  /// Test whether the current optimized point has negative depth in its earliest active observation.
  bool landmark_has_negative_anchor_depth(const LandmarkBlocks &landmark, const KltObservationVector &observations) const;

  /// Restore the full graph to the solve-before oldest yaw/position gauge before forming a new prior.
  void restore_global_gauge(const Eigen::Matrix3d &oldest_rotation_before,
                            const Eigen::Vector3d &oldest_position_before, bool transform_pointcloud_anchor);

  /// Refresh the fixed point-cloud anchor from its still-live optimizer clone.
  bool synchronize_pointcloud_anchor_from_live_clone();

  /// Factor information in model-unit^-2.
  double model_relative_translation_information() const;
  ceres::CostFunction *make_model_relative_translation_factor(const StreamRelativeTranslationObservation &observation,
                                                               std::vector<double *> &parameters);

  /// Marginalize the oldest clone (Schur-complement IMU + prior into a new prior over the next clone)
  bool marginalize_oldest(const std::vector<double> &clonetimes, double target_time, double t_off,
                          const MarginalizationContext &context);

  /// Marginalize an exact non-oldest pose from the existing prior only, matching VINS-Mono.
  bool marginalize_second_newest(const std::vector<double> &clonetimes, double target_time, double t_off);

  /// Register every persistent block that a marginalization prior may reference.
  void register_marginalization_blocks(const std::shared_ptr<MarginInfo> &margin, const std::vector<double> &clonetimes);

  /// Remove model observations belonging to a discarded non-keyframe timestamp.
  void erase_pointcloud_timestamp(double timestamp);

  /// Mark the current graph session irrecoverable. VioManager performs the actual full reset.
  void require_graph_reset(const std::string &reason);

  /// Depth scale state (StreamDepthScale.h). Collect, per inference frame in the window, the landmarks that pass the
  /// anchor's acceptance rules together with their camera-local model depth, seed new states, and add their factors,
  /// the smoothness edges, and the link to the shared scale to the problem.
  void build_depth_scale_observations(ceres::Problem &problem, const std::vector<std::shared_ptr<ov_core::Feature>> &feature_vec,
                                      const KltObservationCache &klt_observation_cache);
  /// After a usable main solve: update the bookkeeping of the Depth scale states.
  void finish_depth_scale_states_after_main_solve();
  double current_metric_scale() const;

  void publish_optimizer_state_view(double excluded_timestamp = std::numeric_limits<double>::quiet_NaN());

  /// Options used during update (we use sigma_pix as raw pixel noise)
  UpdaterOptions _options;

  /// Continuous-time IMU noise + gravity for CPI preintegration
  double _gravity_mag, _sigma_w, _sigma_wb, _sigma_a, _sigma_ab;

  /// Our own copy of IMU readings (Propagator's buffer is private)
  std::vector<ov_core::ImuData> imu_data;
  mutable std::mutex imu_data_mtx;

  struct CpiCacheEntry {
    double time_offset;
    std::vector<ov_core::ImuData> readings;
    std::shared_ptr<ov_core::CpiV1> cpi;
  };
  std::map<std::pair<double, double>, CpiCacheEntry> cpi_cache_;
  size_t cpi_cache_hits_ = 0, cpi_cache_misses_ = 0;
  std::shared_ptr<ov_core::CpiV1> get_cpi(double start_cam, double end_cam, double time_offset,
                                       const Eigen::Vector3d &gyro_bias, const Eigen::Vector3d &accel_bias);


  /// Persistent window parameter blocks keyed by clone time, and constant calibration blocks by cam id
  std::map<double, std::shared_ptr<CloneBlocks>> win;
  std::map<size_t, std::shared_ptr<CalibBlocks>> calib_blk;

  /// Stable optimizer-owned global XYZ blocks. FeatureDatabase never owns these addresses.
  std::unordered_map<size_t, std::unique_ptr<LandmarkBlocks>> landmarks_;
  std::unordered_map<size_t, uint64_t> landmark_generations_;
  size_t last_triangulated_landmark_count_ = 0;

  std::shared_ptr<const OptimizerStateView> optimizer_state_view_ = std::make_shared<const OptimizerStateView>();
  std::atomic<uint64_t> optimizer_state_revision_{0};

  mutable std::mutex staged_initialization_mtx_;
  std::unique_ptr<PendingInitializationGraph> staged_initialization_;
  size_t retained_state_capacity_ = 0;

  /// Persistent marginalization prior (over the current oldest clone). Null until first marginalization.
  std::shared_ptr<MarginInfo> last_marg;
  /// Clone time the prior is anchored on. If this clone disappears (system reset / re-init / time jump),
  /// the prior references freed parameter blocks and MUST be dropped to avoid a dangling-pointer crash.
  double last_marg_time = -1;

  /// Pending VINS-Mono window decisions and exact successful graph deletions.
  std::deque<MarginalizationResult> pending_marginalizations_;
  std::vector<MarginalizationResult> ready_marginalizations_;
  std::vector<double> marginalized_states_pending_commit_;
  bool pending_retained_window_growth_ = false;
  std::vector<RetainedWindowGrowthResult> ready_retained_window_growths_;
  size_t consecutive_solve_failures_ = 0;
  size_t consecutive_marginalization_failures_ = 0;
  bool graph_reset_required_ = false;
  std::string graph_reset_reason_;
  bool detached_candidate_diagnostics_ = false;

  //=== Model observation state ===
  /// Model-anchor IMU pose in the estimator global frame.
  Eigen::Matrix3d R_GtoI0_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_I0inG_ = Eigen::Vector3d::Zero();
  double pointcloud_anchor_timestamp_ = -1.0;
  double anchor_q_[4] = {0.0, 0.0, 0.0, 1.0};
  bool anchor_set_ = false;
  /// Per-keyframe sampled dense observations expressed in the model-anchor frame.
  std::map<double, PointObsVector> kf_obs_;
  /// Raw model depth samples per KLT id and inference frame (Depth scale state).
  std::unordered_map<size_t, StreamDepthSampleVector> depth_samples_;
  StreamRelativeTranslationBuffer relative_translations_;
  size_t last_relative_translation_factor_count_ = 0;
  size_t last_marginalized_relative_translation_factor_count_ = 0;
  size_t last_discarded_relative_translation_factor_count_ = 0;
  /// Number of independent dense Feature-Free factors added by the latest update.
  size_t last_dense_factor_count_ = 0;
  /// Number of raw KLT shared-landmark reprojection factors added by the latest update.
  size_t last_klt_reprojection_factor_count_ = 0;
  /// Number of visual residuals folded by the latest successful MARGIN_OLD operation.
  size_t last_marginalized_visual_factor_count_ = 0;
  /// Factor-provenance diagnostics for the latest successful MARGIN_OLD operation.
  size_t last_marginalized_klt_factor_count_ = 0;
  size_t last_marginalized_model_factor_count_ = 0;
  size_t last_discarded_model_factor_count_ = 0;
  /// Per-solve KLT and Ceres execution diagnostics.
  size_t last_eligible_klt_track_count_ = 0;
  double last_solver_time_budget_ = std::numeric_limits<double>::quiet_NaN();
  size_t last_solver_iteration_count_ = 0;
  std::string last_solver_termination_ = "NOT_RUN";
  double last_solver_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  size_t last_solver_attempted_step_count_ = 0;
  int last_solver_successful_step_count_ = 0;
  int last_solver_unsuccessful_step_count_ = 0;
  std::string last_solver_action_ = "NONE";
  std::string last_solver_stop_reason_ = "NOT_RUN";
  std::string last_solver_summary_message_ = "not run";
  bool last_marginalization_attempted_ = false;
  double last_marginalization_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  bool last_marginalization_success_ = false;
  std::string last_marginalization_reason_ = "NOT_RUN";
  double last_marginalization_target_timestamp_ = std::numeric_limits<double>::quiet_NaN();
  /// Shared metric scale.
  double scale_param_ = 0.0;
  /// Online camera-IMU time-offset correction (seconds), relative to the nominal offset.
  double td_param_[1] = {0.0};
  /// Nominal camera-IMU offset of the current update (state calibration), which places the IMU intervals.
  double nominal_time_offset_ = 0.0;
  /// Bias-corrected gyro reading (IMU frame) at the IMU time of window state t_cam, by linear interpolation.
  bool window_angular_velocity(double t_cam, Eigen::Vector3d &omega_I) const;
  bool scale_init_ = false;
  /// Fixed model-side pose, never refreshed from a VIO clone or changed by global gauge restoration.
  ov_core::PointcloudModelAnchor model_anchor_;
  /// Window-shared C0 correction: p_Ca = s * R_C0toCa * (R_delta * p_C0 + d_delta - p_CainC0).
  /// d_delta and p_CainC0 are raw model units. These blocks are unchanged by a VIO gauge re-expression.
  double sim3_delta_q_[4] = {0.0, 0.0, 0.0, 1.0};
  double sim3_delta_d_[3] = {0.0, 0.0, 0.0};
  /// Seed the Sim(3) correction so that it reproduces the direct mapping s*p_C0.
  void seed_sim3_from_direct_identity();
  /// Metric scale fixed at initialization: the seed of the shared scale and the Pose Constraint admission scale.
  double initial_metric_scale_ = 1.0;
  bool initial_metric_scale_valid_ = false;
  /// Depth scale states per inference frame in the window (stable addresses), the accepted landmark observations of
  /// the latest build, and the latest build's counts.
  std::map<double, DepthScaleState> depth_scale_states_;
  std::map<double, std::vector<DepthScaleObservation>> depth_scale_observations_;
  size_t last_depth_scale_factor_count_ = 0;
  size_t last_depth_scale_link_factor_count_ = 0;
  /// Newest window time of the latest usable solve that observed the shared scale; NaN after the scale is
  /// (re)initialized. The scale random walk measures its elapsed time from here.
  double scale_random_walk_time_ = std::numeric_limits<double>::quiet_NaN();
  double last_scale_random_walk_sigma_ = std::numeric_limits<double>::quiet_NaN();
  /// Variance of the log shared scale after the solve at scale_random_walk_time_; meaningful only while that time
  /// is finite, so every (re)initialization of the scale also restarts the filter.
  double scale_filter_variance_ = std::numeric_limits<double>::quiet_NaN();
  size_t last_depth_scale_frame_count_ = 0;
  /// Point-cloud (model/preprocessed) intrinsics that the sampled uv live in. Falls back to cam0 calib if unset.
  Eigen::Matrix<double, 8, 1> pc_cam_vals_ = Eigen::Matrix<double, 8, 1>::Zero();
  bool pc_fisheye_ = false;
  bool pc_intr_set_ = false;
};

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATER_OPTIMIZE_H
