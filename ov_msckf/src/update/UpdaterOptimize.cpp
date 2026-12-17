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

#include "UpdaterOptimize.h"

#include <boost/date_time/posix_time/posix_time.hpp>
#include <ceres/ceres.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <set>
#include <tuple>
#include <unordered_map>

#include "state/Propagator.h"
#include "state/State.h"

#include "feat/Feature.h"

#include "cam/CamBase.h"
#include "cam/CamEqui.h"
#include "types/IMU.h"
#include "types/PoseJPL.h"
#include "types/Vec.h"

#include "utils/colors.h"
#include "utils/print.h"
#include "utils/quat_ops.h"

#include "update/Factor_ImageReprojAnchoredInverseDepth.h"
#include "update/Factor_ImageReprojAnchoredInverseDepthTd.h"

// Reused nonlinear building blocks from ov_init (ov_msckf links ov_init)
#include "ceres/Factor_GenericPrior.h"
#include "ceres/Factor_ImageReprojSim3.h"
#include "ceres/Factor_Sim3TranslationPrior.h"
#include "Factor_ModelRelativeTranslation.h"
#include "ceres/Factor_ImuCPIv1.h"
#include "ceres/State_JPLQuatLocal.h"
#include "update/Factor_ScaleDynamics.h"
#include "update/StreamDepthScale.h"
#include "cpi/CpiV1.h"
#include "init/InitializationResult.h"

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

namespace {

constexpr size_t kMinimumInitializationSolveStates = 4;

std::string single_line_log_message(const std::string &message) {
  std::string result;
  result.reserve(message.size());
  for (const char value : message) {
    if (value == '\n' || value == '\r' || value == '\t') {
      result.push_back(' ');
    } else if (value == '"') {
      result.push_back('\'');
    } else {
      result.push_back(value);
    }
  }
  return result;
}

std::string solver_stop_reason(const ceres::Solver::Summary &summary) {
  if (summary.termination_type == ceres::CONVERGENCE)
    return "CONVERGENCE";
  if (summary.termination_type == ceres::USER_SUCCESS)
    return "USER_SUCCESS";
  if (summary.termination_type == ceres::USER_FAILURE)
    return "USER_FAILURE";
  if (summary.termination_type == ceres::FAILURE)
    return "FAILURE";
  if (summary.message.find("Maximum solver time reached") != std::string::npos)
    return "TIME_LIMIT";
  if (summary.message.find("Maximum number of iterations reached") != std::string::npos)
    return "ITERATION_LIMIT";
  return "OTHER";
}

bool reject_initialization_install(const std::string &message, std::string *diagnostic) {
  if (diagnostic != nullptr)
    *diagnostic = message;
  return false;
}

bool equal_imu_sample(const ov_core::ImuData &left, const ov_core::ImuData &right) {
  return left.timestamp == right.timestamp && left.wm.isApprox(right.wm, 1e-12) && left.am.isApprox(right.am, 1e-12);
}

bool merge_imu_samples(std::vector<ov_core::ImuData> &target, const std::vector<ov_core::ImuData> &additional,
                       std::string *diagnostic) {
  std::vector<ov_core::ImuData> merged;
  merged.reserve(target.size() + additional.size());
  merged.insert(merged.end(), target.begin(), target.end());
  merged.insert(merged.end(), additional.begin(), additional.end());
  std::sort(merged.begin(), merged.end());

  std::vector<ov_core::ImuData> unique;
  unique.reserve(merged.size());
  for (const ov_core::ImuData &sample : merged) {
    if (unique.empty() || sample.timestamp != unique.back().timestamp) {
      unique.push_back(sample);
      continue;
    }
    if (!equal_imu_sample(sample, unique.back())) {
      if (diagnostic != nullptr)
        *diagnostic = "initializer and live IMU buffers disagree at timestamp " + std::to_string(sample.timestamp);
      return false;
    }
  }
  target.swap(unique);
  return true;
}

} // namespace

struct UpdaterOptimize::PendingInitializationGraph {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  std::map<double, std::shared_ptr<CloneBlocks>> window;
  std::vector<ov_core::ImuData> imu_samples;
  std::unordered_map<size_t, std::unique_ptr<LandmarkBlocks>> landmarks;
  std::unordered_map<size_t, uint64_t> landmark_generations;
  Eigen::Matrix3d R_GtoI0 = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_I0inG = Eigen::Vector3d::Zero();
  Eigen::Vector4d anchor_quaternion = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  double pointcloud_anchor_timestamp = -1.0;
  ov_core::PointcloudModelAnchor model_anchor;
  uint32_t model_session_epoch = 0;
  double metric_scale = 1.0;
  double imu_retention_cutoff = -std::numeric_limits<double>::infinity();
  size_t retained_state_capacity = 0;
  std::shared_ptr<OptimizerStateView> view = std::make_shared<OptimizerStateView>();
};

UpdaterOptimize::UpdaterOptimize(UpdaterOptions &options, double gravity_mag, double sigma_w, double sigma_wb, double sigma_a, double sigma_ab)
    : _options(options), _gravity_mag(gravity_mag), _sigma_w(sigma_w), _sigma_wb(sigma_wb), _sigma_a(sigma_a), _sigma_ab(sigma_ab) {}

UpdaterOptimize::~UpdaterOptimize() {}

bool UpdaterOptimize::record_model_relative_translation_pose(double timestamp, uint32_t session_epoch,
                                                              const Eigen::Matrix3d &R_C0toC,
                                                              const Eigen::Vector3d &p_CinC0,
                                                              std::string *diagnostic) {
  if (!scale_init_ || !initial_metric_scale_valid_ || graph_reset_required_)
    return reject_initialization_install("model relative translation needs an available global scale", diagnostic);
  relative_translations_.maximum_interval = model_relative_translation_maximum_interval;
  relative_translations_.minimum_displacement_m = model_relative_translation_minimum_displacement_m;
  return relative_translations_.add(timestamp, session_epoch, R_C0toC, p_CinC0, initial_metric_scale_,
                                    [this](double time) {
                                      return win.count(time) != 0 &&
                                             std::find(marginalized_states_pending_commit_.begin(),
                                                       marginalized_states_pending_commit_.end(), time) ==
                                                 marginalized_states_pending_commit_.end();
                                    }, diagnostic);
}

double UpdaterOptimize::model_relative_translation_information() const {
  return model_relative_translation_weight /
         (model_relative_translation_sigma_model * model_relative_translation_sigma_model);
}

ceres::CostFunction *UpdaterOptimize::make_model_relative_translation_factor(
    const StreamRelativeTranslationObservation &observation, std::vector<double *> &parameters) {
  const auto first = win.find(observation.first_timestamp);
  const auto second = win.find(observation.second_timestamp);
  const auto calibration = calib_blk.find(0);
  if (first == win.end() || second == win.end() || calibration == calib_blk.end())
    return nullptr;
  parameters = {first->second->ori, first->second->pos, second->second->ori, second->second->pos,
                &scale_param_};
  return new Factor_ModelRelativeTranslation(
      observation.delta_model_Ci, quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(calibration->second->ori)),
      Eigen::Map<const Eigen::Vector3d>(calibration->second->pos), model_relative_translation_information());
}

void UpdaterOptimize::seed_sim3_from_direct_identity() {
  Eigen::Matrix3d R_delta = Eigen::Matrix3d::Identity();
  Eigen::Vector3d d_delta = Eigen::Vector3d::Zero();
  if (model_anchor_.valid()) {
    // Start from the direct mapping s*p_C0.
    ov_core::pointcloud_sim3_from_direct(model_anchor_, 1.0, Eigen::Matrix3d::Identity(),
                                        Eigen::Vector3d::Zero(), R_delta, d_delta);
  }
  Eigen::Map<Eigen::Vector4d> quaternion(sim3_delta_q_);
  Eigen::Map<Eigen::Vector3d> translation(sim3_delta_d_);
  quaternion = rot_2_quat(R_delta);
  translation = d_delta;
}

double UpdaterOptimize::current_metric_scale() const { return scale_init_ ? scale_param_ : initial_metric_scale_; }

UpdaterOptimize::ImuBufferSnapshot UpdaterOptimize::imu_buffer_snapshot() const {
  std::lock_guard<std::mutex> lock(imu_data_mtx);
  ImuBufferSnapshot snapshot;
  snapshot.samples = imu_data;
  return snapshot;
}

bool UpdaterOptimize::load_imu_buffer_snapshot(ImuBufferSnapshot snapshot, std::string *diagnostic) {
  for (const ov_core::ImuData &sample : snapshot.samples) {
    if (!std::isfinite(sample.timestamp) || !sample.wm.allFinite() || !sample.am.allFinite())
      return reject_initialization_install("IMU snapshot contains a non-finite sample", diagnostic);
  }
  std::vector<ov_core::ImuData> normalized_samples;
  if (!merge_imu_samples(normalized_samples, snapshot.samples, diagnostic))
    return false;

  std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
  std::lock_guard<std::mutex> imu_lock(imu_data_mtx);
  if (staged_initialization_ != nullptr || !win.empty() || last_marg != nullptr || !pending_marginalizations_.empty() ||
      pending_retained_window_growth_ || !ready_marginalizations_.empty() || !ready_retained_window_growths_.empty() ||
      !marginalized_states_pending_commit_.empty() || !imu_data.empty()) {
    return reject_initialization_install("IMU snapshot can only be loaded into an empty detached optimizer", diagnostic);
  }
  imu_data.swap(normalized_samples);
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool UpdaterOptimize::merge_imu_buffer_snapshot(ImuBufferSnapshot snapshot, std::string *diagnostic) {
  for (const ov_core::ImuData &sample : snapshot.samples) {
    if (!std::isfinite(sample.timestamp) || !sample.wm.allFinite() || !sample.am.allFinite())
      return reject_initialization_install("IMU snapshot contains a non-finite sample", diagnostic);
  }

  std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
  std::lock_guard<std::mutex> imu_lock(imu_data_mtx);
  if (staged_initialization_ != nullptr)
    return reject_initialization_install("cannot merge an IMU snapshot while an initialization graph is staged", diagnostic);
  if (!merge_imu_samples(imu_data, snapshot.samples, diagnostic))
    return false;
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool UpdaterOptimize::seed_optimizer_state_revision(uint64_t revision, std::string *diagnostic) {
  std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
  const std::shared_ptr<const OptimizerStateView> view = optimizer_state_view();
  if (revision == std::numeric_limits<uint64_t>::max())
    return reject_initialization_install("state-view revision cannot be advanced", diagnostic);
  if (staged_initialization_ != nullptr || !win.empty() || last_marg != nullptr || (view != nullptr && !view->empty()))
    return reject_initialization_install("state-view revision can only be seeded on an empty detached optimizer", diagnostic);
  optimizer_state_revision_.store(revision, std::memory_order_relaxed);
  auto seeded_view = std::make_shared<OptimizerStateView>();
  seeded_view->revision = revision;
  std::shared_ptr<const OptimizerStateView> immutable_view = seeded_view;
  std::atomic_store_explicit(&optimizer_state_view_, std::move(immutable_view), std::memory_order_release);
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

UpdaterOptimize::PointcloudContextSnapshot UpdaterOptimize::pointcloud_context_snapshot() const {
  PointcloudContextSnapshot context;
  context.anchor_timestamp = pointcloud_anchor_timestamp_;
  context.anchor_set = anchor_set_;
  context.R_GtoI0 = R_GtoI0_;
  context.p_I0inG = p_I0inG_;
  context.model_anchor = model_anchor_;
  context.scale_initialized = scale_init_;
  context.metric_scale = current_metric_scale();
  context.intrinsics_set = pc_intr_set_;
  context.intrinsics = pc_cam_vals_;
  context.fisheye = pc_fisheye_;
  return context;
}

void UpdaterOptimize::reset() {
  cpi_cache_.clear();
  {
    std::lock_guard<std::mutex> lock(staged_initialization_mtx_);
    staged_initialization_.reset();
  }
  {
    std::lock_guard<std::mutex> lck(imu_data_mtx);
    imu_data.clear();
  }
  last_marg.reset();
  last_marg_time = -1;
  relative_translations_.reset(0);
  pending_marginalizations_.clear();
  ready_marginalizations_.clear();
  marginalized_states_pending_commit_.clear();
  pending_retained_window_growth_ = false;
  ready_retained_window_growths_.clear();
  win.clear();
  calib_blk.clear();
  landmarks_.clear();
  landmark_generations_.clear();
  last_triangulated_landmark_count_ = 0;
  retained_state_capacity_ = 0;
  consecutive_solve_failures_ = 0;
  consecutive_marginalization_failures_ = 0;
  graph_reset_required_ = false;
  graph_reset_reason_.clear();
  kf_obs_.clear();
  depth_samples_.clear();
  depth_scale_states_.clear();
  depth_scale_observations_.clear();
  R_GtoI0_.setIdentity();
  p_I0inG_.setZero();
  model_anchor_ = ov_core::PointcloudModelAnchor();
  pointcloud_anchor_timestamp_ = -1.0;
  anchor_q_[0] = 0.0;
  anchor_q_[1] = 0.0;
  anchor_q_[2] = 0.0;
  anchor_q_[3] = 1.0;
  anchor_set_ = false;
  scale_param_ = 0.0;
  scale_init_ = false;
  sim3_delta_q_[0] = 0.0;
  sim3_delta_q_[1] = 0.0;
  sim3_delta_q_[2] = 0.0;
  sim3_delta_q_[3] = 1.0;
  sim3_delta_d_[0] = 0.0;
  sim3_delta_d_[1] = 0.0;
  sim3_delta_d_[2] = 0.0;
  initial_metric_scale_ = 1.0;
  initial_metric_scale_valid_ = false;
  scale_random_walk_time_ = std::numeric_limits<double>::quiet_NaN();
  pc_cam_vals_.setZero();
  pc_fisheye_ = false;
  pc_intr_set_ = false;
  last_depth_scale_factor_count_ = 0;
  last_depth_scale_frame_count_ = 0;
  last_dense_factor_count_ = 0;
  last_relative_translation_factor_count_ = 0;
  last_marginalized_relative_translation_factor_count_ = 0;
  last_discarded_relative_translation_factor_count_ = 0;
  last_klt_reprojection_factor_count_ = 0;
  last_marginalized_visual_factor_count_ = 0;
  last_marginalized_klt_factor_count_ = 0;
  last_marginalized_model_factor_count_ = 0;
  last_discarded_model_factor_count_ = 0;
  last_eligible_klt_track_count_ = 0;
  last_solver_time_budget_ = std::numeric_limits<double>::quiet_NaN();
  last_solver_iteration_count_ = 0;
  last_solver_termination_ = "NOT_RUN";
  last_solver_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  last_solver_attempted_step_count_ = 0;
  last_solver_successful_step_count_ = 0;
  last_solver_unsuccessful_step_count_ = 0;
  last_solver_action_ = "NONE";
  last_solver_stop_reason_ = "NOT_RUN";
  last_solver_summary_message_ = "not run";
  last_marginalization_attempted_ = false;
  last_marginalization_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  last_marginalization_success_ = false;
  last_marginalization_reason_ = "NOT_RUN";
  last_marginalization_target_timestamp_ = std::numeric_limits<double>::quiet_NaN();
  last_triangulated_landmark_count_ = 0;
  publish_optimizer_state_view();
}

bool UpdaterOptimize::stage_initialization(const ov_init::InitializationResult &result,
                                           size_t runtime_retained_state_target, std::string *diagnostic) {
  std::string validation_diagnostic;
  if (!result.validate(&validation_diagnostic))
    return reject_initialization_install("invalid initialization result: " + validation_diagnostic, diagnostic);
  if (result.solve_state_capacity < kMinimumInitializationSolveStates)
    return reject_initialization_install("initialization result contains fewer than 4 solve states", diagnostic);
  if (runtime_retained_state_target == 0)
    return reject_initialization_install("runtime retained-state target must be positive", diagnostic);
  if (result.solve_state_capacity > runtime_retained_state_target + 1)
    return reject_initialization_install("initialization graph exceeds the runtime target by more than one state", diagnostic);
  if (!result.model_anchor.valid())
    return reject_initialization_install("source-frame Sim3 initialization requires the exact model anchor pose", diagnostic);

  const ov_init::InitializedFrame &oldest_frame = result.frames.front();
  if (!quat_2_Rot(oldest_frame.q_GtoI).isApprox(result.gauge.R_GtoI0, 1e-8) ||
      !oldest_frame.p_IinG.isApprox(result.gauge.p_I0inG, 1e-8)) {
    return reject_initialization_install("initialization gauge does not match the oldest full state", diagnostic);
  }

  std::unique_ptr<PendingInitializationGraph> pending(new PendingInitializationGraph());
  pending->view->frames.reserve(result.frames.size());
  for (const ov_init::InitializedFrame &frame : result.frames) {
    std::shared_ptr<CloneBlocks> block = std::make_shared<CloneBlocks>();
    Eigen::Map<Eigen::Vector4d> orientation(block->ori);
    Eigen::Map<Eigen::Vector3d> position(block->pos);
    Eigen::Map<Eigen::Vector3d> velocity(block->vel);
    Eigen::Map<Eigen::Vector3d> gyro_bias(block->bg);
    Eigen::Map<Eigen::Vector3d> accel_bias(block->ba);
    orientation = frame.q_GtoI;
    position = frame.p_IinG;
    velocity = frame.v_IinG;
    gyro_bias = frame.bg;
    accel_bias = frame.ba;
    pending->window.emplace(frame.timestamp_cam, std::move(block));

    OptimizerFrameState view_frame;
    view_frame.timestamp = frame.timestamp_cam;
    view_frame.q_GtoI = frame.q_GtoI;
    view_frame.p_IinG = frame.p_IinG;
    view_frame.v_IinG = frame.v_IinG;
    view_frame.bias_g = frame.bg;
    view_frame.bias_a = frame.ba;
    pending->view->frames.push_back(std::move(view_frame));
  }

  std::unordered_map<size_t, std::pair<double, double>> feature_time_bounds;
  feature_time_bounds.reserve(result.observations.size());
  for (const ov_init::InitializedObservation &observation : result.observations) {
    auto inserted =
        feature_time_bounds.emplace(observation.feature_id, std::make_pair(observation.timestamp_cam, observation.timestamp_cam));
    if (!inserted.second) {
      inserted.first->second.first = std::min(inserted.first->second.first, observation.timestamp_cam);
      inserted.first->second.second = std::max(inserted.first->second.second, observation.timestamp_cam);
    }
  }

  pending->landmarks.reserve(result.landmarks.size());
  pending->landmark_generations.reserve(result.landmarks.size());
  pending->view->landmarks.reserve(result.landmarks.size());
  for (const ov_init::InitializedLandmark &initialized_landmark : result.landmarks) {
    if (!initialized_landmark.valid)
      continue;
    std::unique_ptr<LandmarkBlocks> landmark(new LandmarkBlocks());
    landmark->feature_id = initialized_landmark.feature_id;
    landmark->generation = 1;
    Eigen::Map<Eigen::Vector3d> global_xyz(landmark->xyz);
    global_xyz = initialized_landmark.global_xyz;
    landmark->status = LandmarkStatus::ACTIVE;
    landmark->initialized = true;
    const auto time_bounds = feature_time_bounds.find(initialized_landmark.feature_id);
    landmark->first_seen = time_bounds == feature_time_bounds.end() ? result.oldest_timestamp : time_bounds->second.first;
    landmark->last_seen = time_bounds == feature_time_bounds.end() ? result.newest_timestamp : time_bounds->second.second;
    pending->landmark_generations.emplace(initialized_landmark.feature_id, landmark->generation);
    pending->landmarks.emplace(initialized_landmark.feature_id, std::move(landmark));

    OptimizerLandmarkState view_landmark;
    view_landmark.feature_id = initialized_landmark.feature_id;
    view_landmark.generation = 1;
    view_landmark.global_xyz = initialized_landmark.global_xyz;
    pending->view->landmarks.push_back(std::move(view_landmark));
  }
  std::sort(pending->view->landmarks.begin(), pending->view->landmarks.end(),
            [](const OptimizerLandmarkState &left, const OptimizerLandmarkState &right) {
              return std::tie(left.feature_id, left.generation) < std::tie(right.feature_id, right.generation);
            });

  size_t raw_sample_count = 0;
  for (const ov_init::InitializedImuInterval &interval : result.imu_intervals)
    raw_sample_count += interval.raw_imu_samples.size();
  pending->imu_samples.reserve(raw_sample_count);
  for (const ov_init::InitializedImuInterval &interval : result.imu_intervals)
    pending->imu_samples.insert(pending->imu_samples.end(), interval.raw_imu_samples.begin(), interval.raw_imu_samples.end());
  std::sort(pending->imu_samples.begin(), pending->imu_samples.end());
  std::vector<ov_core::ImuData> deduplicated_samples;
  deduplicated_samples.reserve(pending->imu_samples.size());
  for (const ov_core::ImuData &sample : pending->imu_samples) {
    if (deduplicated_samples.empty() || sample.timestamp != deduplicated_samples.back().timestamp) {
      deduplicated_samples.push_back(sample);
      continue;
    }
    if (!equal_imu_sample(sample, deduplicated_samples.back()))
      return reject_initialization_install("adjacent initialization intervals disagree at a shared IMU timestamp", diagnostic);
  }
  pending->imu_samples.swap(deduplicated_samples);

  pending->R_GtoI0 = result.gauge.R_GtoI0;
  pending->p_I0inG = result.gauge.p_I0inG;
  pending->anchor_quaternion = rot_2_quat(result.gauge.R_GtoI0);
  pending->pointcloud_anchor_timestamp = oldest_frame.timestamp_cam;
  pending->model_anchor = result.model_anchor;
  pending->model_session_epoch = result.model_session_epoch;
  pending->metric_scale = result.gauge.metric_scale;
  pending->imu_retention_cutoff = result.oldest_timestamp + result.calibration.camera_imu_dt - 0.10;
  pending->retained_state_capacity = std::min(result.solve_state_capacity, runtime_retained_state_target);

  {
    std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
    std::lock_guard<std::mutex> imu_lock(imu_data_mtx);
    if (!merge_imu_samples(pending->imu_samples, imu_data, diagnostic))
      return false;
    staged_initialization_.swap(pending);
  }
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool UpdaterOptimize::has_staged_initialization() const {
  std::lock_guard<std::mutex> lock(staged_initialization_mtx_);
  return staged_initialization_ != nullptr;
}

void UpdaterOptimize::commit_staged_initialization() {
  std::unique_ptr<PendingInitializationGraph> pending;
  {
    std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
    std::lock_guard<std::mutex> imu_lock(imu_data_mtx);
    pending.swap(staged_initialization_);
    if (pending != nullptr)
      imu_data.swap(pending->imu_samples);
  }
  if (pending == nullptr)
    return;
  last_marg.reset();
  last_marg_time = -1;
  pending_marginalizations_.clear();
  ready_marginalizations_.clear();
  marginalized_states_pending_commit_.clear();
  pending_retained_window_growth_ = false;
  ready_retained_window_growths_.clear();
  win.swap(pending->window);
  calib_blk.clear();
  landmarks_.swap(pending->landmarks);
  landmark_generations_.swap(pending->landmark_generations);
  kf_obs_.clear();

  last_triangulated_landmark_count_ = 0;
  retained_state_capacity_ = pending->retained_state_capacity;
  consecutive_solve_failures_ = 0;
  consecutive_marginalization_failures_ = 0;
  graph_reset_required_ = false;
  graph_reset_reason_.clear();
  depth_samples_.clear();

  R_GtoI0_ = pending->R_GtoI0;
  p_I0inG_ = pending->p_I0inG;
  pointcloud_anchor_timestamp_ = pending->pointcloud_anchor_timestamp;
  for (int index = 0; index < 4; ++index)
    anchor_q_[index] = pending->anchor_quaternion(index);
  anchor_set_ = true;
  model_anchor_ = pending->model_anchor;
  relative_translations_.reset(pending->model_session_epoch);
  last_relative_translation_factor_count_ = 0;
  last_marginalized_relative_translation_factor_count_ = 0;
  last_discarded_relative_translation_factor_count_ = 0;
  scale_param_ = pending->metric_scale;
  scale_init_ = true;
  initial_metric_scale_ = pending->metric_scale;
  initial_metric_scale_valid_ = true;
  scale_random_walk_time_ = std::numeric_limits<double>::quiet_NaN();
  seed_sim3_from_direct_identity();
  depth_scale_states_.clear();
  depth_scale_observations_.clear();
  pc_cam_vals_.setZero();
  pc_fisheye_ = false;
  pc_intr_set_ = false;
  last_depth_scale_factor_count_ = 0;
  last_depth_scale_frame_count_ = 0;
  last_dense_factor_count_ = 0;
  last_klt_reprojection_factor_count_ = 0;
  last_marginalized_visual_factor_count_ = 0;
  last_marginalized_klt_factor_count_ = 0;
  last_marginalized_model_factor_count_ = 0;
  last_discarded_model_factor_count_ = 0;
  last_eligible_klt_track_count_ = 0;
  last_solver_time_budget_ = std::numeric_limits<double>::quiet_NaN();
  last_solver_iteration_count_ = 0;
  last_solver_termination_ = "NOT_RUN";
  last_solver_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  last_solver_attempted_step_count_ = 0;
  last_solver_successful_step_count_ = 0;
  last_solver_unsuccessful_step_count_ = 0;
  last_solver_action_ = "NONE";
  last_solver_stop_reason_ = "NOT_RUN";
  last_solver_summary_message_ = "not run";
  last_marginalization_attempted_ = false;
  last_marginalization_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  last_marginalization_success_ = false;
  last_marginalization_reason_ = "NOT_RUN";
  last_marginalization_target_timestamp_ = std::numeric_limits<double>::quiet_NaN();

  pending->view->revision = optimizer_state_revision_.fetch_add(1, std::memory_order_relaxed) + 1;
  std::shared_ptr<const OptimizerStateView> immutable_view = pending->view;
  std::atomic_store_explicit(&optimizer_state_view_, std::move(immutable_view), std::memory_order_release);
}

bool UpdaterOptimize::append_state(double timestamp, const Eigen::Vector4d &q_GtoI, const Eigen::Vector3d &p_IinG,
                                   const Eigen::Vector3d &v_IinG, const Eigen::Vector3d &bg, const Eigen::Vector3d &ba,
                                   std::string *diagnostic) {
  std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
  if (staged_initialization_ != nullptr)
    return reject_initialization_install("cannot append a state while an initialization graph is staged", diagnostic);
  if (!std::isfinite(timestamp) || !q_GtoI.allFinite() || std::abs(q_GtoI.norm() - 1.0) > 1e-6 || !p_IinG.allFinite() ||
      !v_IinG.allFinite() || !bg.allFinite() || !ba.allFinite()) {
    return reject_initialization_install("optimizer state contains an invalid timestamp, quaternion, or vector", diagnostic);
  }
  if (retained_state_capacity_ == 0)
    return reject_initialization_install("optimizer window capacity is not initialized", diagnostic);
  if (!win.empty() && timestamp <= win.rbegin()->first)
    return reject_initialization_install("optimizer state timestamp is not strictly newer than the active window", diagnostic);
  if (win.size() >= retained_state_capacity_ + 1)
    return reject_initialization_install("optimizer window already contains its one allowed overfull state", diagnostic);

  std::shared_ptr<CloneBlocks> block = std::make_shared<CloneBlocks>();
  Eigen::Map<Eigen::Vector4d> orientation(block->ori);
  Eigen::Map<Eigen::Vector3d> position(block->pos);
  Eigen::Map<Eigen::Vector3d> velocity(block->vel);
  Eigen::Map<Eigen::Vector3d> gyro_bias(block->bg);
  Eigen::Map<Eigen::Vector3d> accel_bias(block->ba);
  orientation = q_GtoI;
  position = p_IinG;
  velocity = v_IinG;
  gyro_bias = bg;
  accel_bias = ba;
  win.emplace(timestamp, std::move(block));
  publish_optimizer_state_view();
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool UpdaterOptimize::queue_retained_window_growth(std::string *diagnostic) {
  std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
  if (staged_initialization_ != nullptr)
    return reject_initialization_install("cannot grow the optimizer window while an initialization graph is staged", diagnostic);
  if (retained_state_capacity_ == 0)
    return reject_initialization_install("optimizer window capacity is not initialized", diagnostic);
  if (win.size() != retained_state_capacity_ + 1)
    return reject_initialization_install("window growth requires exactly one appended state", diagnostic);
  if (!window_transaction_idle())
    return reject_initialization_install("optimizer window already has a pending transaction", diagnostic);

  pending_retained_window_growth_ = true;
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool UpdaterOptimize::commit_marginalized_state(double timestamp, std::string *diagnostic) {
  const auto pending_commit = std::find_if(marginalized_states_pending_commit_.begin(), marginalized_states_pending_commit_.end(),
                                           [timestamp](double candidate) { return std::abs(candidate - timestamp) < 1e-9; });
  if (pending_commit == marginalized_states_pending_commit_.end())
    return reject_initialization_install("state has no successful marginalization awaiting commit", diagnostic);
  const auto state = std::find_if(win.begin(), win.end(), [timestamp](const auto &entry) {
    return std::abs(entry.first - timestamp) < 1e-9;
  });
  if (state == win.end())
    return reject_initialization_install("marginalized state is absent from the optimizer window", diagnostic);

  erase_pointcloud_timestamp(state->first);
  relative_translations_.retire(state->first);
  win.erase(state);
  marginalized_states_pending_commit_.erase(pending_commit);
  publish_optimizer_state_view();
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

void UpdaterOptimize::require_graph_reset(const std::string &reason) {
  if (graph_reset_required_)
    return;
  graph_reset_required_ = true;
  graph_reset_reason_ = reason;
  PRINT_ERROR(RED "[%s]: graph reset required: %s\n" RESET,
              detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", reason.c_str());
}

void UpdaterOptimize::set_scale_initial_guess(double scale) {
  if (!std::isfinite(scale) || scale <= 1e-5)
    return;
  scale_param_ = scale;
  scale_init_ = true;
  initial_metric_scale_ = scale;
  initial_metric_scale_valid_ = true;
  scale_random_walk_time_ = std::numeric_limits<double>::quiet_NaN();
}

UpdaterOptimize::KltObservationVector UpdaterOptimize::collect_active_klt_observations(
    const ov_core::Feature &feature, const std::vector<double> &active_times,
    const std::unordered_set<size_t> &active_camera_ids) {
  KltObservationVector observations;
  for (const auto &camera_timestamps : feature.timestamps) {
    const size_t camera_id = camera_timestamps.first;
    if (active_camera_ids.count(camera_id) == 0)
      continue;
    const auto camera_uvs = feature.uvs.find(camera_id);
    const auto camera_uvs_norm = feature.uvs_norm.find(camera_id);
    if (camera_uvs == feature.uvs.end() || camera_uvs_norm == feature.uvs_norm.end())
      continue;
    const size_t measurement_count =
        std::min(camera_timestamps.second.size(), std::min(camera_uvs->second.size(), camera_uvs_norm->second.size()));
    for (size_t measurement_index = 0; measurement_index < measurement_count; ++measurement_index) {
      const double timestamp = camera_timestamps.second[measurement_index];
      const bool active = std::any_of(active_times.begin(), active_times.end(), [timestamp](double active_time) {
        return std::abs(active_time - timestamp) < 1e-9;
      });
      const Eigen::VectorXf &uv = camera_uvs->second[measurement_index];
      const Eigen::VectorXf &uv_norm = camera_uvs_norm->second[measurement_index];
      if (!active || uv.size() < 2 || uv_norm.size() < 2 || !std::isfinite(uv(0)) || !std::isfinite(uv(1)) ||
          !std::isfinite(uv_norm(0)) || !std::isfinite(uv_norm(1)))
        continue;
      KltObservation observation;
      observation.camera_id = camera_id;
      observation.timestamp = timestamp;
      observation.uv = Eigen::Vector2d(uv(0), uv(1));
      observation.uv_norm = Eigen::Vector2d(uv_norm(0), uv_norm(1));
      observations.push_back(observation);
    }
  }
  std::sort(observations.begin(), observations.end(), [](const KltObservation &lhs, const KltObservation &rhs) {
    if (std::abs(lhs.timestamp - rhs.timestamp) >= 1e-9)
      return lhs.timestamp < rhs.timestamp;
    return lhs.camera_id < rhs.camera_id;
  });
  return observations;
}

UpdaterOptimize::KltObservationCache UpdaterOptimize::build_active_klt_observation_cache(
    const std::vector<std::shared_ptr<ov_core::Feature>> &features, const std::vector<double> &active_times,
    const std::unordered_set<size_t> &active_camera_ids) {
  KltObservationCache observations_by_feature;
  observations_by_feature.reserve(features.size());
  for (const auto &feature : features) {
    if (feature == nullptr || observations_by_feature.count(feature.get()) != 0)
      continue;
    observations_by_feature.emplace(
        feature.get(), collect_active_klt_observations(*feature, active_times, active_camera_ids));
  }
  return observations_by_feature;
}

bool UpdaterOptimize::klt_observations_touch_timestamp(const KltObservationVector &observations, double timestamp) {
  return std::any_of(observations.begin(), observations.end(), [timestamp](const KltObservation &observation) {
    return std::abs(observation.timestamp - timestamp) < 1e-9;
  });
}

bool UpdaterOptimize::klt_track_is_initializable(const KltObservationVector &observations,
                                                  const std::vector<double> &clonetimes) {
  if (observations.size() < 2 || clonetimes.size() < 3)
    return false;
  const auto first_clone = std::find_if(clonetimes.begin(), clonetimes.end(), [&](double timestamp) {
    return std::abs(timestamp - observations.front().timestamp) < 1e-9;
  });
  return first_clone != clonetimes.end() &&
         static_cast<size_t>(std::distance(clonetimes.begin(), first_clone)) < clonetimes.size() - 2;
}

double UpdaterOptimize::pending_action_solver_time_budget() const {
  const bool marginalizing_oldest =
      !pending_marginalizations_.empty() && pending_marginalizations_.front().mode == StreamVinsMarginalization::MARGIN_OLD;
  return max_solver_time * (marginalizing_oldest ? marginalize_old_solver_time_ratio : 1.0);
}

std::string UpdaterOptimize::pending_action_name() const {
  if (pending_retained_window_growth_)
    return "GROW_WINDOW";
  if (pending_marginalizations_.empty())
    return "NONE";
  return pending_marginalizations_.front().mode == StreamVinsMarginalization::MARGIN_OLD ? "MARGIN_OLD"
                                                                                         : "MARGIN_SECOND_NEW";
}

std::vector<UpdaterOptimize::LandmarkSnapshot> UpdaterOptimize::landmark_snapshot() const {
  std::vector<LandmarkSnapshot> snapshot;
  snapshot.reserve(landmarks_.size());
  for (const auto &entry : landmarks_) {
    if (entry.second == nullptr || entry.second->status != LandmarkStatus::ACTIVE || !entry.second->initialized)
      continue;
    LandmarkSnapshot item;
    item.feature_id = entry.first;
    item.generation = entry.second->generation;
    if (!landmark_global_position(*entry.second, item.xyz))
      continue;
    snapshot.push_back(item);
  }
  std::sort(snapshot.begin(), snapshot.end(), [](const LandmarkSnapshot &lhs, const LandmarkSnapshot &rhs) {
    return lhs.feature_id < rhs.feature_id;
  });
  return snapshot;
}

bool UpdaterOptimize::landmark_global_position(const LandmarkBlocks &landmark,
                                                Eigen::Vector3d &global_position) const {
  if (!landmark.inverse_depth_initialized || !std::isfinite(landmark.inverse_depth[0]) ||
      landmark.inverse_depth[0] <= 1e-12 || !landmark.anchor_bearing.allFinite()) {
    return false;
  }
  const auto host_clone = win.find(landmark.anchor_timestamp);
  const auto host_calibration = calib_blk.find(landmark.anchor_camera_id);
  if (host_clone == win.end() || host_clone->second == nullptr ||
      host_calibration == calib_blk.end() || host_calibration->second == nullptr) {
    return false;
  }
  const Eigen::Matrix3d host_R_GtoI =
      quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(host_clone->second->ori));
  const Eigen::Matrix3d host_R_ItoC =
      quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(host_calibration->second->ori));
  const Eigen::Vector3d host_p_IinG =
      Eigen::Map<const Eigen::Vector3d>(host_clone->second->pos);
  const Eigen::Vector3d host_p_IinC =
      Eigen::Map<const Eigen::Vector3d>(host_calibration->second->pos);
  const Eigen::Vector3d host_point_imu = host_R_ItoC.transpose() *
                                         (landmark.anchor_bearing / landmark.inverse_depth[0] -
                                          host_p_IinC);
  global_position = host_p_IinG + host_R_GtoI.transpose() * host_point_imu;
  return global_position.allFinite();
}

bool UpdaterOptimize::initialize_inverse_depth_from_global(
    LandmarkBlocks &landmark, const KltObservation &anchor_observation,
    const Eigen::Vector3d &global_position) {
  if (!global_position.allFinite() || !anchor_observation.uv_norm.allFinite()) {
    return false;
  }
  const auto host_clone = win.find(anchor_observation.timestamp);
  const auto host_calibration = calib_blk.find(anchor_observation.camera_id);
  if (host_clone == win.end() || host_clone->second == nullptr ||
      host_calibration == calib_blk.end() || host_calibration->second == nullptr) {
    return false;
  }
  const Eigen::Matrix3d host_R_GtoI =
      quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(host_clone->second->ori));
  const Eigen::Matrix3d host_R_ItoC =
      quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(host_calibration->second->ori));
  const Eigen::Vector3d host_p_IinG =
      Eigen::Map<const Eigen::Vector3d>(host_clone->second->pos);
  const Eigen::Vector3d host_p_IinC =
      Eigen::Map<const Eigen::Vector3d>(host_calibration->second->pos);
  const Eigen::Vector3d point_camera =
      host_R_ItoC * host_R_GtoI * (global_position - host_p_IinG) + host_p_IinC;
  if (!point_camera.allFinite() || point_camera.z() <= 1e-8)
    return false;

  landmark.inverse_depth[0] = 1.0 / point_camera.z();
  landmark.anchor_bearing = Eigen::Vector3d(anchor_observation.uv_norm.x(),
                                             anchor_observation.uv_norm.y(), 1.0);
  landmark.anchor_timestamp = anchor_observation.timestamp;
  landmark.anchor_camera_id = anchor_observation.camera_id;
  landmark.inverse_depth_initialized = std::isfinite(landmark.inverse_depth[0]);
  Eigen::Map<Eigen::Vector3d>(landmark.xyz) = global_position;
  return landmark.inverse_depth_initialized;
}

bool UpdaterOptimize::reanchor_inverse_depth_landmark(LandmarkBlocks &landmark,
                                                       const KltObservation &new_anchor) {
  Eigen::Vector3d global_position;
  if (!landmark_global_position(landmark, global_position))
    return false;
  return initialize_inverse_depth_from_global(landmark, new_anchor, global_position);
}

std::vector<size_t> UpdaterOptimize::reanchor_landmarks_after_state_marginalization(
    double removed_timestamp,
    const std::vector<std::shared_ptr<ov_core::Feature>> &features,
    const KltObservationCache &observation_cache) {
  std::vector<size_t> retirements;

  for (const auto &feature : features) {
    if (feature == nullptr)
      continue;
    const auto landmark_entry = landmarks_.find(feature->featid);
    if (landmark_entry == landmarks_.end() || landmark_entry->second == nullptr)
      continue;
    LandmarkBlocks &landmark = *landmark_entry->second;
    if (!landmark.initialized || landmark.status != LandmarkStatus::ACTIVE ||
        !landmark.inverse_depth_initialized ||
        std::abs(landmark.anchor_timestamp - removed_timestamp) >= 1e-9) {
      continue;
    }
    const auto cached = observation_cache.find(feature.get());
    if (cached == observation_cache.end()) {
      landmark.status = LandmarkStatus::FAILED;
      retirements.push_back(feature->featid);
      continue;
    }
    const auto new_anchor = std::find_if(
        cached->second.begin(), cached->second.end(), [&](const KltObservation &observation) {
          return std::abs(observation.timestamp - removed_timestamp) >= 1e-9 &&
                 win.find(observation.timestamp) != win.end();
        });
    if (new_anchor == cached->second.end() || !reanchor_inverse_depth_landmark(landmark, *new_anchor)) {
      landmark.status = LandmarkStatus::FAILED;
      retirements.push_back(feature->featid);
      continue;
    }
    Eigen::Vector3d reanchored_global;
    if (landmark_global_position(landmark, reanchored_global))
      feature->p_FinG = reanchored_global;
  }
  return retirements;
}

bool UpdaterOptimize::is_inverse_depth_host_observation(
    const LandmarkBlocks &landmark, const KltObservation &observation) const {
  return landmark.inverse_depth_initialized &&
         std::abs(landmark.anchor_timestamp - observation.timestamp) < 1e-9 &&
         landmark.anchor_camera_id == observation.camera_id;
}

ceres::CostFunction *UpdaterOptimize::make_landmark_reprojection_factor(
    LandmarkBlocks &landmark, const KltObservation &observation, double pixel_sigma,
    std::vector<double *> &parameters) const {
  parameters.clear();
  const auto target_clone = win.find(observation.timestamp);
  const auto target_calibration = calib_blk.find(observation.camera_id);
  if (target_clone == win.end() || target_clone->second == nullptr ||
      target_calibration == calib_blk.end() || target_calibration->second == nullptr) {
    return nullptr;
  }
  if (!landmark.inverse_depth_initialized || is_inverse_depth_host_observation(landmark, observation))
    return nullptr;
  const auto host_clone = win.find(landmark.anchor_timestamp);
  const auto host_calibration = calib_blk.find(landmark.anchor_camera_id);
  if (host_clone == win.end() || host_clone->second == nullptr ||
      host_calibration == calib_blk.end() || host_calibration->second == nullptr) {
    return nullptr;
  }
  const bool same_pose = std::abs(landmark.anchor_timestamp - observation.timestamp) < 1e-9;
  if (time_offset_online_enabled && !same_pose) {
    Eigen::Vector3d host_omega, target_omega;
    if (!window_angular_velocity(landmark.anchor_timestamp, host_omega) ||
        !window_angular_velocity(observation.timestamp, target_omega))
      return nullptr;
    parameters = {host_clone->second->ori, host_clone->second->pos,
                  target_clone->second->ori, target_clone->second->pos,
                  landmark.inverse_depth, target_calibration->second->ori,
                  target_calibration->second->pos, target_calibration->second->cam, const_cast<double *>(td_param_)};
    return new Factor_ImageReprojAnchoredInverseDepthTd(
        observation.uv, pixel_sigma, target_calibration->second->fisheye, landmark.anchor_bearing,
        Eigen::Map<const Eigen::Vector4d>(host_calibration->second->ori),
        Eigen::Map<const Eigen::Vector3d>(host_calibration->second->pos), host_omega, target_omega,
        Eigen::Map<const Eigen::Vector3d>(host_clone->second->vel), Eigen::Map<const Eigen::Vector3d>(target_clone->second->vel));
  }
  if (same_pose) {
    parameters = {landmark.inverse_depth, target_calibration->second->ori,
                  target_calibration->second->pos, target_calibration->second->cam};
  } else {
    parameters = {host_clone->second->ori, host_clone->second->pos,
                  target_clone->second->ori, target_clone->second->pos,
                  landmark.inverse_depth, target_calibration->second->ori,
                  target_calibration->second->pos, target_calibration->second->cam};
  }
  return new Factor_ImageReprojAnchoredInverseDepth(
      observation.uv, pixel_sigma, target_calibration->second->fisheye,
      landmark.anchor_bearing,
      Eigen::Map<const Eigen::Vector4d>(host_calibration->second->ori),
      Eigen::Map<const Eigen::Vector3d>(host_calibration->second->pos), same_pose);
}

bool UpdaterOptimize::window_angular_velocity(double t_cam, Eigen::Vector3d &omega_I) const {
  const auto state = win.find(t_cam);
  if (state == win.end() || state->second == nullptr)
    return false;
  const double t_imu = t_cam + nominal_time_offset_;
  std::lock_guard<std::mutex> lck(imu_data_mtx);
  if (imu_data.size() < 2)
    return false;
  auto upper = std::lower_bound(imu_data.begin(), imu_data.end(), t_imu,
                                [](const ov_core::ImuData &sample, double t) { return sample.timestamp < t; });
  if (upper == imu_data.begin())
    upper = std::next(upper);
  if (upper == imu_data.end())
    upper = std::prev(upper);
  const auto lower = std::prev(upper);
  const double span = upper->timestamp - lower->timestamp;
  const double alpha = span > 0.0 ? std::min(1.0, std::max(0.0, (t_imu - lower->timestamp) / span)) : 0.0;
  omega_I = (1.0 - alpha) * lower->wm + alpha * upper->wm - Eigen::Map<const Eigen::Vector3d>(state->second->bg);
  return omega_I.allFinite();
}

void UpdaterOptimize::build_depth_scale_observations(ceres::Problem &problem,
                                                     const std::vector<std::shared_ptr<ov_core::Feature>> &feature_vec,
                                                     const KltObservationCache &klt_observation_cache) {
  depth_scale_observations_.clear();
  last_depth_scale_factor_count_ = 0;
  last_depth_scale_link_factor_count_ = 0;
  last_depth_scale_frame_count_ = 0;
  for (auto it = depth_scale_states_.begin(); it != depth_scale_states_.end();) {
    if (win.find(it->first) == win.end()) {
      it = depth_scale_states_.erase(it);
    } else {
      it->second.landmarks = 0;
      it->second.observed = false;
      ++it;
    }
  }
  const auto calibration = calib_blk.find(0);
  if (calibration == calib_blk.end() || calibration->second == nullptr)
    return;
  const Eigen::Matrix3d R_ItoC = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(calibration->second->ori));
  const Eigen::Vector3d p_IinC = Eigen::Map<const Eigen::Vector3d>(calibration->second->pos);
  const double focal_px = calibration->second->cam[0];
  const double min_parallax = depth_scale.min_parallax_deg * M_PI / 180.0;

  // The viewer anchor's acceptance rules, evaluated with the current blocks: window observations, reprojection RMS
  // over them, the landmark's depth in the frame, and its parallax between the frame and another window frame.
  struct WindowObservation {
    double timestamp = -1.0;
    Eigen::Vector3d ray = Eigen::Vector3d::Zero();
    double depth = 0.0;
  };
  std::vector<WindowObservation> window;
  for (const auto &feat : feature_vec) {
    if (feat == nullptr)
      continue;
    const auto landmark_it = landmarks_.find(feat->featid);
    if (landmark_it == landmarks_.end() || landmark_it->second == nullptr || !landmark_it->second->initialized ||
        landmark_it->second->status != LandmarkStatus::ACTIVE)
      continue;
    const auto track = depth_samples_.find(feat->featid);
    if (track == depth_samples_.end() || track->second.empty())
      continue;
    const auto cached = klt_observation_cache.find(feat.get());
    if (cached == klt_observation_cache.end())
      continue;
    Eigen::Vector3d point_global = Eigen::Vector3d::Zero();
    if (!landmark_global_position(*landmark_it->second, point_global))
      continue;
    window.clear();
    double squared_error = 0.0;
    for (const KltObservation &observation : cached->second) {
      if (observation.camera_id != 0)
        continue;
      const auto clone = win.find(observation.timestamp);
      if (clone == win.end() || clone->second == nullptr)
        continue;
      const Eigen::Matrix3d R_GtoI = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(clone->second->ori));
      const Eigen::Vector3d p_IinG = Eigen::Map<const Eigen::Vector3d>(clone->second->pos);
      const Eigen::Vector3d p_FinC = R_ItoC * (R_GtoI * (point_global - p_IinG)) + p_IinC;
      if (!p_FinC.allFinite() || !(p_FinC.z() > 1e-6))
        continue;
      const Eigen::Vector2d residual(p_FinC.x() / p_FinC.z() - observation.uv_norm.x(),
                                     p_FinC.y() / p_FinC.z() - observation.uv_norm.y());
      squared_error += residual.squaredNorm();
      const Eigen::Vector3d p_CinG = p_IinG - R_GtoI.transpose() * (R_ItoC.transpose() * p_IinC);
      window.push_back({observation.timestamp, (point_global - p_CinG).normalized(), p_FinC.z()});
    }
    if (window.size() < static_cast<size_t>(depth_scale.min_observations))
      continue;
    if (focal_px * std::sqrt(squared_error / static_cast<double>(window.size())) > depth_scale.max_reprojection_px)
      continue;
    for (const StreamDepthSample &sample : track->second) {
      if (!std::isfinite(sample.depth_camera) || !(sample.depth_camera > 0.0))
        continue;
      const auto at_frame = std::find_if(window.begin(), window.end(), [&](const WindowObservation &observation) {
        return std::abs(observation.timestamp - sample.timestamp) < 1e-6;
      });
      if (at_frame == window.end() || at_frame->depth < depth_scale.depth_min_m || at_frame->depth > depth_scale.depth_max_m)
        continue;
      double parallax = 0.0;
      for (const WindowObservation &other : window) {
        if (&other == &*at_frame)
          continue;
        parallax = std::max(parallax, std::acos(std::max(-1.0, std::min(1.0, at_frame->ray.dot(other.ray)))));
      }
      if (parallax < min_parallax)
        continue;
      DepthScaleObservation observation;
      observation.feature_id = feat->featid;
      observation.log_model_depth = std::log(sample.depth_camera);
      observation.log_ratio = std::log(at_frame->depth) - observation.log_model_depth;
      depth_scale_observations_[sample.timestamp].push_back(observation);
    }
  }

  // Seed a new state from the frame's own median log ratio (the viewer anchor's estimate); a frame with too few
  // landmarks takes a seeded neighbour instead.
  for (const auto &entry : depth_scale_observations_) {
    DepthScaleState &state = depth_scale_states_[entry.first];
    state.landmarks = entry.second.size();
    state.observed = state.landmarks >= static_cast<size_t>(depth_scale.min_landmarks);
    if (state.seeded)
      continue;
    std::vector<double> ratios;
    ratios.reserve(entry.second.size());
    for (const DepthScaleObservation &observation : entry.second)
      ratios.push_back(observation.log_ratio);
    double seed = median_of(ratios);
    if (!state.observed) {
      const auto self = depth_scale_states_.find(entry.first);
      if (self != depth_scale_states_.begin() && std::prev(self)->second.seeded)
        seed = std::prev(self)->second.log_scale[0];
      else if (std::next(self) != depth_scale_states_.end() && std::next(self)->second.seeded)
        seed = std::next(self)->second.log_scale[0];
    }
    if (!std::isfinite(seed))
      continue;
    state.log_scale[0] = seed;
    state.seeded = true;
    PRINT_DEBUG(BLUE "[OPT-DEPTH-SCALE]: seeded t=%.6f scale=%.5f landmarks=%zu\n" RESET, entry.first, std::exp(seed),
                state.landmarks);
  }
  last_depth_scale_frame_count_ = depth_scale_observations_.size();

  // The factors enter the main problem. They touch only blocks the problem already holds, and they are
  // never registered with the marginalization prior, so a retiring frame simply drops them.
  for (const auto &entry : depth_scale_observations_) {
    DepthScaleState &state = depth_scale_states_.at(entry.first);
    const auto clone = win.find(entry.first);
    if (!state.seeded || clone == win.end() || clone->second == nullptr || !problem.HasParameterBlock(clone->second->ori))
      continue;
    for (const DepthScaleObservation &observation : entry.second) {
      const auto landmark_it = landmarks_.find(observation.feature_id);
      if (landmark_it == landmarks_.end() || landmark_it->second == nullptr)
        continue;
      LandmarkBlocks &landmark = *landmark_it->second;
      if (!problem.HasParameterBlock(landmark.inverse_depth))
        continue;
      const double model_depth = std::exp(observation.log_model_depth);
      ceres::CostFunction *factor = nullptr;
      std::vector<double *> parameters;
      if (!landmark.inverse_depth_initialized)
        continue;
      const bool host_frame = landmark.anchor_camera_id == 0 && std::abs(landmark.anchor_timestamp - entry.first) < 1e-9;
      if (host_frame) {
        if (!(landmark.anchor_bearing.z() > 0.0))
          continue;
        factor = new Factor_DepthScaleLogHost(model_depth, depth_scale.weight, landmark.anchor_bearing.z());
        parameters = {landmark.inverse_depth, state.log_scale};
      } else {
        const auto host_clone = win.find(landmark.anchor_timestamp);
        const auto host_calibration = calib_blk.find(landmark.anchor_camera_id);
        if (host_clone == win.end() || host_clone->second == nullptr || host_calibration == calib_blk.end() ||
            host_calibration->second == nullptr || !problem.HasParameterBlock(host_clone->second->ori))
          continue;
        factor = new Factor_DepthScaleLogAnchoredInverseDepth(
            model_depth, depth_scale.weight, landmark.anchor_bearing,
            Eigen::Map<const Eigen::Vector4d>(host_calibration->second->ori),
            Eigen::Map<const Eigen::Vector3d>(host_calibration->second->pos));
        parameters = {host_clone->second->ori, host_clone->second->pos, landmark.inverse_depth,
                      state.log_scale,         clone->second->ori,     clone->second->pos,
                      calibration->second->ori, calibration->second->pos};
      }
      ceres::LossFunction *loss =
          depth_scale.robust_loss_delta > 0.0 ? new ceres::CauchyLoss(depth_scale.robust_loss_delta) : nullptr;
      problem.AddResidualBlock(factor, loss, parameters);
      last_depth_scale_factor_count_++;
    }
  }
  if (depth_scale.smoothness_weight > 0.0 && depth_scale_states_.size() > 1) {
    for (auto current = std::next(depth_scale_states_.begin()); current != depth_scale_states_.end(); ++current) {
      auto previous = std::prev(current);
      if (!previous->second.seeded || !current->second.seeded)
        continue;
      problem.AddResidualBlock(new Factor_DepthScaleLogSmoothness(depth_scale.smoothness_weight), nullptr,
                               previous->second.log_scale, current->second.log_scale);
    }
  }
  // Link to the pose scale. The gap between the two scales is common to the frames of one window, so the
  // information 1 / link_sigma^2 is that of the window's mean gap, shared equally among its seeded states.
  if (depth_scale.link_sigma > 0.0 && problem.HasParameterBlock(&scale_param_)) {
    size_t seeded_states = 0;
    for (const auto &entry : depth_scale_states_)
      seeded_states += entry.second.seeded ? 1 : 0;
    if (seeded_states > 0) {
      const double weight = 1.0 / (static_cast<double>(seeded_states) * depth_scale.link_sigma * depth_scale.link_sigma);
      for (auto &entry : depth_scale_states_) {
        if (!entry.second.seeded)
          continue;
        problem.AddResidualBlock(new Factor_DepthScaleLogLink(depth_scale.link_offset, weight), nullptr,
                                 entry.second.log_scale, &scale_param_);
        last_depth_scale_link_factor_count_++;
      }
    }
  }
}

void UpdaterOptimize::finish_depth_scale_states_after_main_solve() {
  if (depth_scale_states_.empty())
    return;
  for (const auto &entry : depth_scale_observations_) {
    const auto state = depth_scale_states_.find(entry.first);
    if (state != depth_scale_states_.end() && !entry.second.empty())
      state->second.updates++;
  }
  const auto &newest = *depth_scale_states_.rbegin();
  PRINT_DEBUG(BLUE "[OPT-DEPTH-SCALE]: mode=joint states=%zu frames=%zu factors=%zu newest_t=%.6f scale=%.5f landmarks=%zu "
                   "links=%zu\n" RESET,
              depth_scale_states_.size(), last_depth_scale_frame_count_,
              last_depth_scale_factor_count_, newest.first, std::exp(newest.second.log_scale[0]), newest.second.landmarks,
              last_depth_scale_link_factor_count_);
}

void UpdaterOptimize::retire_landmarks(const std::vector<size_t> &feature_ids) {
  bool changed = false;
  for (size_t feature_id : feature_ids) {
    changed = landmarks_.erase(feature_id) > 0 || changed;
    depth_samples_.erase(feature_id);
  }
  if (changed)
    publish_optimizer_state_view();
}

size_t UpdaterOptimize::active_landmark_count() const {
  return std::count_if(landmarks_.begin(), landmarks_.end(), [](const auto &entry) {
    return entry.second != nullptr && entry.second->initialized && entry.second->status == LandmarkStatus::ACTIVE;
  });
}

bool UpdaterOptimize::initialize_landmark_vins(const ov_core::Feature &feature, const KltObservationVector &observations,
                                               const std::vector<double> &clonetimes, LandmarkBlocks &landmark) {
  if (!klt_track_is_initializable(observations, clonetimes))
    return false;

  const KltObservation &anchor_observation = observations.front();
  const auto anchor_clone = win.find(anchor_observation.timestamp);
  const auto anchor_calibration = calib_blk.find(anchor_observation.camera_id);
  if (anchor_clone == win.end() || anchor_calibration == calib_blk.end())
    return false;

  const Eigen::Map<const Eigen::Vector4d> q_GtoI0(anchor_clone->second->ori);
  const Eigen::Map<const Eigen::Vector4d> q_ItoC0(anchor_calibration->second->ori);
  const Eigen::Map<const Eigen::Vector3d> p_I0inG(anchor_clone->second->pos);
  const Eigen::Map<const Eigen::Vector3d> p_IinC0(anchor_calibration->second->pos);
  const Eigen::Matrix3d R_GtoC0 = quat_2_Rot(q_ItoC0) * quat_2_Rot(q_GtoI0);
  const Eigen::Vector3d p_C0inG = p_I0inG - R_GtoC0.transpose() * p_IinC0;

  Eigen::MatrixXd design = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(2 * observations.size()), 4);
  size_t row = 0;
  for (const KltObservation &observation : observations) {
    const auto clone = win.find(observation.timestamp);
    const auto calibration = calib_blk.find(observation.camera_id);
    if (clone == win.end() || calibration == calib_blk.end())
      return false;
    const Eigen::Map<const Eigen::Vector4d> q_GtoI(clone->second->ori);
    const Eigen::Map<const Eigen::Vector4d> q_ItoC(calibration->second->ori);
    const Eigen::Map<const Eigen::Vector3d> p_IinG(clone->second->pos);
    const Eigen::Map<const Eigen::Vector3d> p_IinC(calibration->second->pos);
    const Eigen::Matrix3d R_GtoC = quat_2_Rot(q_ItoC) * quat_2_Rot(q_GtoI);
    const Eigen::Vector3d p_CinG = p_IinG - R_GtoC.transpose() * p_IinC;

    Eigen::Matrix<double, 3, 4> projection;
    projection.leftCols<3>() = R_GtoC * R_GtoC0.transpose();
    projection.rightCols<1>() = R_GtoC * (p_C0inG - p_CinG);
    const Eigen::Vector3d bearing(observation.uv_norm.x(), observation.uv_norm.y(), 1.0);
    design.row(static_cast<Eigen::Index>(row++)) = bearing.x() * projection.row(2) - projection.row(0);
    design.row(static_cast<Eigen::Index>(row++)) = bearing.y() * projection.row(2) - projection.row(1);
  }

  landmark.triangulation_attempts++;
  const Eigen::Vector4d homogeneous =
      Eigen::JacobiSVD<Eigen::MatrixXd>(design, Eigen::ComputeThinV).matrixV().rightCols<1>();
  Eigen::Vector3d point_in_anchor;
  if (!homogeneous.allFinite() || std::abs(homogeneous.w()) < 1e-12) {
    point_in_anchor = Eigen::Vector3d(anchor_observation.uv_norm.x(), anchor_observation.uv_norm.y(), 1.0) * 5.0;
  } else {
    point_in_anchor = homogeneous.head<3>() / homogeneous.w();
    if (!point_in_anchor.allFinite() || point_in_anchor.z() < 0.1)
      point_in_anchor = Eigen::Vector3d(anchor_observation.uv_norm.x(), anchor_observation.uv_norm.y(), 1.0) * 5.0;
  }
  const Eigen::Vector3d point_in_global = R_GtoC0.transpose() * point_in_anchor + p_C0inG;
  if (!point_in_global.allFinite())
    return false;

  landmark.feature_id = feature.featid;
  landmark.xyz[0] = point_in_global.x();
  landmark.xyz[1] = point_in_global.y();
  landmark.xyz[2] = point_in_global.z();
  landmark.status = LandmarkStatus::ACTIVE;
  landmark.initialized = true;
  landmark.first_seen = observations.front().timestamp;
  landmark.last_seen = observations.back().timestamp;
  if (!initialize_inverse_depth_from_global(landmark, anchor_observation, point_in_global)) {
    landmark.status = LandmarkStatus::COLLECTING;
    landmark.initialized = false;
    return false;
  }
  return true;
}

bool UpdaterOptimize::landmark_has_negative_anchor_depth(const LandmarkBlocks &landmark,
                                                         const KltObservationVector &observations) const {
  if (observations.empty())
    return false;
  if (!landmark.inverse_depth_initialized || !std::isfinite(landmark.inverse_depth[0]) ||
      landmark.inverse_depth[0] <= 0.0) {
    return true;
  }
  const KltObservation &anchor_observation = observations.front();
  const auto clone = win.find(anchor_observation.timestamp);
  const auto calibration = calib_blk.find(anchor_observation.camera_id);
  if (clone == win.end() || calibration == calib_blk.end())
    return false;
  const Eigen::Map<const Eigen::Vector4d> q_GtoI(clone->second->ori);
  const Eigen::Map<const Eigen::Vector4d> q_ItoC(calibration->second->ori);
  const Eigen::Map<const Eigen::Vector3d> p_IinG(clone->second->pos);
  const Eigen::Map<const Eigen::Vector3d> p_IinC(calibration->second->pos);
  Eigen::Vector3d point_in_global;
  if (!landmark_global_position(landmark, point_in_global))
    return true;
  const Eigen::Matrix3d R_GtoC = quat_2_Rot(q_ItoC) * quat_2_Rot(q_GtoI);
  const Eigen::Vector3d point_in_camera = R_GtoC * (point_in_global - p_IinG) + p_IinC;
  return point_in_camera.z() < 0.0;
}

size_t UpdaterOptimize::prune_feature_pc_obs(const std::unordered_set<size_t> &active_feature_ids) {
  size_t removed = 0;
  for (auto it = depth_samples_.begin(); it != depth_samples_.end();) {
    if (active_feature_ids.count(it->first) == 0) {
      it = depth_samples_.erase(it);
      removed++;
    } else {
      ++it;
    }
  }
  return removed;
}

void UpdaterOptimize::erase_pointcloud_timestamp(double timestamp) {
  kf_obs_.erase(timestamp);
  depth_scale_states_.erase(timestamp);
  depth_scale_observations_.erase(timestamp);
  for (auto track = depth_samples_.begin(); track != depth_samples_.end();) {
    auto &depth_samples = track->second;
    depth_samples.erase(std::remove_if(depth_samples.begin(), depth_samples.end(), [&](const StreamDepthSample &sample) {
                          return std::abs(sample.timestamp - timestamp) < 1e-6;
                        }),
                        depth_samples.end());
    if (depth_samples.empty())
      track = depth_samples_.erase(track);
    else
      ++track;
  }
}

void UpdaterOptimize::feed_imu(const ov_core::ImuData &message, double oldest_time) {
  std::lock_guard<std::mutex> staged_lock(staged_initialization_mtx_);
  std::lock_guard<std::mutex> imu_lock(imu_data_mtx);
  imu_data.emplace_back(message);
  if (staged_initialization_ != nullptr)
    staged_initialization_->imu_samples.emplace_back(message);
  if (oldest_time > 0) {
    const double cutoff = oldest_time - 0.10;
    auto prune = [cutoff](std::vector<ov_core::ImuData> &samples) {
      auto sample = samples.begin();
      while (sample != samples.end()) {
        if (sample->timestamp < cutoff)
          sample = samples.erase(sample);
        else
          ++sample;
      }
    };
    prune(imu_data);
    if (staged_initialization_ != nullptr) {
      const double pending_cutoff = std::min(cutoff, staged_initialization_->imu_retention_cutoff);
      auto pending_sample = staged_initialization_->imu_samples.begin();
      while (pending_sample != staged_initialization_->imu_samples.end()) {
        if (pending_sample->timestamp < pending_cutoff)
          pending_sample = staged_initialization_->imu_samples.erase(pending_sample);
        else
          ++pending_sample;
      }
    }
  }
}

//==================================================================================================
// Helper: build a CpiV1 preintegration between two clone times (IMU clock = cam time + t_off).
// Returns nullptr if there are not enough IMU readings spanning the interval.
//==================================================================================================
std::shared_ptr<ov_core::CpiV1> UpdaterOptimize::get_cpi(double t0_cam, double t1_cam, double t_off,
                                                        const Eigen::Vector3d &bg, const Eigen::Vector3d &ba) {
  std::vector<ov_core::ImuData> readings;
  {
    std::lock_guard<std::mutex> lck(imu_data_mtx);
    readings = Propagator::select_imu_readings(imu_data, t0_cam + t_off, t1_cam + t_off, false);
  }
  if (readings.size() < 2)
    return nullptr;
  const bool cacheable = std::isfinite(t0_cam) && std::isfinite(t1_cam) &&
                         std::isfinite(t_off) && bg.allFinite() && ba.allFinite();
  const auto key = std::make_pair(t0_cam, t1_cam);
  if (cacheable) {
    const auto cached = cpi_cache_.find(key);
    if (cached != cpi_cache_.end()) {
      const auto &entry = cached->second;
      const auto same_sample = [](const ov_core::ImuData &a, const ov_core::ImuData &b) {
        return std::memcmp(&a.timestamp, &b.timestamp, sizeof(double)) == 0 &&
               std::memcmp(a.wm.data(), b.wm.data(), 3 * sizeof(double)) == 0 &&
               std::memcmp(a.am.data(), b.am.data(), 3 * sizeof(double)) == 0;
      };
      if (std::memcmp(&t_off, &entry.time_offset, sizeof(double)) == 0 &&
          std::memcmp(bg.data(), entry.cpi->b_w_lin.data(), 3 * sizeof(double)) == 0 &&
          std::memcmp(ba.data(), entry.cpi->b_a_lin.data(), 3 * sizeof(double)) == 0 &&
          readings.size() == entry.readings.size() &&
          std::equal(readings.begin(), readings.end(), entry.readings.begin(), same_sample)) {
        ++cpi_cache_hits_;
        return entry.cpi;
      }
    }
    ++cpi_cache_misses_;
  }
  auto cpi = std::make_shared<ov_core::CpiV1>(_sigma_w, _sigma_wb, _sigma_a, _sigma_ab, true);
  cpi->setLinearizationPoints(bg, ba);
  for (size_t k = 0; k + 1 < readings.size(); k++) {
    cpi->feed_IMU(readings[k].timestamp, readings[k + 1].timestamp, readings[k].wm, readings[k].am, readings[k + 1].wm, readings[k + 1].am);
  }
  if (cacheable)
    cpi_cache_[key] = {t_off, std::move(readings), cpi};
  return cpi;
}

double UpdaterOptimize::global_gauge_restore_yaw(const Eigen::Matrix3d &body_to_global_before,
                                                 const Eigen::Matrix3d &body_to_global_after) {
  // The best-fit rotation about gravity, defined for any IMU mounting. The heading of the body x axis is not:
  // where that axis is near gravity, it swings by tens of degrees under a sub-degree tilt update.
  const Eigen::Matrix3d delta = body_to_global_before * body_to_global_after.transpose();
  return std::atan2(delta(1, 0) - delta(0, 1), delta(0, 0) + delta(1, 1));
}

void UpdaterOptimize::restore_global_gauge(const Eigen::Matrix3d &oldest_rotation_before,
                                           const Eigen::Vector3d &oldest_position_before,
                                           bool transform_pointcloud_anchor) {
  if (win.empty())
    return;
  const CloneBlocks &oldest = *win.begin()->second;
  const Eigen::Matrix3d oldest_rotation_after = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(oldest.ori));
  const Eigen::Vector3d oldest_position_after = Eigen::Map<const Eigen::Vector3d>(oldest.pos);
  const Eigen::Matrix3d oldest_body_to_global_before = oldest_rotation_before.transpose();
  const Eigen::Matrix3d oldest_body_to_global_after = oldest_rotation_after.transpose();
  const Eigen::Matrix3d global_restore = ov_core::rot_z(global_gauge_restore_yaw(
      oldest_body_to_global_before, oldest_body_to_global_after));
  for (auto &entry : win) {
    CloneBlocks &block = *entry.second;
    const Eigen::Matrix3d rotation = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(block.ori)) * global_restore.transpose();
    const Eigen::Vector4d quaternion = rot_2_quat(rotation);
    const Eigen::Vector3d position = global_restore * (Eigen::Map<const Eigen::Vector3d>(block.pos) - oldest_position_after) +
                                     oldest_position_before;
    const Eigen::Vector3d velocity = global_restore * Eigen::Map<const Eigen::Vector3d>(block.vel);
    Eigen::Map<Eigen::Vector4d>(block.ori) = quaternion;
    Eigen::Map<Eigen::Vector3d>(block.pos) = position;
    Eigen::Map<Eigen::Vector3d>(block.vel) = velocity;
  }
  for (auto &entry : landmarks_) {
    if (entry.second == nullptr || !entry.second->initialized || entry.second->inverse_depth_initialized)
      continue;
    const Eigen::Vector3d point(entry.second->xyz[0], entry.second->xyz[1], entry.second->xyz[2]);
    const Eigen::Vector3d restored = global_restore * (point - oldest_position_after) + oldest_position_before;
    entry.second->xyz[0] = restored.x();
    entry.second->xyz[1] = restored.y();
    entry.second->xyz[2] = restored.z();
  }
  if (anchor_set_ && transform_pointcloud_anchor) {
    R_GtoI0_ = R_GtoI0_ * global_restore.transpose();
    p_I0inG_ = global_restore * (p_I0inG_ - oldest_position_after) + oldest_position_before;
    const Eigen::Vector4d anchor_quaternion = rot_2_quat(R_GtoI0_);
    for (int index = 0; index < 4; ++index)
      anchor_q_[index] = anchor_quaternion(index);
  }
}

bool UpdaterOptimize::synchronize_pointcloud_anchor_from_live_clone() {
  if (!anchor_set_ || !std::isfinite(pointcloud_anchor_timestamp_))
    return false;
  const auto anchor_clone = win.find(pointcloud_anchor_timestamp_);
  if (anchor_clone == win.end() || anchor_clone->second == nullptr)
    return false;
  const CloneBlocks &block = *anchor_clone->second;
  R_GtoI0_ = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(block.ori));
  p_I0inG_ = Eigen::Map<const Eigen::Vector3d>(block.pos);
  const Eigen::Vector4d anchor_quaternion = rot_2_quat(R_GtoI0_);
  for (int index = 0; index < 4; ++index)
    anchor_q_[index] = anchor_quaternion(index);
  return true;
}

void UpdaterOptimize::update(std::shared_ptr<State> state, std::vector<std::shared_ptr<ov_core::Feature>> &feature_vec) {

  ready_marginalizations_.clear();
  ready_retained_window_growths_.clear();
  last_depth_scale_factor_count_ = 0;
  last_depth_scale_frame_count_ = 0;
  last_dense_factor_count_ = 0;
  last_relative_translation_factor_count_ = 0;
  last_marginalized_relative_translation_factor_count_ = 0;
  last_discarded_relative_translation_factor_count_ = 0;
  last_klt_reprojection_factor_count_ = 0;
  last_marginalized_visual_factor_count_ = 0;
  last_marginalized_klt_factor_count_ = 0;
  last_marginalized_model_factor_count_ = 0;
  last_discarded_model_factor_count_ = 0;
  last_eligible_klt_track_count_ = 0;
  last_solver_time_budget_ = std::numeric_limits<double>::quiet_NaN();
  last_solver_iteration_count_ = 0;
  last_solver_termination_ = "NOT_RUN";
  last_solver_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  last_solver_attempted_step_count_ = 0;
  last_solver_successful_step_count_ = 0;
  last_solver_unsuccessful_step_count_ = 0;
  last_solver_action_ = "NONE";
  last_solver_stop_reason_ = "NOT_RUN";
  last_solver_summary_message_ = "not run";
  last_marginalization_attempted_ = false;
  last_marginalization_wall_time_ = std::numeric_limits<double>::quiet_NaN();
  last_marginalization_success_ = false;
  last_marginalization_reason_ = "NOT_RUN";
  last_marginalization_target_timestamp_ = std::numeric_limits<double>::quiet_NaN();
  last_scale_random_walk_sigma_ = std::numeric_limits<double>::quiet_NaN();
  ScaleFilterStep scale_filter_step;
  if (graph_reset_required_)
    return;
  if ((!std::isfinite(model_relative_translation_weight) || model_relative_translation_weight <= 0.0 ||
       !std::isfinite(model_relative_translation_robust_loss_delta) || model_relative_translation_robust_loss_delta < 0.0 ||
       !std::isfinite(model_relative_translation_maximum_interval) || model_relative_translation_maximum_interval <= 0.0 ||
       !std::isfinite(model_relative_translation_minimum_displacement_m) || model_relative_translation_minimum_displacement_m < 0.0 ||
       !std::isfinite(model_relative_translation_sigma_model) || model_relative_translation_sigma_model <= 0.0)) {
    require_graph_reset("invalid camera-local model displacement options");
    return;
  }
  if (!marginalized_states_pending_commit_.empty())
    return;
  if (win.size() < 3)
    return;

  boost::posix_time::ptime rT0 = boost::posix_time::microsec_clock::local_time();

  //=================================================================================================
  // 0. Optimizer-owned window times + fixed host constants
  //=================================================================================================
  std::vector<double> clonetimes;
  clonetimes.reserve(win.size());
  for (const auto &entry : win)
    clonetimes.push_back(entry.first);
  const double oldest_time = clonetimes.front();
  const double newest_time = clonetimes.back();
  const double t_off = state->_calib_dt_CAMtoIMU->value()(0);
  nominal_time_offset_ = t_off;
  for (auto entry = cpi_cache_.begin(); entry != cpi_cache_.end();) {
    const auto start = std::lower_bound(clonetimes.begin(), clonetimes.end(), entry->first.first);
    if (start == clonetimes.end() || *start != entry->first.first || std::next(start) == clonetimes.end() ||
        *std::next(start) != entry->first.second || entry->second.time_offset != t_off)
      entry = cpi_cache_.erase(entry);
    else
      ++entry;
  }

  if (std::abs(state->_timestamp - newest_time) > 1e-9) {
    require_graph_reset("host newest IMU timestamp does not match the optimizer-owned newest state");
    return;
  }

  //=================================================================================================
  // 1. Snapshot fixed raw-camera calibration. Window states arrive only through initialization or
  //    append_state(); State::_clones_IMU is deliberately not consulted.
  //=================================================================================================
  // Calibration (allocate once, constant)
  for (const auto &cpair : state->_calib_IMUtoCAM) {
    size_t cid = cpair.first;
    if (calib_blk.find(cid) != calib_blk.end())
      continue;
    auto cb = std::make_shared<CalibBlocks>();
    Eigen::Vector4d q_ItoC = cpair.second->quat();
    Eigen::Vector3d p_IinC = cpair.second->pos();
    Eigen::MatrixXd intr = state->_cam_intrinsics.at(cid)->value();
    for (int j = 0; j < 4; j++)
      cb->ori[j] = cb->ori_nominal[j] = q_ItoC(j);
    for (int j = 0; j < 3; j++)
      cb->pos[j] = cb->pos_nominal[j] = p_IinC(j);
    for (int j = 0; j < 8; j++)
      cb->cam[j] = cb->cam_nominal[j] = intr(j, 0);
    cb->fisheye = (std::dynamic_pointer_cast<ov_core::CamEqui>(state->_cam_intrinsics_cameras.at(cid)) != nullptr);
    calib_blk[cid] = cb;
  }

  // Reset safety: a prior whose anchor vanished indicates a broken optimizer-owned transaction.
  if (last_marg != nullptr && win.find(last_marg_time) == win.end()) {
    require_graph_reset("persistent prior anchor is absent from the optimizer-owned window");
    return;
  }

  // Factor families: shared KLT reprojection, the dense Feature-Free point-cloud factors through the
  // window-shared Sim(3), the Pose Constraint and the Depth scale state.
  if (!model_anchor_.valid() || model_anchor_.timestamp_cam != pointcloud_anchor_timestamp_) {
    require_graph_reset("source-frame Sim3 requires a fixed, timestamp-matched initialization model anchor");
    return;
  }
  // VioManager should provide the model C0 anchor pose from initialization. Fall back to the oldest
  // optimizer state only when set_anchor was not called.
  if (!anchor_set_) {
    R_GtoI0_ = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(win.at(oldest_time)->ori));
    p_I0inG_ = Eigen::Map<const Eigen::Vector3d>(win.at(oldest_time)->pos);
    pointcloud_anchor_timestamp_ = oldest_time;
    anchor_set_ = true;
    PRINT_WARNING(YELLOW "[%s]: model anchor pose captured from oldest optimizer state (set_anchor not called)\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT");
  }
  // Initialize the shared geometry/motion scale. The local motion factor needs no fixed anchor.
  if (!scale_init_) {
    scale_param_ = initial_metric_scale_;
    scale_init_ = true;
    initial_metric_scale_valid_ = true;
    scale_random_walk_time_ = std::numeric_limits<double>::quiet_NaN();
  }
  // Drop point-cloud observations for keyframes that left the window
  for (auto it = kf_obs_.begin(); it != kf_obs_.end();) {
    if (win.find(it->first) == win.end())
      it = kf_obs_.erase(it);
    else
      ++it;
  }

  //=================================================================================================
  // 2. Initialize only previously unknown landmarks. Active blocks keep their last optimized value.
  // Initialization hands off global XYZ; the inverse-depth runtime converts that value once fixed
  // camera calibration and the feature's first active observation are available.
  //=================================================================================================
  std::unordered_set<size_t> active_camera_ids;
  for (const auto &calibration : calib_blk)
    active_camera_ids.insert(calibration.first);
  const KltObservationCache klt_observation_cache =
      build_active_klt_observation_cache(feature_vec, clonetimes, active_camera_ids);
  for (const auto &feature : feature_vec) {
    if (feature == nullptr)
      continue;
    const KltObservationVector &observations = klt_observation_cache.at(feature.get());
    if (!klt_track_is_usable(observations))
      continue;
    ++last_eligible_klt_track_count_;
    auto landmark = landmarks_.find(feature->featid);
    if (landmark == landmarks_.end()) {
      auto block = std::unique_ptr<LandmarkBlocks>(new LandmarkBlocks());
      block->feature_id = feature->featid;
      block->generation = ++landmark_generations_[feature->featid];
      landmark = landmarks_.emplace(feature->featid, std::move(block)).first;
    }
    landmark->second->last_seen = observations.back().timestamp;
    if (landmark->second->initialized && !landmark->second->inverse_depth_initialized) {
      const Eigen::Vector3d initial_global = Eigen::Map<const Eigen::Vector3d>(landmark->second->xyz);
      if (!initialize_inverse_depth_from_global(*landmark->second, observations.front(), initial_global)) {
        landmark->second->status = LandmarkStatus::COLLECTING;
        landmark->second->initialized = false;
      }
    }
    if (!landmark->second->initialized &&
        initialize_landmark_vins(*feature, observations, clonetimes, *landmark->second)) {
      Eigen::Vector3d initialized_global;
      if (landmark_global_position(*landmark->second, initialized_global))
        feature->p_FinG = initialized_global;
      last_triangulated_landmark_count_++;
    }
  }

  // Build every adjacent CPI before constructing a solvable graph. Skipping one factor disconnects
  // the trajectory while Ceres can still report a numerically usable solution.
  std::vector<std::shared_ptr<ov_core::CpiV1>> interval_cpis;
  interval_cpis.reserve(clonetimes.size() - 1);
  for (size_t index = 1; index < clonetimes.size(); ++index) {
    const double t0 = clonetimes[index - 1];
    const double t1 = clonetimes[index];
    const Eigen::Vector3d bg(win.at(t0)->bg[0], win.at(t0)->bg[1], win.at(t0)->bg[2]);
    const Eigen::Vector3d ba(win.at(t0)->ba[0], win.at(t0)->ba[1], win.at(t0)->ba[2]);
    auto cpi = get_cpi(t0, t1, t_off, bg, ba);
    if (cpi == nullptr) {
      require_graph_reset("missing adjacent CPI " + std::to_string(t0) + " -> " + std::to_string(t1));
      return;
    }
    interval_cpis.push_back(std::move(cpi));
  }
  PRINT_DEBUG("[OPT-CPI-CACHE]: hits=%zu misses=%zu entries=%zu\n", cpi_cache_hits_, cpi_cache_misses_, cpi_cache_.size());


  //=================================================================================================
  // 3. Build the Ceres problem: [prior] + [IMU factors] + [visual factors]
  //=================================================================================================
  ceres::Problem problem;
  Eigen::Vector3d gravity(0.0, 0.0, _gravity_mag);

  // State parameter blocks (persistent addresses)
  for (double t : clonetimes) {
    auto &cb = win.at(t);
    problem.AddParameterBlock(cb->ori, 4, new ov_init::State_JPLQuatLocal());
    problem.AddParameterBlock(cb->pos, 3);
    problem.AddParameterBlock(cb->vel, 3);
    problem.AddParameterBlock(cb->bg, 3);
    problem.AddParameterBlock(cb->ba, 3);
  }
  // Constant calibration blocks
  for (auto &cpair : calib_blk) {
    auto &cb = cpair.second;
    problem.AddParameterBlock(cb->ori, 4, new ov_init::State_JPLQuatLocal());
    problem.AddParameterBlock(cb->pos, 3);
    problem.AddParameterBlock(cb->cam, 8);
    if (camera_extrinsics_online_enabled) {
      // Online extrinsics: a per-solve prior around the configured q_ItoC and p_IinC.
      Eigen::VectorXd nominal(7);
      for (int j = 0; j < 4; ++j)
        nominal(j) = cb->ori_nominal[j];
      for (int j = 0; j < 3; ++j)
        nominal(4 + j) = cb->pos_nominal[j];
      Eigen::VectorXd information(6);
      information.head<3>().setConstant(1.0 / (camera_extrinsics_prior_sigma_rotation * camera_extrinsics_prior_sigma_rotation));
      information.tail<3>().setConstant(1.0 / (camera_extrinsics_prior_sigma_translation * camera_extrinsics_prior_sigma_translation));
      auto *extrinsics_prior = new ov_init::Factor_GenericPrior(nominal, std::vector<std::string>{"quat", "vec3"},
                                                                information.asDiagonal(), Eigen::VectorXd::Zero(6));
      problem.AddResidualBlock(extrinsics_prior, nullptr, std::vector<double *>{cb->ori, cb->pos});
    } else {
      problem.SetParameterBlockConstant(cb->ori);
      problem.SetParameterBlockConstant(cb->pos);
    }
    if (!camera_intrinsics_online_enabled) {
      problem.SetParameterBlockConstant(cb->cam);
      continue;
    }
    // Online intrinsics: a per-solve prior around the configured values (it is not folded into the
    // persistent prior, which accumulates only the KLT information on the block).
    Eigen::VectorXd nominal(8);
    Eigen::VectorXd information(8);
    for (int j = 0; j < 8; ++j) {
      nominal(j) = cb->cam_nominal[j];
      const double sigma = j < 2 ? camera_intrinsics_prior_sigma_focal
                                 : (j < 4 ? camera_intrinsics_prior_sigma_center : camera_intrinsics_prior_sigma_distortion);
      information(j) = 1.0 / (sigma * sigma);
    }
    auto *intrinsics_prior = new ov_init::Factor_GenericPrior(nominal, std::vector<std::string>{"vec8"},
                                                              information.asDiagonal(), Eigen::VectorXd::Zero(8));
    problem.AddResidualBlock(intrinsics_prior, nullptr, std::vector<double *>{cb->cam});
  }

  // Online time-offset correction: registered before the persistent prior, which may already hold it.
  if (time_offset_online_enabled) {
    problem.AddParameterBlock(td_param_, 1);
    problem.SetParameterLowerBound(td_param_, 0, -time_offset_max_abs);
    problem.SetParameterUpperBound(td_param_, 0, time_offset_max_abs);
    auto *td_prior = new ov_init::Factor_GenericPrior(
        Eigen::VectorXd::Zero(1), std::vector<std::string>{"vec1"},
        Eigen::MatrixXd::Identity(1, 1) / (time_offset_prior_sigma * time_offset_prior_sigma), Eigen::VectorXd::Zero(1));
    problem.AddResidualBlock(td_prior, nullptr, std::vector<double *>{td_param_});
  }

  // A retained Sim(3) block can already be referenced by the persistent prior. Register its quaternion
  // manifold before instantiating that prior; Ceres may otherwise auto-register it as an unconstrained
  // four-vector when AddResidualBlock is called.
  const bool pointcloud_ready = anchor_set_ && calib_blk.count(0);
  const bool relative_translation_ready = scale_init_ && calib_blk.count(0);
  const bool scale_ready = pointcloud_ready || relative_translation_ready;
  if (pointcloud_ready) {
    problem.AddParameterBlock(sim3_delta_q_, 4, new ov_init::State_JPLQuatLocal());
    problem.AddParameterBlock(sim3_delta_d_, 3);
  }

  // The first full-window solve deliberately has no synthetic filter covariance prior. The first
  // successful MARGIN_OLD creates the persistent prior from IMU and visual factors, as in VINS-Mono.
  if (last_marg != nullptr) {
    std::vector<double *> pblocks;
    std::unordered_map<long, double *> no_shift; // timestamp-keyed storage => addresses are stable
    ceres::CostFunction *pf = last_marg->makePriorFactor(no_shift, pblocks);
    if (pf == nullptr) {
      require_graph_reset("failed to instantiate the persistent marginalization prior");
      return;
    }
    problem.AddResidualBlock(pf, nullptr, pblocks);
  }

  // One window-shared metric scale for the Feature-Free factors, the Pose Constraint, and the Depth scale link.
  if (scale_ready) {
    problem.AddParameterBlock(&scale_param_, 1);
    if (scale_random_walk_sigma > 0.0) {
      // The random walk is in log scale, so the scale block must stay positive.
      if (!std::isfinite(scale_param_) || scale_param_ < scale_minimum) {
        require_graph_reset("the scale random walk needs a positive scale");
        return;
      }
      problem.SetParameterLowerBound(&scale_param_, 0, scale_minimum);
    }
  }

  // IMU preintegration factors between consecutive clones
  int num_imu = 0;
  for (size_t i = 1; i < clonetimes.size(); i++) {
    double tk = clonetimes[i - 1], tk1 = clonetimes[i];
    const auto &cpi = interval_cpis[i - 1];
    auto &a = win.at(tk);
    auto &b = win.at(tk1);
    std::vector<double *> fp = {a->ori, a->bg, a->vel, a->ba, a->pos, b->ori, b->bg, b->vel, b->ba, b->pos};
    auto *factor = new ov_init::Factor_ImuCPIv1(cpi->DT, gravity, cpi->alpha_tau, cpi->beta_tau, cpi->q_k2tau, cpi->b_a_lin, cpi->b_w_lin,
                                                cpi->J_q, cpi->J_b, cpi->J_a, cpi->H_b, cpi->H_a, cpi->P_meas);
    problem.AddResidualBlock(factor, nullptr, fp);
    num_imu++;
  }

  // Every triangulated track contributes its raw KLT reprojections.
  std::unordered_map<size_t, double *> feat_blocks;
  int num_vis = 0;
  int num_scale = 0;
  for (size_t feature_index = 0; feature_index < feature_vec.size(); ++feature_index) {
    auto &feat = feature_vec[feature_index];
    if (feat == nullptr)
      continue;
    const KltObservationVector &observations = klt_observation_cache.at(feat.get());
    if (!klt_track_is_usable(observations))
      continue;
    const auto landmark = landmarks_.find(feat->featid);
    if (landmark == landmarks_.end() || landmark->second == nullptr || !landmark->second->initialized ||
        landmark->second->status != LandmarkStatus::ACTIVE)
      continue;

    double *fp = landmark->second->inverse_depth;
    problem.AddParameterBlock(fp, 1);
    feat_blocks[feat->featid] = fp;

    const double reprojection_sigma = _options.sigma_pix / std::sqrt(shared_reprojection_weight);
    const double robust_delta = shared_reprojection_robust_loss_delta;
    for (const KltObservation &observation : observations) {
      if (is_inverse_depth_host_observation(*landmark->second, observation))
        continue;
      std::vector<double *> parameters;
      ceres::CostFunction *factor = make_landmark_reprojection_factor(
          *landmark->second, observation, reprojection_sigma, parameters);
      if (factor == nullptr) {
        require_graph_reset("failed to construct a landmark reprojection factor");
        return;
      }
      ceres::LossFunction *loss = robust_delta > 0.0 ? new ceres::CauchyLoss(robust_delta) : nullptr;
      problem.AddResidualBlock(factor, loss, parameters);
      num_vis++;
      last_klt_reprojection_factor_count_++;
    }
  }

  // Depth scale state: the accepted landmarks of every inference frame in the window and their camera-local
  // log-depth factors.
  if (pointcloud_ready)
    build_depth_scale_observations(problem, feature_vec, klt_observation_cache);

  // Feature-Free factors: independent dense points through the window-shared Sim(3).
  if (pointcloud_ready) {
    auto &cal0 = calib_blk.at(0); // point-cloud observations are sampled from cam0
    // The sampled uv live in the model/preprocessed (virtual pinhole) image -> use those intrinsics,
    // NOT the original camera intrinsics. Extrinsics (cal0->ori/pos) are the same physical camera.
    Eigen::Matrix<double, 8, 1> cam_vals;
    bool pc_fisheye = pc_intr_set_ ? pc_fisheye_ : cal0->fisheye;
    if (pc_intr_set_) {
      cam_vals = pc_cam_vals_;
    } else {
      for (int j = 0; j < 8; j++)
        cam_vals(j) = cal0->cam[j];
    }
    for (auto const &kf : kf_obs_) {
      double t = kf.first;
      if (win.find(t) == win.end())
        continue;
      auto &cb = win.at(t);
      for (auto const &o : kf.second) {
        ceres::CostFunction *factor = new ov_init::Factor_ImageReprojSim3(
            o.uv, o.p_c0, scale_sigma_pix / std::sqrt(dense_reprojection_weight), o.conf, cam_vals,
            R_GtoI0_, p_I0inG_, pc_fisheye, model_anchor_);
        std::vector<double *> pr = {cb->ori, cb->pos, &scale_param_, sim3_delta_q_, sim3_delta_d_, cal0->ori, cal0->pos};
        ceres::LossFunction *loss = dense_reprojection_robust_loss_delta > 0.0
                                        ? new ceres::CauchyLoss(dense_reprojection_robust_loss_delta)
                                        : nullptr;
        problem.AddResidualBlock(factor, loss, pr);
        num_scale++;
        last_dense_factor_count_++;
      }
    }
  }

  const int num_pointcloud = num_scale;
  std::vector<std::pair<ceres::CostFunction *, std::vector<double *>>> relative_translation_factors;
  if (relative_translation_ready) {
    for (const auto &observation : relative_translations_.observations()) {
      std::vector<double *> parameters;
      ceres::CostFunction *factor = make_model_relative_translation_factor(observation, parameters);
      if (factor == nullptr) {
        require_graph_reset("model relative translation has an inactive endpoint or missing cam0 calibration");
        return;
      }
      ceres::LossFunction *loss = model_relative_translation_robust_loss_delta > 0.0
                                      ? new ceres::CauchyLoss(model_relative_translation_robust_loss_delta) : nullptr;
      problem.AddResidualBlock(factor, loss, parameters);
      relative_translation_factors.emplace_back(factor, parameters);
      ++last_relative_translation_factor_count_;
      ++num_scale;
    }
  }

  if (scale_ready) {
    if (scale_random_walk_sigma > 0.0) {
      // Centred on the scale entering this solve: the previous solve's result, or the initialization value
      // before the first solve.
      const bool restarted = !std::isfinite(scale_random_walk_time_);
      if (scale_filter_initial_sigma > 0.0) {
        // Filtered: the prior is as wide as the log scale is still unknown. Before the first solve the newest
        // clone interval stands in for the time between solves.
        const double previous_time =
            !restarted ? scale_random_walk_time_ : clonetimes.size() > 1 ? clonetimes[clonetimes.size() - 2] : oldest_time;
        scale_filter_step = ScaleFilterStep(
            restarted ? scale_filter_initial_sigma * scale_filter_initial_sigma : scale_filter_variance_,
            scale_random_walk_sigma, std::max(newest_time - previous_time, 1e-3), newest_time - oldest_time);
        last_scale_random_walk_sigma_ = scale_filter_step.prior_sigma();
      } else {
        // Plain walk: before the first solve the window span stands in for the elapsed time.
        const double elapsed = restarted ? newest_time - oldest_time : newest_time - scale_random_walk_time_;
        last_scale_random_walk_sigma_ = scale_random_walk_sigma * std::sqrt(std::max(elapsed, 1e-3));
      }
      problem.AddResidualBlock(new Factor_LogScaleRandomWalk(scale_param_, last_scale_random_walk_sigma_), nullptr,
                               &scale_param_);
    }
    if (pointcloud_ready && num_pointcloud > 0) {
      // Near-identity correction in C0. Keep the translation prior in metres, including its scale derivative.
      auto *rotation_prior = new ov_init::Factor_GenericPrior(
          Eigen::Vector4d(0.0, 0.0, 0.0, 1.0), std::vector<std::string>{"quat"},
          pointcloud_sim3_rotation_prior_weight * Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
      problem.AddResidualBlock(rotation_prior, nullptr, std::vector<double *>{sim3_delta_q_});
      auto *translation_prior = new ov_init::Factor_Sim3TranslationPrior(pointcloud_sim3_translation_prior_weight);
      problem.AddResidualBlock(translation_prior, nullptr, std::vector<double *>{&scale_param_, sim3_delta_d_});
    }
  }

  if (num_imu == 0 && num_vis == 0 && num_scale == 0 && last_marg == nullptr) {
    return;
  }

  //=================================================================================================
  // 4. Solve
  //=================================================================================================
  ceres::Solver::Options opts;
  opts.linear_solver_type = ceres::DENSE_SCHUR;
  opts.trust_region_strategy_type = ceres::DOGLEG;
  opts.num_threads = num_threads;
  opts.max_num_iterations = max_iterations;
  last_solver_action_ = pending_action_name();
  last_solver_time_budget_ = pending_action_solver_time_budget();
  opts.max_solver_time_in_seconds = last_solver_time_budget_;
  opts.function_tolerance = 1e-5;
  opts.gradient_tolerance = 1e-4 * opts.function_tolerance;
  std::map<double, CloneBlocks> window_before_solve;
  for (const auto &entry : win)
    window_before_solve.emplace(entry.first, *entry.second);
  const Eigen::Matrix3d oldest_rotation_before = quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(win.at(oldest_time)->ori));
  const Eigen::Vector3d oldest_position_before = Eigen::Map<const Eigen::Vector3d>(win.at(oldest_time)->pos);
  const double scale_before_solve = scale_param_;
  const Eigen::Vector4d sim3_delta_q_before = Eigen::Map<const Eigen::Vector4d>(sim3_delta_q_);
  const Eigen::Vector3d sim3_delta_d_before = Eigen::Map<const Eigen::Vector3d>(sim3_delta_d_);
  const std::map<double, DepthScaleState> depth_scale_states_before_solve = depth_scale_states_;
  std::unordered_map<size_t, std::vector<double>> landmarks_before_solve;
  landmarks_before_solve.reserve(feat_blocks.size());
  for (const auto &entry : feat_blocks)
    landmarks_before_solve.emplace(entry.first, std::vector<double>(entry.second, entry.second + 1));
  ceres::Solver::Summary summary;
  const auto solve_start = std::chrono::steady_clock::now();
  ceres::Solve(opts, &problem, &summary);
  const auto solve_finish = std::chrono::steady_clock::now();
  last_solver_wall_time_ = std::chrono::duration<double>(solve_finish - solve_start).count();
  last_solver_iteration_count_ = summary.iterations.size();
  last_solver_termination_ = ceres::TerminationTypeToString(summary.termination_type);
  last_solver_successful_step_count_ = summary.num_successful_steps;
  last_solver_unsuccessful_step_count_ = summary.num_unsuccessful_steps;
  // Ceres counts iteration zero as a successful iteration even though it is
  // the initial objective/gradient evaluation before any optimization step.
  // Remove that record so this diagnostic reports actual attempted updates.
  const int solver_iteration_count =
      std::max(0, last_solver_successful_step_count_) + std::max(0, last_solver_unsuccessful_step_count_);
  last_solver_attempted_step_count_ = static_cast<size_t>(std::max(0, solver_iteration_count - 1));
  last_solver_stop_reason_ = solver_stop_reason(summary);
  last_solver_summary_message_ = single_line_log_message(summary.message);
  bool solution_finite = std::isfinite(scale_param_);
  for (double value : sim3_delta_q_)
    solution_finite = solution_finite && std::isfinite(value);
  for (double value : sim3_delta_d_)
    solution_finite = solution_finite && std::isfinite(value);
  for (const auto &state : depth_scale_states_)
    solution_finite = solution_finite && std::isfinite(state.second.log_scale[0]);
  for (const auto &entry : win) {
    const CloneBlocks &block = *entry.second;
    for (double value : block.ori)
      solution_finite = solution_finite && std::isfinite(value);
    for (double value : block.pos)
      solution_finite = solution_finite && std::isfinite(value);
    for (double value : block.vel)
      solution_finite = solution_finite && std::isfinite(value);
    for (double value : block.bg)
      solution_finite = solution_finite && std::isfinite(value);
    for (double value : block.ba)
      solution_finite = solution_finite && std::isfinite(value);
  }
  for (const auto &feature : feat_blocks)
    solution_finite = solution_finite && std::isfinite(feature.second[0]);
  const bool solution_usable = summary.IsSolutionUsable() && solution_finite;
  if (!solution_usable) {
    for (const auto &entry : window_before_solve)
      *win.at(entry.first) = entry.second;
    for (const auto &entry : landmarks_before_solve) {
      auto landmark = landmarks_.find(entry.first);
      if (landmark == landmarks_.end() || landmark->second == nullptr)
        continue;
      std::copy(entry.second.begin(), entry.second.end(), landmark->second->inverse_depth);
    }
    scale_param_ = scale_before_solve;
    Eigen::Map<Eigen::Vector4d> sim3_delta_q_map(sim3_delta_q_);
    Eigen::Map<Eigen::Vector3d> sim3_delta_d_map(sim3_delta_d_);
    sim3_delta_q_map = sim3_delta_q_before;
    sim3_delta_d_map = sim3_delta_d_before;
    for (const auto &state : depth_scale_states_before_solve) {
      const auto live = depth_scale_states_.find(state.first);
      if (live != depth_scale_states_.end())
        live->second.log_scale[0] = state.second.log_scale[0];
    }
    PRINT_WARNING(YELLOW "[%s]: unusable Ceres solution (%s); restored the pre-solve state\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", summary.BriefReport().c_str());
    constexpr size_t kMaximumConsecutiveSolveFailures = 3;
    if (++consecutive_solve_failures_ >= kMaximumConsecutiveSolveFailures)
      require_graph_reset("Ceres produced three consecutive unusable solutions");
  } else {
    consecutive_solve_failures_ = 0;
    const bool scale_observed = num_scale > 0 || last_depth_scale_link_factor_count_ > 0;
    if (scale_filter_step.active() && scale_observed) {
      scale_filter_variance_ = scale_filter_step.updated_variance(scale_filter_measurement_sigma);
      PRINT_DEBUG(BLUE "[OPT-SCALE-FILTER]: prior_sigma=%.6f solves=%.3f predicted_sigma=%.6f sigma=%.6f\n" RESET,
                  scale_filter_step.prior_sigma(), scale_filter_step.solve_count,
                  std::sqrt(scale_filter_step.predicted_variance), std::sqrt(scale_filter_variance_));
    }
    finish_depth_scale_states_after_main_solve();
    if (std::isfinite(last_scale_random_walk_sigma_)) {
      PRINT_DEBUG(BLUE "[OPT-SCALE-WALK]: sigma=%.6f before=%.9g after=%.9g model_factors=%d links=%zu\n" RESET,
                  last_scale_random_walk_sigma_, scale_before_solve, current_metric_scale(), num_scale,
                  last_depth_scale_link_factor_count_);
      if (scale_observed)
        scale_random_walk_time_ = newest_time;
    }
  }
  if (!solution_usable) {
    return;
  }
  // VINS restores the solve-before yaw/position gauge; the persistent prior holds sensor information only, so
  // the model anchor moves with the graph when model factors took part. After a solve without them, refresh
  // the fixed anchor copy from its optimized physical clone before the clone can be marginalized.
  restore_global_gauge(oldest_rotation_before, oldest_position_before, num_pointcloud > 0);
  if (num_pointcloud == 0)
    synchronize_pointcloud_anchor_from_live_clone();

  //=================================================================================================
  // 5. Publish the newest optimized mean to the host compatibility state. Historical graph states
  //    remain optimizer-owned and are never written through State::_clones_IMU.
  //=================================================================================================
  {
    auto &cb = win.at(newest_time);
    Eigen::Matrix<double, 16, 1> imu;
    for (int j = 0; j < 4; j++)
      imu(j) = cb->ori[j];
    for (int j = 0; j < 3; j++) {
      imu(4 + j) = cb->pos[j];
      imu(7 + j) = cb->vel[j];
      imu(10 + j) = cb->bg[j];
      imu(13 + j) = cb->ba[j];
    }
    state->_imu->set_value(imu);
  }
  std::vector<size_t> feature_retirements_after_slide;
  for (const auto &feature : feature_vec) {
    if (feature == nullptr)
      continue;
    const auto feature_block = feat_blocks.find(feature->featid);
    if (feature_block == feat_blocks.end())
      continue;
    const KltObservationVector &observations = klt_observation_cache.at(feature.get());
    const auto landmark = landmarks_.find(feature->featid);
    if (landmark == landmarks_.end() || landmark->second == nullptr)
      continue;
    Eigen::Vector3d optimized_global = Eigen::Vector3d::Zero();
    const bool optimized_global_valid = landmark_global_position(*landmark->second, optimized_global);
    if (optimized_global_valid)
      feature->p_FinG = optimized_global;
    if (!optimized_global_valid ||
        landmark_has_negative_anchor_depth(*landmark->second, observations)) {
      feature_retirements_after_slide.push_back(feature->featid);
    }
  }
  std::sort(feature_retirements_after_slide.begin(), feature_retirements_after_slide.end());
  feature_retirements_after_slide.erase(
      std::unique(feature_retirements_after_slide.begin(), feature_retirements_after_slide.end()),
      feature_retirements_after_slide.end());
  publish_optimizer_state_view();
  MarginalizationContext marginalization_context;
  marginalization_context.features = &feature_vec;
  marginalization_context.feature_blocks = &feat_blocks;
  marginalization_context.klt_observations = &klt_observation_cache;
  marginalization_context.pointcloud_ready = pointcloud_ready;

  //=================================================================================================
  // 6. Apply exactly one delayed keyframe decision. VINS-Mono performs one solve followed by one
  //    slide; processing a backlog here would reuse a landmark without an intervening solve.
  //=================================================================================================
  if (win.size() > retained_state_capacity_) {
    if (retained_state_capacity_ == 0) {
      require_graph_reset("retained optimizer state capacity must be positive");
    }
    if (win.size() != retained_state_capacity_ + 1) {
      require_graph_reset("one-solve/one-slide invariant requires exactly one overfull graph state");
    } else if (pending_window_action_count() != 1) {
      require_graph_reset("one-solve/one-action invariant requires exactly one pending window decision");
    } else if (pending_retained_window_growth_) {
      RetainedWindowGrowthResult result;
      result.old_capacity = retained_state_capacity_;
      result.new_capacity = win.size();
      retained_state_capacity_ = result.new_capacity;
      pending_retained_window_growth_ = false;
      ready_retained_window_growths_.push_back(result);
    } else {
      MarginalizationResult request = pending_marginalizations_.front();
      last_marginalization_attempted_ = true;
      last_marginalization_target_timestamp_ = request.timestamp;
      const auto target = std::find_if(clonetimes.begin(), clonetimes.end(), [&](double timestamp) {
        return std::abs(timestamp - request.timestamp) < 1e-9;
      });
      if (target == clonetimes.end()) {
        last_marginalization_wall_time_ = 0.0;
        last_marginalization_reason_ = "TARGET_ABSENT";
        if (!detached_candidate_diagnostics_) {
          PRINT_DEBUG(CYAN "[OPT-MARGIN]: timestamp=%.6f action=%s target=%.6f marg_wall_ms=0.000 success=0 "
                           "reason=TARGET_ABSENT\n" RESET,
                      newest_time, last_solver_action_.c_str(), request.timestamp);
        }
        require_graph_reset("pending marginalization target is absent from the active graph");
      } else {
        bool marginalized = false;
        const auto marginalization_start = std::chrono::steady_clock::now();
        if (request.mode == StreamVinsMarginalization::MARGIN_OLD) {
          if (target != clonetimes.begin()) {
            last_marginalization_reason_ = "OLD_TARGET_NOT_OLDEST";
            require_graph_reset("MARGIN_OLD target is not the oldest active state");
          } else {
            marginalized = marginalize_oldest(clonetimes, request.timestamp, t_off, marginalization_context);
          }
        } else {
          marginalized = marginalize_second_newest(clonetimes, request.timestamp, t_off);
        }
        const auto marginalization_finish = std::chrono::steady_clock::now();
        last_marginalization_wall_time_ =
            std::chrono::duration<double>(marginalization_finish - marginalization_start).count();
        last_marginalization_success_ = marginalized;
        if (marginalized) {
          last_marginalization_reason_ = "SUCCESS";
        } else if (last_marginalization_reason_ == "NOT_RUN") {
          last_marginalization_reason_ = graph_reset_required_ ? "GRAPH_RESET" : "MARGINALIZER_RETURNED_FALSE";
        }
        if (!detached_candidate_diagnostics_) {
          PRINT_DEBUG(CYAN "[OPT-MARGIN]: timestamp=%.6f action=%s target=%.6f marg_wall_ms=%.3f success=%d reason=%s\n" RESET,
                      newest_time, last_solver_action_.c_str(), request.timestamp, 1e3 * last_marginalization_wall_time_,
                      last_marginalization_success_ ? 1 : 0, last_marginalization_reason_.c_str());
        }
        if (!graph_reset_required_ && !marginalized) {
          constexpr size_t kMaximumConsecutiveMarginalizationFailures = 3;
          if (++consecutive_marginalization_failures_ >= kMaximumConsecutiveMarginalizationFailures)
            require_graph_reset("three consecutive marginalization failures");
        } else if (marginalized) {
          consecutive_marginalization_failures_ = 0;
          if (request.mode == StreamVinsMarginalization::MARGIN_SECOND_NEW) {
            // Preserve VINS' prior-only non-keyframe policy: current motion edges are retired, not folded.
            last_discarded_relative_translation_factor_count_ = static_cast<size_t>(std::count_if(
                relative_translations_.observations().begin(), relative_translations_.observations().end(),
                [&](const auto &observation) { return observation.touches(request.timestamp); }));
            last_discarded_model_factor_count_ += last_discarded_relative_translation_factor_count_;
          }
          request.retired_feature_ids = feature_retirements_after_slide;
          const std::vector<size_t> reanchor_retirements =
              reanchor_landmarks_after_state_marginalization(
                  request.timestamp, feature_vec, klt_observation_cache);
          request.retired_feature_ids.insert(request.retired_feature_ids.end(),
                                             reanchor_retirements.begin(),
                                             reanchor_retirements.end());
          std::sort(request.retired_feature_ids.begin(), request.retired_feature_ids.end());
          request.retired_feature_ids.erase(
              std::unique(request.retired_feature_ids.begin(), request.retired_feature_ids.end()),
              request.retired_feature_ids.end());
          ready_marginalizations_.push_back(request);
          marginalized_states_pending_commit_.push_back(request.timestamp);
          pending_marginalizations_.pop_front();
            }
      }
    }
  }

  boost::posix_time::ptime rT1 = boost::posix_time::microsec_clock::local_time();
  double dt = (rT1 - rT0).total_microseconds() * 1e-6;
  const double scale_now = current_metric_scale();
  // Per-solve factor summary; the run scripts check it for KLT and dense factors in a usable solve.
  PRINT_INFO(BLUE "[OPT-FACTORS]: raw_tracks=%zu eligible=%zu newly_triangulated=%zu klt=%zu dense=%zu "
                  "depth_sample_tracks=%zu usable=%d\n" RESET,
             feature_vec.size(), last_eligible_klt_track_count_, last_triangulated_landmark_count_,
             last_klt_reprojection_factor_count_, last_dense_factor_count_, depth_samples_.size(), solution_usable);
  PRINT_DEBUG(BLUE "[OPT]: %d clones | %d imu + %d vis + %d scale | prior=%d | scale=%.4f | cost %.3e=>%.3e | %.4f s\n" RESET,
              (int)clonetimes.size(), num_imu, num_vis, num_scale, (last_marg != nullptr), scale_now, summary.initial_cost,
              summary.final_cost, dt);
  if (time_offset_online_enabled)
    PRINT_DEBUG(CYAN "[OPT-TD]: t=%.6f correction_ms=%.4f effective_offset_ms=%.4f\n" RESET, newest_time, 1e3 * td_param_[0],
                1e3 * (nominal_time_offset_ + td_param_[0]));
  if (camera_intrinsics_online_enabled) {
    for (const auto &cpair : calib_blk) {
      const double *k = cpair.second->cam;
      PRINT_DEBUG(CYAN "[OPT-INTR]: t=%.6f cam=%zu fx=%.3f fy=%.3f cx=%.3f cy=%.3f d=%.5f,%.5f,%.5f,%.5f\n" RESET, newest_time,
                  cpair.first, k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]);
    }
  }
  if (camera_extrinsics_online_enabled) {
    for (const auto &cpair : calib_blk) {
      const Eigen::Matrix3d R = ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(cpair.second->ori));
      const Eigen::Matrix3d R0 = ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(cpair.second->ori_nominal));
      const Eigen::Vector3d dp =
          Eigen::Map<const Eigen::Vector3d>(cpair.second->pos) - Eigen::Map<const Eigen::Vector3d>(cpair.second->pos_nominal);
      PRINT_DEBUG(CYAN "[OPT-EXTR]: t=%.6f cam=%zu rotation_change_deg=%.4f translation_change_mm=%.3f,%.3f,%.3f\n" RESET,
                  newest_time, cpair.first, ov_core::log_so3(R * R0.transpose()).norm() * 180.0 / std::acos(-1.0), 1e3 * dp.x(),
                  1e3 * dp.y(), 1e3 * dp.z());
    }
  }
  // Report metric error: a model-unit residual is |d_vio - s * d_model| / s.
  const double metric_per_whitened = scale_now / std::sqrt(model_relative_translation_information());
  double squared_error_m = 0.0;
  double squared_whitened = 0.0;
  double maximum_error_m = 0.0;
  size_t evaluated_motion_factors = 0;
  for (const auto &entry : relative_translation_factors) {
    Eigen::Vector3d residual;
    if (!entry.first->Evaluate(entry.second.data(), residual.data(), nullptr))
      continue;
    const double error_m = residual.norm() * metric_per_whitened;
    squared_error_m += error_m * error_m;
    squared_whitened += residual.squaredNorm();
    maximum_error_m = std::max(maximum_error_m, error_m);
    ++evaluated_motion_factors;
  }
  const double rms_m = evaluated_motion_factors > 0 ? std::sqrt(squared_error_m / evaluated_motion_factors) : 0.0;
  const double rms_whitened = evaluated_motion_factors > 0 ? std::sqrt(squared_whitened / evaluated_motion_factors) : 0.0;
  PRINT_DEBUG(CYAN "[OPT-MODEL-MOTION]: t=%.6f live=%zu marginalized=%zu discarded=%zu prior_motion=0 "
                   "prior_fixed_anchor=0 scale=%.9f evaluated=%zu rms_m=%.9f max_m=%.9f rms_whitened=%.6f\n" RESET,
              newest_time, last_relative_translation_factor_count_, last_marginalized_relative_translation_factor_count_,
              last_discarded_relative_translation_factor_count_, scale_now, evaluated_motion_factors, rms_m, maximum_error_m,
              rms_whitened);
  if (pointcloud_ready && num_pointcloud > 0) {
    const Eigen::Map<const Eigen::Vector4d> q_delta(sim3_delta_q_);
    const Eigen::Map<const Eigen::Vector3d> d_delta(sim3_delta_d_);
    const Eigen::Vector3d displacement_Ca = scale_now * model_anchor_.R_C0toCa * d_delta;
    PRINT_INFO(CYAN "[OPT-SIM3]: t=%.6f scale=%.9f q_xyzw=%.9f,%.9f,%.9f,%.9f "
                    "translation=%.9f,%.9f,%.9f rotation_deg=%.6f translation_norm=%.6f "
                    "model_factors=%d parameterization=source_c0_v2 translation_units=m "
                    "translation_kind=correction_displacement_Ca d_C0_model=%.9f,%.9f,%.9f\n" RESET,
               newest_time, scale_now, q_delta.x(),
               q_delta.y(), q_delta.z(), q_delta.w(), displacement_Ca.x(), displacement_Ca.y(), displacement_Ca.z(),
               ov_core::log_so3(pointcloud_sim3_delta_rotation()).norm() * 180.0 / std::acos(-1.0),
               displacement_Ca.norm(), num_pointcloud, d_delta.x(), d_delta.y(), d_delta.z());
  }
}

//==================================================================================================
// Register every stable parameter block that can be retained by a marginalization prior.
//==================================================================================================
void UpdaterOptimize::register_marginalization_blocks(const std::shared_ptr<MarginInfo> &margin,
                                                      const std::vector<double> &clonetimes) {
  for (double timestamp : clonetimes) {
    const auto block = win.find(timestamp);
    if (block == win.end())
      continue;
    margin->setBlockType(block->second->ori, MargType::QUAT);
    margin->setBlockType(block->second->pos, MargType::VEC3);
    margin->setBlockType(block->second->vel, MargType::VEC3);
    margin->setBlockType(block->second->bg, MargType::VEC3);
    margin->setBlockType(block->second->ba, MargType::VEC3);
  }
  for (const auto &calibration : calib_blk) {
    margin->setBlockType(calibration.second->ori, MargType::QUAT);
    margin->setBlockType(calibration.second->pos, MargType::VEC3);
    margin->setBlockType(calibration.second->cam, MargType::VEC8);
  }
  margin->setBlockType(&scale_param_, MargType::VEC1);
  margin->setBlockType(td_param_, MargType::VEC1);
  margin->setBlockType(sim3_delta_q_, MargType::QUAT);
  margin->setBlockType(sim3_delta_d_, MargType::VEC3);
  margin->setBlockType(anchor_q_, MargType::QUAT);
  margin->setBlockType(pc_cam_vals_.data(), MargType::VEC8);
}

//==================================================================================================
// Marginalize the oldest clone: fold the previous prior, oldest IMU factor, and KLT factors into a
// prior over the retained graph. Model factors touching the oldest clone are discarded, not folded.
//==================================================================================================
bool UpdaterOptimize::marginalize_oldest(const std::vector<double> &clonetimes, double target_time, double t_off,
                                         const MarginalizationContext &context) {
  double t0 = clonetimes.front();
  if (clonetimes.size() < 2 || std::abs(t0 - target_time) > 1e-9 || win.find(t0) == win.end())
    return false;
  double t1 = clonetimes[1];
  if (win.find(t1) == win.end())
    return false;
  if ((context.features == nullptr || context.feature_blocks == nullptr || context.klt_observations == nullptr)) {
    require_graph_reset("MARGIN_OLD feature context is missing its update-local KLT observation cache");
    return false;
  }

  auto mi = std::make_shared<MarginInfo>();
  register_marginalization_blocks(mi, clonetimes);

  auto &b0 = win.at(t0);
  auto &b1 = win.at(t1);

  // (a) Previous marginalization prior, when one exists. The first MARGIN_OLD intentionally starts
  // from IMU and visual factors only and materializes the first persistent prior.
  if (last_marg != nullptr) {
    if (std::abs(last_marg_time - t0) > 1e-9) {
      PRINT_WARNING(YELLOW "[%s]: marginalization prior anchor %.6f does not match oldest clone %.6f\n" RESET,
                    detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", last_marg_time, t0);
      return false;
    }
    std::vector<double *> pblocks;
    std::unordered_map<long, double *> no_shift;
    ceres::CostFunction *pf = last_marg->makePriorFactor(no_shift, pblocks);
    if (pf == nullptr)
      return false;
    std::vector<int> drop;
    double *t0addr[5] = {b0->ori, b0->pos, b0->vel, b0->bg, b0->ba};
    for (size_t i = 0; i < pblocks.size(); i++) {
      for (double *a : t0addr) {
        if (pblocks[i] == a) {
          drop.push_back((int)i);
          break;
        }
      }
    }
    if (drop.size() != 5) {
      delete pf;
      PRINT_WARNING(YELLOW "[%s]: marginalization prior does not contain all five oldest-clone blocks\n" RESET,
                    detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT");
      return false;
    }
    mi->addResidualBlockInfo(new ResidualBlockInfo(pf, nullptr, pblocks, drop));
  }

  // (b) IMU factor t0 -> t1 (drop the 5 t0 blocks, indices 0..4 in the IMU parameter order)
  Eigen::Vector3d bg(b0->bg[0], b0->bg[1], b0->bg[2]);
  Eigen::Vector3d ba(b0->ba[0], b0->ba[1], b0->ba[2]);
  auto cpi = get_cpi(t0, t1, t_off, bg, ba);
  if (cpi != nullptr) {
    Eigen::Vector3d gravity(0.0, 0.0, _gravity_mag);
    auto *factor = new ov_init::Factor_ImuCPIv1(cpi->DT, gravity, cpi->alpha_tau, cpi->beta_tau, cpi->q_k2tau, cpi->b_a_lin, cpi->b_w_lin,
                                                cpi->J_q, cpi->J_b, cpi->J_a, cpi->H_b, cpi->H_a, cpi->P_meas);
    std::vector<double *> fp = {b0->ori, b0->bg, b0->vel, b0->ba, b0->pos, b1->ori, b1->bg, b1->vel, b1->ba, b1->pos};
    mi->addResidualBlockInfo(new ResidualBlockInfo(factor, nullptr, fp, std::vector<int>{0, 1, 2, 3, 4}));
  } else {
    // No marginalization path may delete t0 without preserving its dynamics to t1.
    PRINT_WARNING(YELLOW "[%s]: cannot build CPI %.6f -> %.6f; retaining oldest state\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", t0, t1);
    return false;
  }

  size_t visual_factor_count = 0;
  size_t marginalized_klt_factor_count = 0;
  size_t discarded_model_factor_count = 0;
  size_t discarded_relative_translation_count = 0;
  // Camera-local displacements touching t0 are discarded. Retire edges only on the physical slide commit.
  for (const auto &observation : relative_translations_.observations()) {
    if (!observation.touches(t0))
      continue;
    ++discarded_relative_translation_count;
    ++discarded_model_factor_count;
  }
  // (c) VINS-Mono MARGIN_OLD visual family. A landmark is included only when it has a validated
  // observation at t0. All of its active-window reprojections are linearized together, then the
  // transient landmark block is eliminated into the persistent prior.
  {
    for (const auto &feature : *context.features) {
      if (feature == nullptr)
        continue;
      const auto feature_block_entry = context.feature_blocks->find(feature->featid);
      if (feature_block_entry == context.feature_blocks->end() || feature_block_entry->second == nullptr)
        continue;
      double *feature_block = feature_block_entry->second;
      const auto landmark_entry = landmarks_.find(feature->featid);
      if (landmark_entry == landmarks_.end() || landmark_entry->second == nullptr)
        return false;
      LandmarkBlocks &landmark = *landmark_entry->second;

      const auto cached_observations = context.klt_observations->find(feature.get());
      if (cached_observations == context.klt_observations->end()) {
        require_graph_reset("MARGIN_OLD feature is absent from its update-local KLT observation cache");
        return false;
      }
      const KltObservationVector &observations = cached_observations->second;
      if (!klt_track_should_marginalize(observations, t0))
        continue;

      mi->setBlockType(feature_block, MargType::VEC1);
      mi->markIndependentDropBlock(feature_block);
      const double reprojection_sigma = _options.sigma_pix / std::sqrt(shared_reprojection_weight);
      const double robust_delta = shared_reprojection_robust_loss_delta;
      for (const KltObservation &observation : observations) {
        if (is_inverse_depth_host_observation(landmark, observation))
          continue;
        std::vector<double *> parameters;
        ceres::CostFunction *factor = make_landmark_reprojection_factor(
            landmark, observation, reprojection_sigma, parameters);
        const auto feature_parameter = std::find(parameters.begin(), parameters.end(), feature_block);
        if (factor == nullptr || feature_parameter == parameters.end()) {
          delete factor;
          return false;
        }
        ceres::LossFunction *loss = robust_delta > 0.0 ? new ceres::CauchyLoss(robust_delta) : nullptr;
        mi->addResidualBlockInfo(new ResidualBlockInfo(
            factor, loss, parameters,
            std::vector<int>{static_cast<int>(std::distance(parameters.begin(), feature_parameter))}));
        ++visual_factor_count;
        ++marginalized_klt_factor_count;
      }

    }
  }

  // (d) Independent dense factors observed by t0 are discarded with the pose.
  if (context.pointcloud_ready && calib_blk.count(0) > 0) {
    const auto dense = kf_obs_.find(t0);
    if (dense != kf_obs_.end())
      discarded_model_factor_count += dense->second.size();
  }

  if (mi->preMarginalize() && mi->marginalize()) {
    double *removed_blocks[5] = {b0->ori, b0->pos, b0->vel, b0->bg, b0->ba};
    for (double *removed_block : removed_blocks) {
      if (mi->keepsBlock(removed_block)) {
        PRINT_ERROR(RED "[%s]: oldest marginalization retained a removed parameter block\n" RESET,
                    detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT");
        return false;
      }
    }
    last_marg = mi;       // replaces (frees) the old prior; new prior references t1 (persists next frame)
    last_marg_time = t1;  // prior is anchored on the next clone
    last_marginalized_relative_translation_factor_count_ = 0;
    last_discarded_relative_translation_factor_count_ = discarded_relative_translation_count;
    last_marginalized_visual_factor_count_ = visual_factor_count;
    last_marginalized_klt_factor_count_ = marginalized_klt_factor_count;
    last_marginalized_model_factor_count_ = 0;
    last_discarded_model_factor_count_ = discarded_model_factor_count;
    PRINT_DEBUG(GREEN "[OPT]: persistent prior committed t0=%.6f -> t1=%.6f policy=sensor-only klt=%zu model=0 discarded=%zu\n" RESET,
                t0, t1, marginalized_klt_factor_count, discarded_model_factor_count);
    return true;
  } else {
    PRINT_WARNING(YELLOW "[%s]: marginalization failed; retaining the anchor prior and oldest clone\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT");
    return false;
  }
}

//==================================================================================================
// Drop an exact non-oldest state using only the existing prior. Current-frame IMU and visual factors
// are deliberately not folded into the prior, matching VINS-Mono's MARGIN_SECOND_NEW semantics. A
// direct predecessor->successor CPI must be constructible before the graph state can be removed.
//==================================================================================================
bool UpdaterOptimize::marginalize_second_newest(const std::vector<double> &clonetimes, double target_time, double t_off) {
  if (clonetimes.size() < 3)
    return false;
  const auto target = std::find_if(clonetimes.begin(), clonetimes.end(), [&](double timestamp) {
    return std::abs(timestamp - target_time) < 1e-9;
  });
  if (target == clonetimes.end() || target == clonetimes.begin() || std::next(target) == clonetimes.end())
    return false;

  const double predecessor_time = *std::prev(target);
  const double successor_time = *std::next(target);
  const auto predecessor = win.find(predecessor_time);
  if (predecessor == win.end() || win.find(target_time) == win.end() || win.find(successor_time) == win.end())
    return false;

  const auto &predecessor_block = predecessor->second;
  const Eigen::Vector3d bg(predecessor_block->bg[0], predecessor_block->bg[1], predecessor_block->bg[2]);
  const Eigen::Vector3d ba(predecessor_block->ba[0], predecessor_block->ba[1], predecessor_block->ba[2]);
  if (get_cpi(predecessor_time, successor_time, t_off, bg, ba) == nullptr) {
    PRINT_WARNING(YELLOW "[%s]: cannot build direct CPI %.6f -> %.6f; retaining state %.6f\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", predecessor_time, successor_time,
                  target_time);
    return false;
  }

  if (last_marg == nullptr)
    return true;

  std::vector<double *> prior_blocks;
  std::unordered_map<long, double *> no_shift;
  ceres::CostFunction *prior_factor = last_marg->makePriorFactor(no_shift, prior_blocks);
  if (prior_factor == nullptr)
    return false;

  const auto &target_block = win.at(target_time);
  double *pose_addresses[2] = {target_block->ori, target_block->pos};
  double *speed_bias_addresses[3] = {target_block->vel, target_block->bg, target_block->ba};
  std::vector<int> drop_set;
  for (size_t block_index = 0; block_index < prior_blocks.size(); ++block_index) {
    for (double *target_address : speed_bias_addresses) {
      if (prior_blocks[block_index] == target_address) {
        delete prior_factor;
        PRINT_ERROR(RED "[%s]: second-newest speed/bias unexpectedly appears in the persistent prior\n" RESET,
                    detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT");
        return false;
      }
    }
    for (double *target_address : pose_addresses) {
      if (prior_blocks[block_index] == target_address) {
        drop_set.push_back(static_cast<int>(block_index));
        break;
      }
    }
  }
  if (drop_set.empty()) {
    delete prior_factor;
    return true;
  }
  if (drop_set.size() != 2) {
    delete prior_factor;
    PRINT_ERROR(RED "[%s]: second-newest prior must contain both pose blocks or neither\n" RESET,
                detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT");
    return false;
  }

  auto next_prior = std::make_shared<MarginInfo>();
  register_marginalization_blocks(next_prior, clonetimes);
  next_prior->addResidualBlockInfo(new ResidualBlockInfo(prior_factor, nullptr, prior_blocks, drop_set));
  if (!next_prior->preMarginalize() || !next_prior->marginalize()) {
    PRINT_WARNING(YELLOW "[%s]: second-newest marginalization failed; retaining state %.6f\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", target_time);
    return false;
  }
  for (double *target_address : pose_addresses) {
    if (next_prior->keepsBlock(target_address)) {
      PRINT_ERROR(RED "[%s]: second-newest marginalization retained target %.6f\n" RESET,
                  detached_candidate_diagnostics_ ? "OPT-CANDIDATE" : "OPT", target_time);
      return false;
    }
  }

  last_marg = next_prior;
  return true;
}

void UpdaterOptimize::publish_optimizer_state_view(double excluded_timestamp) {
  auto next_view = std::make_shared<OptimizerStateView>();
  next_view->revision = optimizer_state_revision_.fetch_add(1, std::memory_order_relaxed) + 1;
  next_view->frames.reserve(win.size());
  for (const auto &entry : win) {
    if (std::isfinite(excluded_timestamp) && std::abs(entry.first - excluded_timestamp) < 1e-9)
      continue;
    if (entry.second == nullptr)
      continue;
    const CloneBlocks &block = *entry.second;
    OptimizerFrameState frame;
    frame.timestamp = entry.first;
    frame.q_GtoI = Eigen::Map<const Eigen::Vector4d>(block.ori);
    frame.p_IinG = Eigen::Map<const Eigen::Vector3d>(block.pos);
    frame.v_IinG = Eigen::Map<const Eigen::Vector3d>(block.vel);
    frame.bias_g = Eigen::Map<const Eigen::Vector3d>(block.bg);
    frame.bias_a = Eigen::Map<const Eigen::Vector3d>(block.ba);
    next_view->frames.push_back(frame);
  }

  next_view->landmarks.reserve(landmarks_.size());
  for (const auto &entry : landmarks_) {
    if (entry.second == nullptr || !entry.second->initialized || entry.second->status != LandmarkStatus::ACTIVE)
      continue;
    OptimizerLandmarkState landmark;
    landmark.feature_id = entry.first;
    landmark.generation = entry.second->generation;
    if (!landmark_global_position(*entry.second, landmark.global_xyz))
      continue;
    next_view->landmarks.push_back(landmark);
  }
  std::sort(next_view->landmarks.begin(), next_view->landmarks.end(),
            [](const OptimizerLandmarkState &left, const OptimizerLandmarkState &right) {
              if (left.feature_id != right.feature_id)
                return left.feature_id < right.feature_id;
              return left.generation < right.generation;
            });

  next_view->depth_scales.reserve(depth_scale_states_.size());
  for (const auto &entry : depth_scale_states_) {
    if (!entry.second.seeded || (std::isfinite(excluded_timestamp) && std::abs(entry.first - excluded_timestamp) < 1e-9))
      continue;
    OptimizerDepthScaleState state;
    state.timestamp = entry.first;
    state.log_scale = entry.second.log_scale[0];
    state.landmarks = entry.second.landmarks;
    state.updates = entry.second.updates;
    state.observed = entry.second.observed;
    next_view->depth_scales.push_back(state);
  }

  std::shared_ptr<const OptimizerStateView> immutable_view = next_view;
  std::atomic_store_explicit(&optimizer_state_view_, std::move(immutable_view), std::memory_order_release);
}
