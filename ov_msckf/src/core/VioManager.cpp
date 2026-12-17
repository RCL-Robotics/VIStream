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

#include "VioManager.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "feat/FeatureHelper.h"
#include "track/TrackKLT.h"
#include "utils/opencv_lambda_body.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"

#include "init/InertialInitializer.h"
#include "init/InitializationResult.h"

#include "state/Propagator.h"
#include "state/State.h"
#include "update/StreamAsyncInferencePolicy.h"
#include "update/StreamDepthSampler.h"
#include "update/StreamPointCloudSampler.h"
#include "update/UpdaterOptimize.h"
#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
#include "update/FF3DStreamClient.h"
#endif

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

namespace {

bool valid_output_frame(const OptimizerFrameState &frame) {
  const double quaternion_norm = frame.q_GtoI.norm();
  return std::isfinite(frame.timestamp) && frame.q_GtoI.allFinite() && std::isfinite(quaternion_norm) &&
         std::abs(quaternion_norm - 1.0) <= 1e-6 && frame.p_IinG.allFinite() && frame.v_IinG.allFinite() &&
         frame.bias_g.allFinite() && frame.bias_a.allFinite();
}

bool valid_output_view(const OptimizerStateView &view) {
  return std::all_of(view.frames.begin(), view.frames.end(), valid_output_frame) &&
         std::all_of(view.landmarks.begin(), view.landmarks.end(),
                     [](const OptimizerLandmarkState &landmark) { return landmark.global_xyz.allFinite(); });
}

std::vector<std::shared_ptr<Feature>> copy_optimizer_feature_snapshot(const FeatureTrackSnapshots &snapshots) {
  std::vector<std::shared_ptr<Feature>> features;
  features.reserve(snapshots.size());
  for (const FeatureTrackSnapshot &snapshot : snapshots) {
    auto feature = std::make_shared<Feature>();
    feature->featid = snapshot.feature_id();
    feature->to_delete = snapshot.marked_for_deletion();
    feature->uvs = snapshot.uvs();
    feature->uvs_norm = snapshot.uvs_norm();
    feature->timestamps = snapshot.timestamps();
    feature->anchor_cam_id = snapshot.anchor_camera_id();
    feature->anchor_clone_timestamp = snapshot.anchor_timestamp();
    feature->p_FinA = snapshot.position_anchor();
    feature->p_FinG = snapshot.position_global();
    features.push_back(std::move(feature));
  }
  return features;
}

std::vector<std::shared_ptr<Feature>> copy_initialization_features(const ov_init::InitializationResult &result) {
  std::vector<std::shared_ptr<Feature>> features;
  features.reserve(result.landmarks.size());
  for (const ov_init::InitializedLandmark &landmark : result.landmarks) {
    if (!landmark.valid || !landmark.optimized)
      continue;

    auto feature = std::make_shared<Feature>();
    feature->featid = landmark.feature_id;
    feature->p_FinG = landmark.global_xyz;
    for (const ov_init::InitializedObservation &observation : result.observations) {
      if (observation.feature_id != landmark.feature_id)
        continue;
      const bool used_by_initializer =
          std::any_of(landmark.observations_used_by_initializer.begin(), landmark.observations_used_by_initializer.end(),
                      [&](const ov_init::InitializedObservationKey &key) {
                        return key.camera_id == observation.camera_id &&
                               std::abs(key.timestamp_cam - observation.timestamp_cam) < 1e-9;
                      });
      if (!used_by_initializer)
        continue;

      Eigen::VectorXf uv(2);
      uv << static_cast<float>(observation.uv_raw.x()), static_cast<float>(observation.uv_raw.y());
      Eigen::VectorXf uv_normalized(2);
      uv_normalized << static_cast<float>(observation.uv_normalized.x()), static_cast<float>(observation.uv_normalized.y());
      feature->timestamps[observation.camera_id].push_back(observation.timestamp_cam);
      feature->uvs[observation.camera_id].push_back(std::move(uv));
      feature->uvs_norm[observation.camera_id].push_back(std::move(uv_normalized));
    }
    features.push_back(std::move(feature));
  }
  return features;
}

std::shared_ptr<State> make_optimizer_compatibility_state(VioManagerOptions &params) {
  auto compatibility_state = std::make_shared<State>(params.state_options);
  Eigen::VectorXd camera_imu_offset(1);
  camera_imu_offset(0) = params.calib_camimu_dt;
  compatibility_state->_calib_dt_CAMtoIMU->set_value(camera_imu_offset);

  compatibility_state->_cam_intrinsics_cameras = params.camera_intrinsics;
  for (int camera_id = 0; camera_id < compatibility_state->_options.num_cameras; ++camera_id) {
    compatibility_state->_cam_intrinsics.at(camera_id)->set_value(params.camera_intrinsics.at(camera_id)->get_value());
    compatibility_state->_calib_IMUtoCAM.at(camera_id)->set_value(params.camera_extrinsics.at(camera_id));
  }
  return compatibility_state;
}

bool initialization_has_visual_support(const ov_init::InitializationResult &result,
                                       StreamVinsMarginalization marginalization, double target_timestamp) {
  return std::any_of(result.landmarks.begin(), result.landmarks.end(), [&](const ov_init::InitializedLandmark &landmark) {
    if (!landmark.valid || !landmark.optimized || landmark.observations_used_by_initializer.size() < 2)
      return false;
    const bool touches_target =
        std::any_of(landmark.observations_used_by_initializer.begin(), landmark.observations_used_by_initializer.end(),
                    [target_timestamp](const ov_init::InitializedObservationKey &key) {
                      return std::abs(key.timestamp_cam - target_timestamp) < 1e-9;
                    });
    return marginalization != StreamVinsMarginalization::MARGIN_OLD || touches_target;
  });
}

} // namespace

std::shared_ptr<const OptimizerStateView> VioManager::get_optimizer_state_view() const {
  std::shared_ptr<UpdaterOptimize> optimizer;
  {
    std::lock_guard<std::mutex> lock(optimizer_updater_mtx_);
    optimizer = updaterOPTIMIZE;
  }
  if (optimizer != nullptr)
    return optimizer->optimizer_state_view();
  return std::make_shared<const OptimizerStateView>();
}

VioManager::OutputSnapshot VioManager::get_output_snapshot() const {
  OutputSnapshot snapshot;
  {
    std::lock_guard<std::mutex> lock(optimizer_updater_mtx_);
    snapshot.state = state;
    snapshot.initialization_frames = vistream_initialization_output_frames_;
    if (updaterOPTIMIZE != nullptr) {
      snapshot.optimizer_view = updaterOPTIMIZE->optimizer_state_view();
      const UpdaterOptimize::PointcloudContextSnapshot context = updaterOPTIMIZE->pointcloud_context_snapshot();
      snapshot.model_to_metric = context.metric_scale;
      snapshot.model_to_metric_valid =
          context.scale_initialized && std::isfinite(context.metric_scale) && context.metric_scale > 0.0;
    }
    if (snapshot.state != nullptr) {
      snapshot.current.timestamp = snapshot.state->_timestamp;
      snapshot.current.q_GtoI = snapshot.state->_imu->quat();
      snapshot.current.p_IinG = snapshot.state->_imu->pos();
      snapshot.current.v_IinG = snapshot.state->_imu->vel();
      snapshot.current.bias_g = snapshot.state->_imu->bias_g();
      snapshot.current.bias_a = snapshot.state->_imu->bias_a();
    }
  }
  if (snapshot.state == nullptr)
    return snapshot;
  if (snapshot.optimizer_view != nullptr) {
    if (!valid_output_view(*snapshot.optimizer_view))
      return snapshot;
    if (!snapshot.optimizer_view->empty())
      snapshot.current = snapshot.optimizer_view->frames.back();
  }
  snapshot.valid = valid_output_frame(snapshot.current);
  return snapshot;
}

std::vector<StreamPoseDepthScaleRecord> VioManager::take_pose_depth_scale_records() {
  std::vector<StreamPoseDepthScaleRecord> records;
  std::lock_guard<std::mutex> lock(pose_depth_scale_records_mtx_);
  records.swap(pose_depth_scale_records_);
  return records;
}

std::vector<StreamDepthScaleRecord> VioManager::take_depth_scale_records() {
  std::vector<StreamDepthScaleRecord> records;
  std::lock_guard<std::mutex> lock(depth_scale_records_mtx_);
  records.swap(depth_scale_records_);
  return records;
}

void VioManager::record_depth_scales(const std::shared_ptr<const OptimizerStateView> &view) {
  if (view == nullptr || view->empty() || view->depth_scales.empty())
    return;
  const double newest = view->newest_timestamp();
  std::lock_guard<std::mutex> lock(depth_scale_records_mtx_);
  for (const OptimizerDepthScaleState &state : view->depth_scales) {
    StreamDepthScaleRecord record;
    record.timestamp = state.timestamp;
    record.newest_timestamp = newest;
    record.log_scale = state.log_scale;
    record.landmarks = state.landmarks;
    record.observed = state.observed;
    record.updates = state.updates;
    if (depth_scale_records_.size() >= 100000) // publisher absent: keep memory bounded
      depth_scale_records_.erase(depth_scale_records_.begin());
    depth_scale_records_.push_back(record);
  }
}

VioManager::OutputPropagationSnapshot VioManager::get_output_propagation_snapshot() const {
  OutputPropagationSnapshot snapshot;
  std::lock_guard<std::mutex> lock(optimizer_updater_mtx_);
  snapshot.state = state;
  return snapshot;
}

std::shared_ptr<UpdaterOptimize> VioManager::make_configured_optimizer_updater(bool detached_candidate) {
  auto optimizer = std::make_shared<UpdaterOptimize>(params.msckf_options, params.gravity_mag,
                                                      params.imu_noises.sigma_w, params.imu_noises.sigma_wb,
                                                      params.imu_noises.sigma_a, params.imu_noises.sigma_ab);
  optimizer->set_detached_candidate_diagnostics(detached_candidate);
  optimizer->max_iterations = params.opt_max_iterations;
  optimizer->max_solver_time = params.opt_max_time;
  optimizer->marginalize_old_solver_time_ratio = params.opt_marginalize_old_solver_time_ratio;
  optimizer->num_threads = params.opt_num_threads;
  optimizer->scale_sigma_pix = params.opt_scale_sigma_pix;
  optimizer->scale_minimum = params.opt_scale_minimum;
  optimizer->scale_random_walk_sigma = params.opt_scale_random_walk_sigma;
  optimizer->scale_filter_initial_sigma = params.opt_scale_filter_initial_sigma;
  optimizer->scale_filter_measurement_sigma = params.opt_scale_filter_measurement_sigma;
  optimizer->depth_scale = params.opt_depth_scale;
  optimizer->pointcloud_sim3_rotation_prior_weight = params.opt_pointcloud_sim3_rotation_prior_weight;
  optimizer->pointcloud_sim3_translation_prior_weight = params.opt_pointcloud_sim3_translation_prior_weight;
  optimizer->model_relative_translation_weight = params.opt_model_relative_translation_weight;
  optimizer->model_relative_translation_sigma_model = params.opt_model_relative_translation_sigma_model;
  optimizer->model_relative_translation_robust_loss_delta = params.opt_model_relative_translation_robust_loss_delta;
  optimizer->model_relative_translation_maximum_interval = params.opt_model_relative_translation_maximum_interval;
  optimizer->model_relative_translation_minimum_displacement_m = params.opt_model_relative_translation_minimum_displacement_m;
  optimizer->dense_reprojection_weight = params.opt_dense_reprojection_weight;
  optimizer->time_offset_online_enabled = params.opt_time_offset_online_enabled;
  optimizer->time_offset_prior_sigma = params.opt_time_offset_prior_sigma;
  optimizer->time_offset_max_abs = params.opt_time_offset_max_abs;
  optimizer->camera_intrinsics_online_enabled = params.opt_camera_intrinsics_online_enabled;
  optimizer->camera_intrinsics_prior_sigma_focal = params.opt_camera_intrinsics_prior_sigma_focal;
  optimizer->camera_intrinsics_prior_sigma_center = params.opt_camera_intrinsics_prior_sigma_center;
  optimizer->camera_intrinsics_prior_sigma_distortion = params.opt_camera_intrinsics_prior_sigma_distortion;
  optimizer->camera_extrinsics_online_enabled = params.opt_camera_extrinsics_online_enabled;
  optimizer->camera_extrinsics_prior_sigma_rotation = params.opt_camera_extrinsics_prior_sigma_rotation;
  optimizer->camera_extrinsics_prior_sigma_translation = params.opt_camera_extrinsics_prior_sigma_translation;
  optimizer->dense_reprojection_robust_loss_delta = params.opt_dense_reprojection_robust_loss_delta;
  optimizer->shared_reprojection_weight = params.opt_shared_reprojection_weight;
  optimizer->shared_reprojection_robust_loss_delta = params.opt_shared_reprojection_robust_loss_delta;
  return optimizer;
}

bool VioManager::commit_optimizer_initialization_result(const ov_init::InitializationResult &result,
                                                        const ov_core::CameraData &message, std::string *diagnostic) {
  const auto reject = [&](const std::string &reason) {
    if (diagnostic != nullptr)
      *diagnostic = reason;
    return false;
  };

  std::shared_ptr<UpdaterOptimize> live_updater;
  {
    std::lock_guard<std::mutex> lock(optimizer_updater_mtx_);
    live_updater = updaterOPTIMIZE;
  }
  if (live_updater == nullptr || stream_keyframe_selector_ == nullptr)
    return reject("optimizer initialization commit requires the optimization backend");
  if (is_initialized_vio)
    return reject("optimizer initialization commit was requested after the estimator became initialized");

  const uint64_t epoch = optimizer_initialization_async_->epoch.load(std::memory_order_acquire);
  const size_t solve_state_capacity = static_cast<size_t>(params.init_options.init_num_pose);
  const size_t runtime_retained_state_target = static_cast<size_t>(params.state_options.max_clone_size);
  const bool initial_window_requires_slide = solve_state_capacity > runtime_retained_state_target;
  const size_t expected_retained_state_capacity = std::min(solve_state_capacity, runtime_retained_state_target);
  std::string validation_diagnostic;
  if (result.init_epoch != epoch)
    return reject("optimizer initialization result belongs to a stale epoch");
  if (!result.validate(solve_state_capacity, &validation_diagnostic))
    return reject("invalid optimizer initialization result: " + validation_diagnostic);
  if (result.model_session_epoch == 0)
    return reject("acknowledged model initialization did not report its model session epoch");
#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
  // The runtime client is a different object from the initializer. Continue the
  // exact acknowledged session so HorizonStream retains its warmup cache, while
  // late outputs from any older session remain distinguishable and rejected.
  if (ff3d_stream_ == nullptr || !ff3d_stream_->adopt_model_session_epoch(result.model_session_epoch)) {
    return reject("runtime model client could not adopt the initializer model session");
  }
#endif
  if (result.frames.size() != solve_state_capacity || result.imu_intervals.size() + 1 != result.frames.size())
    return reject("optimizer initialization result does not contain one full solve window");
  if (message.timestamp + 1e-9 < result.newest_timestamp)
    return reject("camera callback predates the newest initialized state");
  if (std::abs(result.calibration.camera_imu_dt - params.calib_camimu_dt) > 1e-9)
    return reject("initializer and runtime camera-IMU offsets disagree");
  const Eigen::Vector3d expected_gravity(0.0, 0.0, params.gravity_mag);
  if (!result.gauge.gravity_G.isApprox(expected_gravity, 1e-8))
    return reject("initializer and runtime gravity vectors disagree");
  const std::shared_ptr<const OptimizerStateView> live_view = live_updater->optimizer_state_view();
  if (live_updater->active_state_count() != 0 || (live_view != nullptr && !live_view->empty()) ||
      live_updater->pending_marginalization_count() != 0) {
    return reject("optimizer initialization commit requires an empty live graph");
  }

  auto pending_state = make_optimizer_compatibility_state(params);
  const ov_init::InitializedFrame &newest_frame = result.frames.back();
  Eigen::Matrix<double, 16, 1> newest_imu;
  newest_imu << newest_frame.q_GtoI, newest_frame.p_IinG, newest_frame.v_IinG, newest_frame.bg, newest_frame.ba;
  pending_state->_imu->set_value(newest_imu);
  pending_state->_timestamp = newest_frame.timestamp_cam;

  auto pending_selector = std::make_shared<StreamVinsKeyframeSelector>(stream_keyframe_selector_->options());
  StreamVinsKeyframeDecision first_decision;
  for (const ov_init::InitializedFrame &frame : result.frames) {
    StreamVinsKeyframeSelector::FeatureMap frame_features;
    for (const ov_init::InitializedObservation &observation : result.observations) {
      if (observation.camera_id != 0 || std::abs(observation.timestamp_cam - frame.timestamp_cam) >= 1e-9)
        continue;
      StreamVinsNormalizedPoint point;
      point.x = observation.uv_normalized.x();
      point.y = observation.uv_normalized.y();
      frame_features.emplace(observation.feature_id, point);
    }
    first_decision = pending_selector->push_frame(std::move(frame_features));
  }

  size_t target_index = 0;
  double target_timestamp = -1.0;
  if (initial_window_requires_slide) {
    target_index = first_decision.marginalization == StreamVinsMarginalization::MARGIN_OLD
                       ? 0
                       : result.frames.size() - 2;
    target_timestamp = result.frames[target_index].timestamp_cam;
    if (!initialization_has_visual_support(result, first_decision.marginalization, target_timestamp))
      return reject("initialized solve window has no eligible visual family");
  }

  std::vector<std::shared_ptr<Feature>> initialization_features = copy_initialization_features(result);
  std::deque<double> pending_graph_times;
  for (size_t frame_index = 0; frame_index < result.frames.size(); ++frame_index) {
    if (!initial_window_requires_slide || frame_index != target_index)
      pending_graph_times.push_back(result.frames[frame_index].timestamp_cam);
  }

  std::shared_ptr<UpdaterOptimize> candidate_updater = make_configured_optimizer_updater(true);
  if (!candidate_updater->load_imu_buffer_snapshot(live_updater->imu_buffer_snapshot(), &validation_diagnostic))
    return reject("failed to snapshot live optimizer IMU data: " + validation_diagnostic);
  const uint64_t live_revision = live_view == nullptr ? 0 : live_view->revision;
  if (!candidate_updater->seed_optimizer_state_revision(live_revision, &validation_diagnostic))
    return reject("failed to seed optimizer candidate revision: " + validation_diagnostic);
  if (!candidate_updater->stage_initialization(result, runtime_retained_state_target, &validation_diagnostic))
    return reject("failed to stage optimizer initialization: " + validation_diagnostic);
  if (optimizer_initialization_async_->epoch.load(std::memory_order_acquire) != epoch)
    return reject("optimizer initialization epoch changed while staging");
  candidate_updater->commit_staged_initialization();
  if (candidate_updater->active_state_count() != solve_state_capacity)
    return reject("staged optimizer window was not installed at solve capacity");
  if (candidate_updater->retained_state_capacity() != expected_retained_state_capacity)
    return reject("staged optimizer window has an invalid retained capacity");

  {
    const auto model_camera = params.ff3d_camera_intrinsics.find(0);
    if (model_camera == params.ff3d_camera_intrinsics.end())
      return reject("point-cloud optimizer has no virtual camera calibration");
    const Eigen::MatrixXd intrinsics = model_camera->second->get_value();
    Eigen::Matrix<double, 8, 1> camera_values = Eigen::Matrix<double, 8, 1>::Zero();
    for (int index = 0; index < std::min<int>(8, intrinsics.rows()); ++index)
      camera_values(index) = intrinsics(index, 0);
    candidate_updater->set_pc_intrinsics(camera_values, false);
  }

  if (initial_window_requires_slide &&
      !candidate_updater->queue_marginalization(first_decision.marginalization, target_timestamp))
    return reject("optimizer refused the initialization window slide");
  candidate_updater->update(pending_state, initialization_features);
  const std::vector<UpdaterOptimize::MarginalizationResult> ready = candidate_updater->consume_marginalization_results();
  const std::vector<UpdaterOptimize::RetainedWindowGrowthResult> unexpected_growth =
      candidate_updater->consume_retained_window_growth_results();
  if (candidate_updater->graph_reset_required())
    return reject("initial optimizer solve failed: " + candidate_updater->graph_reset_reason());
  const size_t initial_visual_factor_count = candidate_updater->last_klt_reprojection_factor_count() +
                                             candidate_updater->last_dense_factor_count();
  if (initial_visual_factor_count == 0)
    return reject("initial optimizer solve did not add any visual factor");
  if (initial_window_requires_slide && first_decision.marginalization == StreamVinsMarginalization::MARGIN_OLD &&
      candidate_updater->last_marginalized_visual_factor_count() == 0) {
    return reject("initial oldest-state prior did not fold any visual factor");
  }
  if (!unexpected_growth.empty())
    return reject("initial optimizer solve unexpectedly completed a retained-window growth");
  if (initial_window_requires_slide) {
    if (ready.size() != 1 || ready.front().mode != first_decision.marginalization ||
        std::abs(ready.front().timestamp - target_timestamp) >= 1e-9 ||
        candidate_updater->pending_marginalization_count() != 0) {
      return reject("initial optimizer solve did not produce exactly one requested slide");
    }
  } else if (!ready.empty() || candidate_updater->pending_window_action_count() != 0) {
    return reject("underfilled initialization unexpectedly performed a window action");
  }
  if (optimizer_initialization_async_->epoch.load(std::memory_order_acquire) != epoch)
    return reject("optimizer initialization epoch changed after the first solve");

  if (initial_window_requires_slide &&
      !candidate_updater->commit_marginalized_state(target_timestamp, &validation_diagnostic))
    return reject("optimizer failed to commit its initial physical slide: " + validation_diagnostic);

  const std::shared_ptr<const OptimizerStateView> post_slide_view = candidate_updater->optimizer_state_view();
  if (post_slide_view == nullptr || post_slide_view->frames.size() != expected_retained_state_capacity)
    return reject("optimizer initialization did not publish the expected retained window");
  StreamModelChunkFrame initial_model_chunk_frame;
  {
    const UpdaterOptimize::PointcloudContextSnapshot initial_context = candidate_updater->pointcloud_context_snapshot();
    if (!initial_context.anchor_set)
      return reject("optimizer initialization did not install its model anchor");
    if (!StreamModelChunkFrame::create(0, initial_context.anchor_timestamp, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(),
                                       &initial_model_chunk_frame, &validation_diagnostic)) {
      return reject("optimizer initialization produced an invalid model frame: " + validation_diagnostic);
    }
  }
  if (!pending_state->_clones_IMU.empty())
    return reject("optimizer compatibility state unexpectedly owns historical clones");
  for (size_t frame_index = 0; frame_index < post_slide_view->frames.size(); ++frame_index) {
    if (std::abs(post_slide_view->frames[frame_index].timestamp - pending_graph_times[frame_index]) >= 1e-9)
      return reject("optimizer post-slide window timestamps disagree with the staged graph");
  }

  if (trackFEATS == nullptr)
    return reject("optimizer initialization has no live feature tracker");
  const std::shared_ptr<FeatureDatabase> feature_database = trackFEATS->get_feature_database();
  if (feature_database == nullptr)
    return reject("optimizer initialization has no live feature database");
  const std::vector<size_t> failed_feature_ids = initial_window_requires_slide ? ready.front().retired_feature_ids
                                                                               : std::vector<size_t>();
  std::unique_lock<std::mutex> updater_lock(optimizer_updater_mtx_);
  if (updaterOPTIMIZE.get() != live_updater.get())
    return reject("live optimizer changed while the detached candidate was solving");
  if (!candidate_updater->merge_imu_buffer_snapshot(live_updater->imu_buffer_snapshot(), &validation_diagnostic))
    return reject("failed to merge the live optimizer IMU tail: " + validation_diagnostic);
  if (optimizer_initialization_async_->epoch.load(std::memory_order_acquire) != epoch)
    return reject("optimizer initialization epoch changed before the transaction commit");

  std::vector<size_t> retired_feature_ids;
  if (initial_window_requires_slide) {
    if (first_decision.marginalization == StreamVinsMarginalization::MARGIN_OLD) {
      FeatureSlideResult slide = feature_database->slide_old_and_report(target_timestamp);
      retired_feature_ids = std::move(slide.retired_feature_ids);
    } else {
      feature_database->cleanup_measurements_before(result.oldest_timestamp);
      FeatureSlideResult slide = feature_database->slide_second_new_and_report(target_timestamp);
      retired_feature_ids = std::move(slide.retired_feature_ids);
    }
  }
  const std::vector<size_t> failed_retirements = feature_database->retire_features(failed_feature_ids);
  retired_feature_ids.insert(retired_feature_ids.end(), failed_retirements.begin(), failed_retirements.end());
  std::sort(retired_feature_ids.begin(), retired_feature_ids.end());
  retired_feature_ids.erase(std::unique(retired_feature_ids.begin(), retired_feature_ids.end()), retired_feature_ids.end());
  candidate_updater->retire_landmarks(retired_feature_ids);

  // Preserve the complete accepted initializer solution for the canonical
  // output. The optimizer view below may already have physically removed one
  // solve-window frame, while the model emitted Depth for every initializer
  // frame. The visualizer publishes these first and then the retained
  // optimizer view, so duplicate timestamps resolve to the newer optimized
  // values during packaging.
  vistream_initialization_output_frames_.clear();
  vistream_initialization_output_frames_.reserve(result.frames.size());
  for (const ov_init::InitializedFrame &frame : result.frames) {
    OptimizerFrameState output_frame;
    output_frame.timestamp = frame.timestamp_cam;
    output_frame.q_GtoI = frame.q_GtoI;
    output_frame.p_IinG = frame.p_IinG;
    output_frame.v_IinG = frame.v_IinG;
    output_frame.bias_g = frame.bg;
    output_frame.bias_a = frame.ba;
    vistream_initialization_output_frames_.push_back(output_frame);
  }

  state = std::move(pending_state);
  stream_keyframe_selector_ = std::move(pending_selector);
  previous_stream_candidate_time_ = result.newest_timestamp;
  stream_candidate_cadence_.seed_published_frame(result.newest_timestamp);
  stream_optimizer_sequence_ = 0;
  previous_stream_candidate_sequence_ = 0;
  clear_async_pointcloud_requests();
  stream_requested_model_times_.clear();
  stream_model_chunk_frame_ = initial_model_chunk_frame;
  if (stream_model_inference_scheduler_ != nullptr) {
    stream_model_inference_scheduler_->reset();
    stream_model_inference_scheduler_->seed(result.newest_timestamp);
  }
  pointcloud_context_installed_ = true;
  trackFEATS->set_num_features(std::floor(static_cast<double>(params.num_pts) /
                                         static_cast<double>(params.state_options.num_cameras)));
  propagator->invalidate_cache();
  timelastupdate = result.newest_timestamp;
  candidate_updater->set_detached_candidate_diagnostics(false);
  updaterOPTIMIZE = candidate_updater;
  const std::shared_ptr<const OptimizerStateView> committed_view = candidate_updater->optimizer_state_view();
  PRINT_INFO(GREEN "[OPT-INIT]: epoch=%llu solve_states=%zu initial_action=%s target=%.6f retained_states=%zu "
                   "runtime_target=%d landmarks=%zu host_clones=0\n" RESET,
             static_cast<unsigned long long>(epoch), solve_state_capacity,
             !initial_window_requires_slide
                 ? "RETAIN_AND_GROW"
                 : (first_decision.marginalization == StreamVinsMarginalization::MARGIN_OLD ? "MARGIN_OLD"
                                                                                            : "MARGIN_SECOND_NEW"),
             target_timestamp, committed_view->frames.size(), params.state_options.max_clone_size, committed_view->landmarks.size());
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

VioManager::VioManager(VioManagerOptions &params_) {

  // The optimization backend reuses OpenVINS transport, tracking, calibration, and IMU utilities,
  // but it is a VINS-style fixed-lag smoother.
  this->params = params_;
  params.print_and_load_estimator();
  params.print_and_load_noise();
  params.print_and_load_state();
  params.print_and_load_trackers();

  params.validate_candidate_only_publication_options();
  params.validate_model_relative_translation_options();
  params.validate_pose_depth_scale_options();
  params.validate_depth_scale_options();
  params.validate_online_calibration_options();
  pose_depth_scale_.window_intervals = params.opt_pose_depth_scale_window_intervals;
  pose_depth_scale_.minimum_vio_displacement_m = params.opt_pose_depth_scale_minimum_vio_displacement_m;
  params.init_options.validate_ff3d_warmup_options();
  if (params.state_options.max_clone_size < 2)
    throw std::invalid_argument("The optimization backend requires max_clones>=2");
  if (params.init_options.init_num_pose < 4)
    throw std::invalid_argument("The optimization backend requires init_num_pose>=4");
  if (params.init_options.init_num_pose > params.state_options.max_clone_size + 1)
    throw std::invalid_argument("The optimization backend requires init_num_pose<=max_clones + 1");
  if ((!std::isfinite(params.opt_scale_sigma_pix) || params.opt_scale_sigma_pix <= 0.0))
    throw std::invalid_argument("Stream point-cloud scale sigma must be positive");
  if (params.opt_points_per_keyframe <= 0 || !std::isfinite(params.opt_point_conf_thresh) || params.opt_point_conf_thresh < 0.0 ||
      !std::isfinite(params.opt_pc_wait_timeout) || params.opt_pc_wait_timeout <= 0.0)
    throw std::invalid_argument("Stream point-cloud sampling options must be finite/non-negative and timeout must be positive");
  if (!std::isfinite(params.opt_dense_reprojection_weight) || params.opt_dense_reprojection_weight <= 0.0 ||
      !std::isfinite(params.opt_dense_reprojection_robust_loss_delta) || params.opt_dense_reprojection_robust_loss_delta < 0.0)
    throw std::invalid_argument("Stream dense reprojection weight must be positive and robust-loss delta non-negative");
  if (!std::isfinite(params.opt_shared_reprojection_weight) || params.opt_shared_reprojection_weight <= 0.0 ||
      !std::isfinite(params.opt_shared_reprojection_robust_loss_delta) || params.opt_shared_reprojection_robust_loss_delta < 0.0)
    throw std::invalid_argument("Stream KLT reprojection weight must be positive and its robust-loss delta non-negative");

  // This will globally set the thread count we will use
  // -1 will reset to the system default threading (usually the num of cores)
  cv::setNumThreads(params.num_opencv_threads);
  cv::setRNGSeed(0);

  // Create the state!!
  state = std::make_shared<State>(params.state_options);

  // Timeoffset from camera to IMU
  Eigen::VectorXd temp_camimu_dt;
  temp_camimu_dt.resize(1);
  temp_camimu_dt(0) = params.calib_camimu_dt;
  state->_calib_dt_CAMtoIMU->set_value(temp_camimu_dt);

  // Loop through and load each of the cameras
  state->_cam_intrinsics_cameras = params.camera_intrinsics;
  for (int i = 0; i < state->_options.num_cameras; i++) {
    state->_cam_intrinsics.at(i)->set_value(params.camera_intrinsics.at(i)->get_value());
    state->_calib_IMUtoCAM.at(i)->set_value(params.camera_extrinsics.at(i));
  }

  // Let's make a feature extractor
  // NOTE: after we initialize we will increase the total number of feature tracks
  // NOTE: we will split the total number of features over all cameras uniformly
  int init_max_features = initialization_tracker_features();
  trackFEATS = std::shared_ptr<TrackBase>(new TrackKLT(state->_cam_intrinsics_cameras, init_max_features, params.fast_threshold,
                                                       params.grid_x, params.grid_y, params.min_px_dist));
  trackFEATS->set_viz_params(params.viz_font_scale, params.viz_font_thickness);

  // Initialize our state propagator
  propagator = std::make_shared<Propagator>(params.gravity_mag);

  // Optimization has one feature identity/lifecycle. The raw tracker's normalized observations are
  // projected into a virtual-pinhole mirror for FF3D instead of running an unrelated second KLT.
  optimizer_init_feature_database_ = std::make_shared<ov_core::FeatureDatabase>();
  initializer = std::make_shared<ov_init::InertialInitializer>(params.init_options, optimizer_init_feature_database_);
  initializer->set_source_feature_database(trackFEATS->get_feature_database());
  PRINT_DEBUG("[VioManager]: Optimizer initializer uses raw feature IDs with virtual-pinhole observations\n");

  // The optimization backend reuses the opt_klt_sigma_px pixel noise and the propagator's continuous IMU noise and gravity.
  updaterOPTIMIZE = make_configured_optimizer_updater();
  StreamVinsKeyframeSelector::Options keyframe_options;
  keyframe_options.candidate_frequency = params.opt_stream_candidate_frequency;
  keyframe_options.minimum_continuous_tracks = static_cast<size_t>(params.opt_stream_minimum_continuous_tracks);
  keyframe_options.parallax_pixels = params.opt_stream_parallax_pixels;
  keyframe_options.reference_focal = params.opt_stream_reference_focal;
  stream_keyframe_selector_ = std::make_shared<StreamVinsKeyframeSelector>(keyframe_options);
  stream_candidate_cadence_ = StreamVinsCandidateCadence(keyframe_options.candidate_frequency);
  stream_model_inference_scheduler_ = std::make_shared<StreamModelInferenceScheduler>(params.opt_stream_inference_frequency);
  PRINT_INFO(GREEN "[VioManager]: optimization backend enabled (sliding-window BA)\n" RESET);
#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
  // The model observations need the streaming 3D-inference client.
  ff3d_stream_ = std::make_shared<FF3DStreamClient>(params.init_options.ff3d_preprocess_plans.at(0).output_size());
#endif
}

VioManager::~VioManager() {}

bool VioManager::stream_candidate_due(double timestamp) const {
  if (stream_keyframe_selector_ == nullptr)
    return false;
  return stream_candidate_cadence_.due(timestamp);
}

bool VioManager::admit_stream_candidate(double timestamp) {
  if (stream_keyframe_selector_ == nullptr)
    return false;
  return stream_candidate_cadence_.admit(timestamp);
}

StreamVinsKeyframeSelector::FeatureMap VioManager::stream_feature_snapshot(double timestamp) const {
  StreamVinsKeyframeSelector::FeatureMap snapshot;
  const auto features = trackFEATS->get_feature_database()->features_containing(timestamp, false, true);
  snapshot.reserve(features.size());
  for (const auto &feature : features) {
    const auto times = feature->timestamps.find(0);
    const auto normalized = feature->uvs_norm.find(0);
    if (times == feature->timestamps.end() || normalized == feature->uvs_norm.end())
      continue;
    for (size_t index = 0; index < times->second.size() && index < normalized->second.size(); ++index) {
      if (std::abs(times->second[index] - timestamp) >= 1e-6)
        continue;
      StreamVinsNormalizedPoint point;
      point.x = normalized->second[index](0);
      point.y = normalized->second[index](1);
      if (std::isfinite(point.x) && std::isfinite(point.y))
        snapshot.emplace(feature->featid, point);
      break;
    }
  }
  return snapshot;
}

VioManager::StreamAsyncModelRequest VioManager::make_async_pointcloud_request(double timestamp,
                                                                               uint64_t source_sequence) const {
  StreamAsyncModelRequest request;
  request.timestamp = timestamp;
  request.source_sequence = source_sequence;
  request.feature_snapshot = stream_feature_snapshot(timestamp);
  request.valid = std::isfinite(timestamp);
  return request;
}

void VioManager::clear_async_pointcloud_requests() {
  stream_async_active_request_.clear();
  stream_async_pending_request_.clear();
  stream_async_submitted_count_ = 0;
  stream_async_completed_count_ = 0;
  stream_async_applied_count_ = 0;
  stream_async_klt_only_count_ = 0;
  stream_async_dropped_count_ = 0;
  stream_async_pending_replaced_count_ = 0;
}

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
void VioManager::offer_async_pointcloud_request(StreamAsyncModelRequest request) {
  if (!request.valid)
    return;
  if (stream_async_pending_request_.valid) {
    const double superseded_timestamp = stream_async_pending_request_.timestamp;
    stream_requested_model_times_.insert(superseded_timestamp);
    stream_async_pending_request_.clear();
    stream_async_pending_replaced_count_++;
    stream_async_dropped_count_++;
    PRINT_INFO(CYAN "[OPT-PC-ASYNC] event=pending_drop source=%.6f status=dropped reason=pending_overwritten "
                    "replaced_total=%llu dropped_total=%llu\n" RESET,
               superseded_timestamp,
               static_cast<unsigned long long>(stream_async_pending_replaced_count_),
               static_cast<unsigned long long>(stream_async_dropped_count_));
  }
  stream_async_pending_request_ = std::move(request);
}

void VioManager::retire_async_pointcloud_request(double timestamp) {
  if (stream_async_pending_request_.valid &&
      std::abs(stream_async_pending_request_.timestamp - timestamp) < 1e-9) {
    stream_requested_model_times_.insert(timestamp);
    stream_async_pending_request_.clear();
    stream_async_dropped_count_++;
    PRINT_INFO(CYAN "[OPT-PC-ASYNC] event=pending_drop source=%.6f status=dropped reason=source_marginalized "
                    "dropped_total=%llu\n" RESET,
               timestamp, static_cast<unsigned long long>(stream_async_dropped_count_));
  }
  // Do not cancel an active GPU request. The Python worker may still be computing it, and dispatching
  // a replacement immediately would turn the intended depth-one pipeline into an external FIFO.
}

void VioManager::advance_async_pointcloud_pipeline(
    double current_timestamp, uint64_t current_sequence, double marginalization_target,
    const std::shared_ptr<const OptimizerStateView> &solve_view) {
  if (ff3d_stream_ == nullptr || updaterOPTIMIZE == nullptr || solve_view == nullptr || !ff3d_stream_->ready())
    return;

  FF3DStreamKeyframeResult completed_result;
  bool transport_ok = false;
  const bool completion_available = ff3d_stream_->try_take_keyframe_result(completed_result, transport_ok);
  StreamAsyncModelRequest completed_request;
  bool completion_has_owner = false;
  if (completion_available) {
    stream_async_completed_count_++;
    if (stream_async_active_request_.valid) {
      completed_request = std::move(stream_async_active_request_);
      stream_async_active_request_.clear();
      completion_has_owner = true;
    }
    // Clear a failed local transaction before admitting a new one. The server enforces one admitted
    // request, so a transport-watchdog expiry cannot queue a replacement behind active GPU work.
    if (!transport_ok)
      ff3d_stream_->abandon_keyframe(completed_result.timestamp);
  }

  if (stream_async_active_request_.valid &&
      !stream_async_active_request_.freshness_expired_reported) {
    const bool source_active = solve_view->find_frame(stream_async_active_request_.timestamp) != nullptr;
    const bool source_marginalizing =
        marginalization_target >= 0.0 &&
        std::abs(stream_async_active_request_.timestamp - marginalization_target) < 1e-9;
    const StreamAsyncFreshnessResult freshness = evaluate_stream_async_freshness(
        stream_async_active_request_.source_sequence, current_sequence,
        stream_async_active_request_.timestamp, current_timestamp,
        params.opt_pc_async_inference_max_lag_frames,
        params.opt_pc_async_inference_max_lag_seconds, source_active, source_marginalizing);
    if (!freshness.fresh()) {
      stream_async_active_request_.freshness_expired_reported = true;
      PRINT_INFO(CYAN "[OPT-PC-ASYNC] event=inflight_stale source=%.6f current=%.6f source_seq=%llu "
                      "current_seq=%llu lag_optimizer_frames=%llu age_sec=%.6f reason=%s "
                      "action=drain_without_injection\n" RESET,
                 stream_async_active_request_.timestamp, current_timestamp,
                 static_cast<unsigned long long>(stream_async_active_request_.source_sequence),
                 static_cast<unsigned long long>(current_sequence),
                 static_cast<unsigned long long>(freshness.lag_optimizer_frames),
                 freshness.age_seconds, stream_async_freshness_reason_name(freshness.reason));
    }
  }

  // Freeing the completion slot permits exactly one latest pending request to start before result
  // ingestion, maximizing overlap with both ingestion and the Ceres solve below.
  if (stream_async_pending_request_.valid && !ff3d_stream_->async_keyframe_busy()) {
    const StreamAsyncModelRequest &pending = stream_async_pending_request_;
    const bool source_active = solve_view->find_frame(pending.timestamp) != nullptr;
    const bool source_marginalizing = marginalization_target >= 0.0 &&
                                      std::abs(pending.timestamp - marginalization_target) < 1e-9;
    const StreamAsyncFreshnessResult freshness = evaluate_stream_async_freshness(
        pending.source_sequence, current_sequence, pending.timestamp, current_timestamp,
        params.opt_pc_async_inference_max_lag_frames,
        params.opt_pc_async_inference_max_lag_seconds, source_active, source_marginalizing);
    if (!freshness.fresh()) {
      PRINT_INFO(CYAN "[OPT-PC-ASYNC] event=pending_drop source=%.6f current=%.6f source_seq=%llu "
                      "current_seq=%llu lag_optimizer_frames=%llu age_sec=%.6f status=dropped "
                      "reason=%s\n" RESET,
                 pending.timestamp, current_timestamp,
                 static_cast<unsigned long long>(pending.source_sequence),
                 static_cast<unsigned long long>(current_sequence),
                 static_cast<unsigned long long>(freshness.lag_optimizer_frames),
                 freshness.age_seconds, stream_async_freshness_reason_name(freshness.reason));
      stream_requested_model_times_.insert(pending.timestamp);
      stream_async_pending_request_.clear();
      stream_async_dropped_count_++;
    } else {
      // Keep pose in the immutable result payload even when no factor consumes it. The client
      // separately requires the server's tagged terminal, while the finite transport watchdog recovers
      // from a lost terminal or cross-topic payload without ever accepting a partial result.
      constexpr bool kNeedTerminalPose = true;
      if (ff3d_stream_->submit_keyframe_async(pending.timestamp, params.opt_pc_wait_timeout,
                                               /*need_depth*/ false, /*need_pointcloud*/ true,
                                               /*need_pose*/ kNeedTerminalPose)) {
        stream_async_active_request_ = std::move(stream_async_pending_request_);
        stream_async_pending_request_.clear();
        stream_async_active_request_.submitted_at = std::chrono::steady_clock::now();
        stream_async_submitted_count_++;
        PRINT_INFO(CYAN "[OPT-PC-ASYNC] event=submit source=%.6f current=%.6f source_seq=%llu "
                        "current_seq=%llu lag_optimizer_frames=%llu age_sec=%.6f submitted_total=%llu\n" RESET,
                   stream_async_active_request_.timestamp, current_timestamp,
                   static_cast<unsigned long long>(stream_async_active_request_.source_sequence),
                   static_cast<unsigned long long>(current_sequence),
                   static_cast<unsigned long long>(freshness.lag_optimizer_frames),
                   freshness.age_seconds,
                   static_cast<unsigned long long>(stream_async_submitted_count_));
      }
    }
  }

  if (!completion_available)
    return;
  if (!completion_has_owner) {
    stream_async_dropped_count_++;
    PRINT_WARNING(YELLOW "[OPT-PC-ASYNC] event=complete source=%.6f current=%.6f status=dropped "
                         "reason=missing_manager_owner dropped_total=%llu\n" RESET,
                  completed_result.timestamp, current_timestamp,
                  static_cast<unsigned long long>(stream_async_dropped_count_));
    return;
  }

  const auto completion_time = std::chrono::steady_clock::now();
  const double service_seconds =
      std::chrono::duration_cast<std::chrono::duration<double>>(completion_time - completed_request.submitted_at)
          .count();
  const bool timestamp_matches =
      std::abs(completed_result.timestamp - completed_request.timestamp) < 1e-6;
  const bool source_active = solve_view->find_frame(completed_request.timestamp) != nullptr;
  const bool source_marginalizing = marginalization_target >= 0.0 &&
                                    std::abs(completed_request.timestamp - marginalization_target) < 1e-9;
  const StreamAsyncFreshnessResult freshness = evaluate_stream_async_freshness(
      completed_request.source_sequence, current_sequence, completed_request.timestamp,
      current_timestamp, params.opt_pc_async_inference_max_lag_frames,
      params.opt_pc_async_inference_max_lag_seconds, source_active, source_marginalizing);
  constexpr bool kNeedTerminalPose = true;

  const char *status = "dropped";
  const char *reason = "apply_failed";
  PointcloudApplyOutcome apply_outcome = PointcloudApplyOutcome::FAILED;
  if (!timestamp_matches) {
    reason = "timestamp_mismatch";
  } else if (!transport_ok || !completed_result.has_pointcloud ||
             (kNeedTerminalPose && !completed_result.has_pose)) {
    reason = "transport_incomplete";
  } else if (!freshness.fresh()) {
    reason = stream_async_freshness_reason_name(freshness.reason);
    // Too old for the graph, but its Depth is still reconstruction output: keep the frame's scale record.
    // Without both VIO camera centres in the optimizer snapshot the previous frames' scale is held.
    record_pose_depth_scale(completed_request.timestamp, completed_result);
  } else {
    apply_outcome = apply_pointcloud_observation(completed_request, completed_result);
    if (apply_outcome == PointcloudApplyOutcome::APPLIED) {
      status = "applied";
      reason = "model_observation_recorded";
    } else if (apply_outcome == PointcloudApplyOutcome::KLT_ONLY) {
      status = "klt_only";
      reason = "no_model_observation_recorded";
    }
  }

  stream_requested_model_times_.insert(completed_request.timestamp);
  if (apply_outcome == PointcloudApplyOutcome::APPLIED)
    stream_async_applied_count_++;
  else if (apply_outcome == PointcloudApplyOutcome::KLT_ONLY)
    stream_async_klt_only_count_++;
  else
    stream_async_dropped_count_++;
  PRINT_INFO(CYAN "[OPT-PC-ASYNC] event=complete source=%.6f current=%.6f source_seq=%llu current_seq=%llu "
                  "lag_optimizer_frames=%llu age_sec=%.6f service_sec=%.6f status=%s reason=%s "
                  "completed_total=%llu applied_total=%llu klt_only_total=%llu dropped_total=%llu\n" RESET,
             completed_request.timestamp, current_timestamp,
             static_cast<unsigned long long>(completed_request.source_sequence),
             static_cast<unsigned long long>(current_sequence),
             static_cast<unsigned long long>(freshness.lag_optimizer_frames),
             freshness.age_seconds, service_seconds, status, reason,
             static_cast<unsigned long long>(stream_async_completed_count_),
             static_cast<unsigned long long>(stream_async_applied_count_),
             static_cast<unsigned long long>(stream_async_klt_only_count_),
             static_cast<unsigned long long>(stream_async_dropped_count_));
}
#endif

int VioManager::initialization_tracker_features() const {
  const int features = std::floor((double)params.init_options.init_max_features / (double)params.state_options.num_cameras);
  if (!params.init_options.init_max_features_in_model_view)
    return features;

  // Share of the raw image whose rays fall inside the model camera's image, over a grid of raw pixels. A pixel
  // whose ray does not map back onto itself is outside the raw camera's valid field of view.
  const int samples = 64;
  double covered = 0.0, total = 0.0;
  for (const auto &camera : params.camera_intrinsics) {
    const auto model_camera = params.ff3d_camera_intrinsics.find(camera.first);
    if (camera.second == nullptr || model_camera == params.ff3d_camera_intrinsics.end() || model_camera->second == nullptr)
      continue;
    for (int row = 0; row < samples; ++row) {
      for (int column = 0; column < samples; ++column) {
        total += 1.0;
        const Eigen::Vector2d pixel((column + 0.5) * camera.second->w() / samples, (row + 0.5) * camera.second->h() / samples);
        const Eigen::Vector2d normalized = camera.second->undistort_d(pixel);
        if (!normalized.allFinite() || (camera.second->distort_d(normalized) - pixel).norm() > 1.0)
          continue;
        const Eigen::Vector2d model_pixel = model_camera->second->distort_d(normalized);
        if (model_pixel.allFinite() && model_pixel.x() >= 0.0 && model_pixel.y() >= 0.0 &&
            model_pixel.x() < static_cast<double>(model_camera->second->w()) &&
            model_pixel.y() < static_cast<double>(model_camera->second->h()))
          covered += 1.0;
      }
    }
  }
  if (covered <= 0.0)
    return features;
  const int runtime_features = std::floor((double)params.num_pts / (double)params.state_options.num_cameras);
  const int scaled = std::max(features, std::min(runtime_features, (int)std::ceil(features * total / covered)));
  PRINT_INFO("[INIT]: the model camera covers %.1f%% of the raw image, so the tracker extracts %d instead of %d features "
             "before initialization\n", 100.0 * covered / total, scaled, features);
  return scaled;
}

void VioManager::mirror_optimizer_initialization_features(double timestamp) {
  if (optimizer_init_feature_database_ == nullptr)
    return;

  const auto features = trackFEATS->get_feature_database()->features_containing(timestamp, false, true);
  for (const auto &feature : features) {
    for (const auto &camera_timestamps : feature->timestamps) {
      const size_t camera_id = camera_timestamps.first;
      const auto normalized = feature->uvs_norm.find(camera_id);
      const auto model_camera = params.ff3d_camera_intrinsics.find(camera_id);
      if (normalized == feature->uvs_norm.end() || model_camera == params.ff3d_camera_intrinsics.end() || model_camera->second == nullptr)
        continue;
      const size_t count = std::min(camera_timestamps.second.size(), normalized->second.size());
      for (size_t index = 0; index < count; ++index) {
        if (std::abs(camera_timestamps.second[index] - timestamp) >= 1e-9 || normalized->second[index].size() < 2)
          continue;
        const Eigen::Vector2d normalized_point = normalized->second[index].head<2>().cast<double>();
        const Eigen::Vector2d initializer_pixel = model_camera->second->distort_d(normalized_point);
        if (!initializer_pixel.allFinite() || initializer_pixel.x() < 0.0 || initializer_pixel.y() < 0.0 ||
            initializer_pixel.x() >= static_cast<double>(model_camera->second->w()) ||
            initializer_pixel.y() >= static_cast<double>(model_camera->second->h()))
          continue;
        optimizer_init_feature_database_->update_feature(feature->featid, timestamp, camera_id,
                                                         static_cast<float>(initializer_pixel.x()),
                                                         static_cast<float>(initializer_pixel.y()),
                                                         static_cast<float>(normalized_point.x()),
                                                         static_cast<float>(normalized_point.y()));
      }
    }
  }
}

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
// Confidence-filter first, then uniformly subsample the surviving row-major candidates. This matches the
// batch shared-scale point-cloud constraint sampler and deliberately avoids patch-max selection once every
// retained point passed the gate.
static UpdaterOptimize::PointObsVector sample_pointcloud_grid(const cv::Mat &pc, int desired, double conf_thresh,
                                                               bool has_confidence) {
  UpdaterOptimize::PointObsVector candidates;
  if (pc.empty() || pc.type() != CV_32FC4 || desired <= 0)
    return candidates;
  const int rows = pc.rows, cols = pc.cols;
  candidates.reserve(static_cast<size_t>(rows) * cols);
  for (int v = 0; v < rows; ++v) {
    for (int u = 0; u < cols; ++u) {
      const cv::Vec4f &point = pc.at<cv::Vec4f>(v, u);
      if (!valid_stream_pointcloud_geometry(point) || !std::isfinite(point[3]) ||
          (has_confidence && point[3] < conf_thresh)) {
        continue;
      }
      UpdaterOptimize::PointObs o;
      o.uv = Eigen::Vector2d(static_cast<double>(u), static_cast<double>(v));
      o.p_c0 = Eigen::Vector3d(point[0], point[1], point[2]);
      o.conf = point[3];
      candidates.push_back(o);
    }
  }

  const size_t selected_count = std::min(static_cast<size_t>(desired), candidates.size());
  if (selected_count == candidates.size())
    return candidates;
  UpdaterOptimize::PointObsVector out;
  out.reserve(selected_count);
  for (size_t output_index = 0; output_index < selected_count; ++output_index) {
    const size_t candidate_index = selected_count == 1
                                       ? candidates.size() / 2
                                       : static_cast<size_t>(static_cast<long double>(output_index) /
                                                             static_cast<long double>(selected_count - 1) *
                                                             static_cast<long double>(candidates.size() - 1));
    out.push_back(candidates[candidate_index]);
  }
  return out;
}
#endif

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
void VioManager::record_pose_depth_scale(double timestamp, const FF3DStreamKeyframeResult &result) {
  if (!result.has_pose || updaterOPTIMIZE == nullptr || state == nullptr || state->_calib_IMUtoCAM.count(0) == 0)
    return;
  // One optimizer snapshot supplies both VIO camera centres of the newest step.
  const std::shared_ptr<const OptimizerStateView> view = updaterOPTIMIZE->optimizer_state_view();
  const Eigen::Matrix3d R_ItoC = state->_calib_IMUtoCAM.at(0)->Rot();
  const Eigen::Vector3d p_IinC = state->_calib_IMUtoCAM.at(0)->pos();
  const auto vio_centre = [&](double time, Eigen::Vector3d *p_CinG) {
    const OptimizerFrameState *frame = view == nullptr ? nullptr : view->find_frame(time);
    if (frame == nullptr)
      return false;
    const Eigen::Matrix3d R_GtoC = R_ItoC * quat_2_Rot(frame->q_GtoI);
    *p_CinG = frame->p_IinG - R_GtoC.transpose() * p_IinC;
    return true;
  };
  StreamPoseDepthScaleRecord record;
  pose_depth_scale_.add(timestamp, result.model_session_epoch, result.pos, vio_centre, &record);
  std::lock_guard<std::mutex> lock(pose_depth_scale_records_mtx_);
  if (pose_depth_scale_records_.size() >= 100000) // publisher absent: keep memory bounded
    pose_depth_scale_records_.erase(pose_depth_scale_records_.begin());
  pose_depth_scale_records_.push_back(record);
}

VioManager::PointcloudApplyOutcome VioManager::apply_pointcloud_observation(
    const StreamAsyncModelRequest &request, const FF3DStreamKeyframeResult &res) {
  const double t = request.timestamp;
  if (ff3d_stream_ == nullptr || updaterOPTIMIZE == nullptr || !ff3d_stream_->ready())
    return PointcloudApplyOutcome::FAILED;
  // Reconstruction output only; recorded before any graph decision so dropped point clouds keep their scale.
  record_pose_depth_scale(t, res);

  // 1. The initialization commit installs the model anchor, scale, and intrinsics. Keep this fallback for an
  //    optimizer that received them from no initialization result.
  if (!pointcloud_context_installed_) {
    if (!stream_model_chunk_frame_.valid()) {
      PRINT_WARNING(YELLOW "[OPT-PC]: model anchor is unavailable; retaining keyframe %.6f as KLT-only\n" RESET, t);
      return PointcloudApplyOutcome::KLT_ONLY;
    }
    updaterOPTIMIZE->set_anchor(initializer->get_anchor_R_GtoI0(), initializer->get_anchor_p_I0inG(),
                                stream_model_chunk_frame_.boundary_timestamp());
    updaterOPTIMIZE->set_scale_initial_guess(initializer->get_metric_scale());
    if (!params.ff3d_camera_intrinsics.empty() && params.ff3d_camera_intrinsics.count(0)) {
      Eigen::MatrixXd intr = params.ff3d_camera_intrinsics.at(0)->get_value();
      Eigen::Matrix<double, 8, 1> cam_vals = Eigen::Matrix<double, 8, 1>::Zero();
      for (int j = 0; j < 8 && j < intr.rows(); j++)
        cam_vals(j) = intr(j, 0);
      updaterOPTIMIZE->set_pc_intrinsics(cam_vals, false); // model output is an undistorted virtual pinhole
    }
    pointcloud_context_installed_ = true;
    PRINT_INFO(GREEN "[OPT-PC]: model anchor pose + point-cloud intrinsics captured from init\n" RESET);
  }

  // 2. Depth-sample cache GC: keep every feature that still exists in the database, including lost tracks
  // waiting for selection/retry.
  std::unordered_set<size_t> active_feature_ids;
  for (const auto &feature : trackFEATS->get_feature_database()->get_internal_data())
    active_feature_ids.insert(feature.first);
  const size_t pruned = updaterOPTIMIZE->prune_feature_pc_obs(active_feature_ids);
  if (pruned > 0)
    PRINT_DEBUG(BLUE "[OPT-SHARED]: pruned %zu associations whose feature IDs left the database\n" RESET, pruned);

  // 3. Apply the exact keyframe selected one candidate later by the C++ policy. Transport has already
  // completed; graph mutation remains exclusively on this camera/optimizer thread.
  if (!std::isfinite(t)) {
    PRINT_WARNING(YELLOW "[OPT-PC]: keyframe has a non-finite timestamp; retaining it as KLT-only\n" RESET);
    return PointcloudApplyOutcome::KLT_ONLY;
  }
  if (!stream_model_chunk_frame_.valid()) {
    PRINT_WARNING(YELLOW "[OPT-PC]: keyframe %.6f has no installed model frame; retaining it as KLT-only\n" RESET, t);
    return PointcloudApplyOutcome::KLT_ONLY;
  }
  {
    StreamModelCameraPose raw_model_pose;
    raw_model_pose.R_chart_to_camera = quat_2_Rot(res.quat);
    raw_model_pose.p_camera_in_chart = res.pos;
    StreamModelCameraPose model_pose;
    std::string pose_diagnostic;
    if (!stream_model_chunk_frame_.rebase_pose(raw_model_pose, &model_pose, &pose_diagnostic)) {
      PRINT_WARNING(YELLOW "[OPT-PC]: keyframe %.6f model pose is invalid: %s; retaining it as KLT-only\n" RESET, t,
                    pose_diagnostic.c_str());
      return PointcloudApplyOutcome::KLT_ONLY;
    }
  }

  bool model_observation_recorded = false;
  const auto record_relative_pose = [&]() {
    if (!res.has_pose || !res.quat.allFinite() || std::abs(res.quat.norm() - 1.0) > 1e-6) {
      PRINT_WARNING(YELLOW "[OPT-MODEL-MOTION]: source=%.6f status=rejected reason=invalid_pose\n" RESET, t);
      return false;
    }
    std::string diagnostic;
    const bool accepted = updaterOPTIMIZE->record_model_relative_translation_pose(
        t, res.model_session_epoch, quat_2_Rot(res.quat), res.pos, &diagnostic);
    PRINT_DEBUG(CYAN "[OPT-MODEL-MOTION]: source=%.6f session=%u status=%s reason=%s pending_pairs=%zu\n" RESET,
                t, res.model_session_epoch, accepted ? "accepted" : "rejected", diagnostic.c_str(),
                updaterOPTIMIZE->pending_model_relative_translations());
    return accepted;
  };

  // Feature-Free factors: dense points sampled from the model point cloud.
  UpdaterOptimize::PointObsVector dense_observations =
      sample_pointcloud_grid(res.pointcloud, params.opt_points_per_keyframe, params.opt_point_conf_thresh,
                             res.pointcloud_has_confidence);
  for (UpdaterOptimize::PointObs &observation : dense_observations) {
    Eigen::Vector3d point_in_chunk;
    if (!stream_model_chunk_frame_.rebase_point(observation.p_c0, &point_in_chunk)) {
      PRINT_WARNING(YELLOW "[OPT-PC]: keyframe %.6f contains a point that cannot be rebased; retaining it as KLT-only\n"
                           RESET,
                    t);
      return PointcloudApplyOutcome::KLT_ONLY;
    }
    observation.p_c0 = point_in_chunk;
  }
  updaterOPTIMIZE->set_keyframe_pc_obs(t, dense_observations);
  model_observation_recorded = !dense_observations.empty();
  PRINT_DEBUG(BLUE "[OPT-PC]: keyframe %.4f -> %zu independent points\n" RESET, t, dense_observations.size());

  // Depth scale state: the raw model depth at each tracked landmark's pixel, sampled with the viewer anchor's rules
  // from the depth image (not the confidence-gated point cloud), so low-confidence frames keep their landmarks. The
  // depth image shares the point cloud's grid; a mismatched or missing image leaves the frame without depth samples
  // (its state then follows the smoothness term).
  if (params.ff3d_camera_intrinsics.count(0)) {
    const bool depth_scale_sampling = res.has_depth && !res.depth.empty() && res.depth.type() == CV_32FC2 &&
                                      res.depth.rows == res.pointcloud.rows && res.depth.cols == res.pointcloud.cols;
    if (!depth_scale_sampling) {
      PRINT_WARNING(YELLOW "[OPT-DEPTH-SCALE]: keyframe %.6f has no usable depth image (has_depth=%d %dx%d vs %dx%d)\n" RESET, t,
                    res.has_depth, res.depth.rows, res.depth.cols, res.pointcloud.rows, res.pointcloud.cols);
    } else {
      const float depth_confidence_threshold =
          stream_depth_confidence_threshold(res.depth, params.opt_depth_scale.min_confidence_rank);
      std::vector<std::pair<size_t, StreamVinsNormalizedPoint>> current_features(request.feature_snapshot.begin(),
                                                                                 request.feature_snapshot.end());
      std::sort(current_features.begin(), current_features.end(),
                [](const std::pair<size_t, StreamVinsNormalizedPoint> &a,
                   const std::pair<size_t, StreamVinsNormalizedPoint> &b) { return a.first < b.first; });
      size_t depth_samples = 0;
      for (const auto &feature : current_features) {
        const size_t feature_id = feature.first;
        if (active_feature_ids.count(feature_id) == 0)
          continue;
        const Eigen::Vector2d uv_model = params.ff3d_camera_intrinsics.at(0)->distort_d(
            Eigen::Vector2d(feature.second.x, feature.second.y));
        if (!uv_model.allFinite() || uv_model.x() < 0.0 || uv_model.y() < 0.0 ||
            uv_model.x() > res.pointcloud.cols - 1.0 || uv_model.y() > res.pointcloud.rows - 1.0) {
          continue;
        }
        StreamDepthSample depth_sample;
        if (sample_stream_depth(res.depth, uv_model.x(), uv_model.y(), params.opt_depth_scale.edge_max_ratio,
                                depth_confidence_threshold, &depth_sample.depth_camera, &depth_sample.confidence) &&
            updaterOPTIMIZE->set_feature_depth_sample(t, feature_id, depth_sample))
          depth_samples++;
      }
      PRINT_DEBUG(BLUE "[OPT-DEPTH-SCALE]: keyframe %.4f -> %zu depth samples (confidence >= %.4f)\n" RESET, t, depth_samples,
                  depth_confidence_threshold);
      model_observation_recorded = model_observation_recorded || depth_samples > 0;
    }
  }
  model_observation_recorded = record_relative_pose() || model_observation_recorded;
  return model_observation_recorded ? PointcloudApplyOutcome::APPLIED
                                    : PointcloudApplyOutcome::KLT_ONLY;
}
#endif

void VioManager::reset_system(double timestamp) {

  std::lock_guard<std::mutex> optimizer_lock(optimizer_updater_mtx_);

  advance_initialization_epoch();

  PRINT_WARNING(YELLOW "========================================\n" RESET);
  PRINT_WARNING(YELLOW "[RESET]: System reset triggered at %.3f seconds\n" RESET, timestamp);
  PRINT_WARNING(YELLOW "========================================\n" RESET);

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
  // Strict model sessions must prove that their published request is terminal and that the remote
  // adapter has completed reset before any new initializer can publish into the session. A missing
  // ACK aborts this camera transaction instead of racing a new request against a draining server.
  if (ff3d_stream_ != nullptr &&
      !ff3d_stream_->reset_model_barrier(params.opt_pc_async_reset_timeout)) {
    throw std::runtime_error("strict model reset barrier failed; refusing to start a new model session");
  }
#endif

  // Reset status flags and bookkeeping
  did_reset = true;
  did_reset_for_serial = true;
  is_initialized_vio = false;
  timelastupdate = -1;
  distance = 0.0;
  startup_time = -1;

  // Point-cloud streaming: drop the model's stream state and re-arm warmup for the next init.
  pointcloud_context_installed_ = false;
  stream_candidate_cadence_.reset();
  previous_stream_candidate_time_ = -1.0;
  stream_optimizer_sequence_ = 0;
  previous_stream_candidate_sequence_ = 0;
  clear_async_pointcloud_requests();
  vistream_initialization_output_frames_.clear();
  stream_requested_model_times_.clear();
  stream_model_chunk_frame_ = StreamModelChunkFrame();
  if (stream_keyframe_selector_ != nullptr)
    stream_keyframe_selector_->reset();
  if (stream_model_inference_scheduler_ != nullptr)
    stream_model_inference_scheduler_->reset();
  if (updaterOPTIMIZE != nullptr)
    updaterOPTIMIZE->reset();
  good_features_MSCKF.clear();
  {
    std::lock_guard<std::mutex> lck(camera_queue_init_mtx);
    optimizer_initialization_candidates_.clear();
  }

  // Recreate state and set calibration parameters from configuration
  state = std::make_shared<State>(params.state_options);

  Eigen::VectorXd temp_camimu_dt(1);
  temp_camimu_dt(0) = params.calib_camimu_dt;
  state->_calib_dt_CAMtoIMU->set_value(temp_camimu_dt);

  state->_cam_intrinsics_cameras = params.camera_intrinsics;
  for (int i = 0; i < state->_options.num_cameras; i++) {
    state->_cam_intrinsics.at(i)->set_value(params.camera_intrinsics.at(i)->get_value());
    state->_calib_IMUtoCAM.at(i)->set_value(params.camera_extrinsics.at(i));
  }

  // Recreate trackers
  int init_max_features = initialization_tracker_features();
  trackFEATS = std::shared_ptr<TrackBase>(new TrackKLT(state->_cam_intrinsics_cameras, init_max_features, params.fast_threshold,
                                                       params.grid_x, params.grid_y, params.min_px_dist));
  trackFEATS->set_viz_params(params.viz_font_scale, params.viz_font_thickness);

  // Recreate propagator and initializer
  propagator = std::make_shared<Propagator>(params.gravity_mag);
  optimizer_init_feature_database_ = std::make_shared<ov_core::FeatureDatabase>();
  initializer = std::make_shared<ov_init::InertialInitializer>(params.init_options, optimizer_init_feature_database_);
  initializer->set_source_feature_database(trackFEATS->get_feature_database());

  // Restore the initialization log stream after recreating initializer
  if (initializer != nullptr && init_of_state_est != nullptr) {
    initializer->set_logstreams(init_of_state_est);
  }

}

void VioManager::feed_measurement_imu(const ov_core::ImuData &message) {

  double oldest_time = -1.0;
  bool initialized_for_feed = false;
  {
    std::lock_guard<std::mutex> optimizer_lock(optimizer_updater_mtx_);
    initialized_for_feed = is_initialized_vio;
    const std::shared_ptr<UpdaterOptimize> optimizer = updaterOPTIMIZE;
    if (initialized_for_feed) {
      // Keep the IMU of the optimizer's window.
      const std::shared_ptr<const OptimizerStateView> view = optimizer == nullptr ? nullptr : optimizer->optimizer_state_view();
      if (view != nullptr && !view->empty())
        oldest_time = view->oldest_timestamp() + state->_calib_dt_CAMtoIMU->value()(0);
    } else {
      // message.timestamp is already in the IMU clock. Retain one extra 0.20 s beyond the
      // initializer's camera-window guard so the newest camera/IMU phase offset cannot trim the
      // left interpolation bracket before a value snapshot is taken.
      oldest_time = message.timestamp - params.init_options.init_window_time - 0.30;
    }

    const bool pin_optimizer_initialization_imu =
        !initialized_for_feed && optimizer_initialization_async_->imu_retention_epoch.load(std::memory_order_acquire) != 0;
    const double estimator_oldest_time = pin_optimizer_initialization_imu ? -1.0 : oldest_time;
    propagator->feed_imu(message, estimator_oldest_time);
    if (optimizer != nullptr)
      optimizer->feed_imu(message, estimator_oldest_time);
  }

  // Push back to our initializer
  if (!initialized_for_feed) {
    initializer->feed_imu(message, oldest_time);
  }
}

void VioManager::track_image_and_update(const ov_core::CameraData &message_const) {

  // Start timing
  rT1 = boost::posix_time::microsec_clock::local_time();

  // Assert we have valid measurement data and ids
  assert(!message_const.sensor_ids.empty());
  assert(message_const.sensor_ids.size() == message_const.images.size());
  for (size_t i = 0; i < message_const.sensor_ids.size() - 1; i++) {
    assert(message_const.sensor_ids.at(i) != message_const.sensor_ids.at(i + 1));
  }
  ov_core::CameraData message = message_const;

  // Clear reset display flag from previous reset
  // (kept true between resets so 20Hz publish thread continues showing RESET overlay)
  did_reset = false;

  // Before initialization, the secondary FF3D stream stays full-rate for the
  // initializer. Afterwards it only needs admitted optimizer candidates.
  const auto process_ff3d_image = [&]() {
    // Create separate message for FF3D callback (preprocessed images)
    ov_core::CameraData message_ff3d;
    message_ff3d.timestamp = message.timestamp;
    message_ff3d.sensor_ids = message.sensor_ids;

    for (size_t i = 0; i < message.sensor_ids.size(); i++) {
      const size_t cam_id = message.sensor_ids.at(i);
      const auto &plan = params.init_options.ff3d_preprocess_plans.at(cam_id);
      ov_core::FF3DPreprocessOutput processed =
          ov_core::applyFF3DPreprocessPlan(plan, message.images.at(i), message.masks.at(i));
      message_ff3d.images.push_back(std::move(processed.image));
      message_ff3d.masks.push_back(std::move(processed.mask));
    }

    // Call callback with preprocessed images for FF3D
    if (processed_camera_callback) {
      processed_camera_callback(message_ff3d);
    }

    // message remains unmodified - main tracking uses original images
  };

  const bool model_image_processed_before_tracking = !is_initialized_vio;
  if (model_image_processed_before_tracking) {
    process_ff3d_image();
  }

  // Perform our feature tracking on the original images. Once the
  // optimizer is initialized, candidate-gated policies still maintain KLT on every admitted
  // raw image, but publish observations only on optimizer-candidate frames.
  if (is_initialized_vio) {
    const ov_core::TrackBase::FramePublishPolicy frame_policy =
        stream_candidate_due(message.timestamp) ? ov_core::TrackBase::FramePublishPolicy::PUBLISH
                                                : ov_core::TrackBase::FramePublishPolicy::TRACK_ONLY;
    trackFEATS->feed_new_camera(message, frame_policy);
  } else {
    trackFEATS->feed_new_camera(message);
  }
  if (!is_initialized_vio)
    mirror_optimizer_initialization_features(message.timestamp);

  rT2 = boost::posix_time::microsec_clock::local_time();

  // If we do not have VIO initialization, then try to initialize
  const bool initialized_before_callback = is_initialized_vio;
  if (!is_initialized_vio) {
    is_initialized_vio = try_to_initialize(message);
    if (!is_initialized_vio) {
      double time_track = (rT2 - rT1).total_microseconds() * 1e-6;
      PRINT_DEBUG(BLUE "[TIME]: %.4f seconds for tracking\n" RESET, time_track);
      return;
    }
  }

  // The detached initializer may finish several camera callbacks after its newest initialized
  // frame. Replay their value-only metadata in sensor-time order so the optimizer builds each
  // admitted VINS slot instead of integrating directly across the whole initialization latency.
  if (!initialized_before_callback && is_initialized_vio) {
    std::vector<OptimizerInitializationCandidate> candidates;
    {
      std::lock_guard<std::mutex> lock(camera_queue_init_mtx);
      candidates.swap(optimizer_initialization_candidates_);
    }
    const uint64_t epoch = optimizer_initialization_async_->epoch.load(std::memory_order_acquire);
    std::sort(candidates.begin(), candidates.end(), [](const auto &left, const auto &right) {
      return left.timestamp < right.timestamp;
    });
    double last_replayed_timestamp = -1.0;
    for (const OptimizerInitializationCandidate &candidate : candidates) {
      if (candidate.epoch != epoch || candidate.timestamp <= state->_timestamp + 1e-9 ||
          std::abs(candidate.timestamp - last_replayed_timestamp) < 1e-9) {
        continue;
      }
      last_replayed_timestamp = candidate.timestamp;
      if (!admit_stream_candidate(candidate.timestamp))
        continue;

      ov_core::CameraData replay_message;
      replay_message.timestamp = candidate.timestamp;
      replay_message.sensor_ids = candidate.sensor_ids;
      rT1 = boost::posix_time::microsec_clock::local_time();
      rT2 = rT1;
      do_optimizer_propagate_update(replay_message);
      if (!is_initialized_vio)
        break;
    }
    uint64_t retained_epoch = epoch;
    optimizer_initialization_async_->imu_retention_epoch.compare_exchange_strong(retained_epoch, 0, std::memory_order_acq_rel,
                                                                                  std::memory_order_acquire);
    return;
  }

  // Primary KLT stays full-rate; secondary model images follow the admitted candidate cadence.
  if (!admit_stream_candidate(message.timestamp))
    return;

  if (!model_image_processed_before_tracking) {
    process_ff3d_image();
    rT2 = boost::posix_time::microsec_clock::local_time();
  }

  // Call on our propagate and update function
  do_optimizer_propagate_update(message);
}

void VioManager::do_optimizer_propagate_update(const ov_core::CameraData &message) {
  const auto reset_after_graph_failure = [&](const std::string &reason) {
    PRINT_ERROR(RED "[OPT]: controlled reset after graph failure: %s\n" RESET, reason.c_str());
    reset_system(message.timestamp);
  };

  const auto commit_optimizer_window_action = [&]() {
    const std::vector<UpdaterOptimize::MarginalizationResult> ready = updaterOPTIMIZE->consume_marginalization_results();
    const std::vector<UpdaterOptimize::RetainedWindowGrowthResult> growth =
        updaterOPTIMIZE->consume_retained_window_growth_results();
    if (ready.size() + growth.size() > 1) {
      reset_after_graph_failure("more than one optimizer window action completed in one update");
      return false;
    }

    if (!growth.empty()) {
      if (growth.front().new_capacity != growth.front().old_capacity + 1 ||
          updaterOPTIMIZE->active_state_count() != growth.front().new_capacity ||
          updaterOPTIMIZE->retained_state_capacity() != growth.front().new_capacity ||
          growth.front().new_capacity > static_cast<size_t>(params.state_options.max_clone_size)) {
        reset_after_graph_failure("retained optimizer window growth committed an invalid capacity transition");
        return false;
      }
      PRINT_INFO(CYAN "[OPT-WINDOW]: retained states grew to %zu/%d after dynamic initialization\n" RESET,
                 growth.front().new_capacity, params.state_options.max_clone_size);
      return true;
    }

    if (!ready.empty()) {
      std::string diagnostic;
      if (!updaterOPTIMIZE->commit_marginalized_state(ready.front().timestamp, &diagnostic)) {
        reset_after_graph_failure("physical optimizer slide commit failed: " + diagnostic);
        return false;
      }
    }

    std::vector<size_t> retired_feature_ids;
    const std::shared_ptr<FeatureDatabase> feature_database = trackFEATS->get_feature_database();
    if (!ready.empty()) {
      const UpdaterOptimize::MarginalizationResult &marginalization = ready.front();
      FeatureSlideResult slide = marginalization.mode == StreamVinsMarginalization::MARGIN_OLD
                                     ? feature_database->slide_old_and_report(marginalization.timestamp)
                                     : feature_database->slide_second_new_and_report(marginalization.timestamp);
      retired_feature_ids = std::move(slide.retired_feature_ids);

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
      retire_async_pointcloud_request(marginalization.timestamp);
#endif
      stream_requested_model_times_.erase(marginalization.timestamp);
      const std::vector<size_t> failed_retirements = feature_database->retire_features(marginalization.retired_feature_ids);
      retired_feature_ids.insert(retired_feature_ids.end(), failed_retirements.begin(), failed_retirements.end());
    }

    std::sort(retired_feature_ids.begin(), retired_feature_ids.end());
    retired_feature_ids.erase(std::unique(retired_feature_ids.begin(), retired_feature_ids.end()), retired_feature_ids.end());
    updaterOPTIMIZE->retire_landmarks(retired_feature_ids);
    return true;
  };

  const auto finish_timing = [&](size_t feature_count, bool advanced_state, const Eigen::Vector3d &previous_position) {
    rT7 = boost::posix_time::microsec_clock::local_time();
    const double time_track = (rT2 - rT1).total_microseconds() * 1e-6;
    const double time_prop = (rT3 - rT2).total_microseconds() * 1e-6;
    const double time_update = (rT4 - rT3).total_microseconds() * 1e-6;
    const double time_marg = (rT7 - rT6).total_microseconds() * 1e-6;
    const double time_total = (rT7 - rT1).total_microseconds() * 1e-6;
    const std::shared_ptr<const OptimizerStateView> view = updaterOPTIMIZE->optimizer_state_view();
    const size_t state_count = view == nullptr ? 0 : view->frames.size();

    PRINT_DEBUG(BLUE "[TIME]: %.4f seconds for tracking\n" RESET, time_track);
    PRINT_DEBUG(BLUE "[TIME]: %.4f seconds for optimizer-state propagation\n" RESET, time_prop);
    PRINT_DEBUG(BLUE "[TIME]: %.4f seconds for optimizer update (%zu tracks)\n" RESET, time_update, feature_count);
    PRINT_DEBUG(BLUE "[TIME]: %.4f seconds for optimizer slide (%zu states retained)\n" RESET, time_marg, state_count);
    PRINT_DEBUG(BLUE "[TIME]: %.4f seconds for total (camera %d)\n" RESET, time_total,
                message.sensor_ids.empty() ? -1 : message.sensor_ids.front());
    PRINT_DEBUG(CYAN "[OPT-SOLVE]: raw_tracks=%zu eligible_tracks=%zu klt_factors=%zu dense_factors=%zu "
                     "budget_ms=%.3f solve_wall_ms=%.3f iterations=%zu termination=%s\n" RESET,
                feature_count, updaterOPTIMIZE->last_eligible_klt_track_count(),
                updaterOPTIMIZE->last_klt_reprojection_factor_count(), updaterOPTIMIZE->last_dense_factor_count(),
                1e3 * updaterOPTIMIZE->last_solver_time_budget(),
                1e3 * updaterOPTIMIZE->last_solver_wall_time(), updaterOPTIMIZE->last_solver_iteration_count(),
                updaterOPTIMIZE->last_solver_termination().c_str());
    if (advanced_state)
      distance += (state->_imu->pos() - previous_position).norm();
    timelastupdate = state->_timestamp;
    PRINT_DEBUG("q_GtoI = %.9f,%.9f,%.9f,%.9f | p_IinG = %.9f,%.9f,%.9f | dist = %.2f (meters)\n",
                state->_imu->quat()(0), state->_imu->quat()(1), state->_imu->quat()(2), state->_imu->quat()(3),
                state->_imu->pos()(0), state->_imu->pos()(1), state->_imu->pos()(2), distance);
  };

  const std::shared_ptr<const OptimizerStateView> initial_view = updaterOPTIMIZE->optimizer_state_view();
  if (initial_view == nullptr || initial_view->empty()) {
    reset_after_graph_failure("optimizer has no initialized state window");
    return;
  }
  if (!state->_clones_IMU.empty()) {
    reset_after_graph_failure("optimizer compatibility state acquired historical clones");
    return;
  }

  // A failed solve retains the exact overfull graph and its one window action. Retry without appending.
  if (updaterOPTIMIZE->pending_window_action_count() > 0) {
    if (updaterOPTIMIZE->active_state_count() != updaterOPTIMIZE->retained_state_capacity() + 1) {
      reset_after_graph_failure("pending optimizer window action does not own exactly one overfull state");
      return;
    }
    rT3 = boost::posix_time::microsec_clock::local_time();
    std::vector<std::shared_ptr<Feature>> features =
        copy_optimizer_feature_snapshot(trackFEATS->get_feature_database()->snapshot_tracks(true));
    updaterOPTIMIZE->update(state, features);
    rT4 = boost::posix_time::microsec_clock::local_time();
    rT5 = rT4;
    rT6 = rT4;
    if (updaterOPTIMIZE->graph_reset_required()) {
      reset_after_graph_failure(updaterOPTIMIZE->graph_reset_reason());
      return;
    }
    if (!commit_optimizer_window_action())
      return;
    propagator->invalidate_cache();
    finish_timing(features.size(), false, state->_imu->pos());
    return;
  }

  if (message.timestamp <= state->_timestamp + 1e-9) {
    if (message.timestamp < state->_timestamp - 1e-9) {
      PRINT_WARNING(YELLOW "image received out of order, unable to append optimizer state (dt=%.6f)\n" RESET,
                    message.timestamp - state->_timestamp);
    }
    return;
  }
  const size_t active_state_count_before_update = updaterOPTIMIZE->active_state_count();
  const size_t retained_state_capacity = updaterOPTIMIZE->retained_state_capacity();
  if (active_state_count_before_update != retained_state_capacity) {
    reset_after_graph_failure("optimizer did not begin the camera slot at retained capacity");
    return;
  }
  const size_t runtime_retained_state_target = static_cast<size_t>(params.state_options.max_clone_size);
  if (retained_state_capacity > runtime_retained_state_target) {
    reset_after_graph_failure("optimizer retained capacity exceeds the configured runtime target");
    return;
  }
  const bool growing_retained_window = retained_state_capacity < runtime_retained_state_target;

  const Eigen::Vector3d previous_position = state->_imu->pos();
  const Eigen::Vector3d previous_bg = state->_imu->bias_g();
  const Eigen::Vector3d previous_ba = state->_imu->bias_a();
  Eigen::Matrix<double, 13, 1> propagated_state;
  if (!propagator->propagate_mean_from_state(state, message.timestamp, propagated_state)) {
    reset_after_graph_failure("missing IMU coverage for optimizer propagation " + std::to_string(state->_timestamp) + " -> " +
                              std::to_string(message.timestamp));
    return;
  }
  const Eigen::Vector4d propagated_quaternion = propagated_state.segment<4>(0);
  const Eigen::Vector3d propagated_position = propagated_state.segment<3>(4);
  const Eigen::Vector3d propagated_velocity = quat_2_Rot(propagated_quaternion).transpose() * propagated_state.segment<3>(7);

  std::string append_diagnostic;
  if (!updaterOPTIMIZE->append_state(message.timestamp, propagated_quaternion, propagated_position, propagated_velocity, previous_bg,
                                     previous_ba, &append_diagnostic)) {
    reset_after_graph_failure("failed to append optimizer state: " + append_diagnostic);
    return;
  }

  Eigen::Matrix<double, 16, 1> host_imu;
  host_imu << propagated_quaternion, propagated_position, propagated_velocity, previous_bg, previous_ba;
  state->_imu->set_value(host_imu);
  state->_timestamp = message.timestamp;
  rT3 = boost::posix_time::microsec_clock::local_time();

  const std::shared_ptr<const OptimizerStateView> solve_view = updaterOPTIMIZE->optimizer_state_view();
  if (solve_view == nullptr || solve_view->frames.size() != active_state_count_before_update + 1) {
    reset_after_graph_failure("optimizer did not expose the expected incoming solve state");
    return;
  }
  if (stream_optimizer_sequence_ == std::numeric_limits<uint64_t>::max()) {
    reset_after_graph_failure("asynchronous optimizer-frame sequence overflow");
    return;
  }

  const uint64_t current_stream_sequence = ++stream_optimizer_sequence_;
  const double decided_timestamp = previous_stream_candidate_time_;
  const uint64_t decided_stream_sequence = previous_stream_candidate_sequence_;
  const StreamVinsKeyframeDecision decision = stream_keyframe_selector_->push_frame(stream_feature_snapshot(message.timestamp));
  previous_stream_candidate_time_ = message.timestamp;
  previous_stream_candidate_sequence_ = current_stream_sequence;
  double target_timestamp = -1.0;
  if (growing_retained_window) {
    std::string growth_diagnostic;
    if (!updaterOPTIMIZE->queue_retained_window_growth(&growth_diagnostic)) {
      reset_after_graph_failure("optimizer refused retained-window growth: " + growth_diagnostic);
      return;
    }
  } else {
    const size_t target_index = decision.marginalization == StreamVinsMarginalization::MARGIN_OLD
                                    ? 0
                                    : solve_view->frames.size() - 2;
    target_timestamp = solve_view->frames[target_index].timestamp;
    if (!updaterOPTIMIZE->queue_marginalization(decision.marginalization, target_timestamp)) {
      reset_after_graph_failure("optimizer refused the camera slot's only keyframe decision");
      return;
    }
  }
  PRINT_DEBUG(BLUE "[OPT-KF]: current=%.6f decided=%.6f tracks=%zu parallax=%zu/%.6f mode=%s target=%.6f\n" RESET,
              message.timestamp, decided_timestamp, decision.continuous_track_count, decision.parallax_sample_count,
              decision.mean_normalized_parallax,
              growing_retained_window
                  ? "GROW_WINDOW"
                  : (decision.marginalization == StreamVinsMarginalization::MARGIN_OLD ? "MARGIN_OLD" : "MARGIN_SECOND_NEW"),
              target_timestamp);

#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
  if (!growing_retained_window && decision.marginalization == StreamVinsMarginalization::MARGIN_SECOND_NEW)
    retire_async_pointcloud_request(target_timestamp);
#endif

  {
    const bool matches_async_active = stream_async_active_request_.valid &&
                                      std::abs(stream_async_active_request_.timestamp - decided_timestamp) < 1e-9;
    const bool matches_async_pending = stream_async_pending_request_.valid &&
                                       std::abs(stream_async_pending_request_.timestamp - decided_timestamp) < 1e-9;
    const bool model_timestamp_is_new =
        stream_requested_model_times_.count(decided_timestamp) == 0 && !matches_async_active && !matches_async_pending;
    const double model_admission_boundary =
        stream_model_chunk_frame_.valid() ? stream_model_chunk_frame_.boundary_timestamp() : -1.0;
    const bool model_timestamp_is_after_model_anchor = decided_timestamp > model_admission_boundary + 1e-9;
#if defined(ROS_AVAILABLE) && ROS_AVAILABLE == 1
    if (decided_timestamp >= 0.0 && model_timestamp_is_new && model_timestamp_is_after_model_anchor &&
        stream_model_inference_scheduler_ != nullptr &&
        stream_model_inference_scheduler_->should_request(decided_timestamp, decision.marginalization)) {
      offer_async_pointcloud_request(make_async_pointcloud_request(decided_timestamp, decided_stream_sequence));
    }
    advance_async_pointcloud_pipeline(message.timestamp, current_stream_sequence, target_timestamp, solve_view);
#else
    (void)model_timestamp_is_new;
    (void)model_timestamp_is_after_model_anchor;
#endif
  }

  std::vector<std::shared_ptr<Feature>> features =
      copy_optimizer_feature_snapshot(trackFEATS->get_feature_database()->snapshot_tracks(true));
  updaterOPTIMIZE->update(state, features);
  rT4 = boost::posix_time::microsec_clock::local_time();
  rT5 = rT4;
  rT6 = rT4;
  if (updaterOPTIMIZE->graph_reset_required()) {
    reset_after_graph_failure(updaterOPTIMIZE->graph_reset_reason());
    return;
  }
  if (!commit_optimizer_window_action())
    return;
  propagator->invalidate_cache();

  if (updaterOPTIMIZE->pending_window_action_count() > 0) {
    finish_timing(features.size(), true, previous_position);
    return;
  }

  const std::shared_ptr<const OptimizerStateView> retained_view = updaterOPTIMIZE->optimizer_state_view();
  const size_t expected_state_count = updaterOPTIMIZE->retained_state_capacity();
  if (retained_view == nullptr || retained_view->frames.size() != expected_state_count) {
    reset_after_graph_failure(growing_retained_window ? "optimizer window growth produced an unexpected state count"
                                                      : "optimizer slide did not restore retained window capacity");
    return;
  }
  good_features_MSCKF.clear();
  for (const OptimizerLandmarkState &landmark : retained_view->landmarks)
    good_features_MSCKF.push_back(landmark.global_xyz);
  record_depth_scales(retained_view);
  finish_timing(features.size(), true, previous_position);
}

void VioManager::set_initialization_logstreams(std::ofstream *of_est) {
  // Save the pointer for future use (e.g., after reset)
  init_of_state_est = of_est;

  // Pass through to the initializer
  if (initializer != nullptr) {
    initializer->set_logstreams(of_est);
  }
}
