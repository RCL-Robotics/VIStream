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

#include "InertialInitializer.h"

#include "ff3d/FF3DInitializer.h"

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "feat/FeatureHelper.h"
#include "types/Type.h"
#include "types/IMU.h"
#include "types/Landmark.h"
#include "utils/colors.h"
#include "utils/helper.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/sensor_data.h"

#include <cmath>
#include <set>
#include <tuple>
#include <utility>

using namespace ov_core;
using namespace ov_type;
using namespace ov_init;

namespace {

using ObservationTuple = std::tuple<size_t, size_t, double>;

std::map<ObservationTuple, Eigen::Vector2d> initializer_pixels(const ov_core::FeatureTrackSnapshots &tracks) {
  std::map<ObservationTuple, Eigen::Vector2d> pixels;
  for (const ov_core::FeatureTrackSnapshot &track : tracks) {
    for (const auto &camera_timestamps : track.timestamps()) {
      const auto camera_uvs = track.uvs().find(camera_timestamps.first);
      if (camera_uvs == track.uvs().end() || camera_uvs->second.size() != camera_timestamps.second.size()) {
        continue;
      }
      for (size_t index = 0; index < camera_timestamps.second.size(); ++index) {
        if (camera_uvs->second[index].size() != 2) {
          continue;
        }
        pixels.emplace(ObservationTuple(track.feature_id(), camera_timestamps.first, camera_timestamps.second[index]),
                       camera_uvs->second[index].cast<double>());
      }
    }
  }
  return pixels;
}

InitializationInput build_initialization_input(const InertialInitializerOptions &params,
                                               const ov_core::FeatureTrackSnapshots &source_tracks,
                                               const ov_core::FeatureTrackSnapshots &working_tracks,
                                               std::vector<ov_core::ImuData> raw_imu_samples, uint64_t init_epoch) {
  InitializationInput input;
  input.init_epoch = init_epoch;
  input.provenance = "InertialInitializer::snapshot_input";
  input.solve_state_capacity = static_cast<size_t>(std::max(params.init_num_pose, 0));
  input.raw_imu_samples = std::move(raw_imu_samples);
  input.calibration.camera_imu_dt = params.calib_camimu_dt;

  for (const auto &camera : params.camera_intrinsics) {
    const auto extrinsics = params.camera_extrinsics.find(camera.first);
    if (camera.second == nullptr || extrinsics == params.camera_extrinsics.end() || extrinsics->second.size() != 7) {
      continue;
    }
    InitializedCameraCalibration calibration;
    calibration.camera_id = camera.first;
    calibration.distortion_model = std::dynamic_pointer_cast<ov_core::CamEqui>(camera.second) != nullptr ? "equidistant" : "radtan";
    calibration.image_width = camera.second->w();
    calibration.image_height = camera.second->h();
    calibration.intrinsics = camera.second->get_value();
    calibration.q_ItoC = extrinsics->second.head<4>();
    calibration.p_IinC = extrinsics->second.tail<3>();
    input.calibration.cameras.push_back(std::move(calibration));
  }
  std::sort(input.calibration.cameras.begin(), input.calibration.cameras.end(),
            [](const InitializedCameraCalibration &lhs, const InitializedCameraCalibration &rhs) {
              return lhs.camera_id < rhs.camera_id;
            });

  for (const ov_core::FeatureTrackSnapshot &track : working_tracks) {
    for (const auto &camera_timestamps : track.timestamps()) {
      for (const double timestamp : camera_timestamps.second) {
        input.newest_timestamp = std::max(input.newest_timestamp, timestamp);
      }
    }
  }
  if (input.newest_timestamp < 0.0) {
    return input;
  }
  input.oldest_timestamp = input.newest_timestamp - params.init_window_time - 0.10;

  const std::map<ObservationTuple, Eigen::Vector2d> working_pixels = initializer_pixels(working_tracks);
  for (const ov_core::FeatureTrackSnapshot &track : source_tracks) {
    for (const auto &camera_timestamps : track.timestamps()) {
      const size_t camera_id = camera_timestamps.first;
      const auto raw_uvs = track.uvs().find(camera_id);
      const auto normalized_uvs = track.uvs_norm().find(camera_id);
      if (raw_uvs == track.uvs().end() || normalized_uvs == track.uvs_norm().end() ||
          raw_uvs->second.size() != camera_timestamps.second.size() ||
          normalized_uvs->second.size() != camera_timestamps.second.size()) {
        continue;
      }
      for (size_t index = 0; index < camera_timestamps.second.size(); ++index) {
        const double timestamp = camera_timestamps.second[index];
        const auto initializer_uv = working_pixels.find(ObservationTuple(track.feature_id(), camera_id, timestamp));
        if (timestamp < input.oldest_timestamp || timestamp > input.newest_timestamp || raw_uvs->second[index].size() != 2 ||
            normalized_uvs->second[index].size() != 2 || initializer_uv == working_pixels.end()) {
          continue;
        }
        InitializedObservation observation;
        observation.feature_id = track.feature_id();
        observation.camera_id = camera_id;
        observation.timestamp_cam = timestamp;
        observation.uv_raw = raw_uvs->second[index].cast<double>();
        observation.uv_initializer = initializer_uv->second;
        observation.uv_normalized = normalized_uvs->second[index].cast<double>();
        input.observations.push_back(std::move(observation));
      }
    }
  }
  std::sort(input.observations.begin(), input.observations.end(), [](const InitializedObservation &lhs, const InitializedObservation &rhs) {
    return std::tie(lhs.timestamp_cam, lhs.camera_id, lhs.feature_id) < std::tie(rhs.timestamp_cam, rhs.camera_id, rhs.feature_id);
  });
  return input;
}

std::shared_ptr<ov_core::FeatureDatabase> detached_feature_database(const ov_core::FeatureTrackSnapshots &tracks) {
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  for (const ov_core::FeatureTrackSnapshot &track : tracks) {
    for (const auto &camera_timestamps : track.timestamps()) {
      const size_t camera_id = camera_timestamps.first;
      const auto raw_uvs = track.uvs().find(camera_id);
      const auto normalized_uvs = track.uvs_norm().find(camera_id);
      if (raw_uvs == track.uvs().end() || normalized_uvs == track.uvs_norm().end() ||
          raw_uvs->second.size() != camera_timestamps.second.size() ||
          normalized_uvs->second.size() != camera_timestamps.second.size()) {
        continue;
      }
      for (size_t index = 0; index < camera_timestamps.second.size(); ++index) {
        if (raw_uvs->second[index].size() != 2 || normalized_uvs->second[index].size() != 2) {
          continue;
        }
        database->update_feature(track.feature_id(), camera_timestamps.second[index], camera_id, raw_uvs->second[index](0),
                                 raw_uvs->second[index](1), normalized_uvs->second[index](0), normalized_uvs->second[index](1));
      }
    }
    const std::shared_ptr<ov_core::Feature> feature = database->get_feature(track.feature_id());
    if (feature != nullptr) {
      feature->anchor_cam_id = track.anchor_camera_id();
      feature->anchor_clone_timestamp = track.anchor_timestamp();
      feature->p_FinA = track.position_anchor();
      feature->p_FinG = track.position_global();
    }
  }
  return database;
}

double metric_scale_from_metrics(const InitializationMetrics &metrics) {
  double scale_sum = 0.0;
  size_t valid_scales = 0;
  for (const auto &scale : metrics.nonlinear_scales) {
    if (std::isfinite(scale.second) && scale.second > 0.0) {
      scale_sum += scale.second;
      ++valid_scales;
    }
  }
  if (valid_scales > 0) {
    return scale_sum / static_cast<double>(valid_scales);
  }
  if (std::isfinite(metrics.linear_scale) && metrics.linear_scale != 0.0) {
    return std::abs(metrics.linear_scale);
  }
  return 1.0;
}

bool build_ff3d_initialization_result(
    uint64_t init_epoch, uint32_t model_session_epoch, size_t expected_solve_state_capacity,
    const InitializationInput &input, const std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &initializer_landmarks,
    const ov_core::FeatureTrackSnapshots &working_tracks, const FF3DInitializationAttemptSnapshot &attempt_snapshot,
    const InitializationMetrics &metrics, double gravity_magnitude, InitializationResult &result, std::string *diagnostic) {
  InitializationResult candidate;
  candidate.init_epoch = init_epoch;
  candidate.model_session_epoch = model_session_epoch;
  candidate.provenance = "FF3DInitializer exact-used value snapshot";
  candidate.solve_state_capacity = expected_solve_state_capacity;
  candidate.calibration = input.calibration;

  for (const auto &state : metrics.nonlinear_traj) {
    if (state.second == nullptr || state.second->value().size() != 16) {
      if (diagnostic != nullptr) {
        *diagnostic = "FF3D nonlinear trajectory contains a null or malformed state";
      }
      return false;
    }
    InitializedFrame frame;
    frame.timestamp_cam = state.first;
    frame.q_GtoI = state.second->quat();
    frame.p_IinG = state.second->pos();
    frame.v_IinG = state.second->vel();
    frame.bg = state.second->bias_g();
    frame.ba = state.second->bias_a();
    frame.source_frame_index = candidate.frames.size();
    candidate.frames.push_back(frame);
  }
  if (candidate.frames.empty()) {
    if (diagnostic != nullptr) {
      *diagnostic = "FF3D nonlinear trajectory is empty";
    }
    return false;
  }
  candidate.oldest_timestamp = candidate.frames.front().timestamp_cam;
  candidate.newest_timestamp = candidate.frames.back().timestamp_cam;

  // ff3d_traj stores raw model W2C rotation and camera centre despite its IMU-shaped container.
  // Capture the exact timestamp/session before VIO gauge normalization; do not scale the model centre.
  const auto model_anchor_pose = metrics.ff3d_traj.find(candidate.oldest_timestamp);
  if (model_anchor_pose != metrics.ff3d_traj.end() && model_anchor_pose->second != nullptr) {
    candidate.model_anchor.available = true;
    candidate.model_anchor.timestamp_cam = candidate.oldest_timestamp;
    candidate.model_anchor.model_session_epoch = model_session_epoch;
    candidate.model_anchor.R_C0toCa = ov_core::quat_2_Rot(model_anchor_pose->second->quat());
    candidate.model_anchor.p_CainC0 = model_anchor_pose->second->pos();
  }

  const Eigen::Vector3d oldest_position = candidate.frames.front().p_IinG;
  const Eigen::Matrix3d oldest_R_ItoG = ov_core::quat_2_Rot(candidate.frames.front().q_GtoI).transpose();
  const double oldest_yaw = ov_core::rot2rpy(oldest_R_ItoG).z();
  const Eigen::Matrix3d R_oldGtoNormalizedG = ov_core::rot_z(-oldest_yaw);
  for (InitializedFrame &frame : candidate.frames) {
    const Eigen::Matrix3d R_oldGtoI = ov_core::quat_2_Rot(frame.q_GtoI);
    frame.q_GtoI = ov_core::rot_2_quat(R_oldGtoI * R_oldGtoNormalizedG.transpose());
    frame.p_IinG = R_oldGtoNormalizedG * (frame.p_IinG - oldest_position);
    frame.v_IinG = R_oldGtoNormalizedG * frame.v_IinG;
  }

  std::set<double> frame_timestamps;
  for (const InitializedFrame &frame : candidate.frames) {
    frame_timestamps.insert(frame.timestamp_cam);
  }
  std::map<ObservationTuple, const InitializedObservation *> source_observations;
  for (const InitializedObservation &observation : input.observations) {
    source_observations.emplace(ObservationTuple(observation.feature_id, observation.camera_id, observation.timestamp_cam), &observation);
  }
  std::set<ObservationTuple> inserted_observations;
  for (const ov_core::FeatureTrackSnapshot &track : working_tracks) {
    for (const auto &camera_timestamps : track.timestamps()) {
      const auto working_uvs = track.uvs().find(camera_timestamps.first);
      if (working_uvs == track.uvs().end() || working_uvs->second.size() != camera_timestamps.second.size()) {
        continue;
      }
      for (size_t index = 0; index < camera_timestamps.second.size(); ++index) {
        const double timestamp = camera_timestamps.second[index];
        const ObservationTuple key(track.feature_id(), camera_timestamps.first, timestamp);
        const auto source_observation = source_observations.find(key);
        if (frame_timestamps.count(timestamp) == 0 || working_uvs->second[index].size() != 2 ||
            source_observation == source_observations.end() || !inserted_observations.insert(key).second) {
          continue;
        }
        InitializedObservation observation = *source_observation->second;
        observation.uv_initializer = working_uvs->second[index].cast<double>();
        candidate.observations.push_back(std::move(observation));
      }
    }
  }
  std::sort(candidate.observations.begin(), candidate.observations.end(), [](const InitializedObservation &lhs,
                                                                            const InitializedObservation &rhs) {
    return std::tie(lhs.timestamp_cam, lhs.camera_id, lhs.feature_id) < std::tie(rhs.timestamp_cam, rhs.camera_id, rhs.feature_id);
  });

  for (const auto &initializer_landmark : initializer_landmarks) {
    if (initializer_landmark.second == nullptr) {
      continue;
    }
    InitializedLandmark landmark;
    landmark.feature_id = initializer_landmark.first;
    landmark.global_xyz = R_oldGtoNormalizedG * (initializer_landmark.second->get_xyz() - oldest_position);
    landmark.optimized = true;
    landmark.valid = landmark.global_xyz.allFinite();
    const auto used_observations = attempt_snapshot.feature_observations_used.find(landmark.feature_id);
    if (used_observations == attempt_snapshot.feature_observations_used.end() || used_observations->second.empty()) {
      if (diagnostic != nullptr) {
        *diagnostic = "FF3D optimized landmark has no recorded Ceres reprojection observations";
      }
      return false;
    }
    landmark.observations_used_by_initializer = used_observations->second;
    candidate.landmarks.push_back(std::move(landmark));
  }

  for (size_t index = 0; index + 1 < candidate.frames.size(); ++index) {
    InitializedImuInterval interval;
    interval.t0_cam = candidate.frames[index].timestamp_cam;
    interval.t1_cam = candidate.frames[index + 1].timestamp_cam;
    interval.camera_imu_dt = candidate.calibration.camera_imu_dt;
    interval.bg_linearization = candidate.frames[index].bg;
    interval.ba_linearization = candidate.frames[index].ba;
    interval.raw_imu_samples = InitializerHelper::select_imu_readings(
        input.raw_imu_samples, interval.t0_cam + interval.camera_imu_dt, interval.t1_cam + interval.camera_imu_dt);
    candidate.imu_intervals.push_back(std::move(interval));
  }

  candidate.gauge.origin_timestamp = candidate.oldest_timestamp;
  candidate.gauge.gravity_G = R_oldGtoNormalizedG * Eigen::Vector3d(0.0, 0.0, gravity_magnitude);
  candidate.gauge.R_GtoI0 = ov_core::quat_2_Rot(candidate.frames.front().q_GtoI);
  candidate.gauge.p_I0inG = candidate.frames.front().p_IinG;
  candidate.gauge.metric_scale = metric_scale_from_metrics(metrics);

  candidate.metrics.linear_scale = metrics.linear_scale;
  candidate.metrics.pointcloud_normalization_scale = metrics.pointcloud_norm_scale;
  candidate.metrics.linear_average_residual = metrics.linear_avg_residual;
  candidate.metrics.nonlinear_average_residual = metrics.nonlinear_avg_residual;
  candidate.metrics.points_used = metrics.num_points_used;

  if (!candidate.validate(expected_solve_state_capacity, diagnostic)) {
    return false;
  }
  result = std::move(candidate);
  return true;
}

} // namespace

InertialInitializer::InertialInitializer(InertialInitializerOptions &params_, std::shared_ptr<ov_core::FeatureDatabase> db,
                                         std::ofstream *of_state_est_)
    : params(params_), _db(db), _source_db(db), of_state_est(of_state_est_) {

  // Vector of our IMU data
  imu_data = std::make_shared<std::vector<ov_core::ImuData>>();

  // Create the initializer
  init_ff3d = std::make_shared<FF3DInitializer>(params, _db, imu_data);
}

void InertialInitializer::feed_imu(const ov_core::ImuData &message, double oldest_time) {

  std::lock_guard<std::mutex> lock(imu_data_mutex);

  // Append it to our vector
  imu_data->emplace_back(message);

  // Loop through and delete imu messages that are older than our requested time
  if (oldest_time != -1) {
    auto it0 = imu_data->begin();
    while (it0 != imu_data->end()) {
      if (it0->timestamp < oldest_time) {
        it0 = imu_data->erase(it0);
      } else {
        it0++;
      }
    }
  }
}

std::vector<ov_core::ImuData> InertialInitializer::snapshot_imu_data() const {
  std::lock_guard<std::mutex> lock(imu_data_mutex);
  return *imu_data;
}

InitializationInput InertialInitializer::snapshot_input(uint64_t init_epoch) const {
  const ov_core::FeatureTrackSnapshots working_tracks = _db->snapshot_tracks(true);
  const ov_core::FeatureTrackSnapshots source_tracks = _source_db == _db ? working_tracks : _source_db->snapshot_tracks(true);
  return build_initialization_input(params, source_tracks, working_tracks, snapshot_imu_data(), init_epoch);
}

void InertialInitializer::set_source_feature_database(const std::shared_ptr<ov_core::FeatureDatabase> &source_db) {
  _source_db = source_db != nullptr ? source_db : _db;
}

void InertialInitializer::set_logstreams(std::ofstream *of_state_est_) { of_state_est = of_state_est_; }

void InertialInitializer::begin_result_log_epoch(uint64_t init_epoch) {
  std::lock_guard<std::mutex> lock(pending_result_log_mutex_);
  if (!result_log_epoch_started_ || init_epoch > newest_result_log_epoch_started_) {
    newest_result_log_epoch_started_ = init_epoch;
    result_log_epoch_started_ = true;
    pending_result_logs_.erase(pending_result_logs_.begin(), pending_result_logs_.lower_bound(init_epoch));
  }
  pending_result_logs_.erase(init_epoch);
}

void InertialInitializer::defer_result_log(uint64_t init_epoch) {
  std::lock_guard<std::mutex> lock(pending_result_log_mutex_);
  if (!result_log_epoch_started_ || init_epoch != newest_result_log_epoch_started_) {
    return;
  }
  pending_result_logs_.insert(init_epoch);
}

bool InertialInitializer::commit_result_log(uint64_t init_epoch) {
  {
    std::lock_guard<std::mutex> lock(pending_result_log_mutex_);
    if (pending_result_logs_.count(init_epoch) == 0) {
      return false;
    }
    pending_result_logs_.erase(pending_result_logs_.begin(), pending_result_logs_.upper_bound(init_epoch));
  }
  write_est_traj_marker();
  return true;
}

bool InertialInitializer::initialize_result(uint64_t init_epoch, size_t expected_solve_state_capacity, InitializationResult &result,
                                            std::string *diagnostic) {
  begin_result_log_epoch(init_epoch);

  const ov_core::FeatureTrackSnapshots feature_snapshot = _db->snapshot_tracks(true);
  const ov_core::FeatureTrackSnapshots source_snapshot = _source_db == _db ? feature_snapshot : _source_db->snapshot_tracks(true);
  const InitializationInput result_input =
      build_initialization_input(params, source_snapshot, feature_snapshot, snapshot_imu_data(), init_epoch);
  if (!result_input.validate(expected_solve_state_capacity, diagnostic)) {
    return false;
  }

  // Get the newest and oldest timestamps we will try to initialize between!
  double newest_cam_time = -1;
  for (const ov_core::FeatureTrackSnapshot &feature : feature_snapshot) {
    for (const auto &camtimepair : feature.timestamps()) {
      for (auto const &time : camtimepair.second) {
        newest_cam_time = std::max(newest_cam_time, time);
      }
    }
  }
  double oldest_time = newest_cam_time - params.init_window_time - 0.10;
  if (newest_cam_time < 0 || oldest_time < 0) {
    return false;
  }
  // Remove all measurements that are older then our initialization window
  // Then we will try to use all features that are in the feature database!
  const std::shared_ptr<ov_core::FeatureDatabase> attempt_db = detached_feature_database(feature_snapshot);
  attempt_db->cleanup_measurements(oldest_time);
  auto attempt_imu_data = std::make_shared<std::vector<ov_core::ImuData>>(snapshot_imu_data());
  auto it_imu = attempt_imu_data->begin();
  while (it_imu != attempt_imu_data->end() && it_imu->timestamp < oldest_time + params.calib_camimu_dt) {
    it_imu = attempt_imu_data->erase(it_imu);
  }
  init_ff3d->set_imu_data_snapshot(attempt_imu_data);

  // Compute the disparity of the system at the current timestep
  // If the disparity threshold is zero or negative the platform is always treated as still
  bool disparity_detected_moving_1to0 = false;
  bool disparity_detected_moving_2to1 = false;
  if (params.init_max_disparity > 0) {

    // Get the disparity statistics from this image to the previous
    // Only compute the disparity for the oldest half of the initialization period
    double newest_time_allowed = newest_cam_time - 0.5 * params.init_window_time;
    int num_features0 = 0;
    int num_features1 = 0;
    double avg_disp0, avg_disp1;
    double var_disp0, var_disp1;
    FeatureHelper::compute_disparity(attempt_db, avg_disp0, var_disp0, num_features0, newest_time_allowed);
    FeatureHelper::compute_disparity(attempt_db, avg_disp1, var_disp1, num_features1, newest_cam_time, newest_time_allowed);

    // Return if we can't compute the disparity
    int feat_thresh = 15;
    if (num_features0 < feat_thresh || num_features1 < feat_thresh) {
      PRINT_INFO(YELLOW "[INIT]: not enough feats to compute disp: %d,%d < %d\n" RESET, num_features0, num_features1, feat_thresh);
      return false;
    }

    // Check if it passed our check!
    PRINT_INFO(YELLOW "[INIT]: disparity is %.3f,%.3f (%.2f thresh)\n" RESET, avg_disp0, avg_disp1, params.init_max_disparity);
    disparity_detected_moving_1to0 = (avg_disp0 > params.init_max_disparity);
    disparity_detected_moving_2to1 = (avg_disp1 > params.init_max_disparity);
  }

  // Wait until the platform has moved: if both disparities are below the threshold, then the platform
  // has been stationary during both periods
  bool is_still = (!disparity_detected_moving_1to0 && !disparity_detected_moving_2to1);
  if (is_still)
    return false;

  std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> _features_SLAM;
  PRINT_INFO(GREEN "[INIT]: using the FF3D point-cloud initializer\n" RESET);
  init_ff3d->set_working_feature_database(attempt_db);
  FF3DInitializationAttemptSnapshot attempt_snapshot;
  bool success = init_ff3d->initialize(_features_SLAM, init_metrics_, attempt_snapshot);
  init_ff3d->set_working_feature_database(_db);
  if (success) {
    if (!build_ff3d_initialization_result(init_epoch, init_ff3d->get_model_session_epoch(), expected_solve_state_capacity,
                                          result_input, _features_SLAM, attempt_db->snapshot_tracks(true), attempt_snapshot,
                                          init_metrics_, params.gravity_mag, result, diagnostic)) {
      return false;
    }
    defer_result_log(init_epoch);
    init_metrics_.reset_attempt_stats();
  }
  return success;
}

void InertialInitializer::write_est_traj_marker() {
  if (of_state_est == nullptr || !of_state_est->is_open()) {
    return;
  }
  *of_state_est << "# Est Traj" << std::endl;
}

Eigen::Matrix3d InertialInitializer::get_anchor_R_GtoI0() const {
  if (init_ff3d != nullptr)
    return init_ff3d->get_anchor_R_GtoI0();
  return Eigen::Matrix3d::Identity();
}

Eigen::Vector3d InertialInitializer::get_anchor_p_I0inG() const {
  if (init_ff3d != nullptr)
    return init_ff3d->get_anchor_p_I0inG();
  return Eigen::Vector3d::Zero();
}

double InertialInitializer::get_metric_scale() const {
  if (!init_metrics_.nonlinear_scales.empty()) {
    double scale_sum = 0.0;
    size_t valid_scales = 0;
    for (const auto &scale_pair : init_metrics_.nonlinear_scales) {
      if (std::isfinite(scale_pair.second)) {
        scale_sum += scale_pair.second;
        valid_scales++;
      }
    }
    if (valid_scales > 0) {
      const double scale = scale_sum / static_cast<double>(valid_scales);
      if (std::isfinite(scale) && scale > 0.0) {
        return scale;
      }
    }
  }
  if (std::isfinite(init_metrics_.linear_scale) && init_metrics_.linear_scale != 0.0) {
    return std::abs(init_metrics_.linear_scale);
  }
  return 1.0;
}
