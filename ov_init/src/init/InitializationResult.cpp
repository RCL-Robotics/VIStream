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
 */

#include "InitializationResult.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

using namespace ov_init;

namespace {

constexpr double kQuaternionNormTolerance = 1e-6;
constexpr double kRotationTolerance = 1e-6;
constexpr double kSymmetryTolerance = 1e-9;
constexpr double kPositiveSemidefiniteTolerance = 1e-9;

bool reject(const std::string &message, std::string *diagnostic) {
  if (diagnostic != nullptr) {
    *diagnostic = message;
  }
  return false;
}

bool finite_imu_sample(const ov_core::ImuData &sample) {
  return std::isfinite(sample.timestamp) && sample.wm.allFinite() && sample.am.allFinite();
}

bool unit_quaternion(const Eigen::Vector4d &quaternion) {
  return quaternion.allFinite() && std::abs(quaternion.norm() - 1.0) <= kQuaternionNormTolerance;
}

bool valid_rotation(const Eigen::Matrix3d &rotation) {
  return rotation.allFinite() &&
         (rotation * rotation.transpose()).isApprox(Eigen::Matrix3d::Identity(), kRotationTolerance) &&
         std::abs(rotation.determinant() - 1.0) <= kRotationTolerance;
}

template <typename MatrixType>
bool positive_semidefinite(const MatrixType &matrix) {
  if (!matrix.allFinite() || !matrix.isApprox(matrix.transpose(), kSymmetryTolerance)) {
    return false;
  }
  Eigen::SelfAdjointEigenSolver<MatrixType> eigen_solver(0.5 * (matrix + matrix.transpose()), Eigen::EigenvaluesOnly);
  return eigen_solver.info() == Eigen::Success && eigen_solver.eigenvalues().minCoeff() >= -kPositiveSemidefiniteTolerance;
}

bool valid_calibration(const InitializationCalibrationSnapshot &calibration, std::string *diagnostic) {
  if (calibration.schema_version != kInitializationSchemaVersion) {
    return reject("calibration schema version mismatch", diagnostic);
  }
  if (!std::isfinite(calibration.camera_imu_dt)) {
    return reject("camera-IMU time offset is not finite", diagnostic);
  }
  if (calibration.cameras.empty()) {
    return reject("calibration contains no cameras", diagnostic);
  }
  std::unordered_set<size_t> camera_ids;
  for (const InitializedCameraCalibration &camera : calibration.cameras) {
    if (!camera_ids.insert(camera.camera_id).second) {
      return reject("calibration contains duplicate camera IDs", diagnostic);
    }
    if (camera.distortion_model.empty() || camera.image_width <= 0 || camera.image_height <= 0) {
      return reject("camera calibration metadata is incomplete", diagnostic);
    }
    if (!unit_quaternion(camera.q_ItoC) || !camera.p_IinC.allFinite() || camera.intrinsics.size() < 4 ||
        !camera.intrinsics.allFinite()) {
      return reject("camera calibration contains invalid numeric values", diagnostic);
    }
  }
  return true;
}

bool strictly_increasing_imu(const std::vector<ov_core::ImuData> &samples, std::string *diagnostic) {
  if (samples.size() < 2) {
    return reject("fewer than two raw IMU samples", diagnostic);
  }
  for (size_t index = 0; index < samples.size(); ++index) {
    if (!finite_imu_sample(samples[index])) {
      return reject("raw IMU sample contains NaN or Inf", diagnostic);
    }
    if (index > 0 && !(samples[index - 1].timestamp < samples[index].timestamp)) {
      return reject("raw IMU timestamps are not strictly increasing", diagnostic);
    }
  }
  return true;
}

std::unordered_set<size_t> calibration_camera_ids(const InitializationCalibrationSnapshot &calibration) {
  std::unordered_set<size_t> camera_ids;
  for (const InitializedCameraCalibration &camera : calibration.cameras) {
    camera_ids.insert(camera.camera_id);
  }
  return camera_ids;
}

using ObservationTuple = std::tuple<size_t, size_t, double>;

bool valid_observations(const std::vector<InitializedObservation, Eigen::aligned_allocator<InitializedObservation>> &observations,
                        double oldest_timestamp, double newest_timestamp, const std::unordered_set<size_t> &camera_ids,
                        const std::vector<double> *frame_timestamps, std::string *diagnostic) {
  if (observations.empty()) {
    return reject("initialization observation snapshot is empty", diagnostic);
  }
  std::set<ObservationTuple> unique_observations;
  for (const InitializedObservation &observation : observations) {
    if (!std::isfinite(observation.timestamp_cam) || !observation.uv_raw.allFinite() || !observation.uv_initializer.allFinite() ||
        !observation.uv_normalized.allFinite()) {
      return reject("initialization observation contains NaN or Inf", diagnostic);
    }
    if (observation.timestamp_cam < oldest_timestamp || observation.timestamp_cam > newest_timestamp) {
      return reject("initialization observation lies outside the declared window", diagnostic);
    }
    if (camera_ids.count(observation.camera_id) == 0) {
      return reject("initialization observation references an uncalibrated camera", diagnostic);
    }
    if (frame_timestamps != nullptr &&
        !std::binary_search(frame_timestamps->begin(), frame_timestamps->end(), observation.timestamp_cam)) {
      return reject("initialization observation timestamp does not belong to a frame", diagnostic);
    }
    if (!unique_observations.emplace(observation.feature_id, observation.camera_id, observation.timestamp_cam).second) {
      return reject("initialization observation snapshot contains duplicate keys", diagnostic);
    }
  }
  return true;
}

bool finite_metrics(const InitializationMetricsSnapshot &metrics) {
  return std::isfinite(metrics.linear_scale) && std::isfinite(metrics.pointcloud_normalization_scale) &&
         std::isfinite(metrics.linear_average_residual) && std::isfinite(metrics.nonlinear_average_residual);
}

} // namespace


bool InitializationInput::validate(std::string *diagnostic) const { return validate(solve_state_capacity, diagnostic); }

bool InitializationInput::validate(size_t expected_solve_state_capacity, std::string *diagnostic) const {
  if (schema_version != kInitializationSchemaVersion) {
    return reject("initialization input schema version mismatch", diagnostic);
  }
  if (provenance.empty()) {
    return reject("initialization input provenance is empty", diagnostic);
  }
  if (expected_solve_state_capacity < 2 || solve_state_capacity != expected_solve_state_capacity) {
    return reject("initialization input solve-state capacity mismatch", diagnostic);
  }
  if (!std::isfinite(oldest_timestamp) || !std::isfinite(newest_timestamp) || !(oldest_timestamp < newest_timestamp)) {
    return reject("initialization input timestamp bounds are invalid", diagnostic);
  }
  if (!valid_calibration(calibration, diagnostic)) {
    return false;
  }
  if (!strictly_increasing_imu(raw_imu_samples, diagnostic)) {
    return false;
  }
  const double oldest_imu_timestamp = oldest_timestamp + calibration.camera_imu_dt;
  const double newest_imu_timestamp = newest_timestamp + calibration.camera_imu_dt;
  if (raw_imu_samples.front().timestamp > oldest_imu_timestamp || raw_imu_samples.back().timestamp < newest_imu_timestamp) {
    return reject("raw IMU snapshot does not cover the initialization window", diagnostic);
  }
  const std::unordered_set<size_t> camera_ids = calibration_camera_ids(calibration);
  if (!valid_observations(observations, oldest_timestamp, newest_timestamp, camera_ids, nullptr, diagnostic)) {
    return false;
  }
  std::set<double> observation_timestamps;
  for (const InitializedObservation &observation : observations) {
    observation_timestamps.insert(observation.timestamp_cam);
  }
  if (observation_timestamps.size() < solve_state_capacity) {
    return reject("initialization input has fewer distinct camera timestamps than the solve-state capacity", diagnostic);
  }
  return true;
}

bool InitializationResult::validate(std::string *diagnostic) const { return validate(solve_state_capacity, diagnostic); }

bool InitializationResult::validate(size_t expected_solve_state_capacity, std::string *diagnostic) const {
  if (schema_version != kInitializationSchemaVersion) {
    return reject("initialization result schema version mismatch", diagnostic);
  }
  if (provenance.empty()) {
    return reject("initialization result provenance is empty", diagnostic);
  }
  if (expected_solve_state_capacity < 2 || solve_state_capacity != expected_solve_state_capacity ||
      frames.size() != expected_solve_state_capacity) {
    return reject("initialization result frame count does not match solve-state capacity", diagnostic);
  }
  if (!std::isfinite(oldest_timestamp) || !std::isfinite(newest_timestamp) || !(oldest_timestamp < newest_timestamp)) {
    return reject("initialization result timestamp bounds are invalid", diagnostic);
  }
  if (!valid_calibration(calibration, diagnostic)) {
    return false;
  }

  std::vector<double> frame_timestamps;
  frame_timestamps.reserve(frames.size());
  std::unordered_set<size_t> source_indices;
  for (size_t index = 0; index < frames.size(); ++index) {
    const InitializedFrame &frame = frames[index];
    if (!std::isfinite(frame.timestamp_cam) || !unit_quaternion(frame.q_GtoI) || !frame.p_IinG.allFinite() ||
        !frame.v_IinG.allFinite() || !frame.bg.allFinite() || !frame.ba.allFinite()) {
      return reject("initialized frame contains invalid numeric values", diagnostic);
    }
    if (index > 0 && !(frames[index - 1].timestamp_cam < frame.timestamp_cam)) {
      return reject("initialized frame timestamps are not strictly increasing", diagnostic);
    }
    if (!source_indices.insert(frame.source_frame_index).second) {
      return reject("initialized frame source indices are not unique", diagnostic);
    }
    frame_timestamps.push_back(frame.timestamp_cam);
  }
  if (frames.front().timestamp_cam != oldest_timestamp || frames.back().timestamp_cam != newest_timestamp) {
    return reject("oldest/newest result metadata does not match frame timestamps", diagnostic);
  }

  const std::unordered_set<size_t> camera_ids = calibration_camera_ids(calibration);
  if (!valid_observations(observations, oldest_timestamp, newest_timestamp, camera_ids, &frame_timestamps, diagnostic)) {
    return false;
  }
  std::set<ObservationTuple> observation_keys;
  for (const InitializedObservation &observation : observations) {
    observation_keys.emplace(observation.feature_id, observation.camera_id, observation.timestamp_cam);
  }

  std::unordered_set<size_t> landmark_ids;
  for (const InitializedLandmark &landmark : landmarks) {
    if (!landmark_ids.insert(landmark.feature_id).second || !landmark.global_xyz.allFinite()) {
      return reject("initialized landmark is duplicated or non-finite", diagnostic);
    }
    if (landmark.optimized && !landmark.valid) {
      return reject("optimized landmark is marked invalid", diagnostic);
    }
    if (landmark.optimized && landmark.observations_used_by_initializer.empty()) {
      return reject("optimized landmark has no initializer reprojection observations", diagnostic);
    }
    std::set<std::pair<size_t, double>> used_observation_keys;
    for (const InitializedObservationKey &key : landmark.observations_used_by_initializer) {
      if (!used_observation_keys.emplace(key.camera_id, key.timestamp_cam).second) {
        return reject("initialized landmark repeats an initializer observation key", diagnostic);
      }
      if (observation_keys.count(std::make_tuple(landmark.feature_id, key.camera_id, key.timestamp_cam)) == 0) {
        return reject("initialized landmark references an observation outside the snapshot", diagnostic);
      }
    }
  }

  if (imu_intervals.size() + 1 != frames.size()) {
    return reject("initialization result does not contain N-1 IMU intervals", diagnostic);
  }
  for (size_t index = 0; index < imu_intervals.size(); ++index) {
    const InitializedImuInterval &interval = imu_intervals[index];
    if (interval.t0_cam != frames[index].timestamp_cam || interval.t1_cam != frames[index + 1].timestamp_cam ||
        interval.camera_imu_dt != calibration.camera_imu_dt) {
      return reject("IMU interval endpoints or time offset do not match consecutive frames", diagnostic);
    }
    if (!interval.bg_linearization.allFinite() || !interval.ba_linearization.allFinite() ||
        !interval.bg_linearization.isApprox(frames[index].bg, 1e-12) || !interval.ba_linearization.isApprox(frames[index].ba, 1e-12)) {
      return reject("IMU interval bias linearization does not match its predecessor frame", diagnostic);
    }
    if (!strictly_increasing_imu(interval.raw_imu_samples, diagnostic)) {
      return false;
    }
    const double t0_imu = interval.t0_cam + interval.camera_imu_dt;
    const double t1_imu = interval.t1_cam + interval.camera_imu_dt;
    if (interval.raw_imu_samples.front().timestamp > t0_imu || interval.raw_imu_samples.back().timestamp < t1_imu) {
      return reject("raw IMU interval does not cover both frame endpoints", diagnostic);
    }
    if (interval.cpi.available) {
      if (!std::isfinite(interval.cpi.duration) || std::abs(interval.cpi.duration - (interval.t1_cam - interval.t0_cam)) > 1e-9 ||
          !valid_rotation(interval.cpi.R_k2tau) || !interval.cpi.alpha_tau.allFinite() || !interval.cpi.beta_tau.allFinite() ||
          !positive_semidefinite(interval.cpi.covariance)) {
        return reject("cached CPI snapshot is invalid", diagnostic);
      }
    }
  }

  if (!std::isfinite(gauge.origin_timestamp) || gauge.origin_timestamp != oldest_timestamp ||
      gauge.convention != InitializationGaugeConvention::OLDEST_POSITION_AND_YAW || !gauge.gravity_G.allFinite() ||
      gauge.gravity_G.norm() <= 1e-6 || !valid_rotation(gauge.R_GtoI0) || !gauge.p_I0inG.allFinite() ||
      !std::isfinite(gauge.metric_scale) || gauge.metric_scale <= 0.0) {
    return reject("initialization gauge or scale metadata is invalid", diagnostic);
  }

  if (model_anchor.available &&
      (!model_anchor.valid() || model_anchor.timestamp_cam != oldest_timestamp ||
       model_anchor.model_session_epoch != model_session_epoch || camera_ids.count(0) == 0)) {
    return reject("model anchor is invalid or does not match initialization timestamp/session/cam0", diagnostic);
  }


  if (!finite_metrics(metrics)) {
    return reject("initialization metrics contain NaN or Inf", diagnostic);
  }
  return true;
}
