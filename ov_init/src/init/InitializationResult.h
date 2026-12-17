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

#ifndef OV_INIT_INITIALIZATIONRESULT_H
#define OV_INIT_INITIALIZATIONRESULT_H

#include <Eigen/Eigen>
#include <Eigen/StdVector>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "utils/sensor_data.h"
#include "utils/pointcloud_sim3.h"

namespace ov_init {

constexpr uint32_t kInitializationSchemaVersion = 1;


enum class InitializationGaugeConvention { OLDEST_POSITION_AND_YAW = 0 };

struct InitializedObservation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  size_t feature_id = 0;
  size_t camera_id = 0;
  double timestamp_cam = -1.0;
  Eigen::Vector2d uv_raw = Eigen::Vector2d::Zero();
  Eigen::Vector2d uv_initializer = Eigen::Vector2d::Zero();
  Eigen::Vector2d uv_normalized = Eigen::Vector2d::Zero();
};

struct InitializedObservationKey {
  size_t camera_id = 0;
  double timestamp_cam = -1.0;
};

struct InitializedFrame {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double timestamp_cam = -1.0;
  Eigen::Vector4d q_GtoI = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  Eigen::Vector3d p_IinG = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_IinG = Eigen::Vector3d::Zero();
  Eigen::Vector3d bg = Eigen::Vector3d::Zero();
  Eigen::Vector3d ba = Eigen::Vector3d::Zero();
  size_t source_frame_index = 0;
};

struct InitializedLandmark {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  size_t feature_id = 0;
  Eigen::Vector3d global_xyz = Eigen::Vector3d::Zero();
  bool optimized = false;
  bool valid = false;
  std::vector<InitializedObservationKey> observations_used_by_initializer;
};

struct InitializedCpiSnapshot {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool available = false;
  double duration = 0.0;
  Eigen::Matrix3d R_k2tau = Eigen::Matrix3d::Identity();
  Eigen::Vector3d alpha_tau = Eigen::Vector3d::Zero();
  Eigen::Vector3d beta_tau = Eigen::Vector3d::Zero();
  Eigen::Matrix<double, 15, 15> covariance = Eigen::Matrix<double, 15, 15>::Zero();
};

struct InitializedImuInterval {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double t0_cam = -1.0;
  double t1_cam = -1.0;
  double camera_imu_dt = 0.0;
  std::vector<ov_core::ImuData> raw_imu_samples;
  Eigen::Vector3d bg_linearization = Eigen::Vector3d::Zero();
  Eigen::Vector3d ba_linearization = Eigen::Vector3d::Zero();
  InitializedCpiSnapshot cpi;
};

struct InitializedCameraCalibration {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  size_t camera_id = 0;
  std::string distortion_model;
  int image_width = 0;
  int image_height = 0;
  Eigen::Vector4d q_ItoC = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  Eigen::Vector3d p_IinC = Eigen::Vector3d::Zero();
  Eigen::VectorXd intrinsics;
};

struct InitializationCalibrationSnapshot {
  uint32_t schema_version = kInitializationSchemaVersion;
  double camera_imu_dt = 0.0;
  std::vector<InitializedCameraCalibration, Eigen::aligned_allocator<InitializedCameraCalibration>> cameras;
};

struct InitializationGauge {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double origin_timestamp = -1.0;
  Eigen::Vector3d gravity_G = Eigen::Vector3d(0.0, 0.0, 9.81);
  InitializationGaugeConvention convention = InitializationGaugeConvention::OLDEST_POSITION_AND_YAW;
  Eigen::Matrix3d R_GtoI0 = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_I0inG = Eigen::Vector3d::Zero();
  double metric_scale = 1.0;
};

struct InitializationMetricsSnapshot {
  double linear_scale = 1.0;
  double pointcloud_normalization_scale = 1.0;
  double linear_average_residual = -1.0;
  double nonlinear_average_residual = -1.0;
  int points_used = -1;
};

struct InitializationInput {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  uint32_t schema_version = kInitializationSchemaVersion;
  uint64_t init_epoch = 0;
  std::string provenance;
  size_t solve_state_capacity = 0;
  double oldest_timestamp = -1.0;
  double newest_timestamp = -1.0;
  std::vector<InitializedObservation, Eigen::aligned_allocator<InitializedObservation>> observations;
  std::vector<ov_core::ImuData> raw_imu_samples;
  InitializationCalibrationSnapshot calibration;

  bool validate(std::string *diagnostic = nullptr) const;
  bool validate(size_t expected_solve_state_capacity, std::string *diagnostic) const;
};

struct InitializationResult {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  uint32_t schema_version = kInitializationSchemaVersion;
  uint64_t init_epoch = 0;
  /// Stateful inference session containing this result's warmup cache.
  uint32_t model_session_epoch = 0;
  std::string provenance;
  size_t solve_state_capacity = 0;
  double oldest_timestamp = -1.0;
  double newest_timestamp = -1.0;
  std::vector<InitializedFrame, Eigen::aligned_allocator<InitializedFrame>> frames;
  std::vector<InitializedLandmark, Eigen::aligned_allocator<InitializedLandmark>> landmarks;
  std::vector<InitializedObservation, Eigen::aligned_allocator<InitializedObservation>> observations;
  std::vector<InitializedImuInterval, Eigen::aligned_allocator<InitializedImuInterval>> imu_intervals;
  InitializationGauge gauge;
  /// Model-side cam0 anchor, independent of the VIO gauge. Optional for scale-only consumers.
  ov_core::PointcloudModelAnchor model_anchor;
  InitializationCalibrationSnapshot calibration;
  InitializationMetricsSnapshot metrics;

  bool validate(std::string *diagnostic = nullptr) const;
  bool validate(size_t expected_solve_state_capacity, std::string *diagnostic) const;
};

} // namespace ov_init

#endif // OV_INIT_INITIALIZATIONRESULT_H
