/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2025-2026 Yuantai-Z
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "Factor_ImageReprojSim3.h"

#include <algorithm>
#include <cassert>
#include <cmath>

#include "cam/CamEqui.h"
#include "cam/CamRadtan.h"
#include "utils/quat_ops.h"

using namespace ov_init;

Factor_ImageReprojSim3::Factor_ImageReprojSim3(
    const Eigen::Vector2d &uv_meas, const Eigen::Vector3d &point3d_c0, double pix_sigma,
    double confidence, const Eigen::Matrix<double, 8, 1> &camera_vals,
    const Eigen::Matrix3d &R_GtoI0, const Eigen::Vector3d &p_I0inG,
    bool is_fisheye, const ov_core::PointcloudModelAnchor &model_anchor)
    : uv_meas_(uv_meas), point3d_c0_(point3d_c0), model_anchor_(model_anchor), camera_vals_(camera_vals),
      R_GtoI0_(R_GtoI0), p_I0inG_(p_I0inG), is_fisheye_(is_fisheye) {
  sqrtQ_ = Eigen::Matrix2d::Identity() * (confidence / pix_sigma);
  set_num_residuals(2);
  mutable_parameter_block_sizes()->push_back(4);
  mutable_parameter_block_sizes()->push_back(3);
  mutable_parameter_block_sizes()->push_back(1);
  mutable_parameter_block_sizes()->push_back(4);
  mutable_parameter_block_sizes()->push_back(3);
  mutable_parameter_block_sizes()->push_back(4);
  mutable_parameter_block_sizes()->push_back(3);
}

bool Factor_ImageReprojSim3::Evaluate(double const *const *parameters, double *residuals,
                                      double **jacobians) const {
  const Eigen::Map<const Eigen::Vector4d> q_GtoIi(parameters[0]);
  const Eigen::Map<const Eigen::Vector3d> p_IiinG(parameters[1]);
  const double scale = parameters[2][0];
  const Eigen::Map<const Eigen::Vector4d> q_delta(parameters[3]);
  const Eigen::Map<const Eigen::Vector3d> d_delta(parameters[4]);
  const Eigen::Map<const Eigen::Vector4d> q_ItoC(parameters[5]);
  const Eigen::Map<const Eigen::Vector3d> p_IinC(parameters[6]);

  const Eigen::Matrix3d R_GtoIi = ov_core::quat_2_Rot(q_GtoIi);
  const Eigen::Matrix3d R_delta = ov_core::quat_2_Rot(q_delta);
  const Eigen::Matrix3d R_ItoC = ov_core::quat_2_Rot(q_ItoC);
  const auto model = ov_core::evaluate_pointcloud_sim3(model_anchor_, point3d_c0_, R_delta, d_delta,
                                                     scale);
  const Eigen::Vector3d &p_FinCa = model.point_Ca;
  const Eigen::Vector3d p_FinI0 = R_ItoC.transpose() * (p_FinCa - p_IinC);
  const Eigen::Vector3d p_FinG = p_I0inG_ + R_GtoI0_.transpose() * p_FinI0;
  const Eigen::Vector3d p_FinIi = R_GtoIi * (p_FinG - p_IiinG);
  const Eigen::Vector3d p_FinCi = R_ItoC * p_FinIi + p_IinC;

  Eigen::Vector2d uv_norm(p_FinCi.x() / p_FinCi.z(), p_FinCi.y() / p_FinCi.z());
  const Eigen::Matrix2d sqrtQ_gate = gate * sqrtQ_;
  Eigen::Vector2d uv_dist;
  Eigen::MatrixXd H_dz_dzn;
  Eigen::MatrixXd H_dz_dzeta;
  if (is_fisheye_) {
    assert(!is_fisheye_);
    ov_core::CamEqui camera(0, 0);
    camera.set_value(camera_vals_);
    uv_dist = camera.distort_d(uv_norm);
    if (jacobians != nullptr) {
      camera.compute_distort_jacobian(uv_norm, H_dz_dzn, H_dz_dzeta);
      H_dz_dzn = sqrtQ_gate * H_dz_dzn;
    }
  } else {
    ov_core::CamRadtan camera(0, 0);
    camera.set_value(camera_vals_);
    uv_dist = camera.distort_d(uv_norm);
    if (jacobians != nullptr) {
      camera.compute_distort_jacobian(uv_norm, H_dz_dzn, H_dz_dzeta);
      H_dz_dzn = sqrtQ_gate * H_dz_dzn;
    }
  }

  Eigen::Map<Eigen::Vector2d> residual(residuals);
  residual = sqrtQ_gate * (uv_dist - uv_meas_);
  if (jacobians == nullptr)
    return true;

  Eigen::Matrix<double, 2, 3> H_dzn_dpfc;
  H_dzn_dpfc << 1.0 / p_FinCi.z(), 0.0, -p_FinCi.x() / std::pow(p_FinCi.z(), 2),
      0.0, 1.0 / p_FinCi.z(), -p_FinCi.y() / std::pow(p_FinCi.z(), 2);
  const Eigen::Matrix<double, 2, 3> H_dz_dpfc = H_dz_dzn * H_dzn_dpfc;
  const Eigen::Matrix3d H_dpfc_dpca =
      R_ItoC * R_GtoIi * R_GtoI0_.transpose() * R_ItoC.transpose();

  if (jacobians[0] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[0]);
    jacobian.setZero();
    jacobian.block<2, 3>(0, 0) = H_dz_dpfc * R_ItoC * ov_core::skew_x(p_FinIi);
  }
  if (jacobians[1] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jacobian(jacobians[1]);
    jacobian = -H_dz_dpfc * R_ItoC * R_GtoIi;
  }
  if (jacobians[2] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 1>> jacobian(jacobians[2]);
    jacobian = H_dz_dpfc * H_dpfc_dpca * model.scale_jacobian;
  }
  if (jacobians[3] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[3]);
    jacobian.setZero();
    jacobian.block<2, 3>(0, 0) =
        H_dz_dpfc * H_dpfc_dpca * model.rotation_jacobian;
  }
  if (jacobians[4] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jacobian(jacobians[4]);
    jacobian = H_dz_dpfc * H_dpfc_dpca * model.translation_jacobian;
  }
  if (jacobians[5] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[5]);
    jacobian.setZero();
  }
  if (jacobians[6] != nullptr) {
    Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jacobian(jacobians[6]);
    jacobian.setZero();
  }
  return true;
}
