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

#ifndef OV_INIT_CERES_FACTOR_IMAGEREPROJSIM3_H
#define OV_INIT_CERES_FACTOR_IMAGEREPROJSIM3_H

#include <Eigen/Eigen>
#include <ceres/ceres.h>

#include "utils/pointcloud_sim3.h"

namespace ov_init {

/**
 * @brief Dense reprojection factor with one window-shared model-to-anchor Sim(3).
 *
 * Correct in raw C0, then map into the nominal model anchor and convert to metres:
 * p_Ca = scale * R_C0toCa * (R_delta * p_C0 + d_delta - p_CainC0).
 * The VIO anchor-to-global and current-camera projection chains are unchanged.
 *
 * Parameter blocks:
 * [0] q_GtoIk (4), [1] p_IkinG (3), [2] scale (1), [3] q_delta (4),
 * [4] d_delta (3, model units), [5] q_ItoC (4), [6] p_IinC (3).
 */
class Factor_ImageReprojSim3 : public ceres::CostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Factor_ImageReprojSim3(const Eigen::Vector2d &uv_meas, const Eigen::Vector3d &point3d_c0,
                         double pix_sigma, double confidence,
                         const Eigen::Matrix<double, 8, 1> &camera_vals,
                         const Eigen::Matrix3d &R_GtoI0, const Eigen::Vector3d &p_I0inG,
                         bool is_fisheye, const ov_core::PointcloudModelAnchor &model_anchor);

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override;

  double gate = 1.0;

private:
  Eigen::Vector2d uv_meas_;
  Eigen::Vector3d point3d_c0_;
  const ov_core::PointcloudModelAnchor model_anchor_;
  Eigen::Matrix2d sqrtQ_;
  Eigen::Matrix<double, 8, 1> camera_vals_;
  Eigen::Matrix3d R_GtoI0_;
  Eigen::Vector3d p_I0inG_;
  bool is_fisheye_ = false;
};

} // namespace ov_init

#endif // OV_INIT_CERES_FACTOR_IMAGEREPROJSIM3_H
