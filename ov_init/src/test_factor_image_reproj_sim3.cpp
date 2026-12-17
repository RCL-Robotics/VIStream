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

#include "ceres/Factor_ImageReprojSim3.h"
#include "ceres/Factor_Sim3TranslationPrior.h"

#include <array>
#include <cmath>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "utils/quat_ops.h"

namespace {

ov_core::PointcloudModelAnchor model_anchor() {
  ov_core::PointcloudModelAnchor anchor;
  anchor.available = true;
  anchor.timestamp_cam = 1.0;
  anchor.R_C0toCa = Eigen::AngleAxisd(-0.32, Eigen::Vector3d(0.3, 0.6, -0.2).normalized()).toRotationMatrix();
  anchor.p_CainC0 = Eigen::Vector3d(-0.2, 0.3, 0.1);
  return anchor;
}

Eigen::Vector4d perturb_quaternion(const Eigen::Vector4d &quaternion, const Eigen::Vector3d &delta) {
  Eigen::Vector4d delta_quaternion;
  const double angle = delta.norm();
  if (angle < 1e-12) {
    delta_quaternion << 0.5 * delta, 1.0;
  } else {
    delta_quaternion.head<3>() = delta / angle * std::sin(0.5 * angle);
    delta_quaternion(3) = std::cos(0.5 * angle);
  }
  return ov_core::quatnorm(ov_core::quat_multiply(delta_quaternion, quaternion));
}

Eigen::Vector2d project(const Eigen::Vector3d &point, const Eigen::Matrix<double, 8, 1> &intrinsics) {
  return Eigen::Vector2d(intrinsics(0) * point.x() / point.z() + intrinsics(2),
                         intrinsics(1) * point.y() / point.z() + intrinsics(3));
}

struct Inputs {
  Eigen::Vector4d q_GtoIk;
  Eigen::Vector3d p_IkinG;
  double scale_parameter;
  Eigen::Vector4d q_delta;
  Eigen::Vector3d d_delta;
  Eigen::Vector4d q_ItoC;
  Eigen::Vector3d p_IinC;
};

Eigen::Vector2d evaluate(const ov_init::Factor_ImageReprojSim3 &factor, const Inputs &inputs) {
  const double *parameters[] = {inputs.q_GtoIk.data(), &inputs.p_IkinG.x(), &inputs.scale_parameter,
                                inputs.q_delta.data(), inputs.d_delta.data(), inputs.q_ItoC.data(),
                                inputs.p_IinC.data()};
  Eigen::Vector2d residual;
  EXPECT_TRUE(factor.Evaluate(parameters, residual.data(), nullptr));
  return residual;
}

TEST(FactorImageReprojSim3, AppliesSourceCorrectionBeforeNonidentityNominalAnchor) {
  const Eigen::Vector3d point_model(0.7, -0.2, 2.4);
  const Eigen::Matrix3d R_GtoI0 =
      Eigen::AngleAxisd(0.18, Eigen::Vector3d(0.2, 0.7, -0.4).normalized()).toRotationMatrix();
  const Eigen::Vector3d p_I0inG(-0.4, 0.2, 0.1);
  Eigen::Matrix<double, 8, 1> intrinsics;
  intrinsics << 400.0, 420.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0;

  Inputs inputs;
  const Eigen::Matrix3d R_GtoIk =
      Eigen::AngleAxisd(-0.12, Eigen::Vector3d(0.3, -0.1, 0.8).normalized()).toRotationMatrix();
  const Eigen::Matrix3d R_delta =
      Eigen::AngleAxisd(0.09, Eigen::Vector3d(-0.6, 0.3, 0.2).normalized()).toRotationMatrix();
  const Eigen::Matrix3d R_ItoC =
      Eigen::AngleAxisd(-0.07, Eigen::Vector3d(0.5, 0.1, -0.2).normalized()).toRotationMatrix();
  inputs.q_GtoIk = ov_core::rot_2_quat(R_GtoIk);
  inputs.p_IkinG = Eigen::Vector3d(0.3, -0.1, 0.2);
  inputs.scale_parameter = 1.5;
  inputs.q_delta = ov_core::rot_2_quat(R_delta);
  inputs.d_delta = Eigen::Vector3d(0.08, -0.03, 0.05);
  inputs.q_ItoC = ov_core::rot_2_quat(R_ItoC);
  inputs.p_IinC = Eigen::Vector3d(0.05, -0.02, 0.11);

  const auto nominal = model_anchor();
  const Eigen::Vector3d point_anchor =
      inputs.scale_parameter * nominal.R_C0toCa * (R_delta * point_model + inputs.d_delta - nominal.p_CainC0);
  const Eigen::Vector3d point_i0 = R_ItoC.transpose() * (point_anchor - inputs.p_IinC);
  const Eigen::Vector3d point_global = p_I0inG + R_GtoI0.transpose() * point_i0;
  const Eigen::Vector3d point_current_camera =
      R_ItoC * R_GtoIk * (point_global - inputs.p_IkinG) + inputs.p_IinC;
  const Eigen::Vector2d measurement = project(point_current_camera, intrinsics);
  const ov_init::Factor_ImageReprojSim3 factor(measurement, point_model, 1.0, 1.0, intrinsics,
                                                R_GtoI0, p_I0inG, false, nominal);
  EXPECT_LT(evaluate(factor, inputs).norm(), 1e-4);
}

TEST(FactorImageReprojSim3, AnalyticLiveJacobiansMatchFiniteDifferences) {
  {
    const Eigen::Vector3d point_model(0.7, -0.2, 2.4);
    const Eigen::Matrix3d R_GtoI0 =
        Eigen::AngleAxisd(0.18, Eigen::Vector3d(0.2, 0.7, -0.4).normalized()).toRotationMatrix();
    const Eigen::Vector3d p_I0inG(-0.4, 0.2, 0.1);
    Eigen::Matrix<double, 8, 1> intrinsics;
    intrinsics << 400.0, 420.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0;
    const ov_init::Factor_ImageReprojSim3 factor(Eigen::Vector2d(430.0, 210.0), point_model, 1.3, 0.8,
                                                  intrinsics, R_GtoI0, p_I0inG, false, model_anchor());

    Inputs inputs;
    inputs.q_GtoIk = ov_core::rot_2_quat(
        Eigen::AngleAxisd(-0.12, Eigen::Vector3d(0.3, -0.1, 0.8).normalized()).toRotationMatrix());
    inputs.p_IkinG = Eigen::Vector3d(0.3, -0.1, 0.2);
    inputs.scale_parameter = 0.7;
    inputs.q_delta = ov_core::rot_2_quat(
        Eigen::AngleAxisd(0.09, Eigen::Vector3d(-0.6, 0.3, 0.2).normalized()).toRotationMatrix());
    inputs.d_delta = Eigen::Vector3d(0.08, -0.03, 0.05);
    inputs.q_ItoC = ov_core::rot_2_quat(
        Eigen::AngleAxisd(-0.07, Eigen::Vector3d(0.5, 0.1, -0.2).normalized()).toRotationMatrix());
    inputs.p_IinC = Eigen::Vector3d(0.05, -0.02, 0.11);

    const double *parameters[] = {inputs.q_GtoIk.data(), inputs.p_IkinG.data(), &inputs.scale_parameter,
                                  inputs.q_delta.data(), inputs.d_delta.data(), inputs.q_ItoC.data(),
                                  inputs.p_IinC.data()};
    Eigen::Vector2d residual;
    std::array<double, 8> q_current_storage;
    std::array<double, 6> p_current_storage;
    std::array<double, 2> scale_storage;
    std::array<double, 8> q_delta_storage;
    std::array<double, 6> d_delta_storage;
    std::array<double, 8> q_extrinsic_storage;
    std::array<double, 6> p_extrinsic_storage;
    double *jacobians[] = {q_current_storage.data(), p_current_storage.data(), scale_storage.data(),
                           q_delta_storage.data(), d_delta_storage.data(), q_extrinsic_storage.data(),
                           p_extrinsic_storage.data()};
    ASSERT_TRUE(factor.Evaluate(parameters, residual.data(), jacobians));

    const Eigen::Map<const Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> J_q_current(q_current_storage.data());
    const Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_p_current(p_current_storage.data());
    const Eigen::Map<const Eigen::Vector2d> J_scale(scale_storage.data());
    const Eigen::Map<const Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> J_q_delta(q_delta_storage.data());
    const Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_d_delta(d_delta_storage.data());
    const Eigen::Map<const Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> J_q_extrinsic(q_extrinsic_storage.data());
    const Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_p_extrinsic(p_extrinsic_storage.data());

    // CamRadtan's public distortion path is float-quantized, so use a perturbation large enough
    // to keep the finite difference above that numerical floor.
    constexpr double epsilon = 1e-2;
    constexpr double tolerance = 5e-4;
    for (int index = 0; index < 3; ++index) {
      Inputs plus = inputs;
      Inputs minus = inputs;
      plus.p_IkinG(index) += epsilon;
      minus.p_IkinG(index) -= epsilon;
      const Eigen::Vector2d numerical_p_current =
          (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
      EXPECT_TRUE(numerical_p_current.isApprox(J_p_current.col(index), tolerance))
          << "index=" << index << " numerical=" << numerical_p_current.transpose()
          << " analytic=" << J_p_current.col(index).transpose();

      plus = inputs;
      minus = inputs;
      plus.d_delta(index) += epsilon;
      minus.d_delta(index) -= epsilon;
      const Eigen::Vector2d numerical_t_delta =
          (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
      EXPECT_TRUE(numerical_t_delta.isApprox(J_d_delta.col(index), tolerance))
          << "index=" << index << " numerical=" << numerical_t_delta.transpose()
          << " analytic=" << J_d_delta.col(index).transpose();

      Eigen::Vector3d delta = Eigen::Vector3d::Zero();
      delta(index) = epsilon;
      plus = inputs;
      minus = inputs;
      plus.q_GtoIk = perturb_quaternion(inputs.q_GtoIk, delta);
      minus.q_GtoIk = perturb_quaternion(inputs.q_GtoIk, -delta);
      const Eigen::Vector2d numerical_q_current =
          (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
      EXPECT_TRUE(numerical_q_current.isApprox(J_q_current.col(index), tolerance))
          << "index=" << index << " numerical=" << numerical_q_current.transpose()
          << " analytic=" << J_q_current.col(index).transpose();

      plus = inputs;
      minus = inputs;
      plus.q_delta = perturb_quaternion(inputs.q_delta, delta);
      minus.q_delta = perturb_quaternion(inputs.q_delta, -delta);
      const Eigen::Vector2d numerical_q_delta =
          (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
      EXPECT_TRUE(numerical_q_delta.isApprox(J_q_delta.col(index), tolerance))
          << "index=" << index << " numerical=" << numerical_q_delta.transpose()
          << " analytic=" << J_q_delta.col(index).transpose();
    }
    Inputs plus = inputs;
    Inputs minus = inputs;
    plus.scale_parameter += epsilon;
    minus.scale_parameter -= epsilon;
    const Eigen::Vector2d numerical_scale =
        (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
    EXPECT_TRUE(numerical_scale.isApprox(J_scale, tolerance))
        << "numerical=" << numerical_scale.transpose() << " analytic=" << J_scale.transpose();
    EXPECT_TRUE(J_q_current.col(3).isZero());
    EXPECT_TRUE(J_q_delta.col(3).isZero());
    EXPECT_TRUE(J_q_extrinsic.isZero());
    EXPECT_TRUE(J_p_extrinsic.isZero());
  }
}

TEST(FactorImageReprojSim3, DirectMetricScaleJacobianMatchesFiniteDifference) {
  const Eigen::Vector3d point_model(0.5, -0.15, 2.8);
  const Eigen::Matrix3d R_GtoI0 =
      Eigen::AngleAxisd(0.11, Eigen::Vector3d(0.1, 0.8, -0.3).normalized()).toRotationMatrix();
  Eigen::Matrix<double, 8, 1> intrinsics;
  intrinsics << 400.0, 420.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0;
  const ov_init::Factor_ImageReprojSim3 factor(
      Eigen::Vector2d(425.0, 215.0), point_model, 1.2, 0.9, intrinsics, R_GtoI0,
      Eigen::Vector3d(-0.3, 0.2, 0.1), false, model_anchor());

  Inputs inputs;
  inputs.q_GtoIk = ov_core::rot_2_quat(
      Eigen::AngleAxisd(-0.09, Eigen::Vector3d(0.4, -0.2, 0.7).normalized()).toRotationMatrix());
  inputs.p_IkinG = Eigen::Vector3d(0.2, -0.15, 0.25);
  inputs.scale_parameter = 1.3;
  inputs.q_delta = ov_core::rot_2_quat(
      Eigen::AngleAxisd(0.07, Eigen::Vector3d(-0.5, 0.4, 0.2).normalized()).toRotationMatrix());
  inputs.d_delta = Eigen::Vector3d(0.05, -0.02, 0.04);
  inputs.q_ItoC = ov_core::rot_2_quat(
      Eigen::AngleAxisd(-0.05, Eigen::Vector3d(0.6, 0.2, -0.1).normalized()).toRotationMatrix());
  inputs.p_IinC = Eigen::Vector3d(0.04, -0.02, 0.10);

  const double *parameters[] = {inputs.q_GtoIk.data(), inputs.p_IkinG.data(), &inputs.scale_parameter,
                                inputs.q_delta.data(), inputs.d_delta.data(), inputs.q_ItoC.data(),
                                inputs.p_IinC.data()};
  Eigen::Vector2d residual;
  std::array<double, 2> scale_storage;
  double *jacobians[] = {nullptr, nullptr, scale_storage.data(), nullptr, nullptr, nullptr, nullptr};
  ASSERT_TRUE(factor.Evaluate(parameters, residual.data(), jacobians));

  constexpr double epsilon = 1e-2;
  Inputs plus = inputs;
  Inputs minus = inputs;
  plus.scale_parameter += epsilon;
  minus.scale_parameter -= epsilon;
  const Eigen::Vector2d numerical = (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
  EXPECT_TRUE(numerical.isApprox(Eigen::Map<const Eigen::Vector2d>(scale_storage.data()), 5e-4));
}

TEST(FactorImageReprojSim3, GaugeReexpressionPreservesPixelsWithUnchangedModelCorrection) {
  const auto nominal = model_anchor();
  const Eigen::Vector3d point(0.6, -0.1, 3.2);
  const Eigen::Matrix3d anchor_rotation = ov_core::exp_so3(Eigen::Vector3d(0.1, 0.2, -0.1));
  const Eigen::Vector3d anchor_position(0.3, -0.4, 0.2);
  Eigen::Matrix<double, 8, 1> intrinsics;
  intrinsics << 400, 410, 320, 240, 0, 0, 0, 0;
  Inputs inputs;
  inputs.q_GtoIk = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.08, 0.15, -0.12)));
  inputs.p_IkinG = Eigen::Vector3d(0.4, 0.1, -0.2);
  inputs.scale_parameter = 1.7;
  inputs.q_delta = ov_core::rot_2_quat(ov_core::rot_z(0.2));
  inputs.d_delta = Eigen::Vector3d(0.05, -0.06, 0.07);
  inputs.q_ItoC = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.03, -0.04, 0.02)));
  inputs.p_IinC = Eigen::Vector3d(0.04, -0.03, 0.06);
  const ov_init::Factor_ImageReprojSim3 before(Eigen::Vector2d(400, 200), point, 1, 1, intrinsics,
                                               anchor_rotation, anchor_position, false, nominal);
  const Eigen::Vector2d residual_before = evaluate(before, inputs);
  const Eigen::Matrix3d Q = ov_core::rot_z(-0.7);
  const Eigen::Vector3d u(2.0, -3.0, 0.5);
  inputs.p_IkinG = Q * inputs.p_IkinG + u;
  inputs.q_GtoIk = ov_core::rot_2_quat(ov_core::quat_2_Rot(inputs.q_GtoIk) * Q.transpose());
  const ov_init::Factor_ImageReprojSim3 after(Eigen::Vector2d(400, 200), point, 1, 1, intrinsics,
                                              anchor_rotation * Q.transpose(), Q * anchor_position + u, false, nominal);
  EXPECT_LT((residual_before - evaluate(after, inputs)).norm(), 1e-9);
}

TEST(Sim3TranslationPrior, MetricUnitsAndAllJacobians) {
  {
    ov_init::Factor_Sim3TranslationPrior prior(25.0);
    double parameter = 1.3;
    Eigen::Vector3d d_delta(0.3, -0.1, 0.2);
    const double *parameters[] = {&parameter, d_delta.data()};
    Eigen::Vector3d residual, J_scale;
    Eigen::Matrix<double, 3, 3, Eigen::RowMajor> J_translation;
    double *jacobians[] = {J_scale.data(), J_translation.data()};
    ASSERT_TRUE(prior.Evaluate(parameters, residual.data(), jacobians));
    const double metric_scale = parameter;
    EXPECT_LT((residual - 5.0 * metric_scale * d_delta).norm(), 1e-12);
    constexpr double epsilon = 1e-7;
    for (int block = 0; block < 2; ++block) {
      for (int column = 0; column < (block == 0 ? 1 : 3); ++column) {
        double *value = block == 0 ? &parameter : &d_delta(column);
        const double original = *value;
        Eigen::Vector3d plus, minus;
        *value = original + epsilon;
        ASSERT_TRUE(prior.Evaluate(parameters, plus.data(), nullptr));
        *value = original - epsilon;
        ASSERT_TRUE(prior.Evaluate(parameters, minus.data(), nullptr));
        *value = original;
        const Eigen::Vector3d expected = block == 0 ? J_scale : Eigen::Vector3d(J_translation.col(column));
        EXPECT_LT(((plus - minus) / (2 * epsilon) - expected).norm(), 1e-8);
      }
    }
    d_delta.setZero();
    ASSERT_TRUE(prior.Evaluate(parameters, residual.data(), jacobians));
    EXPECT_TRUE(residual.isZero());
    EXPECT_TRUE(J_scale.isZero());
  }
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
