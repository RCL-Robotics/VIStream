#include <array>
#include <cmath>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "update/Factor_ImageReprojAnchoredInverseDepth.h"
#include "utils/quat_ops.h"

namespace {

Eigen::Vector4d perturb_quaternion(const Eigen::Vector4d &quaternion,
                                   const Eigen::Vector3d &delta) {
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

struct TemporalInputs {
  Eigen::Vector4d host_q;
  Eigen::Vector3d host_p;
  Eigen::Vector4d target_q;
  Eigen::Vector3d target_p;
  double inverse_depth = 0.4;
  Eigen::Vector4d target_extrinsic_q;
  Eigen::Vector3d target_extrinsic_p;
  Eigen::Matrix<double, 8, 1> intrinsics;
};

Eigen::Vector2d evaluate(
    const ov_msckf::Factor_ImageReprojAnchoredInverseDepth &factor,
    const TemporalInputs &inputs) {
  const double *parameters[] = {
      inputs.host_q.data(), inputs.host_p.data(), inputs.target_q.data(),
      inputs.target_p.data(), &inputs.inverse_depth, inputs.target_extrinsic_q.data(),
      inputs.target_extrinsic_p.data(), inputs.intrinsics.data()};
  Eigen::Vector2d residual;
  EXPECT_TRUE(factor.Evaluate(parameters, residual.data(), nullptr));
  return residual;
}

TEST(FactorImageReprojAnchoredInverseDepth, TemporalAnalyticJacobiansMatchFiniteDifferences) {
  const Eigen::Vector3d host_bearing(0.13, -0.08, 1.0);
  const Eigen::Vector4d host_extrinsic_q = ov_core::rot_2_quat(
      Eigen::AngleAxisd(0.07, Eigen::Vector3d(0.2, -0.5, 0.4).normalized())
          .toRotationMatrix());
  const Eigen::Vector3d host_extrinsic_p(0.04, -0.01, 0.08);
  const ov_msckf::Factor_ImageReprojAnchoredInverseDepth factor(
      Eigen::Vector2d(366.0, 201.0), 1.3, false, host_bearing, host_extrinsic_q,
      host_extrinsic_p, false);

  TemporalInputs inputs;
  inputs.host_q = ov_core::rot_2_quat(
      Eigen::AngleAxisd(0.16, Eigen::Vector3d(0.3, 0.6, -0.2).normalized())
          .toRotationMatrix());
  inputs.host_p = Eigen::Vector3d(-0.3, 0.2, 0.4);
  inputs.target_q = ov_core::rot_2_quat(
      Eigen::AngleAxisd(-0.12, Eigen::Vector3d(0.7, -0.1, 0.4).normalized())
          .toRotationMatrix());
  inputs.target_p = Eigen::Vector3d(0.2, -0.15, 0.25);
  inputs.inverse_depth = 0.31;
  inputs.target_extrinsic_q = ov_core::rot_2_quat(
      Eigen::AngleAxisd(-0.05, Eigen::Vector3d(-0.2, 0.8, 0.3).normalized())
          .toRotationMatrix());
  inputs.target_extrinsic_p = Eigen::Vector3d(0.02, 0.01, 0.06);
  inputs.intrinsics << 420.0, 415.0, 320.0, 240.0, 0.01, -0.002, 0.0004,
      -0.0003;

  const double *parameters[] = {
      inputs.host_q.data(), inputs.host_p.data(), inputs.target_q.data(),
      inputs.target_p.data(), &inputs.inverse_depth, inputs.target_extrinsic_q.data(),
      inputs.target_extrinsic_p.data(), inputs.intrinsics.data()};
  Eigen::Vector2d residual;
  std::array<double, 8> host_q_storage;
  std::array<double, 6> host_p_storage;
  std::array<double, 8> target_q_storage;
  std::array<double, 6> target_p_storage;
  std::array<double, 2> inverse_depth_storage;
  std::array<double, 8> target_extrinsic_q_storage;
  std::array<double, 6> target_extrinsic_p_storage;
  std::array<double, 16> intrinsics_storage;
  double *jacobians[] = {
      host_q_storage.data(), host_p_storage.data(), target_q_storage.data(),
      target_p_storage.data(), inverse_depth_storage.data(),
      target_extrinsic_q_storage.data(), target_extrinsic_p_storage.data(),
      intrinsics_storage.data()};
  ASSERT_TRUE(factor.Evaluate(parameters, residual.data(), jacobians));

  const Eigen::Map<const Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> J_host_q(
      host_q_storage.data());
  const Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_host_p(
      host_p_storage.data());
  const Eigen::Map<const Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> J_target_q(
      target_q_storage.data());
  const Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_target_p(
      target_p_storage.data());
  const Eigen::Map<const Eigen::Vector2d> J_inverse_depth(inverse_depth_storage.data());
  const Eigen::Map<const Eigen::Matrix<double, 2, 4, Eigen::RowMajor>>
      J_target_extrinsic_q(target_extrinsic_q_storage.data());
  const Eigen::Map<const Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>
      J_target_extrinsic_p(target_extrinsic_p_storage.data());
  const Eigen::Map<const Eigen::Matrix<double, 2, 8, Eigen::RowMajor>> J_intrinsics(
      intrinsics_storage.data());

  // CamRadtan's public distortion path is float-quantized, so the finite-difference
  // step must stay above that numerical floor (matching the existing Sim3 test).
  constexpr double epsilon = 1e-2;
  constexpr double tolerance = 5e-4;
  for (int index = 0; index < 3; ++index) {
    Eigen::Vector3d delta = Eigen::Vector3d::Zero();
    delta(index) = epsilon;
    TemporalInputs plus = inputs;
    TemporalInputs minus = inputs;
    plus.host_q = perturb_quaternion(inputs.host_q, delta);
    minus.host_q = perturb_quaternion(inputs.host_q, -delta);
    EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                    .isApprox(J_host_q.col(index), tolerance));

    plus = inputs;
    minus = inputs;
    plus.target_q = perturb_quaternion(inputs.target_q, delta);
    minus.target_q = perturb_quaternion(inputs.target_q, -delta);
    EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                    .isApprox(J_target_q.col(index), tolerance));

    plus = inputs;
    minus = inputs;
    plus.target_extrinsic_q = perturb_quaternion(inputs.target_extrinsic_q, delta);
    minus.target_extrinsic_q = perturb_quaternion(inputs.target_extrinsic_q, -delta);
    EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                    .isApprox(J_target_extrinsic_q.col(index), tolerance));

    plus = inputs;
    minus = inputs;
    plus.host_p(index) += epsilon;
    minus.host_p(index) -= epsilon;
    EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                    .isApprox(J_host_p.col(index), tolerance));

    plus = inputs;
    minus = inputs;
    plus.target_p(index) += epsilon;
    minus.target_p(index) -= epsilon;
    EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                    .isApprox(J_target_p.col(index), tolerance));

    plus = inputs;
    minus = inputs;
    plus.target_extrinsic_p(index) += epsilon;
    minus.target_extrinsic_p(index) -= epsilon;
    EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                    .isApprox(J_target_extrinsic_p.col(index), tolerance));
  }
  EXPECT_TRUE(J_host_q.col(3).isZero());
  EXPECT_TRUE(J_target_q.col(3).isZero());
  EXPECT_TRUE(J_target_extrinsic_q.col(3).isZero());

  TemporalInputs plus = inputs;
  TemporalInputs minus = inputs;
  plus.inverse_depth += epsilon;
  minus.inverse_depth -= epsilon;
  EXPECT_TRUE(((evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon))
                  .isApprox(J_inverse_depth, tolerance));

  // The projection is affine in each intrinsic parameter. A unit step gives even
  // the high-order distortion columns enough signal above the float camera output.
  constexpr double intrinsics_epsilon = 1.0;
  for (int index = 0; index < 8; ++index) {
    plus = inputs;
    minus = inputs;
    plus.intrinsics(index) += intrinsics_epsilon;
    minus.intrinsics(index) -= intrinsics_epsilon;
    const Eigen::Vector2d numerical =
        (evaluate(factor, plus) - evaluate(factor, minus)) /
        (2.0 * intrinsics_epsilon);
    EXPECT_TRUE(numerical.isApprox(J_intrinsics.col(index), 5e-3))
        << "index=" << index << " numerical=" << numerical.transpose()
        << " analytic=" << J_intrinsics.col(index).transpose();
  }
}

TEST(FactorImageReprojAnchoredInverseDepth, SamePoseStereoUsesNoPoseBlocks) {
  const Eigen::Vector3d host_bearing(0.1, -0.05, 1.0);
  const Eigen::Vector4d host_extrinsic_q(0.0, 0.0, 0.0, 1.0);
  const Eigen::Vector3d host_extrinsic_p = Eigen::Vector3d::Zero();
  const ov_msckf::Factor_ImageReprojAnchoredInverseDepth factor(
      Eigen::Vector2d(340.0, 230.0), 1.0, false, host_bearing, host_extrinsic_q,
      host_extrinsic_p, true);
  EXPECT_TRUE(factor.same_pose());
  ASSERT_EQ(factor.parameter_block_sizes().size(), 4u);

  double inverse_depth = 0.5;
  Eigen::Vector4d target_extrinsic_q(0.0, 0.0, 0.0, 1.0);
  Eigen::Vector3d target_extrinsic_p(0.2, 0.0, 0.0);
  Eigen::Matrix<double, 8, 1> intrinsics;
  intrinsics << 400.0, 400.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0;
  const double *parameters[] = {&inverse_depth, target_extrinsic_q.data(),
                                target_extrinsic_p.data(), intrinsics.data()};
  Eigen::Vector2d residual;
  std::array<double, 2> inverse_depth_storage;
  double *jacobians[] = {inverse_depth_storage.data(), nullptr, nullptr, nullptr};
  ASSERT_TRUE(factor.Evaluate(parameters, residual.data(), jacobians));

  // See the temporal test: the public camera projection is float-quantized.
  constexpr double epsilon = 1e-2;
  double plus_depth = inverse_depth + epsilon;
  double minus_depth = inverse_depth - epsilon;
  const double *plus_parameters[] = {&plus_depth, target_extrinsic_q.data(),
                                     target_extrinsic_p.data(), intrinsics.data()};
  const double *minus_parameters[] = {&minus_depth, target_extrinsic_q.data(),
                                      target_extrinsic_p.data(), intrinsics.data()};
  Eigen::Vector2d plus_residual;
  Eigen::Vector2d minus_residual;
  ASSERT_TRUE(factor.Evaluate(plus_parameters, plus_residual.data(), nullptr));
  ASSERT_TRUE(factor.Evaluate(minus_parameters, minus_residual.data(), nullptr));
  EXPECT_TRUE(((plus_residual - minus_residual) / (2.0 * epsilon))
                  .isApprox(Eigen::Map<const Eigen::Vector2d>(inverse_depth_storage.data()),
                            2e-5));
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
