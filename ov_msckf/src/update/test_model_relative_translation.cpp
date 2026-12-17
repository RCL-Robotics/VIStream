#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "update/Factor_ModelRelativeTranslation.h"
#include "update/MarginInfo.h"
#include "update/StreamRelativeTranslationBuffer.h"

namespace {

const Eigen::Matrix3d E = ov_core::exp_so3(Eigen::Vector3d(0.2, -0.1, 0.3));
const Eigen::Vector3d lever(0.08, -0.03, 0.12);

struct Inputs {
  Eigen::Vector4d qi = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.3, 0.2, -0.1)));
  Eigen::Vector3d pi = Eigen::Vector3d(1.0, -0.3, 0.4);
  Eigen::Vector4d qj = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(-0.2, 0.4, 0.1)));
  Eigen::Vector3d pj = Eigen::Vector3d(1.4, 0.2, -0.3);
  double scale = 1.7;
};

Eigen::Vector4d perturb(const Eigen::Vector4d &q, const Eigen::Vector3d &delta) {
  Eigen::Vector4d dq;
  dq << 0.5 * delta, 1.0;
  return ov_core::quatnorm(ov_core::quat_multiply(ov_core::quatnorm(dq), q));
}

/// Metric camera-centre displacement E * R_i * (c_j - c_i), from both IMU poses and the lever arm.
Eigen::Vector3d camera_displacement(const Inputs &inputs) {
  const Eigen::Matrix3d Ri = ov_core::quat_2_Rot(inputs.qi);
  const Eigen::Matrix3d Rj = ov_core::quat_2_Rot(inputs.qj);
  const Eigen::Vector3d ci = inputs.pi - Ri.transpose() * E.transpose() * lever;
  const Eigen::Vector3d cj = inputs.pj - Rj.transpose() * E.transpose() * lever;
  return E * Ri * (cj - ci);
}

Eigen::Vector3d evaluate(const ov_msckf::Factor_ModelRelativeTranslation &factor, const Inputs &inputs) {
  const double *parameters[] = {inputs.qi.data(), inputs.pi.data(), inputs.qj.data(), inputs.pj.data(), &inputs.scale};
  Eigen::Vector3d residual;
  EXPECT_TRUE(factor.Evaluate(parameters, residual.data(), nullptr));
  return residual;
}

TEST(ModelRelativeTranslation, MatchesCameraCentreFormulaIncludingBothLeverArms) {
  Inputs inputs;
  const Eigen::Vector3d measurement = camera_displacement(inputs) / inputs.scale;
  ov_msckf::Factor_ModelRelativeTranslation factor(measurement, E, lever, 2.3);
  EXPECT_LT(evaluate(factor, inputs).norm(), 1e-12);
  inputs.scale += 0.1;
  EXPECT_TRUE(evaluate(factor, inputs).isApprox(-std::sqrt(2.3) * 0.1 / inputs.scale * measurement, 1e-11));
}

TEST(ModelRelativeTranslation, ResidualIsMetricErrorOverScaleAndSigma) {
  Inputs inputs;
  const Eigen::Vector3d measurement(0.3, -0.2, 0.1);
  const double weight = 2.3, sigma = 0.04;
  ov_msckf::Factor_ModelRelativeTranslation factor(measurement, E, lever, weight / (sigma * sigma));
  const Eigen::Vector3d metric_error = camera_displacement(inputs) - inputs.scale * measurement;
  EXPECT_TRUE(evaluate(factor, inputs).isApprox(std::sqrt(weight) * metric_error / (inputs.scale * sigma), 1e-12));
  inputs.scale = 0.0;
  const double *parameters[] = {inputs.qi.data(), inputs.pi.data(), inputs.qj.data(), inputs.pj.data(), &inputs.scale};
  Eigen::Vector3d residual;
  EXPECT_FALSE(factor.Evaluate(parameters, residual.data(), nullptr));
}

TEST(ModelRelativeTranslation, AnalyticJacobiansMatchLeftJplFiniteDifferences) {
  {
    Inputs inputs;
    inputs.scale = 0.4;
    ov_msckf::Factor_ModelRelativeTranslation factor(Eigen::Vector3d(0.3, -0.2, 0.1), E, lever, 2.3);
    const double *parameters[] = {inputs.qi.data(), inputs.pi.data(), inputs.qj.data(), inputs.pj.data(), &inputs.scale};
    std::array<std::array<double, 12>, 5> storage;
    double *jacobians[] = {storage[0].data(), storage[1].data(), storage[2].data(), storage[3].data(), storage[4].data()};
    const std::array<int, 5> sizes{{4, 3, 4, 3, 1}};
    Eigen::Vector3d residual;
    ASSERT_TRUE(factor.Evaluate(parameters, residual.data(), jacobians));
    for (int block = 0; block < 5; ++block) {
      const Eigen::Map<const ov_msckf::RowMajorXd> J(storage[block].data(), 3, sizes[block]);
      const int local_size = sizes[block] == 4 ? 3 : sizes[block];
      for (int axis = 0; axis < local_size; ++axis) {
        Inputs plus = inputs, minus = inputs;
        Eigen::Vector3d delta = Eigen::Vector3d::Zero();
        constexpr double epsilon = 1e-6;
        delta(axis) = epsilon;
        if (block == 0) {
          plus.qi = perturb(inputs.qi, delta);
          minus.qi = perturb(inputs.qi, -delta);
        } else if (block == 2) {
          plus.qj = perturb(inputs.qj, delta);
          minus.qj = perturb(inputs.qj, -delta);
        } else if (block == 1) {
          plus.pi += delta;
          minus.pi -= delta;
        } else if (block == 3) {
          plus.pj += delta;
          minus.pj -= delta;
        } else {
          plus.scale += epsilon;
          minus.scale -= epsilon;
        }
        const Eigen::Vector3d numeric = (evaluate(factor, plus) - evaluate(factor, minus)) / (2.0 * epsilon);
        EXPECT_LT((numeric - J.col(axis)).norm(), 1e-7)
            << "block=" << block << " axis=" << axis;
      }
      if (sizes[block] == 4) {
        EXPECT_DOUBLE_EQ(J.col(3).norm(), 0.0);
      }
    }
  }
}

// Noise only on the model displacement, none on VIO. A metric residual d_vio - s * d_model would attenuate the
// least-squares scale toward zero (errors in variables); the model-unit residual recovers the true scale.
TEST(ModelRelativeTranslation, RecoversScaleWithoutAttenuationFromModelNoise) {
  constexpr int kPairs = 4000;
  constexpr double kTrueScale = 1.3, kSigma = 0.04;
  std::mt19937 generator(7);
  std::normal_distribution<double> noise(0.0, kSigma);
  std::uniform_real_distribution<double> direction(-1.0, 1.0);
  const Eigen::Vector4d identity(0.0, 0.0, 0.0, 1.0);
  std::vector<std::array<double, 4>> orientations(2 * kPairs);
  std::vector<std::array<double, 3>> positions(2 * kPairs);
  std::vector<Eigen::Vector3d> measurements(kPairs);
  double cross = 0.0, measurement_squared = 0.0;
  for (int k = 0; k < kPairs; ++k) {
    Eigen::Vector3d model_delta(direction(generator), direction(generator), direction(generator));
    model_delta *= 0.2 / model_delta.norm();
    const Eigen::Vector3d metric_delta = kTrueScale * model_delta;
    std::copy(identity.data(), identity.data() + 4, orientations[2 * k].begin());
    std::copy(identity.data(), identity.data() + 4, orientations[2 * k + 1].begin());
    positions[2 * k] = {0.0, 0.0, 0.0};
    positions[2 * k + 1] = {metric_delta.x(), metric_delta.y(), metric_delta.z()};
    measurements[k] = model_delta + Eigen::Vector3d(noise(generator), noise(generator), noise(generator));
    cross += metric_delta.dot(measurements[k]);
    measurement_squared += measurements[k].squaredNorm();
  }
  const auto solve = [&]() {
    double scale = 1.0;
    ceres::Problem problem;
    for (int k = 0; k < kPairs; ++k) {
      auto *factor = new ov_msckf::Factor_ModelRelativeTranslation(
          measurements[k], Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 1.0 / (kSigma * kSigma));
      problem.AddResidualBlock(factor, nullptr, orientations[2 * k].data(), positions[2 * k].data(),
                               orientations[2 * k + 1].data(), positions[2 * k + 1].data(), &scale);
      for (double *block : {orientations[2 * k].data(), positions[2 * k].data(), orientations[2 * k + 1].data(),
                            positions[2 * k + 1].data()})
        problem.SetParameterBlockConstant(block);
    }
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    EXPECT_TRUE(summary.IsSolutionUsable());
    return scale;
  };
  // The metric least-squares scale; expected attenuation |d|^2 / (|d|^2 + 3 sigma^2) = 0.04 / 0.0448, about 0.89.
  EXPECT_LT(cross / measurement_squared, 0.93 * kTrueScale);
  EXPECT_NEAR(solve(), kTrueScale, 0.01 * kTrueScale);
}

TEST(ModelRelativeTranslation, IsInvariantToGlobalGaugeAndConsistentModelDelta) {
  Inputs inputs;
  const Eigen::Matrix3d Mi = ov_core::exp_so3(Eigen::Vector3d(0.4, -0.2, 0.1));
  const Eigen::Vector3d mi(1.0, 0.2, -0.3), mj(1.2, 0.1, 0.4);
  const Eigen::Vector3d measurement = Mi.transpose() * (mj - mi);
  const Eigen::Matrix3d D = ov_core::exp_so3(Eigen::Vector3d(-0.5, 0.3, 0.7));
  const Eigen::Vector3d d(8.0, -5.0, 2.0);
  EXPECT_TRUE(((D * Mi).transpose() * ((D * mj + d) - (D * mi + d))).isApprox(measurement, 1e-12));
  ov_msckf::Factor_ModelRelativeTranslation factor(measurement, E, lever, 1.0);
  const Eigen::Vector3d before = evaluate(factor, inputs);
  const Eigen::Matrix3d Q = ov_core::exp_so3(Eigen::Vector3d(0.2, -0.1, 0.8));
  inputs.qi = ov_core::rot_2_quat(ov_core::quat_2_Rot(inputs.qi) * Q.transpose());
  inputs.qj = ov_core::rot_2_quat(ov_core::quat_2_Rot(inputs.qj) * Q.transpose());
  inputs.pi = Q * inputs.pi + d;
  inputs.pj = Q * inputs.pj + d;
  EXPECT_TRUE(evaluate(factor, inputs).isApprox(before, 1e-12));
}

TEST(ModelRelativeTranslation, SquareRootMarginalizationPreservesGaugeNullspaceAtLinearization) {
  std::array<Eigen::Vector4d, 4> q;
  std::array<Eigen::Vector3d, 4> p;
  double scale = 1.7;
  ov_msckf::MarginInfo info;
  for (int i = 0; i < 4; ++i) {
    q[i] = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.1 * i, -0.2, 0.3)));
    p[i] = Eigen::Vector3d(0.3 * i, 0.2 * i * i, 0.1 * (i % 2));
    info.setBlockType(q[i].data(), ov_msckf::MargType::QUAT);
    info.setBlockType(p[i].data(), ov_msckf::MargType::VEC3);
  }
  info.setBlockType(&scale, ov_msckf::MargType::VEC1);
  for (int j = 1; j < 4; ++j) {
    Inputs inputs;
    inputs.qi = q[0]; inputs.pi = p[0]; inputs.qj = q[j]; inputs.pj = p[j]; inputs.scale = scale;
    ov_msckf::Factor_ModelRelativeTranslation geometry(Eigen::Vector3d::Zero(), E, lever, 1.0);
    auto *factor = new ov_msckf::Factor_ModelRelativeTranslation(evaluate(geometry, inputs), E, lever, 1.0);
    info.addResidualBlockInfo(new ov_msckf::ResidualBlockInfo(
        factor, nullptr, {q[0].data(), p[0].data(), q[j].data(), p[j].data(), &scale}, {0, 1}));
  }
  ASSERT_TRUE(info.preMarginalize());
  ASSERT_TRUE(info.marginalize());
  EXPECT_EQ(info.m, 6);
  std::vector<double *> blocks;
  std::unique_ptr<ceres::CostFunction> prior(info.makePriorFactor({}, blocks));
  ASSERT_NE(prior, nullptr);
  std::vector<ov_msckf::RowMajorXd> jacobians;
  std::vector<double *> buffers;
  for (int size : prior->parameter_block_sizes()) {
    jacobians.emplace_back(prior->num_residuals(), size);
    buffers.push_back(jacobians.back().data());
  }
  Eigen::VectorXd residual(prior->num_residuals());
  ASSERT_TRUE(prior->Evaluate(blocks.data(), residual.data(), buffers.data()));
  Eigen::MatrixXd gauge = Eigen::MatrixXd::Zero(prior->num_residuals(), 6);
  double jacobian_norm = 0.0;
  for (size_t block = 0; block < blocks.size(); ++block) {
    jacobian_norm += jacobians[block].squaredNorm();
    for (int i = 1; i < 4; ++i) {
      if (blocks[block] == q[i].data())
        gauge.leftCols<3>() += jacobians[block].leftCols<3>() * ov_core::quat_2_Rot(q[i]);
      if (blocks[block] == p[i].data()) {
        gauge.leftCols<3>() -= jacobians[block] * ov_core::skew_x(p[i]);
        gauge.rightCols<3>() += jacobians[block];
      }
    }
  }
  EXPECT_GT(jacobian_norm, 1e-4);
  EXPECT_LT(gauge.norm(), 1e-7);
}

TEST(RelativeTranslationBuffer, PairsAdjacentAcceptedRawPosesInFirstCamera) {
  ov_msckf::StreamRelativeTranslationBuffer buffer;
  buffer.reset(7);
  const auto active = [](double) { return true; };
  std::string reason;
  ASSERT_TRUE(buffer.add(1.0, 7, E, Eigen::Vector3d::Zero(), 2.0, active, &reason));
  EXPECT_EQ(reason, "seed");
  ASSERT_TRUE(buffer.add(1.2, 7, Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.1, 0.2, 0.3), 2.0, active, &reason));
  EXPECT_EQ(reason, "paired");
  ASSERT_EQ(buffer.observations().size(), 1u);
  EXPECT_TRUE(buffer.observations().front().delta_model_Ci.isApprox(E * Eigen::Vector3d(0.1, 0.2, 0.3)));
  EXPECT_DOUBLE_EQ(buffer.observations().front().first_timestamp, 1.0);
  EXPECT_DOUBLE_EQ(buffer.observations().front().second_timestamp, 1.2);
}

TEST(RelativeTranslationBuffer, RejectsWrongSessionDuplicatesInactiveAndInvalidPoses) {
  ov_msckf::StreamRelativeTranslationBuffer buffer;
  buffer.reset(7);
  const auto active = [](double t) { return t <= 2.0; };
  const Eigen::Vector3d p = Eigen::Vector3d::Zero();
  ASSERT_TRUE(buffer.add(1.0, 7, E, p, 2.0, active));
  EXPECT_FALSE(buffer.add(1.2, 8, E, p, 2.0, active));
  EXPECT_FALSE(buffer.add(1.0, 7, E, p, 2.0, active));
  EXPECT_FALSE(buffer.add(0.9, 7, E, p, 2.0, active));
  EXPECT_FALSE(buffer.add(3.0, 7, E, p, 2.0, active));
  EXPECT_FALSE(buffer.add(1.2, 7, 2.0 * E, p, 2.0, active));
  EXPECT_FALSE(buffer.add(1.2, 7, E, p, std::numeric_limits<double>::quiet_NaN(), active));
  EXPECT_TRUE(buffer.observations().empty());
}

TEST(RelativeTranslationBuffer, GatesBaselineAndTimeWithoutBridgingRejectedIntervals) {
  ov_msckf::StreamRelativeTranslationBuffer buffer;
  buffer.reset(1);
  const auto active = [](double) { return true; };
  const auto add = [&](double t, double x, std::string *reason) {
    return buffer.add(t, 1, Eigen::Matrix3d::Identity(), Eigen::Vector3d(x, 0.0, 0.0), 2.0, active, reason);
  };
  std::string reason;
  ASSERT_TRUE(add(1.0, 0.0, &reason));
  ASSERT_TRUE(add(1.2, 0.02, &reason));
  EXPECT_EQ(reason, "low_displacement");
  ASSERT_TRUE(add(1.4, 0.04, &reason));
  EXPECT_EQ(reason, "low_displacement");
  ASSERT_TRUE(add(3.0, 1.0, &reason));
  EXPECT_EQ(reason, "pair_interval");
  EXPECT_TRUE(buffer.observations().empty());
  ASSERT_TRUE(add(3.2, 1.1, &reason));
  ASSERT_EQ(buffer.observations().size(), 1u);
  EXPECT_DOUBLE_EQ(buffer.observations().front().first_timestamp, 3.0);
}

TEST(RelativeTranslationBuffer, RetirementAndResetNeverCreateReplacementEdges) {
  ov_msckf::StreamRelativeTranslationBuffer buffer;
  buffer.reset(1);
  const auto active = [](double) { return true; };
  for (int i = 1; i <= 3; ++i)
    ASSERT_TRUE(buffer.add(i, 1, E, Eigen::Vector3d(i, 0.0, 0.0), 1.0, active));
  ASSERT_EQ(buffer.observations().size(), 2u);
  buffer.retire(2.0);
  EXPECT_TRUE(buffer.observations().empty());
  buffer.retire(3.0);
  EXPECT_FALSE(buffer.add(3.0, 1, E, Eigen::Vector3d::Zero(), 1.0, active));
  ASSERT_TRUE(buffer.add(4.0, 1, E, Eigen::Vector3d(4.0, 0.0, 0.0), 1.0, active));
  EXPECT_TRUE(buffer.observations().empty());
  buffer.reset(2);
  EXPECT_TRUE(buffer.empty());
  EXPECT_FALSE(buffer.add(1.0, 1, E, Eigen::Vector3d::Zero(), 1.0, active));
  EXPECT_TRUE(buffer.add(1.0, 2, E, Eigen::Vector3d::Zero(), 1.0, active));
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
