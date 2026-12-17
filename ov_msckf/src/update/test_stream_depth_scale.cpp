#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <gtest/gtest.h>

#include "update/Factor_DepthScaleLog.h"
#include "update/Factor_ScaleDynamics.h"
#include "update/StreamDepthScale.h"
#include "utils/quat_ops.h"

namespace {

using ov_msckf::DepthScaleOptions;
using ov_msckf::Factor_DepthScaleLogAnchoredInverseDepth;
using ov_msckf::Factor_DepthScaleLogHost;
using ov_msckf::Factor_DepthScaleLogLink;
using ov_msckf::Factor_DepthScaleLogSmoothness;
using ov_msckf::Factor_LogScaleRandomWalk;
using ov_msckf::ScaleFilterStep;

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

Eigen::Vector4d quaternion_of(double angle, const Eigen::Vector3d &axis) {
  return ov_core::rot_2_quat(Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix());
}

/// A landmark 2.4 m in front of frame k, seen from a host frame 0.6 m to the side, with non-trivial extrinsics.
struct Scene {
  Eigen::Vector4d host_q = quaternion_of(0.18, Eigen::Vector3d(0.4, -0.2, 0.6));
  Eigen::Vector3d host_p = Eigen::Vector3d(-0.6, 0.3, 0.2);
  Eigen::Vector4d frame_q = quaternion_of(-0.13, Eigen::Vector3d(0.1, 0.8, 0.3));
  Eigen::Vector3d frame_p = Eigen::Vector3d(0.1, -0.2, 0.4);
  Eigen::Vector4d q_ItoC = quaternion_of(0.06, Eigen::Vector3d(0.2, 0.7, -0.3));
  Eigen::Vector3d p_IinC = Eigen::Vector3d(0.03, -0.02, 0.08);
  Eigen::Vector3d host_bearing = Eigen::Vector3d(0.12, -0.07, 1.0);
  double inverse_depth = 0.37;
  double log_scale = std::log(1.3);
  double model_depth = 1.9;
  double weight = 100.0;

  Eigen::Vector3d point_global() const {
    return host_p + ov_core::quat_2_Rot(host_q).transpose() * ov_core::quat_2_Rot(q_ItoC).transpose() *
                        (host_bearing / inverse_depth - p_IinC);
  }
  double frame_depth() const {
    const Eigen::Vector3d p = ov_core::quat_2_Rot(q_ItoC) * (ov_core::quat_2_Rot(frame_q) * (point_global() - frame_p)) + p_IinC;
    return p.z();
  }
};

double evaluate_anchored(const Factor_DepthScaleLogAnchoredInverseDepth &factor, const Scene &scene) {
  const double *parameters[] = {scene.host_q.data(),  scene.host_p.data(), &scene.inverse_depth, &scene.log_scale,
                                scene.frame_q.data(), scene.frame_p.data(), scene.q_ItoC.data(),  scene.p_IinC.data()};
  double residual = 0.0;
  EXPECT_TRUE(factor.Evaluate(parameters, &residual, nullptr));
  return residual;
}

TEST(StreamDepthScale, AnchoredResidualIsLogDepthRatioAndJacobiansMatchNumerics) {
  const Scene scene;
  const Factor_DepthScaleLogAnchoredInverseDepth factor(scene.model_depth, scene.weight, scene.host_bearing, scene.q_ItoC,
                                                        scene.p_IinC);
  const double expected = std::sqrt(scene.weight) * (std::log(scene.frame_depth()) - scene.log_scale - std::log(scene.model_depth));
  EXPECT_NEAR(evaluate_anchored(factor, scene), expected, 1e-12);

  const double *parameters[] = {scene.host_q.data(),  scene.host_p.data(),  &scene.inverse_depth, &scene.log_scale,
                                scene.frame_q.data(), scene.frame_p.data(), scene.q_ItoC.data(),  scene.p_IinC.data()};
  std::array<double, 4> J_host_q, J_frame_q, J_qc;
  std::array<double, 3> J_host_p, J_frame_p, J_pc;
  double J_rho = 0.0, J_log_scale = 0.0, residual = 0.0;
  double *jacobians[] = {J_host_q.data(),  J_host_p.data(), &J_rho,      &J_log_scale,
                         J_frame_q.data(), J_frame_p.data(), J_qc.data(), J_pc.data()};
  ASSERT_TRUE(factor.Evaluate(parameters, &residual, jacobians));
  EXPECT_NEAR(J_log_scale, -std::sqrt(scene.weight), 1e-12);

  constexpr double epsilon = 1e-7, tolerance = 1e-5;
  Scene plus = scene, minus = scene;
  plus.inverse_depth += epsilon;
  minus.inverse_depth -= epsilon;
  EXPECT_NEAR((evaluate_anchored(factor, plus) - evaluate_anchored(factor, minus)) / (2 * epsilon), J_rho, tolerance);
  for (int index = 0; index < 3; ++index) {
    Eigen::Vector3d delta = Eigen::Vector3d::Zero();
    delta(index) = epsilon;
    plus = scene;
    minus = scene;
    plus.host_q = perturb_quaternion(scene.host_q, delta);
    minus.host_q = perturb_quaternion(scene.host_q, -delta);
    EXPECT_NEAR((evaluate_anchored(factor, plus) - evaluate_anchored(factor, minus)) / (2 * epsilon), J_host_q[index], tolerance);
    plus = scene;
    minus = scene;
    plus.host_p(index) += epsilon;
    minus.host_p(index) -= epsilon;
    EXPECT_NEAR((evaluate_anchored(factor, plus) - evaluate_anchored(factor, minus)) / (2 * epsilon), J_host_p[index], tolerance);
    plus = scene;
    minus = scene;
    plus.frame_q = perturb_quaternion(scene.frame_q, delta);
    minus.frame_q = perturb_quaternion(scene.frame_q, -delta);
    EXPECT_NEAR((evaluate_anchored(factor, plus) - evaluate_anchored(factor, minus)) / (2 * epsilon), J_frame_q[index], tolerance);
    plus = scene;
    minus = scene;
    plus.frame_p(index) += epsilon;
    minus.frame_p(index) -= epsilon;
    EXPECT_NEAR((evaluate_anchored(factor, plus) - evaluate_anchored(factor, minus)) / (2 * epsilon), J_frame_p[index], tolerance);
    // The frame extrinsics are shared with the host in this scene, so perturb the frame copy only through the
    // factor's parameter (the host copy is fixed in the constructor).
    plus = scene;
    minus = scene;
    plus.p_IinC(index) += epsilon;
    minus.p_IinC(index) -= epsilon;
    const Factor_DepthScaleLogAnchoredInverseDepth fixed_host(scene.model_depth, scene.weight, scene.host_bearing,
                                                              scene.q_ItoC, scene.p_IinC);
    EXPECT_NEAR((evaluate_anchored(fixed_host, plus) - evaluate_anchored(fixed_host, minus)) / (2 * epsilon), J_pc[index],
                tolerance);
    plus = scene;
    minus = scene;
    plus.q_ItoC = perturb_quaternion(scene.q_ItoC, delta);
    minus.q_ItoC = perturb_quaternion(scene.q_ItoC, -delta);
    EXPECT_NEAR((evaluate_anchored(fixed_host, plus) - evaluate_anchored(fixed_host, minus)) / (2 * epsilon), J_qc[index],
                tolerance);
  }
}

TEST(StreamDepthScale, HostFactorEqualsAnchoredFactorInTheHostFrame) {
  Scene scene;
  scene.frame_q = scene.host_q;
  scene.frame_p = scene.host_p;
  const Factor_DepthScaleLogAnchoredInverseDepth anchored(scene.model_depth, scene.weight, scene.host_bearing, scene.q_ItoC,
                                                          scene.p_IinC);
  const Factor_DepthScaleLogHost host(scene.model_depth, scene.weight, scene.host_bearing.z());
  const double *parameters[] = {&scene.inverse_depth, &scene.log_scale};
  double residual = 0.0, J_rho = 0.0, J_log_scale = 0.0;
  double *jacobians[] = {&J_rho, &J_log_scale};
  ASSERT_TRUE(host.Evaluate(parameters, &residual, jacobians));
  EXPECT_NEAR(residual, evaluate_anchored(anchored, scene), 1e-12);
  EXPECT_NEAR(J_rho, -std::sqrt(scene.weight) / scene.inverse_depth, 1e-12);
  EXPECT_NEAR(J_log_scale, -std::sqrt(scene.weight), 1e-12);
  Scene plus = scene, minus = scene;
  plus.inverse_depth += 1e-7;
  minus.inverse_depth -= 1e-7;
  EXPECT_NEAR((evaluate_anchored(anchored, plus) - evaluate_anchored(anchored, minus)) / 2e-7, J_rho, 1e-5);
}

TEST(StreamDepthScale, SmoothnessResidualIsTheLogScaleDifference) {
  double residual = 0.0;
  const Factor_DepthScaleLogSmoothness smoothness(9.0);
  const double previous = 0.2, current = 0.5;
  const double *pair[] = {&previous, &current};
  double J_previous = 0.0, J_current = 0.0;
  double *pair_jacobians[] = {&J_previous, &J_current};
  ASSERT_TRUE(smoothness.Evaluate(pair, &residual, pair_jacobians));
  EXPECT_NEAR(residual, 3.0 * 0.3, 1e-12);
  EXPECT_NEAR(J_previous, -3.0, 1e-12);
  EXPECT_NEAR(J_current, 3.0, 1e-12);
}

TEST(StreamDepthScale, OptionsValidation) {
  DepthScaleOptions options;
  std::string diagnostic;
  EXPECT_TRUE(options.valid(&diagnostic)) << diagnostic;
  options.weight = 0.0;
  EXPECT_FALSE(options.valid(&diagnostic));
  options = DepthScaleOptions();
  options.depth_max_m = options.depth_min_m;
  EXPECT_FALSE(options.valid(&diagnostic));
  options = DepthScaleOptions();
  options.min_landmarks = 0;
  EXPECT_FALSE(options.valid(&diagnostic));
  options = DepthScaleOptions();
  options.link_sigma = -0.05;
  EXPECT_FALSE(options.valid(&diagnostic));
  options = DepthScaleOptions();
  options.link_sigma = 0.05;
  EXPECT_TRUE(options.valid(&diagnostic)) << diagnostic;
}

TEST(StreamDepthScale, ScaleDynamicsResidualsAreLogDifferencesAndJacobiansMatchNumerics) {
  {
    const double block = 1.7;
    const double scale = block;
    const double previous_scale = 1.55, sigma = 0.02, offset = -0.03, weight = 400.0, log_depth_scale = 0.61;
    const double step = 1e-6;

    const Factor_LogScaleRandomWalk walk(previous_scale, sigma);
    auto walk_residual = [&](double value) {
      const double *parameters[1] = {&value};
      double residual = 0.0;
      EXPECT_TRUE(walk.Evaluate(parameters, &residual, nullptr));
      return residual;
    };
    double walk_jacobian = 0.0;
    double *walk_jacobians[1] = {&walk_jacobian};
    const double *walk_parameters[1] = {&block};
    double residual = 0.0;
    ASSERT_TRUE(walk.Evaluate(walk_parameters, &residual, walk_jacobians));
    EXPECT_NEAR(residual, (std::log(scale) - std::log(previous_scale)) / sigma, 1e-12);
    EXPECT_NEAR(walk_jacobian, (walk_residual(block + step) - walk_residual(block - step)) / (2.0 * step), 1e-5);

    const Factor_DepthScaleLogLink link(offset, weight);
    auto link_residual = [&](double depth_block, double scale_block) {
      const double *parameters[2] = {&depth_block, &scale_block};
      double value = 0.0;
      EXPECT_TRUE(link.Evaluate(parameters, &value, nullptr));
      return value;
    };
    double link_jacobian_depth = 0.0, link_jacobian_scale = 0.0;
    double *link_jacobians[2] = {&link_jacobian_depth, &link_jacobian_scale};
    const double *link_parameters[2] = {&log_depth_scale, &block};
    ASSERT_TRUE(link.Evaluate(link_parameters, &residual, link_jacobians));
    EXPECT_NEAR(residual, std::sqrt(weight) * (log_depth_scale - std::log(scale) - offset), 1e-12);
    EXPECT_NEAR(link_jacobian_depth,
                (link_residual(log_depth_scale + step, block) - link_residual(log_depth_scale - step, block)) / (2.0 * step), 1e-6);
    EXPECT_NEAR(link_jacobian_scale,
                (link_residual(log_depth_scale, block + step) - link_residual(log_depth_scale, block - step)) / (2.0 * step), 1e-5);
  }
  const Factor_LogScaleRandomWalk walk(1.0, 0.02);
  const double non_positive = 0.0;
  const double *parameters[1] = {&non_positive};
  double residual = 0.0;
  EXPECT_FALSE(walk.Evaluate(parameters, &residual, nullptr));
}

/// A fixed log-ratio observation of one Depth scale state, sqrt(w) (c - l_k): the landmark depths held fixed.
class FixedLogRatioObservation final : public ceres::SizedCostFunction<1, 1> {
public:
  FixedLogRatioObservation(double log_ratio, double weight) : log_ratio_(log_ratio), sqrt_weight_(std::sqrt(weight)) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    residuals[0] = sqrt_weight_ * (log_ratio_ - parameters[0][0]);
    if (jacobians != nullptr && jacobians[0])
      jacobians[0][0] = -sqrt_weight_;
    return std::isfinite(residuals[0]);
  }

private:
  double log_ratio_;
  double sqrt_weight_;
};

/// One window: the pose scale with its random walk, N Depth scale states that all observe the same log ratio, and
/// the link. In log scale the problem is linear, so the solution is the closed-form fusion of the walk's centre with
/// the observation seen through the link.
TEST(StreamDepthScale, LinkSharesOneGapInformationOverTheWindowAndItsLimitIsOneSharedScale) {
  struct Case {
    double link_sigma;
    double link_offset;
  };
  for (const Case &test : {Case{0.05, -0.03}, Case{1e-4, 0.0}}) {
    constexpr int frames = 5;
    const double previous_scale = 1.5, walk_sigma = 0.04;
    const double observed_log_ratio = std::log(1.4), observation_weight = 2500.0; // sigma 0.02 per frame
    double scale = previous_scale;
    std::array<double, frames> log_depth_scales;
    log_depth_scales.fill(observed_log_ratio);

    ceres::Problem problem;
    problem.AddResidualBlock(new Factor_LogScaleRandomWalk(previous_scale, walk_sigma), nullptr, &scale);
    const double link_weight = 1.0 / (frames * test.link_sigma * test.link_sigma);
    for (double &log_depth_scale : log_depth_scales) {
      problem.AddResidualBlock(new FixedLogRatioObservation(observed_log_ratio, observation_weight), nullptr,
                               &log_depth_scale);
      problem.AddResidualBlock(new Factor_DepthScaleLogLink(test.link_offset, link_weight), nullptr, &log_depth_scale,
                               &scale);
    }
    ceres::Solver::Options options;
    options.function_tolerance = 1e-14;
    options.gradient_tolerance = 1e-14;
    options.parameter_tolerance = 1e-14;
    options.max_num_iterations = 100;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    ASSERT_TRUE(summary.IsSolutionUsable()) << summary.BriefReport();

    // All frames are equal by symmetry: one state l with information N w_o, linked to x = log s with 1 / sigma^2.
    const double observation_variance = 1.0 / (frames * observation_weight);
    const double through_link_variance = observation_variance + test.link_sigma * test.link_sigma;
    const double walk_information = 1.0 / (walk_sigma * walk_sigma);
    const double expected_log_scale =
        (walk_information * std::log(previous_scale) + (observed_log_ratio - test.link_offset) / through_link_variance) /
        (walk_information + 1.0 / through_link_variance);
    const double link_information = 1.0 / (test.link_sigma * test.link_sigma);
    const double expected_log_depth_scale =
        (observed_log_ratio / observation_variance + link_information * (expected_log_scale + test.link_offset)) /
        (1.0 / observation_variance + link_information);
    EXPECT_NEAR(std::log(scale), expected_log_scale, 1e-7);
    for (const double log_depth_scale : log_depth_scales)
      EXPECT_NEAR(log_depth_scale, expected_log_depth_scale, 1e-7);
    if (test.link_sigma < 1e-3) {
      EXPECT_NEAR(log_depth_scales.front(), std::log(scale), 1e-5) << "a tight link with no offset is one shared scale";
    }
  }
}

TEST(StreamDepthScale, ScaleFilterStepStartsWideAndSettlesAtAPlainWalk) {
  // sigma_0 0.5, walk 0.005 per sqrt(s), solves 0.2 s apart in a 2 s window that is credited with 3 % on the log scale.
  const double initial_sigma = 0.5, walk_sigma = 0.005, measurement_sigma = 0.03, elapsed = 0.2, window_span = 2.0;
  const ScaleFilterStep first(initial_sigma * initial_sigma, walk_sigma, elapsed, window_span);
  EXPECT_TRUE(first.active());
  EXPECT_FALSE(ScaleFilterStep().active());
  EXPECT_NEAR(first.predicted_variance, 0.25 + 25e-6 * 0.2, 1e-15);
  EXPECT_NEAR(first.solve_count, 10.0, 1e-12);
  EXPECT_NEAR(first.prior_sigma(), std::sqrt(first.predicted_variance / 10.0), 1e-15);
  EXPECT_NEAR(first.prior_sigma(), 0.158, 1e-3) << "the first solve after initialization moves the scale almost freely";
  EXPECT_NEAR(first.updated_variance(measurement_sigma), 1.0 / (1.0 / first.predicted_variance + 1.0 / (10.0 * 9e-4)), 1e-15);
  // A long gap between solves leaves at least one solve per factor.
  EXPECT_DOUBLE_EQ(ScaleFilterStep(0.01, walk_sigma, 5.0, window_span).solve_count, 1.0);

  // The prior of solve k + 1 is about sigma_m / sqrt(k) wide while the walk is negligible ...
  double variance = initial_sigma * initial_sigma;
  for (int solve = 1; solve <= 2000; ++solve) {
    variance = ScaleFilterStep(variance, walk_sigma, elapsed, window_span).updated_variance(measurement_sigma);
    if (solve <= 4) {
      EXPECT_NEAR(ScaleFilterStep(variance, walk_sigma, elapsed, window_span).prior_sigma(), measurement_sigma / std::sqrt(solve),
                  0.03 * measurement_sigma)
          << "solve " << solve;
    }
  }
  // ... and settles at the steady state of P = 1 / (1 / (P + d) + 1 / (N sigma_m^2)), d = q^2 dt.
  const double drift = walk_sigma * walk_sigma * elapsed, per_solve = 1.0 / (10.0 * measurement_sigma * measurement_sigma);
  EXPECT_NEAR(variance, 0.5 * (-drift + std::sqrt(drift * drift + 4.0 * drift / per_solve)), 1e-12);
  EXPECT_NEAR(ScaleFilterStep(variance, walk_sigma, elapsed, window_span).prior_sigma(), 0.0046, 1e-4)
      << "about sqrt(q sigma_m sqrt(T) / N); a plain walk of 0.01 per sqrt(s) gives 0.0045";
}

/// A sliding window of N unary measurements of the log scale that together hold the credited information
/// 1 / sigma_m^2. The solve sees every measurement and the prior N times as strong, so it must move the log scale
/// towards the window's mean by the gain of the filter.
TEST(StreamDepthScale, ScaleFilterGainIsTheGainOfTheSolveOverAWindowThatHoldsTheCreditedInformation) {
  constexpr int window_size = 10;
  const double initial_sigma = 0.5, walk_sigma = 0.004, elapsed = 0.2, window_span = window_size * elapsed;
  const double measurement_sigma = 0.03, per_measurement_sigma = measurement_sigma * std::sqrt(window_size);
  double variance = initial_sigma * initial_sigma, scale = 0.6;
  for (int solve = 0; solve < 40; ++solve) {
    const ScaleFilterStep step(variance, walk_sigma, elapsed, window_span);
    const double log_previous = std::log(scale);
    double log_mean = 0.0;
    ceres::Problem problem;
    problem.AddResidualBlock(new Factor_LogScaleRandomWalk(scale, step.prior_sigma()), nullptr, &scale);
    for (int measurement = 0; measurement < window_size; ++measurement) {
      const double measured = 1.3 + 0.01 * (solve + measurement);
      log_mean += std::log(measured) / window_size;
      problem.AddResidualBlock(new Factor_LogScaleRandomWalk(measured, per_measurement_sigma), nullptr, &scale);
    }
    ceres::Solver::Options options;
    options.function_tolerance = 1e-14;
    options.gradient_tolerance = 1e-14;
    options.parameter_tolerance = 1e-14;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    ASSERT_TRUE(summary.IsSolutionUsable()) << summary.BriefReport();

    variance = step.updated_variance(measurement_sigma);
    const double gain = 1.0 - variance / step.predicted_variance;
    EXPECT_NEAR(std::log(scale) - log_previous, gain * (log_mean - log_previous), 1e-7) << "solve " << solve;
    if (solve == 0) {
      EXPECT_NEAR(gain, 0.965, 1e-3);
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
