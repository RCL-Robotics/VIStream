#ifndef OV_MSCKF_FACTOR_SCALEDYNAMICS_H
#define OV_MSCKF_FACTOR_SCALEDYNAMICS_H

#include <algorithm>
#include <cmath>
#include <limits>

#include <ceres/ceres.h>

namespace ov_msckf {

/**
 * Scale dynamics: the two priors that relate the scales of the model factors to each other and to
 * the previous solve.
 *
 * The pose scale s is the window-shared scale of the Feature-Free and Pose Constraint factors; the Depth scale
 * exp(l_k) of inference frame k is the scale of the camera-form Scale Constraint (Factor_DepthScaleLog.h). Both
 * factors are in log scale, so their information does not depend on the metric size of the scene.
 */

/// Random walk of the log pose scale between consecutive solves: r = (log s - log s_previous) / sigma, with
/// sigma = q sqrt(dt) supplied by the caller. Block: the scale block (1). A non-positive scale is rejected, so the
/// factor also keeps the scale block positive.
class Factor_LogScaleRandomWalk final : public ceres::SizedCostFunction<1, 1> {
public:
  Factor_LogScaleRandomWalk(double previous_scale, double sigma)
      : log_previous_scale_(std::log(previous_scale)), inverse_sigma_(1.0 / sigma) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    const double scale = parameters[0][0];
    if (!(scale > 0.0))
      return false;
    residuals[0] = inverse_sigma_ * (std::log(scale) - log_previous_scale_);
    if (jacobians != nullptr && jacobians[0])
      jacobians[0][0] = inverse_sigma_ / scale;
    return std::isfinite(residuals[0]);
  }

private:
  double log_previous_scale_;
  double inverse_sigma_;
};

/**
 * The pose scale as a filtered state: one step of the filter that carries the variance P of the log pose scale from
 * solve to solve, with the random walk above as its process model.
 *
 *   predict  P^- = P + q^2 dt
 *   prior    r = (log s - log s_previous) / sqrt(P^- / N),   N = window span / dt
 *   update   1 / P = 1 / P^- + 1 / (N sigma_m^2)
 *
 * A factor stays in the window for N solves. Each solve therefore receives the prior N times as strong, so that the
 * prior keeps its weight against factors that are counted N times, and is credited with 1/N of the information
 * 1 / sigma_m^2 that a window holds on the log scale. sigma_m is a constant: the information that the solved window
 * reports for itself is largest where the trajectory scale is wrong, so it is not used. P starts at sigma_0^2
 * whenever the scale is (re)initialized and settles at about q sigma_m sqrt(window span), so the prior is wide after
 * initialization and narrows to a plain random walk.
 */
struct ScaleFilterStep {
  double predicted_variance = std::numeric_limits<double>::quiet_NaN(); ///< P^-; NaN while no step is in progress
  double solve_count = 1.0;                                             ///< N

  ScaleFilterStep() = default;
  ScaleFilterStep(double variance, double walk_sigma, double elapsed, double window_span)
      : predicted_variance(variance + walk_sigma * walk_sigma * elapsed), solve_count(std::max(window_span / elapsed, 1.0)) {}

  bool active() const { return std::isfinite(predicted_variance); }

  /// Standard deviation of the prior on the log scale in this solve.
  double prior_sigma() const { return std::sqrt(predicted_variance / solve_count); }

  /// P after a solve whose window holds the information 1 / measurement_sigma^2 on the log scale.
  double updated_variance(double measurement_sigma) const {
    return 1.0 / (1.0 / predicted_variance + 1.0 / (solve_count * measurement_sigma * measurement_sigma));
  }
};

/// Link between the log Depth scale of one inference frame and the log pose scale:
/// r = sqrt(w) (l_k - log s - offset). Blocks: l_k (1), the scale block (1). A large weight with a zero offset is
/// the one-shared-scale method.
class Factor_DepthScaleLogLink final : public ceres::SizedCostFunction<1, 1, 1> {
public:
  Factor_DepthScaleLogLink(double offset, double weight) : offset_(offset), sqrt_weight_(std::sqrt(weight)) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    const double scale = parameters[1][0];
    if (!(scale > 0.0))
      return false;
    residuals[0] = sqrt_weight_ * (parameters[0][0] - std::log(scale) - offset_);
    if (jacobians != nullptr) {
      if (jacobians[0])
        jacobians[0][0] = sqrt_weight_;
      if (jacobians[1])
        jacobians[1][0] = -sqrt_weight_ / scale;
    }
    return std::isfinite(residuals[0]);
  }

private:
  double offset_;
  double sqrt_weight_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FACTOR_SCALEDYNAMICS_H
