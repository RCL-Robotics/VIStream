#ifndef OV_INIT_FACTOR_SIM3_TRANSLATION_PRIOR_H
#define OV_INIT_FACTOR_SIM3_TRANSLATION_PRIOR_H

#include <ceres/ceres.h>

#include "utils/pointcloud_sim3.h"

namespace ov_init {

/// Prior on the metric displacement s*d_delta, not on the effective C0 -> Ca translation.
/// Blocks: metric scale (1), source-frame d_delta in model units (3).
class Factor_Sim3TranslationPrior final : public ceres::SizedCostFunction<3, 1, 3> {
public:
  explicit Factor_Sim3TranslationPrior(double information_weight) : sqrt_weight_(std::sqrt(information_weight)) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    const double scale = parameters[0][0];
    const Eigen::Map<const Eigen::Vector3d> d_delta(parameters[1]);
    Eigen::Map<Eigen::Vector3d> residual(residuals);
    residual = sqrt_weight_ * scale * d_delta;
    if (jacobians && jacobians[0]) {
      Eigen::Map<Eigen::Vector3d> jacobian(jacobians[0]);
      jacobian = sqrt_weight_ * d_delta;
    }
    if (jacobians && jacobians[1]) {
      Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jacobian(jacobians[1]);
      jacobian = sqrt_weight_ * scale * Eigen::Matrix3d::Identity();
    }
    return residual.allFinite();
  }

private:
  double sqrt_weight_;
};

} // namespace ov_init

#endif // OV_INIT_FACTOR_SIM3_TRANSLATION_PRIOR_H
