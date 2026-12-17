#ifndef OV_MSCKF_FACTOR_MARGINALPRIOR_H
#define OV_MSCKF_FACTOR_MARGINALPRIOR_H

#include <Eigen/Eigen>
#include <ceres/ceres.h>

#include <string>
#include <vector>

namespace ov_msckf {

class Factor_MarginalPrior final : public ceres::CostFunction {
public:
  Factor_MarginalPrior(const Eigen::MatrixXd &x_lin, const std::vector<std::string> &x_type,
                       const Eigen::MatrixXd &prior_information, const Eigen::VectorXd &prior_gradient);

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override;

  bool isValid() const { return valid_; }
  const Eigen::MatrixXd &linearizationPoint() const { return x_lin_; }
  const Eigen::MatrixXd &sqrtInformation() const { return sqrt_information_; }
  const Eigen::VectorXd &constant() const { return constant_; }

  static bool isValidQuaternion(const Eigen::Vector4d &quaternion);

private:
  Eigen::MatrixXd x_lin_;
  std::vector<std::string> x_type_;
  std::vector<int> global_offsets_;
  std::vector<int> local_offsets_;
  std::vector<Eigen::MatrixXd> frozen_chart_jacobians_;
  Eigen::MatrixXd sqrt_information_;
  Eigen::VectorXd constant_;
  bool valid_ = false;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FACTOR_MARGINALPRIOR_H
