#include "Factor_MarginalPrior.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "utils/quat_ops.h"

namespace ov_msckf {

namespace {

constexpr double kQuaternionNormTolerance = 1e-6;

int globalSize(const std::string &type) {
  if (type == "quat")
    return 4;
  if (type == "vec1")
    return 1;
  if (type == "vec3")
    return 3;
  if (type == "vec8")
    return 8;
  return 0;
}

int localSize(const std::string &type) {
  if (type == "quat")
    return 3;
  return globalSize(type);
}

} // namespace

bool Factor_MarginalPrior::isValidQuaternion(const Eigen::Vector4d &quaternion) {
  if (!quaternion.allFinite())
    return false;
  const double norm = quaternion.norm();
  return std::isfinite(norm) && std::abs(norm - 1.0) <= kQuaternionNormTolerance;
}

Factor_MarginalPrior::Factor_MarginalPrior(const Eigen::MatrixXd &x_lin, const std::vector<std::string> &x_type,
                                           const Eigen::MatrixXd &prior_information,
                                           const Eigen::VectorXd &prior_gradient)
    : x_lin_(x_lin), x_type_(x_type) {
  if (x_lin_.cols() != 1 || !x_lin_.allFinite() || x_type_.empty())
    return;

  int global_size = 0;
  int local_size = 0;
  for (const std::string &type : x_type_) {
    const int block_global_size = globalSize(type);
    const int block_local_size = localSize(type);
    if (block_global_size == 0 || block_local_size == 0)
      return;
    global_offsets_.push_back(global_size);
    local_offsets_.push_back(local_size);
    global_size += block_global_size;
    local_size += block_local_size;
  }

  if (x_lin_.rows() != global_size || prior_information.rows() != local_size || prior_information.cols() != local_size ||
      prior_gradient.rows() != local_size || !prior_information.allFinite() || !prior_gradient.allFinite())
    return;

  frozen_chart_jacobians_.reserve(x_type_.size());
  for (size_t index = 0; index < x_type_.size(); ++index) {
    const int block_local_size = localSize(x_type_[index]);
    Eigen::MatrixXd chart_jacobian = Eigen::MatrixXd::Identity(block_local_size, block_local_size);
    if (x_type_[index] == "quat") {
      const Eigen::Vector4d quaternion = x_lin_.block<4, 1>(global_offsets_[index], 0);
      if (!isValidQuaternion(quaternion))
        return;
      const Eigen::Matrix3d rotation = ov_core::quat_2_Rot(quaternion);
      if (!rotation.allFinite())
        return;
      chart_jacobian = -rotation.transpose();
    }
    frozen_chart_jacobians_.push_back(std::move(chart_jacobian));
  }

  const Eigen::MatrixXd symmetric_information = 0.5 * (prior_information + prior_information.transpose());
  if (!symmetric_information.allFinite())
    return;
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetric_information);
  if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite() || !solver.eigenvectors().allFinite())
    return;

  const double maximum_eigenvalue = solver.eigenvalues().cwiseAbs().maxCoeff();
  const double roundoff_scale =
      std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(1, local_size)) * maximum_eigenvalue;
  const double negative_tolerance = std::max(1e-10, 10.0 * roundoff_scale);
  if (solver.eigenvalues().minCoeff() < -negative_tolerance)
    return;

  const double eigenvalue_threshold = std::max(1e-8, roundoff_scale);
  const Eigen::VectorXd square_roots =
      (solver.eigenvalues().array() > eigenvalue_threshold).select(solver.eigenvalues().array().sqrt(), 0.0);
  const Eigen::VectorXd inverse_square_roots =
      (solver.eigenvalues().array() > eigenvalue_threshold).select(solver.eigenvalues().array().sqrt().inverse(), 0.0);
  sqrt_information_ = square_roots.asDiagonal() * solver.eigenvectors().transpose();
  constant_ = inverse_square_roots.asDiagonal() * solver.eigenvectors().transpose() * prior_gradient;
  if (!sqrt_information_.allFinite() || !constant_.allFinite())
    return;

  set_num_residuals(local_size);
  for (const std::string &type : x_type_)
    mutable_parameter_block_sizes()->push_back(globalSize(type));
  valid_ = true;
}

bool Factor_MarginalPrior::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const {
  if (!valid_ || parameters == nullptr || residuals == nullptr)
    return false;

  Eigen::VectorXd error = Eigen::VectorXd::Zero(num_residuals());
  for (size_t index = 0; index < x_type_.size(); ++index) {
    if (parameters[index] == nullptr)
      return false;
    const int global_offset = global_offsets_[index];
    const int local_offset = local_offsets_[index];
    const int block_global_size = globalSize(x_type_[index]);
    const int block_local_size = localSize(x_type_[index]);
    const Eigen::Map<const Eigen::VectorXd> value(parameters[index], block_global_size);
    if (!value.allFinite())
      return false;

    if (x_type_[index] == "quat") {
      const Eigen::Vector4d quaternion = value;
      if (!isValidQuaternion(quaternion))
        return false;
      const Eigen::Vector4d linearized_quaternion = x_lin_.block<4, 1>(global_offset, 0);
      const Eigen::Matrix3d current_rotation = ov_core::quat_2_Rot(quaternion);
      const Eigen::Matrix3d linearized_rotation = ov_core::quat_2_Rot(linearized_quaternion);
      error.segment<3>(local_offset) = -ov_core::log_so3(current_rotation.transpose() * linearized_rotation);
    } else {
      error.segment(local_offset, block_local_size) = value - x_lin_.block(global_offset, 0, block_global_size, 1);
    }

    if (jacobians != nullptr && jacobians[index] != nullptr) {
      Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobian(
          jacobians[index], num_residuals(), block_global_size);
      jacobian.setZero();
      jacobian.leftCols(block_local_size) =
          sqrt_information_.middleCols(local_offset, block_local_size) * frozen_chart_jacobians_[index];
    }
  }

  const Eigen::VectorXd prior_residual = sqrt_information_ * error + constant_;
  if (!error.allFinite() || !prior_residual.allFinite())
    return false;
  Eigen::Map<Eigen::VectorXd>(residuals, num_residuals()) = prior_residual;
  return true;
}

} // namespace ov_msckf
