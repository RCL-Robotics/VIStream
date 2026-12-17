#include "Factor_ImageReprojAnchoredInverseDepthTd.h"

#include <cmath>

#include "utils/quat_ops.h"

namespace ov_msckf {

Factor_ImageReprojAnchoredInverseDepthTd::Factor_ImageReprojAnchoredInverseDepthTd(
    const Eigen::Vector2d &uv_meas, double pix_sigma, bool is_fisheye, const Eigen::Vector3d &host_bearing,
    const Eigen::Vector4d &host_q_ItoC, const Eigen::Vector3d &host_p_IinC, const Eigen::Vector3d &host_omega_I,
    const Eigen::Vector3d &target_omega_I, const Eigen::Vector3d &host_v_IinG, const Eigen::Vector3d &target_v_IinG)
    : base_(uv_meas, pix_sigma, is_fisheye, host_bearing, host_q_ItoC, host_p_IinC, false),
      host_omega_I_(host_omega_I), target_omega_I_(target_omega_I), host_v_(host_v_IinG), target_v_(target_v_IinG) {
  set_num_residuals(2);
  for (const int size : {4, 3, 4, 3, 1, 4, 3, 8, 1})
    mutable_parameter_block_sizes()->push_back(size);
}

bool Factor_ImageReprojAnchoredInverseDepthTd::Evaluate(double const *const *parameters, double *residuals,
                                                        double **jacobians) const {
  const double delta = parameters[8][0];
  const Eigen::Vector3d &host_v = host_v_;
  const Eigen::Vector3d &target_v = target_v_;
  if (!std::isfinite(delta) || !host_v.allFinite() || !target_v.allFinite())
    return false;

  // Move both IMU poses to the corrected image time. E maps a local perturbation of R to one of R'.
  const Eigen::Matrix3d host_E = ov_core::exp_so3(-host_omega_I_ * delta);
  const Eigen::Matrix3d target_E = ov_core::exp_so3(-target_omega_I_ * delta);
  const Eigen::Vector4d host_q = ov_core::rot_2_quat(host_E * ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(parameters[0])));
  const Eigen::Vector4d target_q =
      ov_core::rot_2_quat(target_E * ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(parameters[2])));
  const Eigen::Vector3d host_p = Eigen::Map<const Eigen::Vector3d>(parameters[1]) + host_v * delta;
  const Eigen::Vector3d target_p = Eigen::Map<const Eigen::Vector3d>(parameters[3]) + target_v * delta;
  const double *moved[8] = {host_q.data(), host_p.data(), target_q.data(), target_p.data(),
                            parameters[4],  parameters[5],  parameters[6],   parameters[7]};

  if (jacobians == nullptr)
    return base_.Evaluate(moved, residuals, nullptr);

  Eigen::Matrix<double, 2, 4, Eigen::RowMajor> j_host_q, j_target_q;
  Eigen::Matrix<double, 2, 3, Eigen::RowMajor> j_host_p, j_target_p;
  double *base_jacobians[8] = {j_host_q.data(), j_host_p.data(), j_target_q.data(), j_target_p.data(),
                               jacobians[4],     jacobians[5],     jacobians[6],       jacobians[7]};
  if (!base_.Evaluate(moved, residuals, base_jacobians))
    return false;

  if (jacobians[0]) {
    Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[0]);
    jacobian.setZero();
    jacobian.leftCols<3>() = j_host_q.leftCols<3>() * host_E;
  }
  using Jacobian23 = Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>>;
  if (jacobians[1]) {
    Jacobian23 jacobian(jacobians[1]);
    jacobian = j_host_p;
  }
  if (jacobians[2]) {
    Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[2]);
    jacobian.setZero();
    jacobian.leftCols<3>() = j_target_q.leftCols<3>() * target_E;
  }
  if (jacobians[3]) {
    Jacobian23 jacobian(jacobians[3]);
    jacobian = j_target_p;
  }
  if (jacobians[8]) {
    // d(delta) rotates R' by Exp(-omega d(delta)), a local perturbation omega d(delta).
    Eigen::Map<Eigen::Vector2d> jacobian(jacobians[8]);
    jacobian = j_host_q.leftCols<3>() * host_omega_I_ + j_host_p * host_v + j_target_q.leftCols<3>() * target_omega_I_ +
               j_target_p * target_v;
  }
  return true;
}

} // namespace ov_msckf
