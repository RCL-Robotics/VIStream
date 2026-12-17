#include "Factor_ImageReprojAnchoredInverseDepth.h"

#include <cmath>

#include "cam/CamEqui.h"
#include "cam/CamRadtan.h"
#include "utils/quat_ops.h"

namespace ov_msckf {

Factor_ImageReprojAnchoredInverseDepth::Factor_ImageReprojAnchoredInverseDepth(
    const Eigen::Vector2d &uv_meas, double pix_sigma, bool is_fisheye,
    const Eigen::Vector3d &host_bearing, const Eigen::Vector4d &host_q_ItoC,
    const Eigen::Vector3d &host_p_IinC, bool same_pose)
    : uv_meas_(uv_meas), host_bearing_(host_bearing),
      host_R_ItoC_(ov_core::quat_2_Rot(host_q_ItoC)), host_p_IinC_(host_p_IinC),
      is_fisheye_(is_fisheye), same_pose_(same_pose) {
  sqrt_information_ *= 1.0 / pix_sigma;
  set_num_residuals(2);
  if (same_pose_) {
    mutable_parameter_block_sizes()->push_back(1); // inverse depth
    mutable_parameter_block_sizes()->push_back(4); // target q_ItoC
    mutable_parameter_block_sizes()->push_back(3); // target p_IinC
    mutable_parameter_block_sizes()->push_back(8); // target intrinsics
  } else {
    mutable_parameter_block_sizes()->push_back(4); // host q_GtoI
    mutable_parameter_block_sizes()->push_back(3); // host p_IinG
    mutable_parameter_block_sizes()->push_back(4); // target q_GtoI
    mutable_parameter_block_sizes()->push_back(3); // target p_IinG
    mutable_parameter_block_sizes()->push_back(1); // inverse depth
    mutable_parameter_block_sizes()->push_back(4); // target q_ItoC
    mutable_parameter_block_sizes()->push_back(3); // target p_IinC
    mutable_parameter_block_sizes()->push_back(8); // target intrinsics
  }
}

bool Factor_ImageReprojAnchoredInverseDepth::Evaluate(double const *const *parameters,
                                                       double *residuals, double **jacobians) const {
  const int inverse_depth_index = same_pose_ ? 0 : 4;
  const int target_extrinsic_rotation_index = same_pose_ ? 1 : 5;
  const int target_extrinsic_translation_index = same_pose_ ? 2 : 6;
  const int target_intrinsics_index = same_pose_ ? 3 : 7;
  const double inverse_depth = parameters[inverse_depth_index][0];
  if (!std::isfinite(inverse_depth) || std::abs(inverse_depth) < 1e-12)
    return false;

  const Eigen::Map<const Eigen::Vector4d> target_q_ItoC(parameters[target_extrinsic_rotation_index]);
  const Eigen::Map<const Eigen::Vector3d> target_p_IinC(parameters[target_extrinsic_translation_index]);
  const Eigen::Map<const Eigen::Matrix<double, 8, 1>> camera_values(parameters[target_intrinsics_index]);
  const Eigen::Matrix3d target_R_ItoC = ov_core::quat_2_Rot(target_q_ItoC);

  const Eigen::Vector3d host_point_camera = host_bearing_ / inverse_depth;
  const Eigen::Vector3d host_point_imu =
      host_R_ItoC_.transpose() * (host_point_camera - host_p_IinC_);

  Eigen::Vector3d target_point_imu;
  Eigen::Matrix3d host_R_GtoI = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d target_R_GtoI = Eigen::Matrix3d::Identity();
  if (same_pose_) {
    target_point_imu = host_point_imu;
  } else {
    const Eigen::Map<const Eigen::Vector4d> host_q_GtoI(parameters[0]);
    const Eigen::Map<const Eigen::Vector3d> host_p_IinG(parameters[1]);
    const Eigen::Map<const Eigen::Vector4d> target_q_GtoI(parameters[2]);
    const Eigen::Map<const Eigen::Vector3d> target_p_IinG(parameters[3]);
    host_R_GtoI = ov_core::quat_2_Rot(host_q_GtoI);
    target_R_GtoI = ov_core::quat_2_Rot(target_q_GtoI);
    const Eigen::Vector3d point_global =
        host_p_IinG + host_R_GtoI.transpose() * host_point_imu;
    target_point_imu = target_R_GtoI * (point_global - target_p_IinG);
  }
  const Eigen::Vector3d target_point_camera =
      target_R_ItoC * target_point_imu + target_p_IinC;
  if (!target_point_camera.allFinite() || std::abs(target_point_camera.z()) < 1e-12)
    return false;

  const Eigen::Vector2d normalized(target_point_camera.x() / target_point_camera.z(),
                                   target_point_camera.y() / target_point_camera.z());
  Eigen::Vector2d predicted;
  Eigen::MatrixXd distortion_jacobian;
  Eigen::MatrixXd intrinsics_jacobian;
  if (is_fisheye_) {
    ov_core::CamEqui camera(0, 0);
    camera.set_value(camera_values);
    predicted = camera.distort_d(normalized);
    if (jacobians)
      camera.compute_distort_jacobian(normalized, distortion_jacobian, intrinsics_jacobian);
  } else {
    ov_core::CamRadtan camera(0, 0);
    camera.set_value(camera_values);
    predicted = camera.distort_d(normalized);
    if (jacobians)
      camera.compute_distort_jacobian(normalized, distortion_jacobian, intrinsics_jacobian);
  }

  Eigen::Map<Eigen::Vector2d> residual(residuals);
  residual = sqrt_information_ * (predicted - uv_meas_);
  if (jacobians == nullptr)
    return residual.allFinite();

  Eigen::Matrix<double, 2, 3> normalized_jacobian;
  normalized_jacobian << 1.0 / target_point_camera.z(), 0.0,
      -target_point_camera.x() / std::pow(target_point_camera.z(), 2), 0.0,
      1.0 / target_point_camera.z(),
      -target_point_camera.y() / std::pow(target_point_camera.z(), 2);
  const Eigen::Matrix<double, 2, 3> projection_jacobian =
      sqrt_information_ * distortion_jacobian * normalized_jacobian;
  const Eigen::Vector3d host_point_imu_inverse_depth_derivative =
      -(host_R_ItoC_.transpose() * host_bearing_) /
      (inverse_depth * inverse_depth);

  if (same_pose_) {
    if (jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 2, 1>> jacobian(jacobians[0]);
      jacobian = projection_jacobian * target_R_ItoC *
                 host_point_imu_inverse_depth_derivative;
    }
  } else {
    if (jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[0]);
      jacobian.setZero();
      jacobian.leftCols<3>() = -projection_jacobian * target_R_ItoC * target_R_GtoI *
                               host_R_GtoI.transpose() * ov_core::skew_x(host_point_imu);
    }
    if (jacobians[1]) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jacobian(jacobians[1]);
      jacobian = projection_jacobian * target_R_ItoC * target_R_GtoI;
    }
    if (jacobians[2]) {
      Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(jacobians[2]);
      jacobian.setZero();
      jacobian.leftCols<3>() =
          projection_jacobian * target_R_ItoC * ov_core::skew_x(target_point_imu);
    }
    if (jacobians[3]) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jacobian(jacobians[3]);
      jacobian = -projection_jacobian * target_R_ItoC * target_R_GtoI;
    }
    if (jacobians[4]) {
      Eigen::Map<Eigen::Matrix<double, 2, 1>> jacobian(jacobians[4]);
      jacobian = projection_jacobian * target_R_ItoC * target_R_GtoI *
                 host_R_GtoI.transpose() * host_point_imu_inverse_depth_derivative;
    }
  }

  if (jacobians[target_extrinsic_rotation_index]) {
    Eigen::Map<Eigen::Matrix<double, 2, 4, Eigen::RowMajor>> jacobian(
        jacobians[target_extrinsic_rotation_index]);
    jacobian.setZero();
    jacobian.leftCols<3>() =
        projection_jacobian * ov_core::skew_x(target_R_ItoC * target_point_imu);
  }
  if (jacobians[target_extrinsic_translation_index]) {
    Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> jacobian(
        jacobians[target_extrinsic_translation_index]);
    jacobian = projection_jacobian;
  }
  if (jacobians[target_intrinsics_index]) {
    Eigen::Map<Eigen::Matrix<double, 2, 8, Eigen::RowMajor>> jacobian(
        jacobians[target_intrinsics_index]);
    jacobian = sqrt_information_ * intrinsics_jacobian;
  }
  return residual.allFinite();
}

} // namespace ov_msckf
