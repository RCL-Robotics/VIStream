#ifndef OV_MSCKF_FACTOR_MODEL_RELATIVE_TRANSLATION_H
#define OV_MSCKF_FACTOR_MODEL_RELATIVE_TRANSLATION_H

#include <ceres/ceres.h>

#include "utils/quat_ops.h"

namespace ov_msckf {

/// Camera-local displacement d_Ci = R_GtoCi * (p_Cj_in_G - p_Ci_in_G) against the model's
/// delta_model_Ci = R_C0toCi * (p_Cj_in_C0 - p_Ci_in_C0), in raw model units. Residual d_Ci / s - delta_model_Ci,
/// in model units: the model prediction carries the noise, so its metric error scales with s. A fixed metric sigma
/// on d_Ci - s * delta_model_Ci would let a smaller s shrink the penalty and bias the scale low.
/// Blocks: q_GtoIi (4), p_Ii_in_G (3), q_GtoIj (4), p_Ij_in_G (3), shared scale (1).
/// Fixed cam0 extrinsics include the camera/IMU lever arm. No nominal anchor or Sim3 Delta is involved.
class Factor_ModelRelativeTranslation final : public ceres::SizedCostFunction<3, 4, 3, 4, 3, 1> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /// information_weight is in model-unit^-2.
  Factor_ModelRelativeTranslation(const Eigen::Vector3d &delta_model_Ci, const Eigen::Matrix3d &R_ItoC,
                                  const Eigen::Vector3d &p_IinC, double information_weight)
      : delta_model_Ci_(delta_model_Ci), R_ItoC_(R_ItoC), p_IinC_(p_IinC),
        sqrt_weight_(std::sqrt(information_weight)) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    const Eigen::Matrix3d R_i = ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(parameters[0]));
    const Eigen::Map<const Eigen::Vector3d> p_i(parameters[1]);
    const Eigen::Matrix3d R_j = ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(parameters[2]));
    const Eigen::Map<const Eigen::Vector3d> p_j(parameters[3]);
    const double scale = parameters[4][0];
    const Eigen::Vector3d lever_imu = R_ItoC_.transpose() * p_IinC_;
    const Eigen::Vector3d displacement_imu = R_i * (p_j - p_i - R_j.transpose() * lever_imu);
    const Eigen::Vector3d displacement_camera = R_ItoC_ * displacement_imu + p_IinC_;
    if (!(scale > 0.0))
      return false;
    // Pose blocks enter only through displacement_camera, which the residual divides by s.
    const double pose_weight = sqrt_weight_ / scale;
    Eigen::Map<Eigen::Vector3d> residual(residuals);
    residual = sqrt_weight_ * (displacement_camera / scale - delta_model_Ci_);
    if (!residual.allFinite())
      return false;
    if (jacobians == nullptr)
      return true;

    if (jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> jacobian(jacobians[0]);
      jacobian.setZero();
      jacobian.leftCols<3>() = pose_weight * R_ItoC_ * ov_core::skew_x(displacement_imu);
    }
    if (jacobians[1]) {
      Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jacobian(jacobians[1]);
      jacobian = -pose_weight * R_ItoC_ * R_i;
    }
    if (jacobians[2]) {
      Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>> jacobian(jacobians[2]);
      jacobian.setZero();
      jacobian.leftCols<3>() = pose_weight * R_ItoC_ * R_i * R_j.transpose() * ov_core::skew_x(lever_imu);
    }
    if (jacobians[3]) {
      Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> jacobian(jacobians[3]);
      jacobian = pose_weight * R_ItoC_ * R_i;
    }
    if (jacobians[4]) {
      Eigen::Map<Eigen::Vector3d> jacobian(jacobians[4]);
      jacobian = -sqrt_weight_ / (scale * scale) * displacement_camera;
    }
    return true;
  }

private:
  const Eigen::Vector3d delta_model_Ci_;
  const Eigen::Matrix3d R_ItoC_;
  const Eigen::Vector3d p_IinC_;
  const double sqrt_weight_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FACTOR_MODEL_RELATIVE_TRANSLATION_H
