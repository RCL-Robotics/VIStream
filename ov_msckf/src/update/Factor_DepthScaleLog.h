#ifndef OV_MSCKF_FACTOR_DEPTHSCALELOG_H
#define OV_MSCKF_FACTOR_DEPTHSCALELOG_H

#include <cmath>

#include <Eigen/Eigen>
#include <ceres/ceres.h>

#include "utils/quat_ops.h"

namespace ov_msckf {

/**
 * Depth scale state factors.
 *
 * One log Depth scale l_k = log s_k per model-inference frame k ties the metric depth of a landmark in camera k
 * to the model Depth d at the landmark's pixel in that frame:
 *
 *   r = sqrt(w) * (log z - l_k - log d),   z = e_z^T (R_ItoC R_GtoI_k (X - p_Ik) + p_IinC).
 *
 * Without other constraints, l_k is the least-squares centre of the frame's log depth ratios. The scale is per
 * frame and in that frame's camera, so it equals the Depth scale the display applies. Quaternion blocks follow the
 * other factors: the first three Jacobian columns are the small-angle derivative under State_JPLQuatLocal.
 */

/// Shared geometry: the point in camera k, its depth, and the derivative of the residual with respect to the camera
/// point. Returns false when the point is behind or on the camera plane.
struct DepthScaleFrameGeometry {
  Eigen::Vector3d p_FinI = Eigen::Vector3d::Zero();
  Eigen::Vector3d p_FinC = Eigen::Vector3d::Zero();
  Eigen::Matrix3d R_GtoI = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R_ItoC = Eigen::Matrix3d::Identity();
  Eigen::RowVector3d dr_dp_FinC = Eigen::RowVector3d::Zero(); ///< sqrt(w) / z * e_z^T

  bool compute(const Eigen::Vector3d &point_global, const Eigen::Vector4d &q_GtoI, const Eigen::Vector3d &p_IinG,
               const Eigen::Vector4d &q_ItoC, const Eigen::Vector3d &p_IinC, double sqrt_weight) {
    R_GtoI = ov_core::quat_2_Rot(q_GtoI);
    R_ItoC = ov_core::quat_2_Rot(q_ItoC);
    p_FinI = R_GtoI * (point_global - p_IinG);
    p_FinC = R_ItoC * p_FinI + p_IinC;
    if (!p_FinC.allFinite() || !(p_FinC.z() > 1e-6))
      return false;
    dr_dp_FinC = Eigen::RowVector3d(0.0, 0.0, sqrt_weight / p_FinC.z());
    return true;
  }

  void write_frame_jacobians(double *jacobian_q, double *jacobian_p, double *jacobian_qc, double *jacobian_pc) const {
    if (jacobian_q) {
      Eigen::Map<Eigen::Matrix<double, 1, 4, Eigen::RowMajor>> jacobian(jacobian_q);
      jacobian.setZero();
      jacobian.leftCols<3>() = dr_dp_FinC * R_ItoC * ov_core::skew_x(p_FinI);
    }
    if (jacobian_p) {
      Eigen::Map<Eigen::Matrix<double, 1, 3, Eigen::RowMajor>> jacobian(jacobian_p);
      jacobian = -dr_dp_FinC * R_ItoC * R_GtoI;
    }
    if (jacobian_qc) {
      Eigen::Map<Eigen::Matrix<double, 1, 4, Eigen::RowMajor>> jacobian(jacobian_qc);
      jacobian.setZero();
      jacobian.leftCols<3>() = dr_dp_FinC * ov_core::skew_x(R_ItoC * p_FinI);
    }
    if (jacobian_pc) {
      Eigen::Map<Eigen::Matrix<double, 1, 3, Eigen::RowMajor>> jacobian(jacobian_pc);
      jacobian = dr_dp_FinC;
    }
  }
};

/// Landmark as host-anchored inverse depth, observed in a frame other than its host. Blocks: host q_GtoI (4), host
/// p_IinG (3), inverse depth (1), l_k (1), frame q_GtoI (4), frame p_IinG (3), q_ItoC (4), p_IinC (3). The host
/// extrinsics are fixed in the constructor.
class Factor_DepthScaleLogAnchoredInverseDepth final : public ceres::SizedCostFunction<1, 4, 3, 1, 1, 4, 3, 4, 3> {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Factor_DepthScaleLogAnchoredInverseDepth(double model_depth, double weight, const Eigen::Vector3d &host_bearing,
                                           const Eigen::Vector4d &host_q_ItoC, const Eigen::Vector3d &host_p_IinC)
      : log_model_depth_(std::log(model_depth)), sqrt_weight_(std::sqrt(weight)), host_bearing_(host_bearing),
        host_R_ItoC_(ov_core::quat_2_Rot(host_q_ItoC)), host_p_IinC_(host_p_IinC) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    const Eigen::Map<const Eigen::Vector4d> host_q_GtoI(parameters[0]);
    const Eigen::Map<const Eigen::Vector3d> host_p_IinG(parameters[1]);
    const double inverse_depth = parameters[2][0];
    const double log_scale = parameters[3][0];
    const Eigen::Map<const Eigen::Vector4d> q_GtoI(parameters[4]);
    const Eigen::Map<const Eigen::Vector3d> p_IinG(parameters[5]);
    const Eigen::Map<const Eigen::Vector4d> q_ItoC(parameters[6]);
    const Eigen::Map<const Eigen::Vector3d> p_IinC(parameters[7]);
    if (!std::isfinite(inverse_depth) || std::abs(inverse_depth) < 1e-12)
      return false;
    const Eigen::Matrix3d host_R_GtoI = ov_core::quat_2_Rot(host_q_GtoI);
    const Eigen::Vector3d host_point_imu = host_R_ItoC_.transpose() * (host_bearing_ / inverse_depth - host_p_IinC_);
    const Eigen::Vector3d point_global = host_p_IinG + host_R_GtoI.transpose() * host_point_imu;
    DepthScaleFrameGeometry geometry;
    if (!geometry.compute(point_global, q_GtoI, p_IinG, q_ItoC, p_IinC, sqrt_weight_))
      return false;
    residuals[0] = sqrt_weight_ * (std::log(geometry.p_FinC.z()) - log_scale - log_model_depth_);
    if (jacobians == nullptr)
      return std::isfinite(residuals[0]);
    const Eigen::RowVector3d dr_dX = geometry.dr_dp_FinC * geometry.R_ItoC * geometry.R_GtoI;
    if (jacobians[0]) {
      Eigen::Map<Eigen::Matrix<double, 1, 4, Eigen::RowMajor>> jacobian(jacobians[0]);
      jacobian.setZero();
      jacobian.leftCols<3>() = -dr_dX * host_R_GtoI.transpose() * ov_core::skew_x(host_point_imu);
    }
    if (jacobians[1]) {
      Eigen::Map<Eigen::Matrix<double, 1, 3, Eigen::RowMajor>> jacobian(jacobians[1]);
      jacobian = dr_dX;
    }
    if (jacobians[2]) {
      jacobians[2][0] = dr_dX * host_R_GtoI.transpose() *
                        (-(host_R_ItoC_.transpose() * host_bearing_) / (inverse_depth * inverse_depth));
    }
    if (jacobians[3])
      jacobians[3][0] = -sqrt_weight_;
    geometry.write_frame_jacobians(jacobians[4], jacobians[5], jacobians[6], jacobians[7]);
    return std::isfinite(residuals[0]);
  }

private:
  double log_model_depth_;
  double sqrt_weight_;
  Eigen::Vector3d host_bearing_;
  Eigen::Matrix3d host_R_ItoC_;
  Eigen::Vector3d host_p_IinC_;
};

/// Inverse-depth landmark observed in its own host frame: the camera depth is bearing_z / rho, independent of any
/// pose, so only the inverse depth (1) and l_k (1) remain. Ceres forbids one block twice in a residual, which the
/// anchored factor would need here.
class Factor_DepthScaleLogHost final : public ceres::SizedCostFunction<1, 1, 1> {
public:
  Factor_DepthScaleLogHost(double model_depth, double weight, double host_bearing_z)
      : log_model_depth_(std::log(model_depth)), sqrt_weight_(std::sqrt(weight)), log_bearing_z_(std::log(host_bearing_z)) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    const double inverse_depth = parameters[0][0];
    const double log_scale = parameters[1][0];
    if (!std::isfinite(inverse_depth) || !(inverse_depth > 1e-12))
      return false;
    residuals[0] = sqrt_weight_ * (log_bearing_z_ - std::log(inverse_depth) - log_scale - log_model_depth_);
    if (jacobians == nullptr)
      return std::isfinite(residuals[0]);
    if (jacobians[0])
      jacobians[0][0] = -sqrt_weight_ / inverse_depth;
    if (jacobians[1])
      jacobians[1][0] = -sqrt_weight_;
    return std::isfinite(residuals[0]);
  }

private:
  double log_model_depth_;
  double sqrt_weight_;
  double log_bearing_z_;
};

/// Adjacent inference frames: sqrt(w) (l_k - l_{k-1}). Blocks: l_{k-1} (1), l_k (1).
class Factor_DepthScaleLogSmoothness final : public ceres::SizedCostFunction<1, 1, 1> {
public:
  explicit Factor_DepthScaleLogSmoothness(double weight) : sqrt_weight_(std::sqrt(weight)) {}

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    residuals[0] = sqrt_weight_ * (parameters[1][0] - parameters[0][0]);
    if (jacobians != nullptr) {
      if (jacobians[0])
        jacobians[0][0] = -sqrt_weight_;
      if (jacobians[1])
        jacobians[1][0] = sqrt_weight_;
    }
    return std::isfinite(residuals[0]);
  }

private:
  double sqrt_weight_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FACTOR_DEPTHSCALELOG_H
