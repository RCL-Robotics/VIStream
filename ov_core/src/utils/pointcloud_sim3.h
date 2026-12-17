#ifndef OV_CORE_POINTCLOUD_SIM3_H
#define OV_CORE_POINTCLOUD_SIM3_H

#include <cmath>
#include <cstdint>

#include <Eigen/Eigen>

#include "utils/quat_ops.h"

namespace ov_core {

/// Fixed model cam0 pose at the initialization-selected timestamp a. No metric scaling or VIO gauge is applied here.
struct PointcloudModelAnchor {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool available = false;
  double timestamp_cam = -1.0;
  uint32_t model_session_epoch = 0;
  Eigen::Matrix3d R_C0toCa = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_CainC0 = Eigen::Vector3d::Zero();

  bool valid() const {
    return available && std::isfinite(timestamp_cam) && timestamp_cam >= 0.0 && R_C0toCa.allFinite() &&
           p_CainC0.allFinite() && (R_C0toCa.transpose() * R_C0toCa).isIdentity(1e-6) &&
           std::abs(R_C0toCa.determinant() - 1.0) < 1e-6;
  }
};

struct PointcloudSim3Evaluation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3d point_Ca;
  Eigen::Vector3d scale_jacobian;
  Eigen::Matrix3d rotation_jacobian;
  Eigen::Matrix3d translation_jacobian;
};

/// Correct raw C0 geometry first, then apply the fixed nominal C0 -> Ca transform and metric scale.
/// Quaternion derivatives use State_JPLQuatLocal's left JPL perturbation, not a four-component ambient derivative.
inline PointcloudSim3Evaluation evaluate_pointcloud_sim3(const PointcloudModelAnchor &anchor, const Eigen::Vector3d &point_C0,
                                                       const Eigen::Matrix3d &R_delta, const Eigen::Vector3d &d_delta,
                                                       double scale) {
  const Eigen::Vector3d rotated = R_delta * point_C0;
  const Eigen::Vector3d unscaled = anchor.R_C0toCa * (rotated + d_delta - anchor.p_CainC0);
  PointcloudSim3Evaluation result;
  result.point_Ca = scale * unscaled;
  result.scale_jacobian = unscaled;
  result.rotation_jacobian = scale * anchor.R_C0toCa * skew_x(rotated);
  result.translation_jacobian = scale * anchor.R_C0toCa;
  return result;
}

/// Re-express an existing direct mapping s * R_old * p_C0 + t_old without moving any model point.
/// t_old is metric Ca translation; d_delta is a C0 translation in raw model units.
inline void pointcloud_sim3_from_direct(const PointcloudModelAnchor &anchor, double metric_scale,
                                       const Eigen::Matrix3d &R_old, const Eigen::Vector3d &t_old,
                                       Eigen::Matrix3d &R_delta, Eigen::Vector3d &d_delta) {
  R_delta = anchor.R_C0toCa.transpose() * R_old;
  d_delta = anchor.p_CainC0 + anchor.R_C0toCa.transpose() * t_old / metric_scale;
}

} // namespace ov_core

#endif // OV_CORE_POINTCLOUD_SIM3_H
