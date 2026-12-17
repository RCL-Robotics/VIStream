#ifndef OV_MSCKF_FACTOR_IMAGEREPROJ_ANCHOREDINVERSEDEPTH_TD_H
#define OV_MSCKF_FACTOR_IMAGEREPROJ_ANCHOREDINVERSEDEPTH_TD_H

#include <Eigen/Eigen>
#include <ceres/ceres.h>

#include "update/Factor_ImageReprojAnchoredInverseDepth.h"

namespace ov_msckf {

/**
 * @brief Anchored inverse-depth reprojection with an online camera-IMU time-offset correction.
 *
 * Each window state is the IMU state at t_cam + t_off for the nominal offset t_off. With a correction
 * delta, the image was taken at IMU time t_cam + t_off + delta, so host and target IMU poses are moved
 * to that time with the state velocity and the bias-corrected gyro reading of that state:
 *
 *   R_GtoI' = Exp(-omega_I * delta) * R_GtoI,   p_IinG' = p_IinG + v_IinG * delta,
 *
 * and the anchored inverse-depth residual is evaluated at the moved poses. The velocities are constants
 * taken at factor construction, so the factor does not tie visual observations to velocity blocks (the
 * MARGIN_SECOND_NEW path requires that a dropped state's speed never enters the persistent prior).
 * Parameter blocks are those of the cross-time base factor (host q/p, target q/p, rho, target
 * q_ItoC/p_IinC, intrinsics) followed by delta. Quaternion Jacobians follow the base factor: local left
 * JPL perturbations in the first three columns.
 */
class Factor_ImageReprojAnchoredInverseDepthTd final : public ceres::CostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Factor_ImageReprojAnchoredInverseDepthTd(const Eigen::Vector2d &uv_meas, double pix_sigma, bool is_fisheye,
                                           const Eigen::Vector3d &host_bearing, const Eigen::Vector4d &host_q_ItoC,
                                           const Eigen::Vector3d &host_p_IinC, const Eigen::Vector3d &host_omega_I,
                                           const Eigen::Vector3d &target_omega_I, const Eigen::Vector3d &host_v_IinG,
                                           const Eigen::Vector3d &target_v_IinG);

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override;

private:
  Factor_ImageReprojAnchoredInverseDepth base_;
  Eigen::Vector3d host_omega_I_;
  Eigen::Vector3d target_omega_I_;
  Eigen::Vector3d host_v_;
  Eigen::Vector3d target_v_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FACTOR_IMAGEREPROJ_ANCHOREDINVERSEDEPTH_TD_H
