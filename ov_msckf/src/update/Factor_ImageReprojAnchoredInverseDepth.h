#ifndef OV_MSCKF_FACTOR_IMAGEREPROJ_ANCHOREDINVERSEDEPTH_H
#define OV_MSCKF_FACTOR_IMAGEREPROJ_ANCHOREDINVERSEDEPTH_H

#include <Eigen/Eigen>
#include <ceres/ceres.h>

namespace ov_msckf {

/**
 * @brief Raw-pixel reprojection of one host-anchored scalar inverse-depth landmark.
 *
 * The host normalized bearing and host IMU-to-camera calibration are fixed at landmark creation.
 * For observations at another timestamp, parameter blocks are host q/p, target q/p, rho, target
 * q_ItoC/p_IinC, and target intrinsics. For a same-timestamp cross-camera observation the common
 * IMU pose cancels, so the compact parameter order is rho, target q_ItoC/p_IinC, and intrinsics.
 */
class Factor_ImageReprojAnchoredInverseDepth final : public ceres::CostFunction {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Factor_ImageReprojAnchoredInverseDepth(const Eigen::Vector2d &uv_meas, double pix_sigma, bool is_fisheye,
                                         const Eigen::Vector3d &host_bearing,
                                         const Eigen::Vector4d &host_q_ItoC,
                                         const Eigen::Vector3d &host_p_IinC, bool same_pose);

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override;

  bool same_pose() const { return same_pose_; }

private:
  Eigen::Vector2d uv_meas_;
  Eigen::Matrix2d sqrt_information_ = Eigen::Matrix2d::Identity();
  Eigen::Vector3d host_bearing_;
  Eigen::Matrix3d host_R_ItoC_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d host_p_IinC_ = Eigen::Vector3d::Zero();
  bool is_fisheye_ = false;
  bool same_pose_ = false;
};

} // namespace ov_msckf

#endif // OV_MSCKF_FACTOR_IMAGEREPROJ_ANCHOREDINVERSEDEPTH_H
