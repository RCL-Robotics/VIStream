#ifndef OV_MSCKF_STREAM_MODEL_CHUNK_FRAME_H
#define OV_MSCKF_STREAM_MODEL_CHUNK_FRAME_H

#include <Eigen/Core>

#include <cstdint>
#include <limits>
#include <string>

namespace ov_msckf {

/** @brief One camera pose expressed in an arbitrary model chart. */
struct StreamModelCameraPose {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Matrix3d R_chart_to_camera = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_camera_in_chart = Eigen::Vector3d::Zero();
};

/**
 * @brief Rigid re-expression from HorizonStream's persistent C0 chart into one chunk-local Ck chart.
 *
 * HorizonStream supplies the boundary camera pose as R_C0_to_Ck and p_Ck_in_C0. This class keeps that
 * raw boundary immutable and applies
 *
 *   p_in_Ck = R_C0_to_Ck * (p_in_C0 - p_Ck_in_C0)
 *   R_Ck_to_Ci = R_C0_to_Ci * R_C0_to_Ck^T.
 *
 * No metric scale or estimator-global transform is applied here.
 */
class StreamModelChunkFrame {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  StreamModelChunkFrame() = default;

  static bool create(uint64_t chunk_id, double boundary_timestamp, const Eigen::Matrix3d &R_C0_to_Ck,
                     const Eigen::Vector3d &p_Ck_in_C0, StreamModelChunkFrame *frame, std::string *diagnostic = nullptr,
                     double rotation_validation_tolerance = 1e-4);

  bool rebase_pose(const StreamModelCameraPose &raw_pose, StreamModelCameraPose *chunk_pose,
                   std::string *diagnostic = nullptr) const;
  bool rebase_point(const Eigen::Vector3d &point_in_C0, Eigen::Vector3d *point_in_Ck,
                    std::string *diagnostic = nullptr) const;

  bool valid() const { return valid_; }
  uint64_t chunk_id() const { return chunk_id_; }
  double boundary_timestamp() const { return boundary_timestamp_; }
  const Eigen::Matrix3d &R_C0_to_Ck() const { return R_C0_to_Ck_; }
  const Eigen::Vector3d &p_Ck_in_C0() const { return p_Ck_in_C0_; }
  double rotation_validation_tolerance() const { return rotation_validation_tolerance_; }

private:
  bool valid_ = false;
  uint64_t chunk_id_ = 0;
  double boundary_timestamp_ = std::numeric_limits<double>::quiet_NaN();
  Eigen::Matrix3d R_C0_to_Ck_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d p_Ck_in_C0_ = Eigen::Vector3d::Zero();
  double rotation_validation_tolerance_ = 1e-4;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STREAM_MODEL_CHUNK_FRAME_H
