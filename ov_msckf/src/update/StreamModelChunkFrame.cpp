#include "StreamModelChunkFrame.h"

#include <Eigen/LU>

#include <cmath>

namespace ov_msckf {
namespace {

bool reject(const std::string &reason, std::string *diagnostic) {
  if (diagnostic != nullptr)
    *diagnostic = reason;
  return false;
}

bool valid_rotation(const Eigen::Matrix3d &rotation, double tolerance) {
  return rotation.allFinite() && (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).norm() <= tolerance &&
         std::abs(rotation.determinant() - 1.0) <= tolerance;
}

} // namespace

bool StreamModelChunkFrame::create(uint64_t chunk_id, double boundary_timestamp, const Eigen::Matrix3d &R_C0_to_Ck,
                                   const Eigen::Vector3d &p_Ck_in_C0, StreamModelChunkFrame *frame,
                                   std::string *diagnostic, double rotation_validation_tolerance) {
  if (frame == nullptr)
    return reject("chunk frame output is null", diagnostic);
  if (!std::isfinite(rotation_validation_tolerance) || rotation_validation_tolerance <= 0.0)
    return reject("rotation validation tolerance must be finite and positive", diagnostic);
  if (!std::isfinite(boundary_timestamp))
    return reject("chunk boundary timestamp is not finite", diagnostic);
  if (!p_Ck_in_C0.allFinite())
    return reject("chunk boundary position is not finite", diagnostic);
  if (!valid_rotation(R_C0_to_Ck, rotation_validation_tolerance))
    return reject("chunk boundary rotation is not a valid SO(3) matrix", diagnostic);

  StreamModelChunkFrame candidate;
  candidate.valid_ = true;
  candidate.chunk_id_ = chunk_id;
  candidate.boundary_timestamp_ = boundary_timestamp;
  candidate.R_C0_to_Ck_ = R_C0_to_Ck;
  candidate.p_Ck_in_C0_ = p_Ck_in_C0;
  candidate.rotation_validation_tolerance_ = rotation_validation_tolerance;
  *frame = candidate;
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool StreamModelChunkFrame::rebase_pose(const StreamModelCameraPose &raw_pose, StreamModelCameraPose *chunk_pose,
                                        std::string *diagnostic) const {
  if (!valid_)
    return reject("chunk frame is not configured", diagnostic);
  if (chunk_pose == nullptr)
    return reject("rebased pose output is null", diagnostic);
  if (!raw_pose.p_camera_in_chart.allFinite())
    return reject("raw model pose position is not finite", diagnostic);
  if (!valid_rotation(raw_pose.R_chart_to_camera, rotation_validation_tolerance_))
    return reject("raw model pose rotation is not a valid SO(3) matrix", diagnostic);

  StreamModelCameraPose candidate;
  candidate.R_chart_to_camera = raw_pose.R_chart_to_camera * R_C0_to_Ck_.transpose();
  candidate.p_camera_in_chart = R_C0_to_Ck_ * (raw_pose.p_camera_in_chart - p_Ck_in_C0_);
  if (!valid_rotation(candidate.R_chart_to_camera, rotation_validation_tolerance_) ||
      !candidate.p_camera_in_chart.allFinite()) {
    return reject("rebased model pose is invalid", diagnostic);
  }

  *chunk_pose = candidate;
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

bool StreamModelChunkFrame::rebase_point(const Eigen::Vector3d &point_in_C0, Eigen::Vector3d *point_in_Ck,
                                         std::string *diagnostic) const {
  if (!valid_)
    return reject("chunk frame is not configured", diagnostic);
  if (point_in_Ck == nullptr)
    return reject("rebased point output is null", diagnostic);
  if (!point_in_C0.allFinite())
    return reject("raw model point is not finite", diagnostic);

  const Eigen::Vector3d candidate = R_C0_to_Ck_ * (point_in_C0 - p_Ck_in_C0_);
  if (!candidate.allFinite())
    return reject("rebased model point is not finite", diagnostic);

  *point_in_Ck = candidate;
  if (diagnostic != nullptr)
    diagnostic->clear();
  return true;
}

} // namespace ov_msckf
