#ifndef OV_MSCKF_OPTIMIZERSTATEVIEW_H
#define OV_MSCKF_OPTIMIZERSTATEVIEW_H

#include <Eigen/Eigen>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ov_msckf {

struct OptimizerFrameState {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double timestamp = -1.0;
  Eigen::Vector4d q_GtoI = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  Eigen::Vector3d p_IinG = Eigen::Vector3d::Zero();
  Eigen::Vector3d v_IinG = Eigen::Vector3d::Zero();
  Eigen::Vector3d bias_g = Eigen::Vector3d::Zero();
  Eigen::Vector3d bias_a = Eigen::Vector3d::Zero();
};

struct OptimizerLandmarkState {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  size_t feature_id = 0;
  uint64_t generation = 0;
  Eigen::Vector3d global_xyz = Eigen::Vector3d::Zero();
};

/// Depth scale state of one model-inference frame (StreamDepthScaleTypes.h), for reconstruction outputs.
struct OptimizerDepthScaleState {
  double timestamp = -1.0;
  double log_scale = 0.0;
  size_t landmarks = 0;
  size_t updates = 0;
  bool observed = false;
};

struct OptimizerStateView {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  using FrameVector = std::vector<OptimizerFrameState, Eigen::aligned_allocator<OptimizerFrameState>>;
  using LandmarkVector = std::vector<OptimizerLandmarkState, Eigen::aligned_allocator<OptimizerLandmarkState>>;

  uint64_t revision = 0;
  FrameVector frames;
  LandmarkVector landmarks;
  /// Depth scale states of the inference frames in the window, in time order (empty unless enabled).
  std::vector<OptimizerDepthScaleState> depth_scales;

  bool empty() const { return frames.empty(); }

  double oldest_timestamp() const {
    return frames.empty() ? std::numeric_limits<double>::quiet_NaN() : frames.front().timestamp;
  }

  double newest_timestamp() const {
    return frames.empty() ? std::numeric_limits<double>::quiet_NaN() : frames.back().timestamp;
  }

  const OptimizerFrameState *find_frame(double timestamp, double tolerance = 1e-9) const {
    for (const OptimizerFrameState &frame : frames) {
      if (std::abs(frame.timestamp - timestamp) <= tolerance)
        return &frame;
    }
    return nullptr;
  }
};

} // namespace ov_msckf

#endif // OV_MSCKF_OPTIMIZERSTATEVIEW_H
