#ifndef OV_MSCKF_STREAMDEPTHSCALETYPES_H
#define OV_MSCKF_STREAMDEPTHSCALETYPES_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ov_msckf {

/// Depth scale state: one log Depth scale per accepted model-inference frame, constrained by the
/// camera-local model depth at each optimizer landmark's pixel. The residual is in Factor_DepthScaleLog.h, the
/// solve in StreamDepthScale.h.
/// The factors enter the main solve, so the model Depth also constrains landmarks and poses.
struct DepthScaleOptions {
  /// Information of one log-depth residual (sigma 0.1 in log depth gives 100).
  double weight = 100.0;
  /// Cauchy loss on the weighted residual (0 disables), as for the other model factors.
  double robust_loss_delta = 1.0;
  /// Information between the log scales of adjacent inference frames (0 disables); the fallback of frames
  /// with few landmarks.
  double smoothness_weight = 25.0;
  /// Landmark acceptance, the viewer anchor's rules: window observations, parallax over the window, reprojection
  /// RMS over the window in raw pixels, metric depth in the frame.
  int min_observations = 3;
  double min_parallax_deg = 1.0;
  double max_reprojection_px = 2.0;
  double depth_min_m = 0.3;
  double depth_max_m = 100.0;
  /// Sampling of the raw model depth at the landmark's pixel (StreamDepthSampler.h): no depth edge in the 4 x 4
  /// pixels around it (max / min <= edge_max_ratio) and confidence not in the frame's lowest share.
  double edge_max_ratio = 1.15;
  double min_confidence_rank = 0.10;
  /// A frame with fewer accepted landmarks is reported as unobserved; its state follows the smoothness term.
  int min_landmarks = 10;
  /// Link between the log Depth scales of the window and the log pose scale (the shared scale of
  /// the Feature-Free and Pose Constraint factors), l_k - log s = link_offset. link_sigma is the standard deviation
  /// of the window's mean difference; its information is shared equally by the window's states. 0 disables the
  /// link; a small sigma with a zero offset is the one-shared-scale method.
  double link_sigma = 0.0;
  double link_offset = 0.0;

  bool valid(std::string *diagnostic = nullptr) const {
    const auto fail = [&](const char *message) {
      if (diagnostic)
        *diagnostic = message;
      return false;
    };
    if (!std::isfinite(weight) || weight <= 0.0)
      return fail("opt_depth_scale_weight must be finite and positive");
    if (!std::isfinite(robust_loss_delta) || robust_loss_delta < 0.0)
      return fail("opt_depth_scale_robust_loss_delta must be finite and non-negative");
    if (!std::isfinite(smoothness_weight) || smoothness_weight < 0.0)
      return fail("opt_depth_scale_smoothness_weight must be finite and non-negative");
    if (min_observations < 1)
      return fail("opt_depth_scale_min_observations must be at least 1");
    if (!std::isfinite(min_parallax_deg) || min_parallax_deg < 0.0)
      return fail("opt_depth_scale_min_parallax_deg must be finite and non-negative");
    if (!std::isfinite(max_reprojection_px) || max_reprojection_px <= 0.0)
      return fail("opt_depth_scale_max_reprojection_px must be finite and positive");
    if (!std::isfinite(depth_min_m) || depth_min_m <= 0.0 || !std::isfinite(depth_max_m) || depth_max_m <= depth_min_m)
      return fail("opt_depth_scale_depth_min_m/max_m must be finite with 0 < min < max");
    if (!std::isfinite(edge_max_ratio) || edge_max_ratio < 1.0)
      return fail("opt_depth_scale_edge_max_ratio must be finite and at least 1");
    if (!std::isfinite(min_confidence_rank) || min_confidence_rank < 0.0 || min_confidence_rank >= 1.0)
      return fail("opt_depth_scale_min_confidence_rank must be in [0, 1)");
    if (min_landmarks < 1)
      return fail("opt_depth_scale_min_landmarks must be at least 1");
    if (!std::isfinite(link_sigma) || link_sigma < 0.0 || !std::isfinite(link_offset))
      return fail("opt_depth_scale_link_sigma must be finite and non-negative, opt_depth_scale_link_offset finite");
    return true;
  }
};

/// One log Depth scale state and its bookkeeping.
struct DepthScaleState {
  double log_scale[1] = {0.0};
  bool seeded = false;
  /// Accepted landmark observations of the frame in the latest build.
  size_t landmarks = 0;
  /// Solves in which the frame had at least one accepted landmark.
  size_t updates = 0;
  /// landmarks >= min_landmarks in the latest build.
  bool observed = false;
};

/// One accepted landmark observation of an inference frame.
struct DepthScaleObservation {
  size_t feature_id = 0;
  double log_model_depth = 0.0;
  /// log z - log d with the pre-solve landmark depth, used to seed a new state.
  double log_ratio = 0.0;
};

/// Raw model depth at a landmark's pixel in one inference frame, model units (StreamDepthSampler.h): the Depth value
/// the display applies its scale to. Used only by the Depth scale state.
struct StreamDepthSample {
  double timestamp = -1.0;
  double depth_camera = 0.0;
  float confidence = 0.0f;
};
using StreamDepthSampleVector = std::vector<StreamDepthSample>;

/// Reconstruction output: the state of one inference frame after one optimizer update.
struct StreamDepthScaleRecord {
  double timestamp = -1.0;
  uint64_t chunk_id = 0;
  /// Newest optimizer frame of the update that produced the record; its age is newest_timestamp - timestamp.
  double newest_timestamp = -1.0;
  double log_scale = 0.0;
  size_t landmarks = 0;
  bool observed = false;
  size_t updates = 0;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STREAMDEPTHSCALETYPES_H
