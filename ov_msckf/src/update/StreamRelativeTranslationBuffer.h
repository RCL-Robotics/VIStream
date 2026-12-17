#ifndef OV_MSCKF_STREAM_RELATIVE_TRANSLATION_BUFFER_H
#define OV_MSCKF_STREAM_RELATIVE_TRANSLATION_BUFFER_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <Eigen/Eigen>
#include <Eigen/StdVector>

namespace ov_msckf {

struct StreamRelativeTranslationObservation {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  double first_timestamp = -1.0;
  double second_timestamp = -1.0;
  Eigen::Vector3d delta_model_Ci = Eigen::Vector3d::Zero();

  bool touches(double timestamp) const { return first_timestamp == timestamp || second_timestamp == timestamp; }
};

/// Manager-thread-only, session-scoped chain of adjacent accepted model poses; no VIO means are cached.
/// Endpoint retirement removes incident edges without creating replacement edges across the removed state.
class StreamRelativeTranslationBuffer {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  using Observations = std::vector<StreamRelativeTranslationObservation, Eigen::aligned_allocator<StreamRelativeTranslationObservation>>;

  double maximum_interval = 1.0;
  double minimum_displacement_m = 0.05;

  void reset(uint32_t session_epoch) {
    session_epoch_ = session_epoch;
    last_timestamp_ = -1.0;
    previous_timestamp_ = -1.0;
    observations_.clear();
  }

  bool add(double timestamp, uint32_t session_epoch, const Eigen::Matrix3d &R_C0toC,
           const Eigen::Vector3d &p_CinC0, double reference_metric_scale,
           const std::function<bool(double)> &is_active, std::string *diagnostic = nullptr) {
    const auto report = [&](bool accepted, const char *reason) {
      if (diagnostic)
        *diagnostic = reason;
      return accepted;
    };
    if (session_epoch != session_epoch_)
      return report(false, "session_mismatch");
    if (!std::isfinite(timestamp) || timestamp < 0.0 || !R_C0toC.allFinite() || !p_CinC0.allFinite() ||
        !(R_C0toC.transpose() * R_C0toC).isIdentity(1e-6) || std::abs(R_C0toC.determinant() - 1.0) >= 1e-6)
      return report(false, "invalid_pose");
    if (timestamp <= last_timestamp_ + 1e-9)
      return report(false, "duplicate_or_out_of_order");
    if (!is_active(timestamp))
      return report(false, "source_inactive");
    if (!std::isfinite(reference_metric_scale) || reference_metric_scale <= 0.0 ||
        !std::isfinite(maximum_interval) || maximum_interval <= 0.0 ||
        !std::isfinite(minimum_displacement_m) || minimum_displacement_m < 0.0)
      return report(false, "invalid_pair_options");

    const char *reason = "seed";
    if (previous_timestamp_ >= 0.0 && is_active(previous_timestamp_)) {
      const Eigen::Vector3d delta = previous_R_C0toC_ * (p_CinC0 - previous_p_CinC0_);
      const double baseline_m = reference_metric_scale * delta.stableNorm();
      if (timestamp - previous_timestamp_ > maximum_interval + 1e-9) {
        reason = "pair_interval";
      } else if (!delta.allFinite() || !std::isfinite(baseline_m) || baseline_m <= 0.0 ||
                 baseline_m < minimum_displacement_m) {
        reason = "low_displacement";
      } else {
        StreamRelativeTranslationObservation observation;
        observation.first_timestamp = previous_timestamp_;
        observation.second_timestamp = timestamp;
        observation.delta_model_Ci = delta;
        observations_.push_back(observation);
        reason = "paired";
      }
    }
    last_timestamp_ = timestamp;
    previous_timestamp_ = timestamp;
    previous_R_C0toC_ = R_C0toC;
    previous_p_CinC0_ = p_CinC0;
    return report(true, reason);
  }

  void retire(double timestamp) {
    observations_.erase(std::remove_if(observations_.begin(), observations_.end(),
                                       [timestamp](const auto &observation) { return observation.touches(timestamp); }),
                        observations_.end());
    if (previous_timestamp_ == timestamp)
      previous_timestamp_ = -1.0;
  }

  const Observations &observations() const { return observations_; }
  bool empty() const { return previous_timestamp_ < 0.0 && observations_.empty(); }
  uint32_t session_epoch() const { return session_epoch_; }

private:
  uint32_t session_epoch_ = 0;
  double last_timestamp_ = -1.0;
  double previous_timestamp_ = -1.0;
  Eigen::Matrix3d previous_R_C0toC_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d previous_p_CinC0_ = Eigen::Vector3d::Zero();
  Observations observations_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STREAM_RELATIVE_TRANSLATION_BUFFER_H
