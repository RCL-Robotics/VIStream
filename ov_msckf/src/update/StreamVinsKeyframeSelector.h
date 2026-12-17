#ifndef OV_MSCKF_STREAM_VINS_KEYFRAME_SELECTOR_H
#define OV_MSCKF_STREAM_VINS_KEYFRAME_SELECTOR_H

#include <cstddef>
#include <unordered_map>

#include "utils/SensorTimeCadenceGate.h"

namespace ov_msckf {

enum class StreamVinsMarginalization {
  MARGIN_OLD,
  MARGIN_SECOND_NEW,
};

struct StreamVinsNormalizedPoint {
  double x = 0.0;
  double y = 0.0;
};

struct StreamVinsKeyframeDecision {
  StreamVinsMarginalization marginalization = StreamVinsMarginalization::MARGIN_OLD;
  size_t continuous_track_count = 0;
  size_t parallax_sample_count = 0;
  double mean_normalized_parallax = 0.0;
};

struct StreamVinsKeyframeSelectorOptions {
  double candidate_frequency = 10.0;
  size_t minimum_continuous_tracks = 20;
  double parallax_pixels = 10.0;
  double reference_focal = 460.0;
};

/// Anchored sensor-time cadence shared with model inference. Preview is read-only;
/// admission alone updates timestamp ordering and consumes due slots.
class StreamVinsCandidateCadence {
public:
  explicit StreamVinsCandidateCadence(double frequency = 10.0);

  bool due(double timestamp) const;
  bool admit(double timestamp);
  void reset();
  void seed_published_frame(double timestamp);

  double frequency() const { return cadence_gate_.maximum_frequency(); }
  /// Admitted frames since the fixed seed/reset epoch (including the seed).
  size_t published_count_since_epoch() const { return published_count_since_epoch_; }

private:
  SensorTimeCadenceGate cadence_gate_;
  size_t published_count_since_epoch_ = 0;
};

class StreamVinsKeyframeSelector {
public:
  using FeatureMap = std::unordered_map<size_t, StreamVinsNormalizedPoint>;
  using Options = StreamVinsKeyframeSelectorOptions;

  StreamVinsKeyframeSelector();
  explicit StreamVinsKeyframeSelector(const Options &options);

  StreamVinsKeyframeDecision push_frame(FeatureMap features);
  void reset();

  const Options &options() const { return options_; }
  double normalized_parallax_threshold() const { return normalized_parallax_threshold_; }
  size_t frame_count() const { return frame_count_; }

private:
  Options options_;
  double normalized_parallax_threshold_ = 0.0;
  FeatureMap previous_previous_frame_;
  FeatureMap previous_frame_;
  size_t frame_count_ = 0;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STREAM_VINS_KEYFRAME_SELECTOR_H
