#include "StreamVinsKeyframeSelector.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ov_msckf {

StreamVinsCandidateCadence::StreamVinsCandidateCadence(double frequency) : cadence_gate_(frequency) {}

bool StreamVinsCandidateCadence::due(double timestamp) const {
  // Preview must not advance ordering or consume a slot before frontend publication.
  SensorTimeCadenceGate preview = cadence_gate_;
  return preview.admit(timestamp);
}

bool StreamVinsCandidateCadence::admit(double timestamp) {
  if (!cadence_gate_.admit(timestamp))
    return false;
  ++published_count_since_epoch_;
  return true;
}

void StreamVinsCandidateCadence::reset() {
  cadence_gate_.reset();
  published_count_since_epoch_ = 0;
}

void StreamVinsCandidateCadence::seed_published_frame(double timestamp) {
  cadence_gate_.seed(timestamp);
  published_count_since_epoch_ = 1;
}

StreamVinsKeyframeSelector::StreamVinsKeyframeSelector() : StreamVinsKeyframeSelector(Options{}) {}

StreamVinsKeyframeSelector::StreamVinsKeyframeSelector(const Options &options) : options_(options) {
  if (!std::isfinite(options_.candidate_frequency) || options_.candidate_frequency <= 0.0)
    throw std::invalid_argument("Stream VINS candidate frequency must be finite and positive");
  if (options_.minimum_continuous_tracks == 0)
    throw std::invalid_argument("Stream VINS minimum continuous tracks must be positive");
  if (!std::isfinite(options_.parallax_pixels) || options_.parallax_pixels <= 0.0)
    throw std::invalid_argument("Stream VINS parallax threshold must be finite and positive");
  if (!std::isfinite(options_.reference_focal) || options_.reference_focal <= 0.0)
    throw std::invalid_argument("Stream VINS reference focal length must be finite and positive");

  normalized_parallax_threshold_ = options_.parallax_pixels / options_.reference_focal;
  if (!std::isfinite(normalized_parallax_threshold_) || normalized_parallax_threshold_ <= 0.0)
    throw std::invalid_argument("Stream VINS normalized parallax threshold must be finite and positive");
}

StreamVinsKeyframeDecision StreamVinsKeyframeSelector::push_frame(FeatureMap features) {
  StreamVinsKeyframeDecision decision;

  for (const auto &feature : features) {
    if (previous_frame_.count(feature.first) > 0)
      ++decision.continuous_track_count;
  }

  if (frame_count_ >= 2 && decision.continuous_track_count >= options_.minimum_continuous_tracks) {
    double parallax_sum = 0.0;
    for (const auto &feature : previous_frame_) {
      const auto older = previous_previous_frame_.find(feature.first);
      if (older == previous_previous_frame_.end())
        continue;

      const double delta_x = older->second.x - feature.second.x;
      const double delta_y = older->second.y - feature.second.y;
      parallax_sum += std::sqrt(delta_x * delta_x + delta_y * delta_y);
      ++decision.parallax_sample_count;
    }

    if (decision.parallax_sample_count > 0) {
      decision.mean_normalized_parallax = parallax_sum / static_cast<double>(decision.parallax_sample_count);
      if (decision.mean_normalized_parallax < normalized_parallax_threshold_)
        decision.marginalization = StreamVinsMarginalization::MARGIN_SECOND_NEW;
    }
  }

  if (decision.marginalization == StreamVinsMarginalization::MARGIN_OLD)
    previous_previous_frame_ = std::move(previous_frame_);
  previous_frame_ = std::move(features);
  ++frame_count_;

  return decision;
}

void StreamVinsKeyframeSelector::reset() {
  previous_previous_frame_.clear();
  previous_frame_.clear();
  frame_count_ = 0;
}

} // namespace ov_msckf
