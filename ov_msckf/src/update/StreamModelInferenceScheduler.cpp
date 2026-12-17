#include "StreamModelInferenceScheduler.h"

namespace ov_msckf {

StreamModelInferenceScheduler::StreamModelInferenceScheduler(double maximum_frequency)
    : cadence_gate_(maximum_frequency) {}

bool StreamModelInferenceScheduler::should_request(double timestamp, StreamVinsMarginalization marginalization) {
  return cadence_gate_.admit(timestamp, marginalization != StreamVinsMarginalization::MARGIN_SECOND_NEW);
}

void StreamModelInferenceScheduler::seed(double timestamp) { cadence_gate_.seed(timestamp); }

void StreamModelInferenceScheduler::reset() { cadence_gate_.reset(); }

} // namespace ov_msckf
