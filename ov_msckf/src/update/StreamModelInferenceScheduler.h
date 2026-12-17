#ifndef OV_MSCKF_STREAM_MODEL_INFERENCE_SCHEDULER_H
#define OV_MSCKF_STREAM_MODEL_INFERENCE_SCHEDULER_H

#include "StreamVinsKeyframeSelector.h"
#include "utils/SensorTimeCadenceGate.h"

namespace ov_msckf {

class StreamModelInferenceScheduler {
public:
  explicit StreamModelInferenceScheduler(double maximum_frequency = 10.0);

  bool should_request(double timestamp, StreamVinsMarginalization marginalization);
  void seed(double timestamp);
  void reset();

  double maximum_frequency() const { return cadence_gate_.maximum_frequency(); }
  double minimum_interval() const { return cadence_gate_.minimum_interval(); }
  bool seeded() const { return cadence_gate_.seeded(); }

private:
  SensorTimeCadenceGate cadence_gate_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STREAM_MODEL_INFERENCE_SCHEDULER_H
