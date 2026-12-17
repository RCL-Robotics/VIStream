#ifndef OV_MSCKF_SENSOR_TIME_CADENCE_GATE_H
#define OV_MSCKF_SENSOR_TIME_CADENCE_GATE_H

#include <cstdint>

namespace ov_msckf {

/// Sensor-time rate gate with an anchored cadence and integer-nanosecond state.
class SensorTimeCadenceGate {
public:
  static constexpr int64_t kDefaultToleranceNanoseconds = 10000;

  explicit SensorTimeCadenceGate(double maximum_frequency,
                                 int64_t tolerance_nanoseconds = kDefaultToleranceNanoseconds);

  /// Observe one timestamp and admit it when it reaches the next cadence slot.
  /// An ineligible input updates ordering but does not consume a cadence slot.
  bool admit(double timestamp, bool eligible = true);

  /// Anchor the cadence at a timestamp that has already consumed a slot.
  void seed(double timestamp);

  void reset();

  double maximum_frequency() const { return maximum_frequency_; }
  double minimum_interval() const { return static_cast<double>(period_nanoseconds_) * 1e-9; }
  bool seeded() const { return has_cadence_anchor_; }

private:
  static bool timestamp_to_nanoseconds(double timestamp, int64_t *timestamp_nanoseconds);
  void establish_anchor(int64_t timestamp_nanoseconds);
  void advance_due_past(int64_t timestamp_nanoseconds);

  double maximum_frequency_ = 0.0;
  int64_t period_nanoseconds_ = 0;
  int64_t tolerance_nanoseconds_ = kDefaultToleranceNanoseconds;
  int64_t last_input_nanoseconds_ = 0;
  int64_t next_due_nanoseconds_ = 0;
  bool has_last_input_ = false;
  bool has_cadence_anchor_ = false;
};

} // namespace ov_msckf

#endif // OV_MSCKF_SENSOR_TIME_CADENCE_GATE_H
