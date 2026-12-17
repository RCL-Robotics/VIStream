#include "SensorTimeCadenceGate.h"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace ov_msckf {
namespace {

constexpr long double kNanosecondsPerSecond = 1000000000.0L;

int64_t saturating_add(int64_t value, int64_t increment) {
  const int64_t maximum = std::numeric_limits<int64_t>::max();
  if (value > maximum - increment)
    return maximum;
  return value + increment;
}

} // namespace

SensorTimeCadenceGate::SensorTimeCadenceGate(double maximum_frequency, int64_t tolerance_nanoseconds)
    : maximum_frequency_(maximum_frequency), tolerance_nanoseconds_(tolerance_nanoseconds) {
  if (!std::isfinite(maximum_frequency_) || maximum_frequency_ <= 0.0)
    throw std::invalid_argument("Sensor-time cadence frequency must be finite and positive");

  const long double period = kNanosecondsPerSecond / static_cast<long double>(maximum_frequency_);
  if (!std::isfinite(period) || period < 1.0L ||
      period > static_cast<long double>(std::numeric_limits<int64_t>::max())) {
    throw std::invalid_argument("Sensor-time cadence period is not representable in integer nanoseconds");
  }
  period_nanoseconds_ = static_cast<int64_t>(std::round(period));
  if (tolerance_nanoseconds_ < 0 || tolerance_nanoseconds_ >= period_nanoseconds_)
    throw std::invalid_argument("Sensor-time cadence tolerance must be non-negative and shorter than one period");
}

bool SensorTimeCadenceGate::timestamp_to_nanoseconds(double timestamp, int64_t *timestamp_nanoseconds) {
  if (timestamp_nanoseconds == nullptr || !std::isfinite(timestamp))
    return false;

  const long double scaled = static_cast<long double>(timestamp) * kNanosecondsPerSecond;
  if (!std::isfinite(scaled))
    return false;
  const long double rounded = std::round(scaled);
  if (rounded < static_cast<long double>(std::numeric_limits<int64_t>::min()) ||
      rounded > static_cast<long double>(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  *timestamp_nanoseconds = static_cast<int64_t>(rounded);
  return true;
}

void SensorTimeCadenceGate::establish_anchor(int64_t timestamp_nanoseconds) {
  has_cadence_anchor_ = true;
  next_due_nanoseconds_ = saturating_add(timestamp_nanoseconds, period_nanoseconds_);
}

void SensorTimeCadenceGate::advance_due_past(int64_t timestamp_nanoseconds) {
  const int64_t maximum = std::numeric_limits<int64_t>::max();
  const int64_t threshold = saturating_add(timestamp_nanoseconds, tolerance_nanoseconds_);
  if (next_due_nanoseconds_ > threshold)
    return;

  const uint64_t delta = static_cast<uint64_t>(threshold) - static_cast<uint64_t>(next_due_nanoseconds_);
  const uint64_t steps = delta / static_cast<uint64_t>(period_nanoseconds_) + 1;
  const uint64_t available = static_cast<uint64_t>(maximum) - static_cast<uint64_t>(next_due_nanoseconds_);
  if (steps > available / static_cast<uint64_t>(period_nanoseconds_)) {
    next_due_nanoseconds_ = maximum;
    return;
  }
  const uint64_t increment = steps * static_cast<uint64_t>(period_nanoseconds_);
  next_due_nanoseconds_ = static_cast<int64_t>(static_cast<uint64_t>(next_due_nanoseconds_) + increment);
}

bool SensorTimeCadenceGate::admit(double timestamp, bool eligible) {
  int64_t timestamp_nanoseconds = 0;
  if (!timestamp_to_nanoseconds(timestamp, &timestamp_nanoseconds))
    return false;
  if (has_last_input_ && timestamp_nanoseconds <= last_input_nanoseconds_)
    return false;

  last_input_nanoseconds_ = timestamp_nanoseconds;
  has_last_input_ = true;
  if (!eligible)
    return false;

  if (!has_cadence_anchor_) {
    establish_anchor(timestamp_nanoseconds);
    return true;
  }

  const int64_t earliest_due = next_due_nanoseconds_ < std::numeric_limits<int64_t>::min() + tolerance_nanoseconds_
                                   ? std::numeric_limits<int64_t>::min()
                                   : next_due_nanoseconds_ - tolerance_nanoseconds_;
  if (timestamp_nanoseconds < earliest_due)
    return false;

  advance_due_past(timestamp_nanoseconds);
  return true;
}

void SensorTimeCadenceGate::seed(double timestamp) {
  int64_t timestamp_nanoseconds = 0;
  if (!timestamp_to_nanoseconds(timestamp, &timestamp_nanoseconds))
    throw std::invalid_argument("Sensor-time cadence seed timestamp is not finite or representable");
  last_input_nanoseconds_ = timestamp_nanoseconds;
  has_last_input_ = true;
  establish_anchor(timestamp_nanoseconds);
}

void SensorTimeCadenceGate::reset() {
  last_input_nanoseconds_ = 0;
  next_due_nanoseconds_ = 0;
  has_last_input_ = false;
  has_cadence_anchor_ = false;
}

} // namespace ov_msckf
