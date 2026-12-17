/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2026 Yuantai-Z
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_MSCKF_STREAM_ASYNC_INFERENCE_POLICY_H
#define OV_MSCKF_STREAM_ASYNC_INFERENCE_POLICY_H

#include <cmath>
#include <cstdint>

namespace ov_msckf {

enum class StreamAsyncFreshnessReason {
  FRESH,
  SEQUENCE_REGRESSION,
  OPTIMIZER_FRAME_LAG,
  SENSOR_AGE,
  SOURCE_INACTIVE,
  SOURCE_MARGINALIZING,
};

struct StreamAsyncFreshnessResult {
  StreamAsyncFreshnessReason reason = StreamAsyncFreshnessReason::SENSOR_AGE;
  uint64_t lag_optimizer_frames = 0;
  double age_seconds = 0.0;

  bool fresh() const { return reason == StreamAsyncFreshnessReason::FRESH; }
};

/// Classify whether a result from one retained optimizer candidate can still mutate the graph.
/// Both configured bounds are inclusive; the small tolerance only absorbs timestamp roundoff.
inline StreamAsyncFreshnessResult evaluate_stream_async_freshness(
    uint64_t source_sequence, uint64_t current_sequence, double source_timestamp,
    double current_timestamp, int max_lag_optimizer_frames, double max_lag_seconds,
    bool source_active, bool source_marginalizing) {
  StreamAsyncFreshnessResult result;
  result.age_seconds = current_timestamp - source_timestamp;
  if (current_sequence < source_sequence) {
    result.reason = StreamAsyncFreshnessReason::SEQUENCE_REGRESSION;
    return result;
  }

  result.lag_optimizer_frames = current_sequence - source_sequence;
  if (max_lag_optimizer_frames < 0 ||
      result.lag_optimizer_frames > static_cast<uint64_t>(max_lag_optimizer_frames)) {
    result.reason = StreamAsyncFreshnessReason::OPTIMIZER_FRAME_LAG;
    return result;
  }

  constexpr double kTimestampToleranceSeconds = 1e-9;
  if (!std::isfinite(result.age_seconds) || result.age_seconds < -kTimestampToleranceSeconds ||
      result.age_seconds > max_lag_seconds + kTimestampToleranceSeconds) {
    result.reason = StreamAsyncFreshnessReason::SENSOR_AGE;
    return result;
  }
  if (!source_active) {
    result.reason = StreamAsyncFreshnessReason::SOURCE_INACTIVE;
    return result;
  }
  if (source_marginalizing) {
    result.reason = StreamAsyncFreshnessReason::SOURCE_MARGINALIZING;
    return result;
  }
  result.reason = StreamAsyncFreshnessReason::FRESH;
  return result;
}

inline const char *stream_async_freshness_reason_name(StreamAsyncFreshnessReason reason) {
  switch (reason) {
  case StreamAsyncFreshnessReason::FRESH:
    return "fresh";
  case StreamAsyncFreshnessReason::SEQUENCE_REGRESSION:
    return "sequence_regression";
  case StreamAsyncFreshnessReason::OPTIMIZER_FRAME_LAG:
    return "optimizer_frame_lag";
  case StreamAsyncFreshnessReason::SENSOR_AGE:
    return "sensor_age";
  case StreamAsyncFreshnessReason::SOURCE_INACTIVE:
    return "source_inactive";
  case StreamAsyncFreshnessReason::SOURCE_MARGINALIZING:
    return "source_marginalizing";
  }
  return "unknown";
}

} // namespace ov_msckf

#endif // OV_MSCKF_STREAM_ASYNC_INFERENCE_POLICY_H
