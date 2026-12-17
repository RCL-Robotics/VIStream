#include "update/StreamAsyncInferencePolicy.h"

#include <gtest/gtest.h>

#include <limits>

namespace ov_msckf {
namespace {

StreamAsyncFreshnessResult evaluate(uint64_t source_sequence, uint64_t current_sequence,
                                    double source_timestamp, double current_timestamp,
                                    bool source_active = true, bool source_marginalizing = false) {
  return evaluate_stream_async_freshness(source_sequence, current_sequence, source_timestamp,
                                         current_timestamp, 4, 0.5, source_active,
                                         source_marginalizing);
}

TEST(StreamAsyncInferencePolicy, OptimizerFrameLimitIsInclusive) {
  EXPECT_TRUE(evaluate(10, 14, 1.0, 1.4).fresh());
  const StreamAsyncFreshnessResult stale = evaluate(10, 15, 1.0, 1.4);
  EXPECT_EQ(stale.reason, StreamAsyncFreshnessReason::OPTIMIZER_FRAME_LAG);
  EXPECT_EQ(stale.lag_optimizer_frames, 5u);
}

TEST(StreamAsyncInferencePolicy, SensorTimeLimitIsInclusive) {
  EXPECT_TRUE(evaluate(10, 14, 1.0, 1.5).fresh());
  EXPECT_EQ(evaluate(10, 14, 1.0, 1.500001).reason,
            StreamAsyncFreshnessReason::SENSOR_AGE);
}

TEST(StreamAsyncInferencePolicy, RejectsInvalidTemporalOrdering) {
  EXPECT_EQ(evaluate(11, 10, 1.0, 1.1).reason,
            StreamAsyncFreshnessReason::SEQUENCE_REGRESSION);
  EXPECT_EQ(evaluate(10, 11, 1.0, 0.9).reason,
            StreamAsyncFreshnessReason::SENSOR_AGE);
  EXPECT_EQ(evaluate(10, 11, 1.0, std::numeric_limits<double>::quiet_NaN()).reason,
            StreamAsyncFreshnessReason::SENSOR_AGE);
}

TEST(StreamAsyncInferencePolicy, RequiresAStableActiveSourceFrame) {
  EXPECT_EQ(evaluate(10, 12, 1.0, 1.2, false).reason,
            StreamAsyncFreshnessReason::SOURCE_INACTIVE);
  EXPECT_EQ(evaluate(10, 12, 1.0, 1.2, true, true).reason,
            StreamAsyncFreshnessReason::SOURCE_MARGINALIZING);
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
