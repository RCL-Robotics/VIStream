#include "update/StreamModelInferenceScheduler.h"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

namespace ov_msckf {
namespace {

TEST(StreamModelInferenceScheduler, DefaultsPreserveTenHertzBehavior) {
  StreamModelInferenceScheduler scheduler;

  EXPECT_DOUBLE_EQ(scheduler.maximum_frequency(), 10.0);
  EXPECT_DOUBLE_EQ(scheduler.minimum_interval(), 0.1);
  EXPECT_TRUE(scheduler.should_request(1.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(1.1, StreamVinsMarginalization::MARGIN_OLD));
}

TEST(StreamModelInferenceScheduler, RejectsInvalidFrequency) {
  EXPECT_THROW(StreamModelInferenceScheduler scheduler(0.0), std::invalid_argument);
  EXPECT_THROW(StreamModelInferenceScheduler scheduler(-1.0), std::invalid_argument);
  EXPECT_THROW(StreamModelInferenceScheduler scheduler(std::numeric_limits<double>::infinity()), std::invalid_argument);
  EXPECT_THROW(StreamModelInferenceScheduler scheduler(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

TEST(StreamModelInferenceScheduler, GatesRetainedKeyframesBySensorTime) {
  StreamModelInferenceScheduler scheduler(5.0);

  EXPECT_TRUE(scheduler.should_request(10.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_FALSE(scheduler.should_request(10.1, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(10.2, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_FALSE(scheduler.should_request(10.399, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(10.401, StreamVinsMarginalization::MARGIN_OLD));
}

TEST(StreamModelInferenceScheduler, AllowsSparseRetainedKeyframesWithoutCallCounting) {
  StreamModelInferenceScheduler scheduler(5.0);

  EXPECT_TRUE(scheduler.should_request(20.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(20.37, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(21.05, StreamVinsMarginalization::MARGIN_OLD));
}

TEST(StreamModelInferenceScheduler, NeverRequestsSecondNewestMarginalization) {
  StreamModelInferenceScheduler scheduler(5.0);

  EXPECT_TRUE(scheduler.should_request(25.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_FALSE(scheduler.should_request(25.2, StreamVinsMarginalization::MARGIN_SECOND_NEW));
  EXPECT_TRUE(scheduler.should_request(25.3, StreamVinsMarginalization::MARGIN_OLD));
}

TEST(StreamModelInferenceScheduler, RejectsNonFiniteDuplicateAndOutOfOrderTimestamps) {
  StreamModelInferenceScheduler scheduler(5.0);

  EXPECT_FALSE(scheduler.should_request(std::numeric_limits<double>::quiet_NaN(), StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(30.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_FALSE(scheduler.should_request(30.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_FALSE(scheduler.should_request(29.0, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(30.2, StreamVinsMarginalization::MARGIN_OLD));
}

TEST(StreamModelInferenceScheduler, SeedEnforcesCadenceAcrossInitializerWarmup) {
  StreamModelInferenceScheduler scheduler(5.0);
  scheduler.seed(40.0);

  EXPECT_TRUE(scheduler.seeded());
  EXPECT_FALSE(scheduler.should_request(40.1, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_TRUE(scheduler.should_request(40.2, StreamVinsMarginalization::MARGIN_OLD));
  EXPECT_THROW(scheduler.seed(std::numeric_limits<double>::infinity()), std::invalid_argument);
}

TEST(StreamModelInferenceScheduler, ResetRearmsFirstRetainedKeyframe) {
  StreamModelInferenceScheduler scheduler(5.0);
  scheduler.seed(40.0);
  ASSERT_FALSE(scheduler.should_request(40.1, StreamVinsMarginalization::MARGIN_OLD));

  scheduler.reset();

  EXPECT_FALSE(scheduler.seeded());
  EXPECT_TRUE(scheduler.should_request(1.0, StreamVinsMarginalization::MARGIN_OLD));
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
