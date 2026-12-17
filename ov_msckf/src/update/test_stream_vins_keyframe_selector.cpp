#include "update/StreamVinsKeyframeSelector.h"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ov_msckf {
namespace {

StreamVinsKeyframeSelector::FeatureMap make_frame(size_t first_id, size_t count, double x) {
  StreamVinsKeyframeSelector::FeatureMap features;
  for (size_t index = 0; index < count; ++index)
    features.emplace(first_id + index, StreamVinsNormalizedPoint{x, 0.0});
  return features;
}

TEST(StreamVinsKeyframeSelector, DefaultsMatchVinsMono) {
  StreamVinsKeyframeSelector selector;

  EXPECT_DOUBLE_EQ(selector.options().candidate_frequency, 10.0);
  EXPECT_EQ(selector.options().minimum_continuous_tracks, 20u);
  EXPECT_DOUBLE_EQ(selector.options().parallax_pixels, 10.0);
  EXPECT_DOUBLE_EQ(selector.options().reference_focal, 460.0);
  EXPECT_DOUBLE_EQ(selector.normalized_parallax_threshold(), 10.0 / 460.0);
}

TEST(StreamVinsCandidateCadence, PreviewIsPureAndAdmissionOwnsState) {
  StreamVinsCandidateCadence cadence(10.0);
  cadence.seed_published_frame(100.0);

  EXPECT_FALSE(cadence.due(100.05));
  EXPECT_TRUE(cadence.due(100.10));
  EXPECT_TRUE(cadence.due(100.10));
  EXPECT_EQ(cadence.published_count_since_epoch(), 1u);
  EXPECT_TRUE(cadence.admit(100.10));
  EXPECT_EQ(cadence.published_count_since_epoch(), 2u);
  EXPECT_FALSE(cadence.due(100.10));
}

TEST(StreamVinsCandidateCadence, OxfordTimestampQuantizationTracksAnchoredSlots) {
  StreamVinsCandidateCadence cadence(10.0);
  const double start = 1710338101.093247;
  const double source_period = 0.049998975;
  cadence.seed_published_frame(start);

  std::vector<double> admitted;
  for (size_t frame = 1; frame <= 200; ++frame) {
    const double timestamp = start + static_cast<double>(frame) * source_period;
    if (cadence.admit(timestamp))
      admitted.push_back(timestamp);
  }

  ASSERT_EQ(admitted.size(), 99u);
  for (size_t index = 0; index < admitted.size(); ++index) {
    const double due = start + static_cast<double>(index + 1) * 0.1;
    EXPECT_GE(admitted[index], due - 11e-6);
    EXPECT_LT(admitted[index], due + 0.05);
  }
  EXPECT_NEAR(static_cast<double>(admitted.size()) / (admitted.back() - start), 10.0, 0.11);
}

TEST(StreamVinsCandidateCadence, UsesSlotBoundaryWithTenMicrosecondTolerance) {
  StreamVinsCandidateCadence cadence(10.0);
  cadence.seed_published_frame(100.0);

  EXPECT_FALSE(cadence.due(100.099980));
  EXPECT_TRUE(cadence.due(100.099995));
}

TEST(StreamVinsCandidateCadence, CarriesVinsAverageRateAcrossIrregularFrames) {
  StreamVinsCandidateCadence cadence(10.0);
  cadence.seed_published_frame(100.0);

  EXPECT_TRUE(cadence.admit(100.12));
  EXPECT_FALSE(cadence.admit(100.18));
  EXPECT_TRUE(cadence.admit(100.20));
  EXPECT_FALSE(cadence.admit(100.25));
  EXPECT_TRUE(cadence.admit(100.30));
}

TEST(StreamVinsCandidateCadence, CatchesUpAfterADroppedSourceFrameLikeVins) {
  StreamVinsCandidateCadence cadence(10.0);
  cadence.seed_published_frame(100.0);

  EXPECT_TRUE(cadence.admit(100.15));
  EXPECT_TRUE(cadence.admit(100.20));
  EXPECT_FALSE(cadence.admit(100.25));
  EXPECT_TRUE(cadence.admit(100.30));
}

TEST(StreamVinsCandidateCadence, ResetAndInputValidationAreExplicit) {
  EXPECT_THROW(StreamVinsCandidateCadence(0.0), std::invalid_argument);
  EXPECT_THROW(StreamVinsCandidateCadence(std::numeric_limits<double>::infinity()), std::invalid_argument);

  StreamVinsCandidateCadence cadence;
  EXPECT_FALSE(cadence.due(std::numeric_limits<double>::quiet_NaN()));
  EXPECT_FALSE(cadence.due(std::numeric_limits<double>::infinity()));
  EXPECT_THROW(cadence.seed_published_frame(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
  EXPECT_TRUE(cadence.admit(5.0));
  EXPECT_FALSE(cadence.due(5.0));
  EXPECT_FALSE(cadence.due(4.0));
  cadence.reset();
  EXPECT_TRUE(cadence.due(5.0));
}

TEST(StreamVinsKeyframeSelector, RejectsInvalidOptions) {
  const auto expect_invalid = [](const StreamVinsKeyframeSelector::Options &options) {
    EXPECT_THROW(StreamVinsKeyframeSelector selector(options), std::invalid_argument);
  };
  StreamVinsKeyframeSelector::Options options;

  options.candidate_frequency = 0.0;
  expect_invalid(options);
  options = StreamVinsKeyframeSelector::Options{};
  options.candidate_frequency = std::numeric_limits<double>::infinity();
  expect_invalid(options);
  options = StreamVinsKeyframeSelector::Options{};
  options.candidate_frequency = std::numeric_limits<double>::quiet_NaN();
  expect_invalid(options);

  options = StreamVinsKeyframeSelector::Options{};
  options.minimum_continuous_tracks = 0;
  expect_invalid(options);

  options = StreamVinsKeyframeSelector::Options{};
  options.parallax_pixels = -1.0;
  expect_invalid(options);
  options = StreamVinsKeyframeSelector::Options{};
  options.parallax_pixels = std::numeric_limits<double>::quiet_NaN();
  expect_invalid(options);

  options = StreamVinsKeyframeSelector::Options{};
  options.reference_focal = 0.0;
  expect_invalid(options);
  options = StreamVinsKeyframeSelector::Options{};
  options.reference_focal = std::numeric_limits<double>::infinity();
  expect_invalid(options);

  options = StreamVinsKeyframeSelector::Options{};
  options.parallax_pixels = std::numeric_limits<double>::max();
  options.reference_focal = std::numeric_limits<double>::min();
  expect_invalid(options);
}

TEST(StreamVinsKeyframeSelector, UsesConfiguredTrackAndParallaxThresholds) {
  StreamVinsKeyframeSelector::Options options;
  options.candidate_frequency = 5.0;
  options.minimum_continuous_tracks = 3;
  options.parallax_pixels = 8.0;
  options.reference_focal = 400.0;
  const double threshold = 8.0 / 400.0;

  StreamVinsKeyframeSelector below_threshold(options);
  below_threshold.push_frame(make_frame(0, 3, 0.0));
  below_threshold.push_frame(make_frame(0, 3, 0.5 * threshold));
  const auto margin_second_newest = below_threshold.push_frame(make_frame(0, 3, 0.5 * threshold));
  EXPECT_EQ(margin_second_newest.marginalization, StreamVinsMarginalization::MARGIN_SECOND_NEW);
  EXPECT_EQ(margin_second_newest.continuous_track_count, 3u);
  EXPECT_NEAR(margin_second_newest.mean_normalized_parallax, 0.5 * threshold, 1e-15);

  StreamVinsKeyframeSelector at_threshold(options);
  at_threshold.push_frame(make_frame(0, 3, 0.0));
  at_threshold.push_frame(make_frame(0, 3, threshold));
  const auto margin_old = at_threshold.push_frame(make_frame(0, 3, threshold));
  EXPECT_EQ(margin_old.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(margin_old.continuous_track_count, 3u);
  EXPECT_NEAR(margin_old.mean_normalized_parallax, threshold, 1e-15);
}

TEST(StreamVinsKeyframeSelector, FirstTwoFramesAlwaysMarginOld) {
  StreamVinsKeyframeSelector selector;

  const auto first = selector.push_frame(make_frame(0, 20, 0.0));
  EXPECT_EQ(first.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(first.continuous_track_count, 0u);

  const auto second = selector.push_frame(make_frame(0, 20, 0.0));
  EXPECT_EQ(second.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(second.continuous_track_count, 20u);
  EXPECT_EQ(second.parallax_sample_count, 0u);
}

TEST(StreamVinsKeyframeSelector, FewerThanTwentyContinuousTracksForcesMarginOld) {
  StreamVinsKeyframeSelector selector;
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.push_frame(make_frame(0, 20, 0.0));

  const auto decision = selector.push_frame(make_frame(0, 19, 0.0));

  EXPECT_EQ(decision.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(decision.continuous_track_count, 19u);
  EXPECT_EQ(decision.parallax_sample_count, 0u);
}

TEST(StreamVinsKeyframeSelector, MissingPriorPairSamplesForcesMarginOld) {
  StreamVinsKeyframeSelector selector;
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.push_frame(make_frame(100, 20, 0.0));

  const auto decision = selector.push_frame(make_frame(100, 20, 0.0));

  EXPECT_EQ(decision.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(decision.continuous_track_count, 20u);
  EXPECT_EQ(decision.parallax_sample_count, 0u);
}

TEST(StreamVinsKeyframeSelector, ThresholdIsInclusiveForMarginOld) {
  StreamVinsKeyframeSelector selector;
  const double threshold = selector.normalized_parallax_threshold();
  selector.push_frame(make_frame(0, 1, 0.0));
  selector.push_frame(make_frame(0, 20, threshold));

  const auto decision = selector.push_frame(make_frame(0, 20, threshold));

  EXPECT_EQ(decision.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(decision.parallax_sample_count, 1u);
  EXPECT_NEAR(decision.mean_normalized_parallax, threshold, 1e-15);
}

TEST(StreamVinsKeyframeSelector, MeanParallaxBelowThresholdMarginsSecondNewest) {
  StreamVinsKeyframeSelector selector;
  const double threshold = selector.normalized_parallax_threshold();
  auto middle = make_frame(0, 10, 0.5 * threshold);
  const auto larger_motion = make_frame(10, 10, 1.25 * threshold);
  middle.insert(larger_motion.begin(), larger_motion.end());
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.push_frame(std::move(middle));

  const auto decision = selector.push_frame(make_frame(0, 20, 0.0));

  EXPECT_EQ(decision.marginalization, StreamVinsMarginalization::MARGIN_SECOND_NEW);
  EXPECT_EQ(decision.parallax_sample_count, 20u);
  EXPECT_NEAR(decision.mean_normalized_parallax, 0.875 * threshold, 1e-15);
}

TEST(StreamVinsKeyframeSelector, DecisionUsesPreviousTwoFramesNotCurrentMotion) {
  StreamVinsKeyframeSelector selector;
  const double threshold = selector.normalized_parallax_threshold();
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.push_frame(make_frame(0, 20, 0.5 * threshold));

  const auto decision = selector.push_frame(make_frame(0, 20, 100.0 * threshold));

  EXPECT_EQ(decision.marginalization, StreamVinsMarginalization::MARGIN_SECOND_NEW);
  EXPECT_NEAR(decision.mean_normalized_parallax, 0.5 * threshold, 1e-15);
}

TEST(StreamVinsKeyframeSelector, SecondNewestMarginKeepsOlderParallaxReference) {
  StreamVinsKeyframeSelector selector;
  const double threshold = selector.normalized_parallax_threshold();
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.push_frame(make_frame(0, 20, 0.4 * threshold));

  const auto remove_second_newest = selector.push_frame(make_frame(0, 20, 1.2 * threshold));
  ASSERT_EQ(remove_second_newest.marginalization, StreamVinsMarginalization::MARGIN_SECOND_NEW);

  const auto keep_second_newest = selector.push_frame(make_frame(0, 20, 1.2 * threshold));
  EXPECT_EQ(keep_second_newest.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_NEAR(keep_second_newest.mean_normalized_parallax, 1.2 * threshold, 1e-15);
}

TEST(StreamVinsKeyframeSelector, ResetRestoresWarmupState) {
  StreamVinsKeyframeSelector selector;
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.push_frame(make_frame(0, 20, 0.0));
  selector.reset();

  EXPECT_EQ(selector.frame_count(), 0u);
  const auto decision = selector.push_frame(make_frame(0, 20, 1.0));
  EXPECT_EQ(decision.marginalization, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_EQ(decision.continuous_track_count, 0u);
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
