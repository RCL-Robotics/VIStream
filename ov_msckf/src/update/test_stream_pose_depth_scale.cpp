#include <cmath>
#include <map>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "update/StreamPoseDepthScale.h"

namespace {

using ov_msckf::StreamPoseDepthScale;
using Decision = ov_msckf::StreamPoseDepthScaleRecord::Decision;

/// Straight-line VIO and model camera centres with the given step lengths.
struct Track {
  std::map<double, Eigen::Vector3d> vio;
  std::vector<double> times;
  std::vector<Eigen::Vector3d> model;

  Track(const std::vector<double> &vio_steps, const std::vector<double> &model_steps) {
    double v = 0.0, m = 0.0;
    for (size_t i = 0; i <= vio_steps.size(); i++) {
      if (i > 0) {
        v += vio_steps[i - 1];
        m += model_steps[i - 1];
      }
      const double t = 0.4 * static_cast<double>(i);
      times.push_back(t);
      vio[t] = Eigen::Vector3d(v, 0.0, 0.0);
      model.emplace_back(m, 0.0, 0.0);
    }
  }

  StreamPoseDepthScale::CameraCentreLookup lookup() const {
    return [this](double t, Eigen::Vector3d *centre) {
      const auto found = vio.find(t);
      if (found == vio.end())
        return false;
      *centre = found->second;
      return true;
    };
  }
};

std::vector<ov_msckf::StreamPoseDepthScaleRecord> run(const Track &track, int window, uint32_t session = 3) {
  StreamPoseDepthScale scale;
  scale.window_intervals = window;
  std::vector<ov_msckf::StreamPoseDepthScaleRecord> records;
  for (size_t i = 0; i < track.times.size(); i++) {
    ov_msckf::StreamPoseDepthScaleRecord record;
    EXPECT_TRUE(scale.add(track.times[i], session, track.model[i], track.lookup(), &record));
    records.push_back(record);
  }
  return records;
}

/// The single-pair motion-only hold (the latest admissible step's dv/dh, held through
/// inadmissible steps), applied to the displacements recorded for each step.
std::vector<double> single_pair(const std::vector<ov_msckf::StreamPoseDepthScaleRecord> &records) {
  std::vector<double> held;
  double last = std::nan("");
  for (size_t i = 0; i < records.size(); i++) {
    const double v = records[i].vio_displacement_m, m = records[i].model_displacement;
    if (i > 0 && std::isfinite(v) && std::isfinite(m) && v > 0.0 && m > 0.0 && std::isfinite(v / m) && v / m > 0.0 &&
        v >= 0.05)
      last = v / m;
    held.push_back(last);
  }
  return held;
}

TEST(StreamPoseDepthScale, WindowOfOneReproducesSinglePairHold) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> uniform(0.0, 0.8);
  std::vector<double> vio_steps, model_steps;
  for (int i = 0; i < 300; i++) {
    vio_steps.push_back(i % 17 == 0 ? 0.01 : uniform(rng));
    model_steps.push_back(i % 23 == 0 ? 0.0 : uniform(rng));
  }
  const Track track(vio_steps, model_steps);
  const auto records = run(track, 1);
  const auto expected = single_pair(records);
  ASSERT_EQ(records.size(), expected.size());
  int accepted = 0;
  for (size_t i = 0; i < records.size(); i++) {
    if (std::isnan(expected[i])) {
      EXPECT_FALSE(records[i].applied_valid) << i;
    } else {
      ASSERT_TRUE(records[i].applied_valid) << i;
      EXPECT_EQ(records[i].applied_scale, expected[i]) << i; // bit-exact for one interval
    }
    accepted += records[i].decision == Decision::ACCEPTED;
  }
  EXPECT_GT(accepted, 200);
  EXPECT_LT(accepted, 300);
}

TEST(StreamPoseDepthScale, WindowOfOneMatchesSinglePairOnRecordedDisplacements) {
  const Track track({0.5, 0.01, 0.3, 0.0, 0.2}, {0.25, 0.4, 0.0, 0.3, 0.1});
  const auto records = run(track, 1);
  // Steps 1..5: 2.0 accepted, held (low motion), held (undefined ratio), held (zero VIO), 2.0 accepted.
  const std::vector<Decision> decisions = {Decision::NO_PREVIOUS_PAIR, Decision::ACCEPTED, Decision::NO_ADMISSIBLE_STEP,
                                           Decision::NO_ADMISSIBLE_STEP, Decision::NO_ADMISSIBLE_STEP,
                                           Decision::ACCEPTED};
  for (size_t i = 0; i < records.size(); i++) {
    EXPECT_EQ(records[i].decision, decisions[i]) << i;
    if (i == 0)
      continue;
    const double expected =
        records[i].vio_displacement_m / records[i].model_displacement; // only used when accepted
    if (records[i].decision == Decision::ACCEPTED) {
      EXPECT_DOUBLE_EQ(records[i].applied_scale, expected) << i;
    }
  }
  EXPECT_DOUBLE_EQ(records[4].applied_scale, records[1].applied_scale);
}

TEST(StreamPoseDepthScale, WindowSumsAdmissiblePathLengths) {
  const Track track({0.40, 0.42, 0.38, 0.41, 0.39}, {0.40, 0.30, 0.45, 0.38, 0.47});
  const auto window = run(track, 5);
  EXPECT_FALSE(window[0].applied_valid);
  EXPECT_NEAR(window[2].applied_scale, 0.82 / 0.70, 1e-12);
  EXPECT_NEAR(window[5].applied_scale, 2.0 / 2.0, 1e-12);
  EXPECT_EQ(window[5].window_admissible_steps, 5);
}

TEST(StreamPoseDepthScale, InadmissibleStepsAreExcludedAndScaleIsHeld) {
  const Track track({0.5, 0.01, 0.02, 0.01, 0.6}, {0.25, 0.5, 0.5, 0.5, 0.2});
  const auto records = run(track, 2);
  const std::vector<double> expected = {2.0, 2.0, 2.0, 2.0, 3.0};
  for (size_t i = 1; i < records.size(); i++)
    EXPECT_NEAR(records[i].applied_scale, expected[i - 1], 1e-12) << i;
  EXPECT_EQ(records[2].window_admissible_steps, 1);
  EXPECT_EQ(records[3].decision, Decision::NO_ADMISSIBLE_STEP);
  EXPECT_EQ(records[4].decision, Decision::NO_ADMISSIBLE_STEP);
  EXPECT_EQ(records[5].decision, Decision::ACCEPTED);
}

TEST(StreamPoseDepthScale, MotionThresholdIsInclusiveAndInitializationWaits) {
  const Track track({0.049, 0.05, 0.3}, {0.1, 0.1, 0.1});
  const auto records = run(track, 3);
  EXPECT_FALSE(records[1].applied_valid);
  EXPECT_EQ(records[1].decision, Decision::NO_ADMISSIBLE_STEP);
  EXPECT_NEAR(records[2].applied_scale, 0.5, 1e-12);
  EXPECT_NEAR(records[3].applied_scale, 0.35 / 0.2, 1e-12);
}

TEST(StreamPoseDepthScale, MissingVioCentreMakesTheIntervalInadmissible) {
  Track track({0.4, 0.4, 0.4}, {0.2, 0.2, 0.1});
  track.vio.erase(track.times[1]); // prediction 1 has no live VIO state
  const auto records = run(track, 2);
  EXPECT_FALSE(records[1].step_available);
  EXPECT_FALSE(records[2].step_available);
  EXPECT_FALSE(records[2].applied_valid);
  EXPECT_TRUE(records[3].step_available);
  EXPECT_NEAR(records[3].applied_scale, 4.0, 1e-12);
  EXPECT_EQ(records[3].window_admissible_steps, 1);
}

TEST(StreamPoseDepthScale, PredictionsWithoutVioCentresKeepTheLastScale) {
  // Predictions 3 to 6 arrive too late: their frames have left the optimizer snapshot.
  Track track({0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.6}, {0.2, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3, 0.2});
  for (size_t i = 3; i <= 6; i++)
    track.vio.erase(track.times[i]);
  const auto records = run(track, 2);
  EXPECT_NEAR(records[2].applied_scale, 2.0, 1e-12);
  for (size_t i = 3; i <= 7; i++) {
    EXPECT_FALSE(records[i].step_available) << i;
    EXPECT_TRUE(records[i].applied_valid) << i;
    EXPECT_NEAR(records[i].applied_scale, 2.0, 1e-12) << i;
  }
  // The window of two intervals has lost every admissible step, and the scale is still held.
  EXPECT_EQ(records[5].window_admissible_steps, 0);
  EXPECT_EQ(records[5].decision, Decision::NO_ADMISSIBLE_STEP);
  EXPECT_TRUE(records[8].step_available);
  EXPECT_NEAR(records[8].applied_scale, 3.0, 1e-12);
}

TEST(StreamPoseDepthScale, NewModelSessionRestartsTheTimeline) {
  const Track track({0.4, 0.4, 0.4}, {0.2, 0.2, 0.4});
  StreamPoseDepthScale scale;
  scale.window_intervals = 10;
  ov_msckf::StreamPoseDepthScaleRecord record;
  for (size_t i = 0; i < 3; i++)
    ASSERT_TRUE(scale.add(track.times[i], 1, track.model[i], track.lookup(), &record));
  EXPECT_NEAR(record.applied_scale, 2.0, 1e-12);
  ASSERT_TRUE(scale.add(track.times[3], 2, track.model[3], track.lookup(), &record));
  EXPECT_EQ(record.decision, Decision::NO_PREVIOUS_PAIR);
  EXPECT_FALSE(record.applied_valid);
  EXPECT_EQ(scale.session_epoch(), 2u);
}

TEST(StreamPoseDepthScale, OutOfOrderPredictionIsRejectedWithoutChangingState) {
  const Track track({0.4, 0.4}, {0.2, 0.4});
  StreamPoseDepthScale scale;
  ov_msckf::StreamPoseDepthScaleRecord record;
  ASSERT_TRUE(scale.add(track.times[0], 0, track.model[0], track.lookup(), &record));
  ASSERT_TRUE(scale.add(track.times[1], 0, track.model[1], track.lookup(), &record));
  EXPECT_FALSE(scale.add(track.times[1], 0, track.model[1], track.lookup(), &record));
  EXPECT_EQ(record.decision, Decision::OUT_OF_ORDER);
  EXPECT_FALSE(scale.add(track.times[0], 0, track.model[0], track.lookup(), &record));
  ASSERT_TRUE(scale.add(track.times[2], 0, track.model[2], track.lookup(), &record));
  EXPECT_NEAR(record.applied_scale, 0.8 / 0.6, 1e-12);
}

TEST(StreamPoseDepthScale, InvalidOptionsAndInputsAreRejected) {
  const Track track({0.4}, {0.2});
  ov_msckf::StreamPoseDepthScaleRecord record;
  for (int window : {0, -2}) {
    StreamPoseDepthScale scale;
    scale.window_intervals = window;
    EXPECT_FALSE(scale.add(track.times[0], 0, track.model[0], track.lookup(), &record));
  }
  StreamPoseDepthScale scale;
  scale.minimum_vio_displacement_m = 0.0;
  EXPECT_FALSE(scale.add(track.times[0], 0, track.model[0], track.lookup(), &record));
  scale.minimum_vio_displacement_m = 0.05;
  EXPECT_FALSE(scale.add(std::nan(""), 0, track.model[0], track.lookup(), &record));
  EXPECT_FALSE(scale.add(1.0, 0, Eigen::Vector3d(std::nan(""), 0.0, 0.0), track.lookup(), &record));
  EXPECT_EQ(record.decision, Decision::INVALID_INPUT);
  EXPECT_FALSE(scale.valid());
}

TEST(StreamPoseDepthScale, BothCentresAreReadAtTheNewerPrediction) {
  const Track track({0.4, 0.4}, {0.2, 0.2});
  std::vector<double> requested;
  const auto lookup = [&](double t, Eigen::Vector3d *centre) {
    requested.push_back(t);
    return track.lookup()(t, centre);
  };
  StreamPoseDepthScale scale;
  ov_msckf::StreamPoseDepthScaleRecord record;
  ASSERT_TRUE(scale.add(track.times[0], 0, track.model[0], lookup, &record));
  EXPECT_TRUE(requested.empty());
  ASSERT_TRUE(scale.add(track.times[1], 0, track.model[1], lookup, &record));
  ASSERT_EQ(requested.size(), 2u);
  EXPECT_DOUBLE_EQ(requested[0], track.times[1]);
  EXPECT_DOUBLE_EQ(requested[1], track.times[0]);
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
