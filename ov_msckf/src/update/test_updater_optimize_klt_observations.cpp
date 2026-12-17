#include "update/UpdaterOptimize.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <unordered_set>

#include "feat/Feature.h"

namespace ov_msckf {
namespace {

class ExposedUpdaterOptimize : public UpdaterOptimize {
public:
  using UpdaterOptimize::KltObservation;
  using UpdaterOptimize::KltObservationCache;
  using UpdaterOptimize::KltObservationVector;
  using UpdaterOptimize::build_active_klt_observation_cache;
  using UpdaterOptimize::collect_active_klt_observations;
  using UpdaterOptimize::klt_observations_touch_timestamp;
  using UpdaterOptimize::klt_track_is_usable;
  using UpdaterOptimize::klt_track_should_marginalize;
};

Eigen::VectorXf pixel(float x, float y) {
  Eigen::VectorXf uv(2);
  uv << x, y;
  return uv;
}

Eigen::VectorXf normalized(float x, float y) {
  Eigen::VectorXf uv(2);
  uv << x, y;
  return uv;
}

TEST(UpdaterOptimizeKltObservations, CollectsEveryActiveRawMeasurementWithoutModelAssociation) {
  ov_core::Feature feature;
  feature.timestamps[0] = {1.0, 2.0, 3.0};
  feature.uvs[0] = {pixel(10.0f, 11.0f), pixel(20.0f, 21.0f), pixel(30.0f, 31.0f)};
  feature.uvs_norm[0] = {normalized(0.10f, 0.11f), normalized(0.20f, 0.21f), normalized(0.30f, 0.31f)};
  feature.timestamps[1] = {2.0, 4.0};
  feature.uvs[1] = {pixel(40.0f, 41.0f), pixel(50.0f, 51.0f)};
  feature.uvs_norm[1] = {normalized(0.40f, 0.41f), normalized(0.50f, 0.51f)};

  auto observations = ExposedUpdaterOptimize::collect_active_klt_observations(feature, {1.0, 2.0, 3.0}, {0, 1});
  std::sort(observations.begin(), observations.end(), [](const auto &lhs, const auto &rhs) {
    return lhs.camera_id == rhs.camera_id ? lhs.timestamp < rhs.timestamp : lhs.camera_id < rhs.camera_id;
  });

  ASSERT_EQ(observations.size(), 4u);
  EXPECT_EQ(observations[0].camera_id, 0u);
  EXPECT_DOUBLE_EQ(observations[0].timestamp, 1.0);
  EXPECT_TRUE(observations[0].uv.isApprox(Eigen::Vector2d(10.0, 11.0)));
  EXPECT_EQ(observations[1].camera_id, 0u);
  EXPECT_DOUBLE_EQ(observations[1].timestamp, 2.0);
  EXPECT_EQ(observations[2].camera_id, 0u);
  EXPECT_DOUBLE_EQ(observations[2].timestamp, 3.0);
  EXPECT_EQ(observations[3].camera_id, 1u);
  EXPECT_DOUBLE_EQ(observations[3].timestamp, 2.0);
}

TEST(UpdaterOptimizeKltObservations, IgnoresUnavailableCamerasAndMalformedMeasurements) {
  ov_core::Feature feature;
  feature.timestamps[0] = {1.0, 2.0, 3.0};
  feature.uvs[0] = {pixel(10.0f, 11.0f), pixel(std::numeric_limits<float>::quiet_NaN(), 21.0f)};
  feature.uvs_norm[0] = {normalized(0.10f, 0.11f), normalized(0.20f, 0.21f)};
  feature.timestamps[1] = {1.0};
  feature.uvs[1] = {pixel(30.0f, 31.0f)};
  feature.uvs_norm[1] = {normalized(0.30f, 0.31f)};

  const auto observations = ExposedUpdaterOptimize::collect_active_klt_observations(feature, {1.0, 2.0, 3.0}, {0});

  ASSERT_EQ(observations.size(), 1u);
  EXPECT_EQ(observations.front().camera_id, 0u);
  EXPECT_DOUBLE_EQ(observations.front().timestamp, 1.0);
}

TEST(UpdaterOptimizeKltObservations, OldestTouchDependsOnRawKltTimestamp) {
  ov_core::Feature feature;
  feature.timestamps[0] = {1.0, 2.0};
  feature.uvs[0] = {pixel(10.0f, 11.0f), pixel(20.0f, 21.0f)};
  feature.uvs_norm[0] = {normalized(0.10f, 0.11f), normalized(0.20f, 0.21f)};
  const auto observations = ExposedUpdaterOptimize::collect_active_klt_observations(feature, {1.0, 2.0}, {0});

  EXPECT_TRUE(ExposedUpdaterOptimize::klt_track_is_usable(observations));
  EXPECT_TRUE(ExposedUpdaterOptimize::klt_observations_touch_timestamp(observations, 1.0));
  EXPECT_TRUE(ExposedUpdaterOptimize::klt_observations_touch_timestamp(observations, 2.0 + 5e-10));
  EXPECT_FALSE(ExposedUpdaterOptimize::klt_observations_touch_timestamp(observations, 3.0));
  EXPECT_TRUE(ExposedUpdaterOptimize::klt_track_should_marginalize(observations, 1.0));
  EXPECT_FALSE(ExposedUpdaterOptimize::klt_track_should_marginalize(observations, 3.0));
}

TEST(UpdaterOptimizeKltObservations, DoesNotCreateAnUnconstrainedLandmark) {
  ov_core::Feature feature;
  feature.timestamps[0] = {1.0};
  feature.uvs[0] = {pixel(10.0f, 11.0f)};
  feature.uvs_norm[0] = {normalized(0.10f, 0.11f)};
  const auto observations = ExposedUpdaterOptimize::collect_active_klt_observations(feature, {1.0}, {0});

  EXPECT_FALSE(ExposedUpdaterOptimize::klt_track_is_usable(observations));
  EXPECT_FALSE(ExposedUpdaterOptimize::klt_track_should_marginalize(observations, 1.0));
}

TEST(UpdaterOptimizeKltObservations, PerUpdateCachePreservesEveryObservationAndOneEntryPerFeature) {
  auto feature = std::make_shared<ov_core::Feature>();
  feature->timestamps[0] = {1.0, 2.0, 3.0};
  feature->uvs[0] = {pixel(10.0f, 11.0f), pixel(20.0f, 21.0f), pixel(30.0f, 31.0f)};
  feature->uvs_norm[0] = {normalized(0.10f, 0.11f), normalized(0.20f, 0.21f), normalized(0.30f, 0.31f)};

  const std::vector<std::shared_ptr<ov_core::Feature>> features = {feature, feature, nullptr};
  const auto cache = ExposedUpdaterOptimize::build_active_klt_observation_cache(features, {1.0, 2.0, 3.0}, {0});

  ASSERT_EQ(cache.size(), 1u);
  const auto cached = cache.find(feature.get());
  ASSERT_NE(cached, cache.end());
  ASSERT_EQ(cached->second.size(), 3u);
  EXPECT_DOUBLE_EQ(cached->second[0].timestamp, 1.0);
  EXPECT_DOUBLE_EQ(cached->second[1].timestamp, 2.0);
  EXPECT_DOUBLE_EQ(cached->second[2].timestamp, 3.0);
  EXPECT_TRUE(cached->second[0].uv.isApprox(Eigen::Vector2d(10.0, 11.0)));
  EXPECT_FLOAT_EQ(static_cast<float>(cached->second[1].uv_norm.x()), 0.20f);
  EXPECT_FLOAT_EQ(static_cast<float>(cached->second[1].uv_norm.y()), 0.21f);
  EXPECT_TRUE(cached->second[2].uv.isApprox(Eigen::Vector2d(30.0, 31.0)));
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
