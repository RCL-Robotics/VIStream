#include "feat/FeatureDatabase.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

#include "feat/Feature.h"

namespace ov_core {
namespace {

void addObservation(FeatureDatabase &database, size_t feature_id, double timestamp, size_t camera_id, float coordinate = 1.0f) {
  database.update_feature(feature_id, timestamp, camera_id, coordinate, coordinate + 1.0f, coordinate + 2.0f, coordinate + 3.0f);
}

std::vector<double> timestampsForCamera(const Feature &feature, size_t camera_id) {
  const auto camera = feature.timestamps.find(camera_id);
  return camera == feature.timestamps.end() ? std::vector<double>() : camera->second;
}

TEST(FeatureDatabaseSlide, SnapshotIsDeepDetachedAndTimestampSortedByFeatureId) {
  FeatureDatabase database;
  addObservation(database, 20, 1.0, 0, 20.0f);
  addObservation(database, 10, 1.0, 1, 10.0f);

  const FeatureTrackSnapshots snapshot = database.snapshot_tracks();
  ASSERT_EQ(snapshot.size(), 2u);
  EXPECT_EQ(snapshot[0].feature_id(), 10u);
  EXPECT_EQ(snapshot[1].feature_id(), 20u);
  ASSERT_EQ(snapshot[0].observation_count(), 1u);
  ASSERT_EQ(snapshot[0].timestamps().at(1).size(), 1u);
  EXPECT_DOUBLE_EQ(snapshot[0].timestamps().at(1).front(), 1.0);
  EXPECT_FLOAT_EQ(snapshot[0].uvs().at(1).front()(0), 10.0f);

  addObservation(database, 10, 2.0, 1, 30.0f);
  EXPECT_TRUE(database.retire_feature(20));

  EXPECT_EQ(snapshot[0].observation_count(), 1u);
  EXPECT_EQ(snapshot[1].observation_count(), 1u);
  EXPECT_DOUBLE_EQ(snapshot[0].timestamps().at(1).front(), 1.0);
  EXPECT_FLOAT_EQ(snapshot[0].uvs().at(1).front()(0), 10.0f);
}

TEST(FeatureDatabaseSlide, CleanupBeforeIsStrictAndRemovesEmptyTracks) {
  FeatureDatabase database;
  addObservation(database, 1, 1.0, 0);
  addObservation(database, 1, 2.0, 0);
  addObservation(database, 2, 1.0, 1);

  EXPECT_EQ(database.cleanup_measurements_before(2.0), 2u);
  EXPECT_EQ(database.size(), 1u);

  Feature retained;
  ASSERT_TRUE(database.get_feature_clone(1, retained));
  EXPECT_EQ(timestampsForCamera(retained, 0), std::vector<double>({2.0}));
  EXPECT_FALSE(database.get_feature_clone(2, retained));
}

TEST(FeatureDatabaseSlide, OldSlideUsesExactTouchForVinsRetirementAcrossCameras) {
  FeatureDatabase database;
  addObservation(database, 1, 1.0, 0);
  addObservation(database, 1, 1.5, 0);
  addObservation(database, 1, 2.0, 1);
  addObservation(database, 2, 1.0, 0);
  addObservation(database, 2, 2.0, 1);
  addObservation(database, 3, 0.5, 0);
  addObservation(database, 3, 2.0, 1);
  addObservation(database, 4, 0.5, 0);

  const FeatureSlideResult result = database.slide_old_and_report(1.0);

  EXPECT_EQ(result.observations_removed, 4u);
  EXPECT_EQ(result.retired_feature_ids, std::vector<size_t>({2, 4}));
  EXPECT_EQ(database.size(), 2u);

  Feature retained;
  ASSERT_TRUE(database.get_feature_clone(1, retained));
  EXPECT_EQ(timestampsForCamera(retained, 0), std::vector<double>({1.5}));
  EXPECT_EQ(timestampsForCamera(retained, 1), std::vector<double>({2.0}));
  ASSERT_TRUE(database.get_feature_clone(3, retained));
  EXPECT_EQ(timestampsForCamera(retained, 1), std::vector<double>({2.0}));
}

TEST(FeatureDatabaseSlide, SecondNewSlideRetiresOnlyTouchedTracksThatBecomeEmpty) {
  FeatureDatabase database;
  addObservation(database, 10, 2.0, 0);
  addObservation(database, 10, 2.0, 1);
  addObservation(database, 11, 2.0, 0);
  addObservation(database, 11, 3.0, 1);
  addObservation(database, 12, 3.0, 0);

  const FeatureSlideResult result = database.slide_second_new_and_report(2.0);

  EXPECT_EQ(result.observations_removed, 3u);
  EXPECT_EQ(result.retired_feature_ids, std::vector<size_t>({10}));
  EXPECT_EQ(database.size(), 2u);

  Feature retained;
  ASSERT_TRUE(database.get_feature_clone(11, retained));
  EXPECT_EQ(timestampsForCamera(retained, 1), std::vector<double>({3.0}));
  ASSERT_TRUE(database.get_feature_clone(12, retained));
  EXPECT_EQ(timestampsForCamera(retained, 0), std::vector<double>({3.0}));
}

TEST(FeatureDatabaseSlide, ExplicitRetirementReportsOnlyExistingUniqueIds) {
  FeatureDatabase database;
  addObservation(database, 7, 1.0, 0);
  addObservation(database, 8, 1.0, 0);
  addObservation(database, 9, 1.0, 0);

  EXPECT_EQ(database.retire_features({9, 7, 9, 42}), std::vector<size_t>({7, 9}));
  EXPECT_FALSE(database.retire_feature(7));
  EXPECT_TRUE(database.retire_feature(8));
  EXPECT_EQ(database.size(), 0u);
}

} // namespace
} // namespace ov_core

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
