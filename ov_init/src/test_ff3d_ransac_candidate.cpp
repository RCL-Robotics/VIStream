#include "ff3d/RansacCandidate.h"
#include "ff3d/RansacGatePolicy.h"
#include "ff3d/RansacSeed.h"

#include <gtest/gtest.h>

#include <limits>
#include <random>

namespace {

TEST(FF3DRansacCandidate, AcceptsFinitePositiveAndNegativeScale) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(7);
  const Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  const Eigen::Vector3d gravity(0.0, 0.0, 9.81);

  for (double scale : {-0.03, 0.03}) {
    state(0) = scale;
    EXPECT_TRUE(ov_init::ff3d_ransac_candidate_is_scoreable(state, velocity, gravity));
  }
}

TEST(FF3DRansacCandidate, RejectsDegenerateOrNonfiniteSolutions) {
  Eigen::VectorXd state = Eigen::VectorXd::Zero(7);
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d gravity(0.0, 0.0, 9.81);

  EXPECT_FALSE(ov_init::ff3d_ransac_candidate_is_scoreable(Eigen::VectorXd(), velocity, gravity));

  for (double scale : {0.0, -1e-13, 1e-13, -1e-12, 1e-12}) {
    state(0) = scale;
    EXPECT_FALSE(ov_init::ff3d_ransac_candidate_is_scoreable(state, velocity, gravity));
  }
  state(0) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(ov_init::ff3d_ransac_candidate_is_scoreable(state, velocity, gravity));
  state.setZero();
  state(0) = 1.0;
  velocity(1) = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(ov_init::ff3d_ransac_candidate_is_scoreable(state, velocity, gravity));
  velocity.setZero();
  gravity(2) = -std::numeric_limits<double>::infinity();
  EXPECT_FALSE(ov_init::ff3d_ransac_candidate_is_scoreable(state, velocity, gravity));
}

TEST(FF3DRansacSeed, FixedSeedProducesIdenticalSamples) {
  constexpr int configured_seed = 123456789;
  const std::uint32_t first_seed = ov_init::ff3d_ransac_resolve_seed(configured_seed);
  const std::uint32_t second_seed = ov_init::ff3d_ransac_resolve_seed(configured_seed);

  ASSERT_EQ(first_seed, second_seed);
  ASSERT_EQ(first_seed, static_cast<std::uint32_t>(configured_seed));

  std::mt19937 first_generator(first_seed);
  std::mt19937 second_generator(second_seed);
  std::uniform_int_distribution<int> first_distribution(0, 999);
  std::uniform_int_distribution<int> second_distribution(0, 999);
  for (int sample_index = 0; sample_index < 64; ++sample_index) {
    EXPECT_EQ(first_distribution(first_generator), second_distribution(second_generator));
  }
}

TEST(FF3DRansacSeed, RandomSeedCanBeReplayedThroughIntegerOption) {
  const std::uint32_t actual_seed = ov_init::ff3d_ransac_resolve_seed(-1);
  ASSERT_LE(actual_seed, static_cast<std::uint32_t>(std::numeric_limits<int>::max()));
  EXPECT_EQ(ov_init::ff3d_ransac_resolve_seed(static_cast<int>(actual_seed)), actual_seed);
}

TEST(FF3DRansacGate, ValidatesMinimumInlierRatio) {
  EXPECT_TRUE(ov_init::ff3d_ransac_min_inlier_ratio_valid(0.0));
  EXPECT_TRUE(ov_init::ff3d_ransac_min_inlier_ratio_valid(0.50));
  EXPECT_TRUE(ov_init::ff3d_ransac_min_inlier_ratio_valid(1.0));
  EXPECT_FALSE(ov_init::ff3d_ransac_min_inlier_ratio_valid(-0.01));
  EXPECT_FALSE(ov_init::ff3d_ransac_min_inlier_ratio_valid(1.01));
  EXPECT_FALSE(ov_init::ff3d_ransac_min_inlier_ratio_valid(std::numeric_limits<double>::quiet_NaN()));
}

TEST(FF3DRansacGate, AcceptsInlierRatioAtOrAboveMinimum) {
  EXPECT_TRUE(ov_init::ff3d_ransac_inlier_ratio_admissible(0.50, 0.50));
  EXPECT_TRUE(ov_init::ff3d_ransac_inlier_ratio_admissible(0.80, 0.50));
  EXPECT_FALSE(ov_init::ff3d_ransac_inlier_ratio_admissible(0.492, 0.50));
  EXPECT_FALSE(ov_init::ff3d_ransac_inlier_ratio_admissible(std::numeric_limits<double>::quiet_NaN(), 0.50));
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
