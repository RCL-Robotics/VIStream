#include <gtest/gtest.h>

#include "Propagator.h"
#include "State.h"

using namespace ov_msckf;

namespace {

class TestPropagator : public Propagator {
public:
  explicit TestPropagator(double gravity_mag) : Propagator(gravity_mag) {}
};

std::shared_ptr<State> make_state() {
  StateOptions options;
  auto state = std::make_shared<State>(options);
  state->_timestamp = 0.0;

  Eigen::Matrix<double, 16, 1> value = Eigen::Matrix<double, 16, 1>::Zero();
  value(3) = 1.0;
  value.block<3, 1>(4, 0) << 0.4, -0.3, 0.2;
  value.block<3, 1>(7, 0) << 0.7, 0.1, -0.2;
  value.block<3, 1>(10, 0) << 0.01, -0.02, 0.015;
  value.block<3, 1>(13, 0) << 0.1, -0.05, 0.08;
  state->_imu->set_value(value);
  return state;
}

void feed_test_imu(TestPropagator &propagator) {
  for (int index = 0; index <= 12; ++index) {
    ov_core::ImuData data;
    data.timestamp = 0.01 * index;
    data.wm << 0.12 + 0.001 * index, -0.08 + 0.002 * index, 0.04 - 0.0005 * index;
    data.am << 0.3 + 0.01 * index, -0.2 + 0.004 * index, 9.7 - 0.003 * index;
    propagator.feed_imu(data);
  }
}

void expect_same_state(const Eigen::Matrix<double, 13, 1> &mean_only, const Eigen::Matrix<double, 13, 1> &other) {
  const Eigen::Matrix<double, 13, 1> difference = mean_only - other;
  EXPECT_TRUE((mean_only.block<4, 1>(0, 0).isApprox(other.block<4, 1>(0, 0), 1e-14)))
      << difference.transpose();
  EXPECT_TRUE((mean_only.block<3, 1>(4, 0).isApprox(other.block<3, 1>(4, 0), 1e-14)))
      << difference.transpose();
  EXPECT_TRUE((mean_only.block<3, 1>(7, 0).isApprox(other.block<3, 1>(7, 0), 1e-14)))
      << difference.transpose();
  EXPECT_TRUE((mean_only.block<3, 1>(10, 0).isApprox(other.block<3, 1>(10, 0), 1e-14)))
      << difference.transpose();
}

} // namespace

TEST(PropagatorFastMean, DoesNotRequireCovarianceRegistration) {
  auto state = make_state();
  TestPropagator propagator(9.81);
  feed_test_imu(propagator);

  Eigen::Matrix<double, 13, 1> mean_only;
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.05, mean_only));
  EXPECT_TRUE(mean_only.allFinite());
}

TEST(PropagatorFastMean, PublicationMatchesAuthoritativePropagationWithCameraImuOffset) {
  auto state = make_state();
  Eigen::VectorXd time_offset(1);
  time_offset << 0.005;
  state->_calib_dt_CAMtoIMU->set_value(time_offset);
  TestPropagator direct_publication_propagator(9.81);
  feed_test_imu(direct_publication_propagator);
  Eigen::Matrix<double, 13, 1> direct_publication;
  ASSERT_TRUE(direct_publication_propagator.fast_state_propagate(state, 0.085, direct_publication));

  TestPropagator authoritative_propagator(9.81);
  feed_test_imu(authoritative_propagator);
  Eigen::Matrix<double, 13, 1> authoritative_mean;
  ASSERT_TRUE(authoritative_propagator.propagate_mean_from_state(state, 0.08, authoritative_mean));
  expect_same_state(direct_publication, authoritative_mean);
}

TEST(PropagatorFastMean, PublicationCacheUsesImuClockWithPositiveOffset) {
  auto state = make_state();
  Eigen::VectorXd time_offset(1);
  time_offset << 0.005;
  state->_calib_dt_CAMtoIMU->set_value(time_offset);
  TestPropagator propagator(9.81);
  feed_test_imu(propagator);

  Eigen::Matrix<double, 13, 1> first_publication;
  Eigen::Matrix<double, 13, 1> second_publication;
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.006, first_publication));
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.007, second_publication));
  EXPECT_TRUE(second_publication.allFinite());

  TestPropagator direct_publication_propagator(9.81);
  feed_test_imu(direct_publication_propagator);
  Eigen::Matrix<double, 13, 1> direct_publication;
  ASSERT_TRUE(direct_publication_propagator.fast_state_propagate(state, 0.007, direct_publication));
  TestPropagator authoritative_propagator(9.81);
  feed_test_imu(authoritative_propagator);
  Eigen::Matrix<double, 13, 1> authoritative_mean;
  ASSERT_TRUE(authoritative_propagator.propagate_mean_from_state(state, 0.002, authoritative_mean));
  expect_same_state(direct_publication, authoritative_mean);
}

TEST(PropagatorFastMean, InvalidateCacheReloadsInitializedState) {
  auto state = make_state();
  TestPropagator propagator(9.81);
  feed_test_imu(propagator);

  Eigen::Matrix<double, 13, 1> old_mean;
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.03, old_mean));

  Eigen::Matrix<double, 16, 1> updated_value = state->_imu->value();
  updated_value.block<3, 1>(4, 0) << 5.0, -3.0, 1.5;
  updated_value.block<3, 1>(7, 0) << -0.4, 0.8, 0.3;
  updated_value.block<3, 1>(10, 0) << -0.04, 0.03, 0.02;
  updated_value.block<3, 1>(13, 0) << -0.2, 0.15, -0.1;
  state->_timestamp = 0.04;
  state->_imu->set_value(updated_value);
  propagator.invalidate_cache();

  Eigen::Matrix<double, 13, 1> reset_mean;
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.08, reset_mean));

  TestPropagator fresh_propagator(9.81);
  feed_test_imu(fresh_propagator);
  Eigen::Matrix<double, 13, 1> fresh_mean;
  ASSERT_TRUE(fresh_propagator.fast_state_propagate(state, 0.08, fresh_mean));
  expect_same_state(reset_mean, fresh_mean);
  EXPECT_GT((reset_mean.block<3, 1>(4, 0) - old_mean.block<3, 1>(4, 0)).norm(), 1.0);
}

TEST(PropagatorFastMean, AuthoritativePropagationIgnoresAdvancedPublicationCache) {
  auto state = make_state();
  TestPropagator propagator(9.81);
  feed_test_imu(propagator);

  Eigen::Matrix<double, 13, 1> publication_mean;
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.09, publication_mean));

  Eigen::Matrix<double, 13, 1> reversed_cache_mean;
  EXPECT_FALSE(propagator.fast_state_propagate(state, 0.07, reversed_cache_mean));

  Eigen::Matrix<double, 13, 1> authoritative_mean;
  const double state_timestamp_before = state->_timestamp;
  const Eigen::MatrixXd state_value_before = state->_imu->value();
  ASSERT_TRUE(propagator.propagate_mean_from_state(state, 0.07, authoritative_mean));
  EXPECT_DOUBLE_EQ(state_timestamp_before, state->_timestamp);
  EXPECT_TRUE(state_value_before.isApprox(state->_imu->value(), 0.0));

  TestPropagator fresh_propagator(9.81);
  feed_test_imu(fresh_propagator);
  Eigen::Matrix<double, 13, 1> fresh_mean;
  ASSERT_TRUE(fresh_propagator.propagate_mean_from_state(state, 0.07, fresh_mean));
  expect_same_state(authoritative_mean, fresh_mean);
  EXPECT_GT((publication_mean.block<3, 1>(4, 0) - authoritative_mean.block<3, 1>(4, 0)).norm(), 1e-4);

  Eigen::Matrix<double, 13, 1> continued_publication;
  ASSERT_TRUE(propagator.fast_state_propagate(state, 0.10, continued_publication));
  TestPropagator publication_baseline(9.81);
  feed_test_imu(publication_baseline);
  Eigen::Matrix<double, 13, 1> baseline_mean;
  ASSERT_TRUE(publication_baseline.fast_state_propagate(state, 0.09, baseline_mean));
  ASSERT_TRUE(publication_baseline.fast_state_propagate(state, 0.10, baseline_mean));
  expect_same_state(continued_publication, baseline_mean);
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
