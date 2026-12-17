#include "update/UpdaterOptimize.h"

#include <gtest/gtest.h>

#include <memory>
#include <type_traits>
#include <utility>

namespace ov_msckf {
namespace {

class ExposedUpdaterOptimize final : public UpdaterOptimize {
public:
  ExposedUpdaterOptimize(UpdaterOptions &options)
      : UpdaterOptimize(options, 9.81, 1e-3, 1e-5, 1e-2, 1e-4) {}

  void add_frame(double timestamp, double seed) {
    auto block = std::make_shared<CloneBlocks>();
    block->ori[0] = 0.0;
    block->ori[1] = 0.0;
    block->ori[2] = 0.0;
    block->ori[3] = 1.0;
    for (int index = 0; index < 3; ++index) {
      block->pos[index] = seed + static_cast<double>(index);
      block->vel[index] = seed + 10.0 + static_cast<double>(index);
      block->bg[index] = seed + 20.0 + static_cast<double>(index);
      block->ba[index] = seed + 30.0 + static_cast<double>(index);
    }
    win[timestamp] = block;
  }

  void set_frame_position(double timestamp, const Eigen::Vector3d &position) {
    Eigen::Map<Eigen::Vector3d>(win.at(timestamp)->pos) = position;
  }

  /// Anchor the landmark's inverse depth in camera 0 of the host frame (identity extrinsics).
  void add_landmark(size_t feature_id, uint64_t generation, double host_timestamp, const Eigen::Vector3d &global_xyz,
                    bool active) {
    if (calib_blk.count(0) == 0) {
      auto calibration = std::make_shared<CalibBlocks>();
      Eigen::Map<Eigen::Vector4d>(calibration->ori) = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
      Eigen::Map<Eigen::Vector3d>(calibration->pos).setZero();
      calib_blk[0] = calibration;
    }
    auto landmark = std::unique_ptr<LandmarkBlocks>(new LandmarkBlocks());
    landmark->feature_id = feature_id;
    landmark->generation = generation;
    Eigen::Map<Eigen::Vector3d>(landmark->xyz) = global_xyz;
    const Eigen::Vector3d point_in_host = global_xyz - Eigen::Map<const Eigen::Vector3d>(win.at(host_timestamp)->pos);
    landmark->inverse_depth[0] = 1.0 / point_in_host.z();
    landmark->anchor_bearing = point_in_host / point_in_host.z();
    landmark->anchor_timestamp = host_timestamp;
    landmark->anchor_camera_id = 0;
    landmark->inverse_depth_initialized = true;
    landmark->initialized = true;
    landmark->status = active ? LandmarkStatus::ACTIVE : LandmarkStatus::FAILED;
    landmarks_[feature_id] = std::move(landmark);
  }

  void publish_solve_view() { publish_optimizer_state_view(); }

  void publish_slide_view(double timestamp) { publish_optimizer_state_view(timestamp); }

  size_t live_window_size() const { return win.size(); }
};

static_assert(std::is_same<decltype(std::declval<const ExposedUpdaterOptimize &>().optimizer_state_view()),
                           std::shared_ptr<const OptimizerStateView>>::value,
              "optimizer state snapshots must be immutable to readers");

TEST(OptimizerStateView, PublishesRevisionedImmutableSolveAndSlideSnapshots) {
  UpdaterOptions options;
  ExposedUpdaterOptimize updater(options);

  const auto initial_view = updater.optimizer_state_view();
  ASSERT_NE(initial_view, nullptr);
  EXPECT_EQ(initial_view->revision, 0u);
  EXPECT_TRUE(initial_view->empty());
  EXPECT_TRUE(std::isnan(initial_view->oldest_timestamp()));
  EXPECT_TRUE(std::isnan(initial_view->newest_timestamp()));

  updater.add_frame(3.0, 30.0);
  updater.add_frame(1.0, 10.0);
  updater.add_frame(2.0, 20.0);
  updater.add_landmark(9, 2, 1.0, Eigen::Vector3d(9.0, 2.0, 21.0), true);
  updater.add_landmark(3, 4, 1.0, Eigen::Vector3d(3.0, 4.0, 25.0), true);
  updater.add_landmark(7, 1, 1.0, Eigen::Vector3d(7.0, 1.0, 20.0), false);
  updater.publish_solve_view();

  const auto solve_view = updater.optimizer_state_view();
  ASSERT_NE(solve_view, nullptr);
  ASSERT_EQ(solve_view->revision, 1u);
  ASSERT_EQ(solve_view->frames.size(), 3u);
  EXPECT_DOUBLE_EQ(solve_view->oldest_timestamp(), 1.0);
  EXPECT_DOUBLE_EQ(solve_view->newest_timestamp(), 3.0);
  EXPECT_DOUBLE_EQ(solve_view->frames[0].timestamp, 1.0);
  EXPECT_DOUBLE_EQ(solve_view->frames[1].timestamp, 2.0);
  EXPECT_DOUBLE_EQ(solve_view->frames[2].timestamp, 3.0);
  ASSERT_NE(solve_view->find_frame(2.0), nullptr);
  EXPECT_TRUE(solve_view->find_frame(2.0)->p_IinG.isApprox(Eigen::Vector3d(20.0, 21.0, 22.0), 0.0));
  EXPECT_TRUE(solve_view->find_frame(2.0)->v_IinG.isApprox(Eigen::Vector3d(30.0, 31.0, 32.0), 0.0));
  EXPECT_TRUE(solve_view->find_frame(2.0)->bias_g.isApprox(Eigen::Vector3d(40.0, 41.0, 42.0), 0.0));
  EXPECT_TRUE(solve_view->find_frame(2.0)->bias_a.isApprox(Eigen::Vector3d(50.0, 51.0, 52.0), 0.0));
  ASSERT_EQ(solve_view->landmarks.size(), 2u);
  EXPECT_EQ(solve_view->landmarks[0].feature_id, 3u);
  EXPECT_EQ(solve_view->landmarks[1].feature_id, 9u);
  EXPECT_TRUE(solve_view->landmarks[0].global_xyz.isApprox(Eigen::Vector3d(3.0, 4.0, 25.0), 1e-12));

  updater.set_frame_position(1.0, Eigen::Vector3d(-1.0, -2.0, -3.0));
  updater.publish_slide_view(2.0);

  const auto slide_view = updater.optimizer_state_view();
  ASSERT_NE(slide_view, nullptr);
  ASSERT_EQ(slide_view->revision, 2u);
  ASSERT_EQ(slide_view->frames.size(), 2u);
  EXPECT_EQ(slide_view->find_frame(2.0), nullptr);
  EXPECT_TRUE(slide_view->find_frame(1.0)->p_IinG.isApprox(Eigen::Vector3d(-1.0, -2.0, -3.0), 0.0));
  EXPECT_EQ(updater.live_window_size(), 3u);
  EXPECT_TRUE(solve_view->find_frame(1.0)->p_IinG.isApprox(Eigen::Vector3d(10.0, 11.0, 12.0), 0.0));
  EXPECT_NE(solve_view.get(), slide_view.get());
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
