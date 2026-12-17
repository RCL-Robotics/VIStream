#include "update/StreamModelChunkFrame.h"

#include <Eigen/Geometry>

#include <gtest/gtest.h>

#include <limits>
#include <string>

namespace ov_msckf {
namespace {

Eigen::Matrix3d nontrivial_rotation(double x, double y, double z) {
  return Eigen::AngleAxisd(z, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
         Eigen::AngleAxisd(y, Eigen::Vector3d::UnitY()).toRotationMatrix() *
         Eigen::AngleAxisd(x, Eigen::Vector3d::UnitX()).toRotationMatrix();
}

StreamModelCameraPose make_pose(const Eigen::Matrix3d &rotation, const Eigen::Vector3d &position) {
  StreamModelCameraPose pose;
  pose.R_chart_to_camera = rotation;
  pose.p_camera_in_chart = position;
  return pose;
}

StreamModelChunkFrame make_frame(uint64_t chunk_id, double timestamp, const StreamModelCameraPose &boundary) {
  StreamModelChunkFrame frame;
  std::string diagnostic;
  EXPECT_TRUE(StreamModelChunkFrame::create(chunk_id, timestamp, boundary.R_chart_to_camera,
                                            boundary.p_camera_in_chart, &frame, &diagnostic))
      << diagnostic;
  return frame;
}

TEST(StreamModelChunkFrame, BoundaryPoseBecomesIdentityAtChunkOrigin) {
  const StreamModelCameraPose boundary =
      make_pose(nontrivial_rotation(0.31, -0.47, 0.82), Eigen::Vector3d(4.2, -1.7, 0.9));
  const StreamModelChunkFrame frame = make_frame(7, 123.45, boundary);

  StreamModelCameraPose rebased;
  std::string diagnostic;
  ASSERT_TRUE(frame.rebase_pose(boundary, &rebased, &diagnostic)) << diagnostic;

  EXPECT_TRUE(frame.valid());
  EXPECT_EQ(frame.chunk_id(), 7u);
  EXPECT_DOUBLE_EQ(frame.boundary_timestamp(), 123.45);
  EXPECT_TRUE(frame.R_C0_to_Ck().isApprox(boundary.R_chart_to_camera, 1e-15));
  EXPECT_TRUE(frame.p_Ck_in_C0().isApprox(boundary.p_camera_in_chart, 1e-15));
  EXPECT_TRUE(rebased.R_chart_to_camera.isApprox(Eigen::Matrix3d::Identity(), 1e-12));
  EXPECT_TRUE(rebased.p_camera_in_chart.isZero(1e-12));
}

TEST(StreamModelChunkFrame, RebasePreservesCameraProjectionGeometry) {
  const StreamModelCameraPose boundary =
      make_pose(nontrivial_rotation(-0.24, 0.39, -0.68), Eigen::Vector3d(2.3, -4.1, 1.6));
  const StreamModelCameraPose raw_camera =
      make_pose(nontrivial_rotation(0.42, -0.17, 1.03), Eigen::Vector3d(5.6, -2.0, 3.4));
  const Eigen::Vector3d point_in_C0(7.2, -0.4, 8.9);
  const StreamModelChunkFrame frame = make_frame(3, 8.0, boundary);

  StreamModelCameraPose chunk_camera;
  Eigen::Vector3d point_in_Ck;
  ASSERT_TRUE(frame.rebase_pose(raw_camera, &chunk_camera));
  ASSERT_TRUE(frame.rebase_point(point_in_C0, &point_in_Ck));

  const Eigen::Vector3d raw_camera_point =
      raw_camera.R_chart_to_camera * (point_in_C0 - raw_camera.p_camera_in_chart);
  const Eigen::Vector3d chunk_camera_point =
      chunk_camera.R_chart_to_camera * (point_in_Ck - chunk_camera.p_camera_in_chart);
  EXPECT_TRUE(chunk_camera_point.isApprox(raw_camera_point, 1e-12));
  EXPECT_TRUE((chunk_camera_point.hnormalized() - raw_camera_point.hnormalized()).isZero(1e-12));
}

TEST(StreamModelChunkFrame, ChunkAnchorAndRebasedPointPreserveMetricGlobalGeometry) {
  const StreamModelCameraPose boundary =
      make_pose(nontrivial_rotation(0.18, -0.42, 0.73), Eigen::Vector3d(3.1, -1.4, 0.8));
  const StreamModelChunkFrame frame = make_frame(6, 42.0, boundary);
  const Eigen::Matrix3d R_G_to_Ik = nontrivial_rotation(-0.27, 0.35, -0.61);
  const Eigen::Vector3d p_Ik_in_G(8.2, -2.7, 1.9);
  const Eigen::Matrix3d R_I_to_C = nontrivial_rotation(0.06, -0.03, 0.02);
  const Eigen::Vector3d p_I_in_C(0.12, -0.04, 0.08);
  const double metric_scale = 1.37;
  const Eigen::Vector3d point_in_C0(6.4, -0.2, 7.8);

  Eigen::Vector3d point_in_Ck;
  ASSERT_TRUE(frame.rebase_point(point_in_C0, &point_in_Ck));

  const Eigen::Vector3d point_in_Ik = R_I_to_C.transpose() * (metric_scale * point_in_Ck - p_I_in_C);
  const Eigen::Vector3d point_in_G_from_chunk = p_Ik_in_G + R_G_to_Ik.transpose() * point_in_Ik;

  const Eigen::Matrix3d R_G_to_Ck = R_I_to_C * R_G_to_Ik;
  const Eigen::Vector3d p_Ck_in_G = p_Ik_in_G - R_G_to_Ck.transpose() * p_I_in_C;
  const Eigen::Matrix3d R_C0_to_G = R_G_to_Ck.transpose() * boundary.R_chart_to_camera;
  const Eigen::Vector3d p_C0_in_G =
      p_Ck_in_G - metric_scale * R_C0_to_G * boundary.p_camera_in_chart;
  const Eigen::Vector3d point_in_G_from_raw = p_C0_in_G + metric_scale * R_C0_to_G * point_in_C0;

  EXPECT_TRUE(point_in_G_from_chunk.isApprox(point_in_G_from_raw, 1e-12));
}

TEST(StreamModelChunkFrame, TwoHopPointRebaseMatchesDirectRebase) {
  const StreamModelCameraPose boundary_C1 =
      make_pose(nontrivial_rotation(0.11, -0.36, 0.57), Eigen::Vector3d(1.4, -0.8, 2.2));
  const StreamModelCameraPose boundary_C2 =
      make_pose(nontrivial_rotation(-0.43, 0.28, 1.19), Eigen::Vector3d(6.1, 1.7, -0.5));
  const StreamModelChunkFrame C0_to_C1 = make_frame(1, 10.0, boundary_C1);
  const StreamModelChunkFrame C0_to_C2 = make_frame(2, 20.0, boundary_C2);

  StreamModelCameraPose boundary_C2_in_C1;
  ASSERT_TRUE(C0_to_C1.rebase_pose(boundary_C2, &boundary_C2_in_C1));
  const StreamModelChunkFrame C1_to_C2 = make_frame(2, 20.0, boundary_C2_in_C1);

  const Eigen::Vector3d raw_point(8.0, -3.2, 4.7);
  Eigen::Vector3d direct;
  Eigen::Vector3d point_in_C1;
  Eigen::Vector3d composed;
  ASSERT_TRUE(C0_to_C2.rebase_point(raw_point, &direct));
  ASSERT_TRUE(C0_to_C1.rebase_point(raw_point, &point_in_C1));
  ASSERT_TRUE(C1_to_C2.rebase_point(point_in_C1, &composed));

  EXPECT_TRUE(composed.isApprox(direct, 1e-12));
}

TEST(StreamModelChunkFrame, TwoHopPoseRebaseMatchesDirectRebase) {
  const StreamModelCameraPose boundary_C1 =
      make_pose(nontrivial_rotation(-0.32, 0.21, -0.75), Eigen::Vector3d(-2.0, 0.7, 1.3));
  const StreamModelCameraPose boundary_C2 =
      make_pose(nontrivial_rotation(0.27, -0.51, 0.94), Eigen::Vector3d(3.8, -4.5, 2.1));
  const StreamModelCameraPose raw_pose =
      make_pose(nontrivial_rotation(0.63, 0.18, -1.08), Eigen::Vector3d(7.4, -1.2, 5.6));
  const StreamModelChunkFrame C0_to_C1 = make_frame(4, 30.0, boundary_C1);
  const StreamModelChunkFrame C0_to_C2 = make_frame(5, 40.0, boundary_C2);

  StreamModelCameraPose boundary_C2_in_C1;
  ASSERT_TRUE(C0_to_C1.rebase_pose(boundary_C2, &boundary_C2_in_C1));
  const StreamModelChunkFrame C1_to_C2 = make_frame(5, 40.0, boundary_C2_in_C1);

  StreamModelCameraPose direct;
  StreamModelCameraPose pose_in_C1;
  StreamModelCameraPose composed;
  ASSERT_TRUE(C0_to_C2.rebase_pose(raw_pose, &direct));
  ASSERT_TRUE(C0_to_C1.rebase_pose(raw_pose, &pose_in_C1));
  ASSERT_TRUE(C1_to_C2.rebase_pose(pose_in_C1, &composed));

  EXPECT_TRUE(composed.R_chart_to_camera.isApprox(direct.R_chart_to_camera, 1e-12));
  EXPECT_TRUE(composed.p_camera_in_chart.isApprox(direct.p_camera_in_chart, 1e-12));
  EXPECT_FALSE(composed.R_chart_to_camera.isApprox(raw_pose.R_chart_to_camera, 1e-3));
}

TEST(StreamModelChunkFrame, RejectsNonFiniteAndNonRotationInputsWithoutMutation) {
  const StreamModelCameraPose boundary =
      make_pose(nontrivial_rotation(0.2, -0.1, 0.4), Eigen::Vector3d(0.5, -0.7, 1.1));
  StreamModelChunkFrame frame = make_frame(9, 50.0, boundary);
  std::string diagnostic;

  Eigen::Matrix3d reflection = Eigen::Matrix3d::Identity();
  reflection(2, 2) = -1.0;
  EXPECT_FALSE(StreamModelChunkFrame::create(10, 51.0, reflection, Eigen::Vector3d::Zero(), &frame, &diagnostic));
  EXPECT_EQ(frame.chunk_id(), 9u);
  EXPECT_NE(diagnostic.find("SO(3)"), std::string::npos);

  EXPECT_FALSE(StreamModelChunkFrame::create(10, std::numeric_limits<double>::quiet_NaN(), Eigen::Matrix3d::Identity(),
                                             Eigen::Vector3d::Zero(), &frame, &diagnostic));
  EXPECT_EQ(frame.chunk_id(), 9u);

  Eigen::Vector3d invalid_point = Eigen::Vector3d::Zero();
  invalid_point.x() = std::numeric_limits<double>::infinity();
  Eigen::Vector3d unchanged(1.0, 2.0, 3.0);
  EXPECT_FALSE(frame.rebase_point(invalid_point, &unchanged, &diagnostic));
  EXPECT_TRUE(unchanged.isApprox(Eigen::Vector3d(1.0, 2.0, 3.0), 0.0));

  StreamModelCameraPose invalid_pose = boundary;
  invalid_pose.R_chart_to_camera(0, 0) = 2.0;
  StreamModelCameraPose unchanged_pose = boundary;
  EXPECT_FALSE(frame.rebase_pose(invalid_pose, &unchanged_pose, &diagnostic));
  EXPECT_TRUE(unchanged_pose.R_chart_to_camera.isApprox(boundary.R_chart_to_camera, 0.0));
  EXPECT_TRUE(unchanged_pose.p_camera_in_chart.isApprox(boundary.p_camera_in_chart, 0.0));
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
