#include "track/TrackKLT.h"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cam/CamRadtan.h"
#include "feat/FeatureDatabase.h"

namespace ov_core {
namespace {

std::unordered_map<size_t, std::shared_ptr<CamBase>> make_cameras(size_t count = 1) {
  std::unordered_map<size_t, std::shared_ptr<CamBase>> cameras;
  for (size_t camera_id = 0; camera_id < count; ++camera_id) {
    auto camera = std::make_shared<CamRadtan>(240, 160);
    Eigen::Matrix<double, 8, 1> intrinsics;
    intrinsics << 200.0, 200.0, 120.0, 80.0, 0.0, 0.0, 0.0, 0.0;
    camera->set_value(intrinsics);
    cameras.emplace(camera_id, std::move(camera));
  }
  return cameras;
}

CameraData make_frame(double timestamp, size_t camera_count = 1) {
  CameraData frame;
  frame.timestamp = timestamp;
  for (size_t camera_id = 0; camera_id < camera_count; ++camera_id) {
    frame.sensor_ids.push_back(static_cast<int>(camera_id));
    frame.images.push_back(cv::Mat::zeros(160, 240, CV_8UC1));
    frame.masks.push_back(cv::Mat::zeros(160, 240, CV_8UC1));
  }
  return frame;
}

class TestableTrackKLT : public TrackKLT {
public:
  TestableTrackKLT(int maximum_features, int minimum_distance, size_t camera_count = 1)
      : TrackKLT(make_cameras(camera_count), maximum_features, 20, 5, 5, minimum_distance) {}

  size_t active_count(size_t camera_id = 0) { return get_last_ids().at(camera_id).size(); }

  std::vector<size_t> active_ids(size_t camera_id = 0) { return get_last_ids().at(camera_id); }

  std::vector<std::vector<cv::Point2f>> scripted_detection_batches;
  std::vector<std::vector<bool>> scripted_match_masks;
  std::vector<size_t> detection_input_counts;
  std::vector<size_t> detection_output_counts;
  std::vector<size_t> klt_ransac_input_counts;

protected:
  void perform_full_rate_detection(const std::vector<cv::Mat> &, const cv::Mat &,
                                   std::vector<cv::KeyPoint> &points, std::vector<size_t> &ids) override {
    detection_input_counts.push_back(points.size());
    const size_t batch_index = detection_input_counts.size() - 1;
    if (batch_index < scripted_detection_batches.size()) {
      for (const cv::Point2f &point : scripted_detection_batches[batch_index]) {
        points.emplace_back(point, 1.0f);
        ids.push_back(++currid);
      }
    }
    detection_output_counts.push_back(points.size());
  }

  void perform_full_rate_matching(const std::vector<cv::Mat> &, const std::vector<cv::Mat> &,
                                  std::vector<cv::KeyPoint> &points0, std::vector<cv::KeyPoint> &points1, size_t,
                                  size_t, std::vector<uchar> &mask_out) override {
    klt_ransac_input_counts.push_back(points0.size());
    points1 = points0;
    mask_out.assign(points0.size(), static_cast<uchar>(1));
    const size_t batch_index = klt_ransac_input_counts.size() - 1;
    if (batch_index < scripted_match_masks.size()) {
      ASSERT_EQ(scripted_match_masks[batch_index].size(), points0.size());
      for (size_t index = 0; index < points0.size(); ++index)
        mask_out[index] = scripted_match_masks[batch_index][index] ? static_cast<uchar>(1) : static_cast<uchar>(0);
    }
  }
};







TEST(TrackKLTRuntime, FullRateTrackOnlyRunsKltRansacAndBoundedReplenishmentWithoutPublishing) {
  TestableTrackKLT tracker(3, 30);
  tracker.scripted_detection_batches = {
      {{40.0f, 40.0f}},
      {{90.0f, 40.0f}, {140.0f, 40.0f}, {190.0f, 40.0f}},
      {{90.0f, 80.0f}, {190.0f, 80.0f}},
      {},
  };
  tracker.scripted_match_masks = {
      {true, false, true},
      {true, true, true},
      {true, true, true},
  };

  tracker.feed_new_camera(make_frame(0.0), TrackBase::FramePublishPolicy::TRACK_ONLY);
  ASSERT_EQ(tracker.active_count(), 1u);
  const size_t first_track_id = tracker.active_ids().front();
  EXPECT_TRUE(tracker.get_feature_database()->snapshot_tracks().empty());

  // The full-rate maintenance stage tops off before tracking. The scripted detector
  // deliberately over-returns, so the matcher seeing exactly three tracks proves
  // that the configured cap was enforced before KLT/RANSAC.
  tracker.feed_new_camera(make_frame(0.05), TrackBase::FramePublishPolicy::TRACK_ONLY);
  EXPECT_EQ(tracker.klt_ransac_input_counts, (std::vector<size_t>{3}));
  EXPECT_EQ(tracker.active_count(), 2u);
  EXPECT_EQ(tracker.active_ids().front(), first_track_id);
  EXPECT_TRUE(tracker.get_feature_database()->snapshot_tracks().empty());

  // A second non-candidate frame replenishes the rejected track, advances the
  // full KLT/RANSAC path, and still must not create a database observation.
  tracker.feed_new_camera(make_frame(0.10), TrackBase::FramePublishPolicy::TRACK_ONLY);
  EXPECT_EQ(tracker.klt_ransac_input_counts, (std::vector<size_t>{3, 3}));
  EXPECT_EQ(tracker.active_count(), 3u);
  EXPECT_TRUE(tracker.get_feature_database()->snapshot_tracks().empty());

  tracker.feed_new_camera(make_frame(0.15), TrackBase::FramePublishPolicy::PUBLISH);
  EXPECT_EQ(tracker.klt_ransac_input_counts, (std::vector<size_t>{3, 3, 3}));
  EXPECT_EQ(tracker.active_count(), 3u);
  EXPECT_EQ(tracker.detection_input_counts, (std::vector<size_t>{0, 1, 2, 3}));
  EXPECT_EQ(tracker.detection_output_counts, (std::vector<size_t>{1, 4, 4, 3}));

  const auto published = tracker.get_feature_database()->snapshot_tracks();
  ASSERT_EQ(published.size(), 3u);
  for (const auto &track : published) {
    EXPECT_EQ(track.observation_count(), 1u);
    ASSERT_EQ(track.timestamps().at(0).size(), 1u);
    EXPECT_DOUBLE_EQ(track.timestamps().at(0).front(), 0.15);
  }
}

TEST(TrackKLTRuntime, FramePublishPolicyRejectsSeveralCameras) {
  TestableTrackKLT tracker(20, 30, 2);
  EXPECT_THROW(tracker.feed_new_camera(make_frame(0.0, 2), TrackBase::FramePublishPolicy::TRACK_ONLY),
               std::invalid_argument);
  EXPECT_THROW(tracker.feed_new_camera(make_frame(0.0, 2), TrackBase::FramePublishPolicy::PUBLISH),
               std::invalid_argument);
}

} // namespace
} // namespace ov_core

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
