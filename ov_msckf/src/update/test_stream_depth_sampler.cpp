#include <cmath>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include "update/StreamDepthSampler.h"

namespace {

/// 8 x 8 depth image: depth 2 m everywhere except a 4 m step in the right half from column 5, confidence rising
/// with the column index.
cv::Mat make_image() {
  cv::Mat image(8, 8, CV_32FC2);
  for (int v = 0; v < 8; v++)
    for (int u = 0; u < 8; u++)
      image.at<cv::Vec2f>(v, u) = cv::Vec2f(u >= 5 ? 4.0f : 2.0f, static_cast<float>(u));
  return image;
}

TEST(StreamDepthSampler, ThresholdIsTheRankQuantileOfTheFrame) {
  const cv::Mat image = make_image();
  // Confidence 0..7 in equal shares: the 10 % rank falls in the lowest column, the 50 % rank at column 4.
  EXPECT_FLOAT_EQ(ov_msckf::stream_depth_confidence_threshold(image, 0.10), 0.0f);
  EXPECT_FLOAT_EQ(ov_msckf::stream_depth_confidence_threshold(image, 0.50), 4.0f);
  EXPECT_TRUE(std::isnan(ov_msckf::stream_depth_confidence_threshold(cv::Mat(), 0.1)));
}

TEST(StreamDepthSampler, BilinearDepthWithEdgeConfidenceAndBorderRules) {
  const cv::Mat image = make_image();
  double depth = 0.0;
  float confidence = 0.0f;
  // Flat region: bilinear sample equals the constant depth, confidence of the nearest pixel.
  ASSERT_TRUE(ov_msckf::sample_stream_depth(image, 2.3, 2.6, 1.15, 1.0f, &depth, &confidence));
  EXPECT_DOUBLE_EQ(depth, 2.0);
  EXPECT_FLOAT_EQ(confidence, 2.0f);
  // Across the step the 4 x 4 patch spans 2 and 4 m: rejected as a depth edge.
  EXPECT_FALSE(ov_msckf::sample_stream_depth(image, 4.5, 2.0, 1.15, 0.0f, &depth));
  // A generous edge ratio accepts it, with the bilinear mix of both sides.
  ASSERT_TRUE(ov_msckf::sample_stream_depth(image, 4.5, 2.0, 3.0, 0.0f, &depth));
  EXPECT_DOUBLE_EQ(depth, 3.0);
  // Confidence below the threshold at the nearest pixel is rejected; a NaN threshold disables the gate.
  EXPECT_FALSE(ov_msckf::sample_stream_depth(image, 1.2, 3.0, 1.15, 2.0f, &depth));
  EXPECT_TRUE(ov_msckf::sample_stream_depth(image, 1.2, 3.0, 1.15, std::nanf(""), &depth));
  // Border pixels and out-of-range coordinates are rejected.
  EXPECT_FALSE(ov_msckf::sample_stream_depth(image, 0.5, 3.0, 1.15, 0.0f, &depth));
  EXPECT_FALSE(ov_msckf::sample_stream_depth(image, 3.0, 6.5, 1.15, 0.0f, &depth));
  EXPECT_FALSE(ov_msckf::sample_stream_depth(image, -1.0, 3.0, 1.15, 0.0f, &depth));
  // Invalid depth in the patch is rejected.
  cv::Mat holed = image.clone();
  holed.at<cv::Vec2f>(3, 3)[0] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(ov_msckf::sample_stream_depth(holed, 2.3, 2.6, 1.15, 0.0f, &depth));
  // Inside the 4 m half, with the 4 x 4 patch (columns 5-7 after clipping) away from the step and the hole.
  EXPECT_TRUE(ov_msckf::sample_stream_depth(holed, 6.0, 5.5, 1.15, 0.0f, &depth));
  EXPECT_DOUBLE_EQ(depth, 4.0);
}

} // namespace

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
