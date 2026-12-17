/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2025-2026 Yuantai-Z
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#include "update/FF3DStreamClient.h"
#include "utils/FF3DModelSession.h"

#include <boost/make_shared.hpp>
#include <gtest/gtest.h>
#include <sensor_msgs/point_cloud2_iterator.h>

#include <mutex>

namespace {

class TestStreamClient : public ov_msckf::FF3DStreamClient {
public:
  explicit TestStreamClient(const cv::Size &pointcloud_size) : FF3DStreamClient(pointcloud_size) {}

  bool begin(double timestamp) { return begin_keyframe_request(timestamp); }

  void setSession(uint32_t session_epoch) {
    std::lock_guard<std::mutex> lock(mtx_);
    active_session_epoch_ = session_epoch;
  }

  void feed(const sensor_msgs::PointCloud2ConstPtr &message) { pointcloudCallback(message); }

  void feedTerminal(double timestamp, double status, uint32_t session_epoch) {
    auto message = boost::make_shared<std_msgs::Float64MultiArray>();
    message->layout.data_offset = session_epoch;
    message->data = {timestamp, status};
    requestTerminalCallback(message);
  }

  void awaitResetEpoch(uint32_t session_epoch) {
    std::lock_guard<std::mutex> lock(mtx_);
    awaited_reset_epoch_ = session_epoch;
    awaited_reset_epoch_acknowledged_ = false;
  }

  void feedResetAck(uint32_t session_epoch) {
    auto message = boost::make_shared<std_msgs::UInt64>();
    message->data = session_epoch;
    resetEpochAckCallback(message);
  }

  bool resetAcknowledged() {
    std::lock_guard<std::mutex> lock(mtx_);
    return awaited_reset_epoch_acknowledged_;
  }

  bool terminalReceived(double timestamp) {
    std::lock_guard<std::mutex> lock(mtx_);
    return recv_terminal_success_.count(timestamp) != 0;
  }

  bool terminalSucceeded(double timestamp) {
    std::lock_guard<std::mutex> lock(mtx_);
    return recv_terminal_success_.at(timestamp);
  }

  bool received(double timestamp) {
    std::lock_guard<std::mutex> lock(mtx_);
    return recv_pc_.count(timestamp) != 0;
  }

  cv::Mat pointcloud(double timestamp) {
    std::lock_guard<std::mutex> lock(mtx_);
    return recv_pc_.at(timestamp).clone();
  }

  bool hasConfidence(double timestamp) {
    std::lock_guard<std::mutex> lock(mtx_);
    return recv_pc_has_confidence_.at(timestamp);
  }
};

sensor_msgs::PointCloud2Ptr makePointcloud(double timestamp, const cv::Size &size, int zero_index = -1,
                                          uint32_t session_epoch = 0) {
  auto message = boost::make_shared<sensor_msgs::PointCloud2>();
  message->header.stamp = ros::Time(timestamp);
  message->header.frame_id = ov_core::make_ff3d_model_session_frame_id(0, session_epoch);
  sensor_msgs::PointCloud2Modifier modifier(*message);
  modifier.setPointCloud2FieldsByString(1, "xyz");
  modifier.resize(static_cast<size_t>(size.width) * size.height);
  message->width = static_cast<uint32_t>(size.width);
  message->height = static_cast<uint32_t>(size.height);
  message->row_step = message->width * message->point_step;

  sensor_msgs::PointCloud2Iterator<float> x(*message, "x");
  sensor_msgs::PointCloud2Iterator<float> y(*message, "y");
  sensor_msgs::PointCloud2Iterator<float> z(*message, "z");
  for (int index = 0; index < size.width * size.height; ++index, ++x, ++y, ++z) {
    *x = index == zero_index ? 0.0f : 1.0f;
    *y = 0.0f;
    *z = index == zero_index ? 0.0f : 2.0f;
  }
  return message;
}

TEST(FF3DModelSession, ParsesTaggedFrameIdsStrictly) {
  uint32_t session_epoch = 99U;
  EXPECT_TRUE(ov_core::parse_ff3d_model_session_frame_id("cam12;session=4294967295", session_epoch));
  EXPECT_EQ(session_epoch, 0xffffffffU);

  EXPECT_FALSE(ov_core::parse_ff3d_model_session_frame_id("cam0", session_epoch));
  EXPECT_FALSE(ov_core::parse_ff3d_model_session_frame_id("cam;session=1", session_epoch));
  EXPECT_FALSE(ov_core::parse_ff3d_model_session_frame_id("cam-1;session=1", session_epoch));
  EXPECT_FALSE(ov_core::parse_ff3d_model_session_frame_id("cam0;session=", session_epoch));
  EXPECT_FALSE(ov_core::parse_ff3d_model_session_frame_id("cam0;session=4294967296", session_epoch));
  EXPECT_FALSE(ov_core::parse_ff3d_model_session_frame_id(
      "cam0;session=184467440737095516160000000000", session_epoch));
}

TEST(FF3DModelSession, KeepsInitializerAndRuntimeEpochNamespacesDisjoint) {
  for (uint64_t entropy : {0ULL, 1ULL, 0xffffffffffffffffULL}) {
    const uint32_t runtime_epoch =
        ov_core::ff3d_model_session_epoch_from_entropy(entropy, false);
    const uint32_t initializer_epoch =
        ov_core::ff3d_model_session_epoch_from_entropy(entropy, true);
    EXPECT_GT(runtime_epoch, 0U);
    EXPECT_LE(runtime_epoch, 0x7fffffffU);
    EXPECT_GE(initializer_epoch, 0x80000000U);
  }
}

TEST(FF3DStreamPointcloudShape, AcceptsOnlyTheConfiguredGrid) {
  TestStreamClient client(cv::Size(14, 14));

  ASSERT_TRUE(client.begin(1.0));
  client.feed(makePointcloud(1.0, cv::Size(14, 14)));
  EXPECT_TRUE(client.received(1.0));

  ASSERT_TRUE(client.begin(2.0));
  client.feed(makePointcloud(2.0, cv::Size(7, 14)));
  EXPECT_FALSE(client.received(2.0));

  ASSERT_TRUE(client.begin(3.0));
  client.feed(makePointcloud(3.0, cv::Size(14, 7)));
  EXPECT_FALSE(client.received(3.0));
}

TEST(FF3DStreamPointcloudShape, RetryPollDoesNotResetAnInflightRequest) {
  TestStreamClient client(cv::Size(14, 14));

  ASSERT_TRUE(client.begin(4.0));
  client.feed(makePointcloud(4.0, cv::Size(14, 14)));
  ASSERT_TRUE(client.received(4.0));
  EXPECT_FALSE(client.begin(4.0));
  EXPECT_TRUE(client.received(4.0));

  client.abandon_keyframe(4.0);
  EXPECT_FALSE(client.received(4.0));
  EXPECT_FALSE(client.begin(4.0));
}

TEST(FF3DStreamPointcloudShape, NoConfidenceUsesUnitWeightAndRetainsZeroGeometry) {
  constexpr int zero_row = 5;
  constexpr int zero_col = 4;
  const cv::Size size(14, 14);
  TestStreamClient client(size);

  ASSERT_TRUE(client.begin(5.0));
  client.feed(makePointcloud(5.0, size, zero_row * size.width + zero_col));
  ASSERT_TRUE(client.received(5.0));
  EXPECT_FALSE(client.hasConfidence(5.0));

  const cv::Mat pointcloud = client.pointcloud(5.0);
  ASSERT_EQ(CV_32FC4, pointcloud.type());
  for (int row = 0; row < pointcloud.rows; ++row)
    for (int col = 0; col < pointcloud.cols; ++col)
      EXPECT_FLOAT_EQ(1.0f, pointcloud.at<cv::Vec4f>(row, col)[3]);

  const cv::Vec4f zero_point = pointcloud.at<cv::Vec4f>(zero_row, zero_col);
  EXPECT_FLOAT_EQ(0.0f, zero_point[0]);
  EXPECT_FLOAT_EQ(0.0f, zero_point[1]);
  EXPECT_FLOAT_EQ(0.0f, zero_point[2]);
}

TEST(FF3DStreamPointcloudShape, RejectsOutputFromAnotherModelSession) {
  const cv::Size size(14, 14);
  TestStreamClient client(size);
  client.setSession(123U);

  ASSERT_TRUE(client.begin(6.0));
  client.feed(makePointcloud(6.0, size, -1, 122U));
  EXPECT_FALSE(client.received(6.0));

  client.feed(makePointcloud(6.0, size, -1, 123U));
  EXPECT_TRUE(client.received(6.0));
}

TEST(FF3DStreamPointcloudShape, UnrelatedResetAckCannotOverwriteTheAwaitedLatch) {
  TestStreamClient client(cv::Size(14, 14));
  client.awaitResetEpoch(23U);

  client.feedResetAck(24U);
  EXPECT_FALSE(client.resetAcknowledged());
  client.feedResetAck(23U);
  EXPECT_TRUE(client.resetAcknowledged());
  client.feedResetAck(25U);
  EXPECT_TRUE(client.resetAcknowledged());
}

TEST(FF3DStreamPointcloudShape, TerminalRequiresMatchingSessionAndStrictStatus) {
  TestStreamClient client(cv::Size(14, 14));
  client.setSession(456U);
  ASSERT_TRUE(client.begin(7.0));

  client.feedTerminal(7.0, 1.0, 455U);
  EXPECT_FALSE(client.terminalReceived(7.0));
  client.feedTerminal(7.0, 2.0, 456U);
  EXPECT_FALSE(client.terminalReceived(7.0));
  client.feedTerminal(7.0, 0.0, 456U);
  ASSERT_TRUE(client.terminalReceived(7.0));
  EXPECT_FALSE(client.terminalSucceeded(7.0));
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
