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

#include "feat/FeatureDatabase.h"
#include "utils/sensor_data.h"
#include "utils/FF3DModelSession.h"
#include "ff3d/FF3DInitializer.h"

#include <boost/make_shared.hpp>
#include <gtest/gtest.h>
#include <sensor_msgs/point_cloud2_iterator.h>

#include <memory>
#include <mutex>
#include <vector>

namespace ov_init {

class FF3DInitializerTestAccess {
public:
  static void feedPointcloud(FF3DInitializer &initializer, const sensor_msgs::PointCloud2ConstPtr &message) {
    initializer.ff3dPointcloudCallback(message);
  }

  static void armPointcloud(FF3DInitializer &initializer, double timestamp, uint32_t session_epoch = 0) {
    std::lock_guard<std::mutex> lock(initializer.ff3d_ros_mutex_);
    initializer.ff3d_expected_session_epoch_ = session_epoch;
    initializer.ff3d_requested_timestamps_ = {timestamp};
  }

  static bool receivedPointcloud(const FF3DInitializer &initializer, double timestamp) {
    return initializer.ff3d_received_pointclouds_.count(timestamp) != 0;
  }

  static void feedTerminal(FF3DInitializer &initializer, const std_msgs::Float64MultiArrayConstPtr &message) {
    initializer.ff3dRequestTerminalCallback(message);
  }

  static bool terminalSucceeded(const FF3DInitializer &initializer, double timestamp, bool &succeeded) {
    std::lock_guard<std::mutex> lock(initializer.ff3d_ros_mutex_);
    const auto terminal = initializer.ff3d_received_terminal_success_.find(timestamp);
    if (terminal == initializer.ff3d_received_terminal_success_.end())
      return false;
    succeeded = terminal->second;
    return true;
  }

  static cv::Mat pointcloud(const FF3DInitializer &initializer, double timestamp) {
    std::lock_guard<std::mutex> lock(initializer.ff3d_ros_mutex_);
    return initializer.ff3d_received_pointclouds_.at(timestamp).clone();
  }
};

} // namespace ov_init

namespace {

ov_init::InertialInitializerOptions makeOptions() {
  ov_init::InertialInitializerOptions options;
  Eigen::VectorXd calibration(8);
  calibration << 12.0, 12.0, 7.0, 7.0, 0.0, 0.0, 0.0, 0.0;
  options.ff3d_preprocess_plans[0] =
      ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, cv::Size(14, 14), 14, 0.15);
  return options;
}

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

TEST(FF3DPointcloudShape, AcceptsOnlyTheProcessedCameraGrid) {
  const ov_init::InertialInitializerOptions options = makeOptions();
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  auto imu_data = std::make_shared<std::vector<ov_core::ImuData>>();
  ov_init::FF3DInitializer initializer(options, database, imu_data);

  ov_init::FF3DInitializerTestAccess::armPointcloud(initializer, 1.0);
  ov_init::FF3DInitializerTestAccess::feedPointcloud(initializer, makePointcloud(1.0, cv::Size(14, 14)));
  EXPECT_TRUE(ov_init::FF3DInitializerTestAccess::receivedPointcloud(initializer, 1.0));

  ov_init::FF3DInitializerTestAccess::armPointcloud(initializer, 2.0);
  ov_init::FF3DInitializerTestAccess::feedPointcloud(initializer, makePointcloud(2.0, cv::Size(7, 14)));
  EXPECT_FALSE(ov_init::FF3DInitializerTestAccess::receivedPointcloud(initializer, 2.0));

  ov_init::FF3DInitializerTestAccess::armPointcloud(initializer, 3.0);
  ov_init::FF3DInitializerTestAccess::feedPointcloud(initializer, makePointcloud(3.0, cv::Size(14, 7)));
  EXPECT_FALSE(ov_init::FF3DInitializerTestAccess::receivedPointcloud(initializer, 3.0));
}

TEST(FF3DPointcloudShape, NoConfidenceUsesUnitWeightAndRetainsZeroGeometry) {
  constexpr int zero_row = 5;
  constexpr int zero_col = 4;
  const cv::Size size(14, 14);
  const ov_init::InertialInitializerOptions options = makeOptions();
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  auto imu_data = std::make_shared<std::vector<ov_core::ImuData>>();
  ov_init::FF3DInitializer initializer(options, database, imu_data);

  ov_init::FF3DInitializerTestAccess::armPointcloud(initializer, 4.0);
  ov_init::FF3DInitializerTestAccess::feedPointcloud(initializer, makePointcloud(4.0, size, zero_row * size.width + zero_col));
  ASSERT_TRUE(ov_init::FF3DInitializerTestAccess::receivedPointcloud(initializer, 4.0));

  const cv::Mat pointcloud = ov_init::FF3DInitializerTestAccess::pointcloud(initializer, 4.0);
  ASSERT_EQ(CV_32FC4, pointcloud.type());
  for (int row = 0; row < pointcloud.rows; ++row)
    for (int col = 0; col < pointcloud.cols; ++col)
      EXPECT_FLOAT_EQ(1.0f, pointcloud.at<cv::Vec4f>(row, col)[3]);

  const cv::Vec4f zero_point = pointcloud.at<cv::Vec4f>(zero_row, zero_col);
  EXPECT_FLOAT_EQ(0.0f, zero_point[0]);
  EXPECT_FLOAT_EQ(0.0f, zero_point[1]);
  EXPECT_FLOAT_EQ(0.0f, zero_point[2]);
}

TEST(FF3DPointcloudShape, RejectsOutputFromAnotherModelSession) {
  const cv::Size size(14, 14);
  const ov_init::InertialInitializerOptions options = makeOptions();
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  auto imu_data = std::make_shared<std::vector<ov_core::ImuData>>();
  ov_init::FF3DInitializer initializer(options, database, imu_data);

  ov_init::FF3DInitializerTestAccess::armPointcloud(initializer, 5.0, 123U);
  ov_init::FF3DInitializerTestAccess::feedPointcloud(initializer, makePointcloud(5.0, size, -1, 122U));
  EXPECT_FALSE(ov_init::FF3DInitializerTestAccess::receivedPointcloud(initializer, 5.0));

  ov_init::FF3DInitializerTestAccess::feedPointcloud(initializer, makePointcloud(5.0, size, -1, 123U));
  EXPECT_TRUE(ov_init::FF3DInitializerTestAccess::receivedPointcloud(initializer, 5.0));
}

TEST(FF3DPointcloudShape, AcceptsOnlyTaggedTerminalForRequestedTimestamp) {
  const ov_init::InertialInitializerOptions options = makeOptions();
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  auto imu_data = std::make_shared<std::vector<ov_core::ImuData>>();
  ov_init::FF3DInitializer initializer(options, database, imu_data);
  ov_init::FF3DInitializerTestAccess::armPointcloud(initializer, 6.0, 123U);

  auto terminal = boost::make_shared<std_msgs::Float64MultiArray>();
  terminal->layout.data_offset = 122U;
  terminal->data = {6.0, 1.0};
  ov_init::FF3DInitializerTestAccess::feedTerminal(initializer, terminal);
  bool succeeded = false;
  EXPECT_FALSE(ov_init::FF3DInitializerTestAccess::terminalSucceeded(initializer, 6.0, succeeded));

  terminal->layout.data_offset = 123U;
  terminal->data = {6.0 + 5e-7, 0.0};
  ov_init::FF3DInitializerTestAccess::feedTerminal(initializer, terminal);
  ASSERT_TRUE(ov_init::FF3DInitializerTestAccess::terminalSucceeded(initializer, 6.0, succeeded));
  EXPECT_FALSE(succeeded);
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
