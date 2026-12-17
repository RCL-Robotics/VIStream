/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "utils/ff3d_preprocessing.h"

#include <gtest/gtest.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

Eigen::VectorXd eurocCalibration() {
  Eigen::VectorXd calibration(8);
  calibration << 458.654, 457.296, 367.215, 248.375, -0.28340811, 0.07395907, 0.00019359, 1.76187114e-05;
  return calibration;
}

Eigen::VectorXd tumViCalibration() {
  Eigen::VectorXd calibration(8);
  calibration << 380.81042871360756, 380.81194179427075, 510.29465304840727, 514.3304630538506,
      0.010171079892421483, -0.010816440029919381, 0.005942781769412756, -0.001662284667857643;
  return calibration;
}

Eigen::VectorXd d455Calibration() {
  Eigen::VectorXd calibration(8);
  calibration << 384.231778, 384.29036633, 319.07342043, 242.13295995, 0.06407878, 0.04445103, -0.00149072,
      -0.00294164;
  return calibration;
}

Eigen::VectorXd umaViUeyeCalibration() {
  Eigen::VectorXd calibration(8);
  calibration << 605.7455777299853, 607.9735414995575, 370.360573680134, 206.06348100221066,
      -0.11566634307511932, 0.08987699968528752, -0.0005582794020918663, -0.0018357664315637888;
  return calibration;
}

cv::Mat centeredRadtanCalibration(const Eigen::VectorXd &calibration, const cv::Size &size) {
  const cv::Mat camera_matrix =
      (cv::Mat_<double>(3, 3) << calibration(0), 0.0, calibration(2), 0.0, calibration(1), calibration(3), 0.0, 0.0, 1.0);
  const cv::Mat distortion =
      (cv::Mat_<double>(4, 1) << calibration(4), calibration(5), calibration(6), calibration(7));
  cv::Mat rectified = cv::getOptimalNewCameraMatrix(camera_matrix, distortion, size, 0.0, size);
  rectified.at<double>(0, 2) = size.width / 2.0;
  rectified.at<double>(1, 2) = size.height / 2.0;
  rectified.at<double>(0, 0) *= 1.05;
  rectified.at<double>(1, 1) *= 1.05;
  return rectified;
}

} // namespace

TEST(FF3DPreprocessing, UsesActualIntegerResizeRatiosForCalibration) {
  const cv::Size input_size(752, 480);
  const ov_core::FF3DPreprocessPlan plan =
      ov_core::makeFF3DPreprocessPlan(0, "radtan", eurocCalibration(), input_size, 504, 0.15);
  const cv::Mat rectified = centeredRadtanCalibration(eurocCalibration(), input_size);

  const double scale_x = static_cast<double>(plan.resized_size.width) / input_size.width;
  const double scale_y = static_cast<double>(plan.resized_size.height) / input_size.height;
  EXPECT_NEAR(plan.output_calib(0), rectified.at<double>(0, 0) * scale_x, 1e-9);
  EXPECT_NEAR(plan.output_calib(1), rectified.at<double>(1, 1) * scale_y, 1e-9);
  EXPECT_NEAR(plan.output_calib(2), rectified.at<double>(0, 2) * scale_x - plan.output_roi.x, 1e-9);
  EXPECT_NEAR(plan.output_calib(3), rectified.at<double>(1, 2) * scale_y - plan.output_roi.y, 1e-9);
  EXPECT_EQ(plan.output_size().width, 504);
  EXPECT_EQ(plan.output_size().height % 14, 0);
  EXPECT_TRUE(plan.output_calib.tail<4>().isZero());
}

TEST(FF3DPreprocessing, MatchesReleaseCameraGeometryAtSupportedTargets) {
  struct TestCase {
    std::string name;
    std::string distortion_model;
    Eigen::VectorXd calibration;
    cv::Size input_size;
    int target_width;
    double fov_scale;
    cv::Size square_size;
    cv::Size resized_size;
    cv::Rect output_roi;
    Eigen::Vector4d output_intrinsics;
  };

  const std::vector<TestCase> cases = {
      {"EuRoC-504", "radtan", eurocCalibration(), cv::Size(752, 480), 504, 0.15, cv::Size(814, 443),
       cv::Size(504, 280), cv::Rect(0, 0, 504, 280), Eigen::Vector4d(250.269281071, 255.511586380, 252.0, 140.0)},
      {"EuRoC-518", "radtan", eurocCalibration(), cv::Size(752, 480), 518, 0.15, cv::Size(814, 443),
       cv::Size(518, 280), cv::Rect(0, 0, 518, 280), Eigen::Vector4d(257.221205545, 255.511586380, 259.0, 140.0)},
      {"TUM-VI-504", "equidistant", tumViCalibration(), cv::Size(1024, 1024), 504, 0.2, cv::Size(1024, 1024),
       cv::Size(504, 504), cv::Rect(0, 0, 504, 504), Eigen::Vector4d(301.442805761, 301.444003489, 252.0, 252.0)},
      {"TUM-VI-518", "equidistant", tumViCalibration(), cv::Size(1024, 1024), 518, 0.2, cv::Size(1024, 1024),
       cv::Size(518, 518), cv::Rect(0, 0, 518, 518), Eigen::Vector4d(309.816217032, 309.817448030, 259.0, 259.0)},
      {"D455-504", "radtan", d455Calibration(), cv::Size(640, 480), 504, 0.15, cv::Size(640, 480),
       cv::Size(504, 378), cv::Rect(0, 0, 504, 378), Eigen::Vector4d(347.756806068, 347.943741188, 252.0, 189.0)},
      {"D455-518", "radtan", d455Calibration(), cv::Size(640, 480), 518, 0.15, cv::Size(640, 480),
       cv::Size(518, 392), cv::Rect(0, 0, 518, 392), Eigen::Vector4d(357.416717348, 360.830546417, 259.0, 196.0)},
      {"UMA-VI-uEye-518", "radtan", umaViUeyeCalibration(), cv::Size(752, 480), 518, 0.2, cv::Size(759, 476),
       cv::Size(518, 322), cv::Rect(0, 0, 518, 322), Eigen::Vector4d(423.294647063, 419.975683289, 259.0, 161.0)},
  };

  for (const TestCase &test : cases) {
    SCOPED_TRACE(test.name);
    const ov_core::FF3DPreprocessPlan plan = ov_core::makeFF3DPreprocessPlan(
        0, test.distortion_model, test.calibration, test.input_size, test.target_width, test.fov_scale);
    EXPECT_EQ(plan.square_size, test.square_size);
    EXPECT_EQ(plan.resized_size, test.resized_size);
    EXPECT_EQ(plan.output_roi, test.output_roi);
    EXPECT_EQ(plan.output_size(), test.output_roi.size());
    for (int index = 0; index < 4; ++index) {
      EXPECT_NEAR(plan.output_calib(index), test.output_intrinsics(index), 1e-6);
    }
  }
}

TEST(FF3DPreprocessing, AppliesOnePlanToImageAndBinaryMask) {
  Eigen::VectorXd calibration(8);
  calibration << 60.0, 58.0, 31.0, 23.0, 0.0, 0.0, 0.0, 0.0;
  const cv::Size input_size(64, 48);
  const ov_core::FF3DPreprocessPlan plan =
      ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, input_size, 56, 0.15);

  cv::Mat image(input_size, CV_8UC3);
  cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(255));
  cv::Mat mask(input_size, CV_8UC1, cv::Scalar(0));
  cv::rectangle(mask, cv::Rect(18, 12, 20, 16), cv::Scalar(255), cv::FILLED);
  const cv::Mat image_before = image.clone();
  const cv::Mat mask_before = mask.clone();

  const ov_core::FF3DPreprocessOutput output = ov_core::applyFF3DPreprocessPlan(plan, image, mask);
  EXPECT_EQ(output.image.size(), plan.output_size());
  EXPECT_EQ(output.image.type(), image.type());
  EXPECT_EQ(output.mask.size(), plan.output_size());
  EXPECT_EQ(output.mask.type(), CV_8UC1);
  EXPECT_EQ(cv::norm(image, image_before, cv::NORM_INF), 0.0);
  EXPECT_EQ(cv::norm(mask, mask_before, cv::NORM_INF), 0.0);

  cv::Mat soft_mask;
  cv::inRange(output.mask, cv::Scalar(1), cv::Scalar(254), soft_mask);
  EXPECT_EQ(cv::countNonZero(soft_mask), 0);
  EXPECT_GT(cv::countNonZero(output.mask), 0);
  EXPECT_LT(cv::countNonZero(output.mask), output.mask.rows * output.mask.cols);

  const ov_core::FF3DPreprocessOutput image_only = ov_core::applyFF3DPreprocessPlan(plan, image);
  EXPECT_TRUE(image_only.mask.empty());
  EXPECT_EQ(image_only.image.size(), plan.output_size());
}

TEST(FF3DPreprocessing, KeepsFullTumViFisheyeModelGrid) {
  const ov_core::FF3DPreprocessPlan plan =
      ov_core::makeFF3DPreprocessPlan(0, "equidistant", tumViCalibration(), cv::Size(1024, 1024), 518, 0.2);

  EXPECT_EQ(plan.input_size, cv::Size(1024, 1024));
  EXPECT_EQ(plan.resized_size, cv::Size(518, 518));
  EXPECT_EQ(plan.output_size(), cv::Size(518, 518));
  EXPECT_EQ(plan.output_roi, cv::Rect(0, 0, 518, 518));
  EXPECT_EQ(plan.map_x.size(), plan.input_size);
  EXPECT_EQ(plan.map_y.size(), plan.input_size);
  EXPECT_EQ(plan.map_x.type(), CV_32FC1);
  EXPECT_EQ(plan.map_y.type(), CV_32FC1);
  EXPECT_TRUE(plan.output_calib.tail<4>().isZero());
}

TEST(FF3DPreprocessing, CropsWidePinholeAroundPrincipalPointAtFullHeight) {
  // KITTI-360 image_00: rectified 1408x376 with the principal point 51 px below the image centre.
  Eigen::VectorXd calibration(8);
  calibration << 552.554261, 552.554261, 682.049453, 238.769549, 0.0, 0.0, 0.0, 0.0;
  const cv::Size input_size(1408, 376);
  const ov_core::FF3DPreprocessPlan plan =
      ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, input_size, 518, 0.15, 1.85);

  EXPECT_EQ(plan.square_size, input_size);
  EXPECT_EQ(plan.resized_size, cv::Size(1049, 280));
  EXPECT_EQ(plan.output_roi, cv::Rect(249, 0, 518, 280));
  const double scale_x = 1049.0 / 1408.0;
  const double scale_y = 280.0 / 376.0;
  EXPECT_NEAR(plan.output_calib(0), 552.554261 * scale_x, 1e-9);
  EXPECT_NEAR(plan.output_calib(1), 552.554261 * scale_y, 1e-9);
  EXPECT_NEAR(plan.output_calib(2), 682.049453 * scale_x - 249.0, 1e-9);
  EXPECT_NEAR(plan.output_calib(3), 238.769549 * scale_y, 1e-9);
  EXPECT_TRUE(plan.output_calib.tail<4>().isZero());

  // The rectified camera passes through the remap unchanged: a pixel on the principal point stays there.
  EXPECT_NEAR(plan.map_x.at<float>(238, 682), 682.0f, 1e-3f);
  EXPECT_NEAR(plan.map_y.at<float>(238, 682), 238.0f, 1e-3f);

  const cv::Mat image(input_size, CV_8UC1, cv::Scalar(77));
  const ov_core::FF3DPreprocessOutput output = ov_core::applyFF3DPreprocessPlan(plan, image);
  EXPECT_EQ(output.image.size(), cv::Size(518, 280));
  EXPECT_EQ(cv::countNonZero(output.image != 77), 0);

  EXPECT_THROW(ov_core::makeFF3DPreprocessPlan(0, "equidistant", tumViCalibration(), cv::Size(1024, 1024), 518, 0.2, 1.85),
               std::invalid_argument);
  EXPECT_THROW(ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, input_size, 518, 0.15, -1.0),
               std::invalid_argument);
  EXPECT_THROW(ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, input_size, 518, 0.15, 4.0), std::runtime_error);
}

TEST(FF3DPreprocessing, RejectsInvalidConfigurationAndInputShape) {
  const Eigen::VectorXd calibration = eurocCalibration();
  EXPECT_THROW(ov_core::makeFF3DPreprocessPlan(0, "unknown", calibration, cv::Size(752, 480), 518), std::invalid_argument);
  EXPECT_THROW(ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, cv::Size(752, 480), 500), std::invalid_argument);

  const ov_core::FF3DPreprocessPlan plan =
      ov_core::makeFF3DPreprocessPlan(0, "radtan", calibration, cv::Size(752, 480), 504, 0.15);
  ov_core::FF3DPreprocessPlan invalid_plan = plan;
  invalid_plan.output_roi.width = 0;
  EXPECT_THROW(ov_core::applyFF3DPreprocessPlan(invalid_plan, cv::Mat::zeros(480, 752, CV_8UC1)), std::invalid_argument);
  EXPECT_THROW(ov_core::applyFF3DPreprocessPlan(plan, cv::Mat::zeros(479, 752, CV_8UC1)), std::invalid_argument);
  EXPECT_THROW(ov_core::applyFF3DPreprocessPlan(plan, cv::Mat::zeros(480, 752, CV_8UC1),
                                               cv::Mat::zeros(480, 752, CV_8UC3)),
               std::invalid_argument);
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
