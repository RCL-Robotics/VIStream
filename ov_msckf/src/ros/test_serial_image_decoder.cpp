#include "ros/SerialImageDecoder.h"

#include <cv_bridge/cv_bridge.h>
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <cstdint>

namespace {

class SerialImageDecoderTest : public ::testing::Test {
protected:
  void SetUp() override {
    cv::Mat fixture(48, 64, CV_8UC3);
    for (int row = 0; row < fixture.rows; ++row) {
      for (int col = 0; col < fixture.cols; ++col) {
        const int base = 24 + (5 * col + 3 * row) % 200;
        fixture.at<cv::Vec3b>(row, col) = cv::Vec3b(
            cv::saturate_cast<uint8_t>(base + 12 * ((col / 8) % 3 - 1)),
            cv::saturate_cast<uint8_t>(base + 8 * ((row / 8) % 3 - 1)),
            cv::saturate_cast<uint8_t>(base + 10 * (((col + row) / 8) % 3 - 1)));
      }
    }

    compressed.reset(new sensor_msgs::CompressedImage());
    compressed->header.seq = 73;
    compressed->header.stamp = ros::Time(1710754612, 345678901);
    compressed->header.frame_id = "cam0_optical";
    compressed->format = "bgr8; jpeg compressed bgr8";
    ASSERT_TRUE(cv::imencode(".jpg", fixture, compressed->data, {cv::IMWRITE_JPEG_QUALITY, 92}));
  }

  cv::Mat direct_view(const sensor_msgs::Image::ConstPtr &image) const {
    return cv::Mat(static_cast<int>(image->height), static_cast<int>(image->width), CV_8UC1,
                   const_cast<uint8_t *>(image->data.data()), image->step);
  }

  cv::Mat legacy_color_then_mono() const {
    cv_bridge::CvImagePtr color = cv_bridge::toCvCopy(compressed);
    color->encoding = color->encoding.empty() ? sensor_msgs::image_encodings::BGR8 : color->encoding;
    sensor_msgs::ImagePtr decoded_color(new sensor_msgs::Image());
    color->toImageMsg(*decoded_color);
    return cv_bridge::toCvCopy(decoded_color, sensor_msgs::image_encodings::MONO8)->image.clone();
  }

  sensor_msgs::CompressedImagePtr compressed;
};

TEST_F(SerialImageDecoderTest, RawImageIsPassedThroughWithoutCopy) {
  sensor_msgs::ImagePtr raw(new sensor_msgs::Image());
  raw->header.seq = 12;
  raw->header.stamp = ros::Time(42, 9);
  raw->header.frame_id = "raw_camera";
  raw->height = 2;
  raw->width = 3;
  raw->encoding = sensor_msgs::image_encodings::RGB8;
  raw->step = 9;
  raw->data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};

  const sensor_msgs::Image::ConstPtr output = ov_msckf::materialize_serial_image(raw, compressed);

  ASSERT_NE(nullptr, output);
  EXPECT_EQ(raw.get(), output.get());
  EXPECT_EQ(sensor_msgs::image_encodings::RGB8, output->encoding);
  EXPECT_EQ(raw->data, output->data);
}

TEST_F(SerialImageDecoderTest, GrayscaleDecodePreservesMessageMetadata) {
  const sensor_msgs::Image::ConstPtr output =
      ov_msckf::materialize_serial_image(sensor_msgs::Image::ConstPtr(), compressed);

  ASSERT_NE(nullptr, output);
  EXPECT_EQ(compressed->header.seq, output->header.seq);
  EXPECT_EQ(compressed->header.stamp, output->header.stamp);
  EXPECT_EQ(compressed->header.frame_id, output->header.frame_id);
  EXPECT_EQ(48u, output->height);
  EXPECT_EQ(64u, output->width);
  EXPECT_EQ(sensor_msgs::image_encodings::MONO8, output->encoding);
  EXPECT_FALSE(output->is_bigendian);
  EXPECT_EQ(output->width, output->step);
  EXPECT_EQ(static_cast<size_t>(output->height) * output->step, output->data.size());
}

TEST_F(SerialImageDecoderTest, GrayscalePixelsExactlyMatchLegacyConversion) {
  const sensor_msgs::Image::ConstPtr output =
      ov_msckf::materialize_serial_image(sensor_msgs::Image::ConstPtr(), compressed);
  ASSERT_NE(nullptr, output);
  const cv::Mat legacy = legacy_color_then_mono();
  const cv::Mat direct = direct_view(output);
  ASSERT_EQ(legacy.size(), direct.size());

  cv::Mat difference;
  cv::absdiff(legacy, direct, difference);
  EXPECT_EQ(0, cv::countNonZero(difference));
}

TEST_F(SerialImageDecoderTest, InvalidCompressedPayloadReturnsNull) {
  compressed->data = {0x00, 0x01, 0x02, 0x03};
  EXPECT_EQ(nullptr, ov_msckf::materialize_serial_image(sensor_msgs::Image::ConstPtr(), compressed));
}

} // namespace

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
