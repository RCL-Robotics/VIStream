/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 OpenVINS Contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_MSCKF_SERIAL_IMAGE_DECODER_H
#define OV_MSCKF_SERIAL_IMAGE_DECODER_H

#include <sensor_msgs/CompressedImage.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/image_encodings.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ov_msckf {

/// Materialize one serial camera message in the format consumed by the tracker.
/// Raw images are returned unchanged. Compressed images preserve the legacy
/// color-decode-then-grayscale pixel path while avoiding an intermediate ROS
/// color image and its full-frame copy.
inline sensor_msgs::Image::ConstPtr materialize_serial_image(const sensor_msgs::Image::ConstPtr &raw,
                                                             const sensor_msgs::CompressedImage::ConstPtr &compressed) {
  if (raw != nullptr)
    return raw;
  if (compressed == nullptr || compressed->data.empty())
    return sensor_msgs::Image::ConstPtr();

  const cv::Mat color = cv::imdecode(compressed->data, cv::IMREAD_COLOR);
  if (color.empty() || color.type() != CV_8UC3)
    return sensor_msgs::Image::ConstPtr();
  cv::Mat gray;
  cv::cvtColor(color, gray, cv::COLOR_BGR2GRAY);

  sensor_msgs::ImagePtr output(new sensor_msgs::Image());
  output->header = compressed->header;
  output->height = static_cast<uint32_t>(gray.rows);
  output->width = static_cast<uint32_t>(gray.cols);
  output->encoding = sensor_msgs::image_encodings::MONO8;
  output->is_bigendian = false;
  output->step = output->width;
  output->data.resize(static_cast<size_t>(output->height) * output->step);
  if (gray.isContinuous()) {
    std::memcpy(output->data.data(), gray.data, output->data.size());
    return output;
  }
  for (int row = 0; row < gray.rows; ++row) {
    std::memcpy(output->data.data() + static_cast<size_t>(row) * output->step, gray.ptr(row), output->step);
  }
  return output;
}

} // namespace ov_msckf

#endif // OV_MSCKF_SERIAL_IMAGE_DECODER_H
