#ifndef OV_MSCKF_UPDATE_STREAMDEPTHSAMPLER_H
#define OV_MSCKF_UPDATE_STREAMDEPTHSAMPLER_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/core.hpp>

namespace ov_msckf {

/// Confidence value at the given rank (0..1) of the whole frame, a within-frame rank gate (a landmark's confidence
/// must not be in the lowest `rank` share of the frame). NaN when the image is empty or not CV_32FC2 [depth, confidence].
inline float stream_depth_confidence_threshold(const cv::Mat &depth_with_conf, double rank) {
  if (depth_with_conf.empty() || depth_with_conf.type() != CV_32FC2 || !std::isfinite(rank))
    return std::numeric_limits<float>::quiet_NaN();
  std::vector<float> values;
  values.reserve(static_cast<size_t>(depth_with_conf.rows) * depth_with_conf.cols);
  for (int v = 0; v < depth_with_conf.rows; v++) {
    const cv::Vec2f *row = depth_with_conf.ptr<cv::Vec2f>(v);
    for (int u = 0; u < depth_with_conf.cols; u++) {
      const float confidence = row[u][1];
      values.push_back(std::isfinite(confidence) ? confidence : -std::numeric_limits<float>::infinity());
    }
  }
  if (values.empty())
    return std::numeric_limits<float>::quiet_NaN();
  const size_t index = std::min(values.size() - 1, static_cast<size_t>(std::max(0.0, rank) * values.size()));
  std::nth_element(values.begin(), values.begin() + index, values.end());
  return values[index];
}

/// Sample the raw model depth at grid pixel (u, v) with the viewer anchor's rules: bilinear depth, no depth edge in
/// the 4 x 4 pixels around the sample (max / min <= edge_max_ratio), confidence at the nearest pixel at least
/// `confidence_threshold`, and the pixel at least one away from the border. Returns false when rejected.
inline bool sample_stream_depth(const cv::Mat &depth_with_conf, double u, double v, double edge_max_ratio,
                                float confidence_threshold, double *depth, float *confidence = nullptr) {
  if (depth == nullptr || depth_with_conf.empty() || depth_with_conf.type() != CV_32FC2 || !std::isfinite(u) ||
      !std::isfinite(v))
    return false;
  const int width = depth_with_conf.cols, height = depth_with_conf.rows;
  if (u < 1.0 || u > width - 2.0 || v < 1.0 || v > height - 2.0)
    return false;
  const int u0 = static_cast<int>(std::floor(u)), v0 = static_cast<int>(std::floor(v));
  const double a = u - u0, b = v - v0;
  const auto at = [&](int row, int col) { return depth_with_conf.at<cv::Vec2f>(row, col); };
  const double sample = at(v0, u0)[0] * (1 - a) * (1 - b) + at(v0, u0 + 1)[0] * a * (1 - b) +
                        at(v0 + 1, u0)[0] * (1 - a) * b + at(v0 + 1, u0 + 1)[0] * a * b;
  if (!std::isfinite(sample) || !(sample > 1e-4))
    return false;
  double patch_min = std::numeric_limits<double>::infinity(), patch_max = -std::numeric_limits<double>::infinity();
  for (int dy = -1; dy <= 2; dy++) {
    for (int dx = -1; dx <= 2; dx++) {
      const double value = at(std::min(std::max(v0 + dy, 0), height - 1), std::min(std::max(u0 + dx, 0), width - 1))[0];
      if (!std::isfinite(value))
        return false;
      patch_min = std::min(patch_min, value);
      patch_max = std::max(patch_max, value);
    }
  }
  if (patch_max / std::max(patch_min, 1e-6) > edge_max_ratio)
    return false;
  const float confidence_here = at(static_cast<int>(std::lround(v)), static_cast<int>(std::lround(u)))[1];
  if (std::isfinite(confidence_threshold) && !(confidence_here >= confidence_threshold))
    return false;
  *depth = sample;
  if (confidence)
    *confidence = confidence_here;
  return true;
}

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATE_STREAMDEPTHSAMPLER_H
