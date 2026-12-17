#ifndef OV_MSCKF_UPDATE_STREAMPOINTCLOUDSAMPLER_H
#define OV_MSCKF_UPDATE_STREAMPOINTCLOUDSAMPLER_H

#include <cmath>

#include <opencv2/core.hpp>

namespace ov_msckf {

/// A model point-cloud sample has usable geometry when its XYZ is finite and not at the camera centre.
/// The sign of Z is not checked: the persistent model anchor may place valid points behind a camera.
inline bool valid_stream_pointcloud_geometry(const cv::Vec4f &point) {
  return std::isfinite(point[0]) && std::isfinite(point[1]) && std::isfinite(point[2]) &&
         (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]) > 1e-12f;
}

} // namespace ov_msckf

#endif // OV_MSCKF_UPDATE_STREAMPOINTCLOUDSAMPLER_H
