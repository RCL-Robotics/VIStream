#ifndef OV_MSCKF_STREAMDEPTHSCALE_H
#define OV_MSCKF_STREAMDEPTHSCALE_H

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "update/Factor_DepthScaleLog.h"
#include "update/StreamDepthScaleTypes.h"

namespace ov_msckf {

inline double median_of(std::vector<double> values) {
  if (values.empty())
    return std::numeric_limits<double>::quiet_NaN();
  const size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  double result = values[middle];
  if (values.size() % 2 == 0) {
    const double lower = *std::max_element(values.begin(), values.begin() + middle);
    result = 0.5 * (lower + result);
  }
  return result;
}

} // namespace ov_msckf

#endif // OV_MSCKF_STREAMDEPTHSCALE_H
