/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2025-2026 Yuantai-Z
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_INIT_FF3D_RANSAC_GATE_POLICY_H
#define OV_INIT_FF3D_RANSAC_GATE_POLICY_H

#include <cmath>

namespace ov_init {

/// The RANSAC minimum inlier ratio must be a finite value in [0, 1].
inline bool ff3d_ransac_min_inlier_ratio_valid(double min_inlier_ratio) {
  return std::isfinite(min_inlier_ratio) && min_inlier_ratio >= 0.0 && min_inlier_ratio <= 1.0;
}

/// Accept a RANSAC result whose finite inlier ratio reaches the minimum ratio.
inline bool ff3d_ransac_inlier_ratio_admissible(double inlier_ratio, double min_inlier_ratio) {
  if (!std::isfinite(inlier_ratio)) {
    return false;
  }
  constexpr double kThresholdEpsilon = 1e-12;
  return inlier_ratio + kThresholdEpsilon >= min_inlier_ratio;
}

} // namespace ov_init

#endif // OV_INIT_FF3D_RANSAC_GATE_POLICY_H
