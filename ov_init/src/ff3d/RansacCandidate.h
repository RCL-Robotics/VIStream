#ifndef OV_INIT_FF3D_RANSAC_CANDIDATE_H
#define OV_INIT_FF3D_RANSAC_CANDIDATE_H

#include <Eigen/Core>

#include <cmath>

namespace ov_init {

inline bool ff3d_ransac_candidate_is_scoreable(const Eigen::VectorXd &state,
                                                const Eigen::Vector3d &velocity,
                                                const Eigen::Vector3d &gravity) {
  constexpr double min_abs_scale = 1e-12;
  return state.size() > 0 && state.allFinite() && velocity.allFinite() && gravity.allFinite() &&
         std::abs(state(0)) > min_abs_scale;
}

} // namespace ov_init

#endif // OV_INIT_FF3D_RANSAC_CANDIDATE_H
