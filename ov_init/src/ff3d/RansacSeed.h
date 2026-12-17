#ifndef OV_INIT_FF3D_RANSAC_SEED_H
#define OV_INIT_FF3D_RANSAC_SEED_H

#include <cstdint>
#include <limits>
#include <random>

namespace ov_init {

inline std::uint32_t ff3d_ransac_resolve_seed(int configured_seed) {
  if (configured_seed >= 0) {
    return static_cast<std::uint32_t>(configured_seed);
  }
  const std::uint32_t entropy = static_cast<std::uint32_t>(std::random_device{}());
  return entropy & static_cast<std::uint32_t>(std::numeric_limits<int>::max());
}

} // namespace ov_init

#endif // OV_INIT_FF3D_RANSAC_SEED_H
