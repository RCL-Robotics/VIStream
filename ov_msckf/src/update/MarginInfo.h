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

#ifndef OV_MSCKF_MARGININFO_H
#define OV_MSCKF_MARGININFO_H

#include <Eigen/Eigen>
#include <algorithm>
#include <ceres/ceres.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ov_msckf {

/**
 * @brief Manifold type of a parameter block supported by the persistent marginal prior.
 *
 * Determines a block's global size (the Ceres parameter dimension) vs local/error size (the tangent
 * dimension used when accumulating the marginalization information matrix). Only QUAT differs (4 vs 3).
 */
enum class MargType { QUAT = 0, VEC1 = 1, VEC3 = 2, VEC8 = 3 };

inline int marg_global_size(MargType t) {
  switch (t) {
  case MargType::QUAT:
    return 4;
  case MargType::VEC1:
    return 1;
  case MargType::VEC3:
    return 3;
  case MargType::VEC8:
    return 8;
  }
  return 0;
}

inline int marg_local_size(MargType t) {
  switch (t) {
  case MargType::QUAT:
    return 3;
  case MargType::VEC1:
    return 1;
  case MargType::VEC3:
    return 3;
  case MargType::VEC8:
    return 8;
  }
  return 0;
}

inline std::string marg_type_str(MargType t) {
  switch (t) {
  case MargType::QUAT:
    return "quat";
  case MargType::VEC1:
    return "vec1";
  case MargType::VEC3:
    return "vec3";
  case MargType::VEC8:
    return "vec8";
  }
  return "vec3";
}

/// Row-major dense matrix (Ceres writes analytic Jacobians row-major)
typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> RowMajorXd;

/**
 * @brief One factor's contribution to the marginalization (ported from VINS-Mono ResidualBlockInfo).
 *
 * Wraps a Ceres cost function (one of OUR ov_init factors), its parameter blocks, and which of those
 * blocks are to be marginalized (drop_set, indices into parameter_blocks). Evaluate() linearizes the
 * factor at the current parameter values (applying the robust loss if any) and caches residual+Jacobians.
 */
struct ResidualBlockInfo {
  ceres::CostFunction *cost_function;
  ceres::LossFunction *loss_function;
  std::vector<double *> parameter_blocks;
  std::vector<int> drop_set;

  // Filled by Evaluate()
  std::vector<RowMajorXd> jacobians; // per block: [num_residuals x global_size]
  Eigen::VectorXd residuals;

  ResidualBlockInfo(ceres::CostFunction *cf, ceres::LossFunction *lf, std::vector<double *> pb, std::vector<int> ds)
      : cost_function(cf), loss_function(lf), parameter_blocks(std::move(pb)), drop_set(std::move(ds)) {}

  bool Evaluate();
};

/**
 * @brief Rank-revealing square-root marginalization engine.
 *
 * Structure ported from VINS-Mono's MarginalizationInfo, but:
 *  - it consumes OUR ov_init Ceres factors (Factor_ImuCPIv1 / Factor_ImageReprojCalib / Factor_GenericPrior),
 *  - it accumulates the information matrix in OUR tangent convention (QUAT = 4 global / 3 local), and
 *  - it emits a dedicated frozen JPL-left marginal prior (instead of VINS' MarginalizationFactor).
 *
 * Usage per marginalization step:
 *   1. setBlockType() for every parameter block that will appear (so we know global/local size + prior type).
 *   2. addResidualBlockInfo() for each factor touching the to-be-removed states (prior, IMU, visual).
 *   3. preMarginalize() linearizes all factors and stores linearization points.
 *   4. marginalize() eliminates the drop-column range directly from stacked J,r with a pivoted QR and
 *      a small SVD of its triangular core, avoiding Schur-complement subtraction in normal equations.
 *   5. makePriorFactor() builds a frozen marginal prior for the next optimization, plus the kept block
 *      pointers (shifted through addr_shift to their addresses in the next window).
 */
class MarginInfo {
public:
  MarginInfo() = default;
  ~MarginInfo();

  /// Register a block address -> manifold type (call before addResidualBlockInfo)
  void setBlockType(double *addr, MargType type) { block_type[reinterpret_cast<long>(addr)] = type; }

  /// Mark an independently eliminated Euclidean drop block. The structured OLD path supports VEC1
  /// and VEC3 leaves, at most one marked leaf per factor, and exactly 15 unmarked/core drop dimensions.
  void markIndependentDropBlock(double *addr) { independent_drop_addrs.insert(reinterpret_cast<long>(addr)); }

  /// Add a factor (ownership of rbi, its cost_function, and its non-shared loss_function transfers here).
  void addResidualBlockInfo(ResidualBlockInfo *rbi);

  /// Linearize all factors and record their finite linearization points; false rejects the new prior.
  bool preMarginalize();

  /// Eliminate the drop set directly from the stacked square-root system.
  bool marginalize();

  /// Build the frozen prior factor for the next window without changing the canonical state-tangent H/g.
  /// @param addr_shift maps current block addresses -> their addresses in the next (slid) window
  /// @param out_blocks filled with the kept block pointers (shifted), in the prior's variable order
  /// @return a newly-allocated factor (caller/Ceres takes ownership), or nullptr on failure
  ceres::CostFunction *makePriorFactor(const std::unordered_map<long, double *> &addr_shift,
                                       std::vector<double *> &out_blocks) const;

  /// True when the reduced prior still references this exact persistent parameter block.
  bool keepsBlock(const double *address) const {
    const long key = reinterpret_cast<long>(address);
    return std::find(keep_addr.begin(), keep_addr.end(), key) != keep_addr.end();
  }

  /// True when the latest successful marginalization used the independent-leaf structured path.
  bool usedStructuredPath() const { return used_structured_path_; }

  /// Total local size of marginalized / kept variables (set by marginalize())
  int m = 0;
  int n = 0;

private:
  std::vector<ResidualBlockInfo *> factors;

  // Per-block bookkeeping keyed by address
  std::unordered_map<long, MargType> block_type;
  std::unordered_map<long, int> block_gsize;                // addr -> global (Ceres) size
  std::unordered_set<long> drop_addrs;                      // blocks to be marginalized out
  std::unordered_set<long> independent_drop_addrs;          // structurally independent VEC1/VEC3 drop leaves
  std::unordered_map<long, int> block_idx;                 // local index in the big A (drop first, keep after)
  std::unordered_map<long, std::vector<double>> block_data; // linearization-point values (global size)

  // Kept-block metadata (ordered), produced by marginalize()
  std::vector<long> keep_addr;
  std::vector<MargType> keep_type;

  // Reduced prior over the kept blocks (local/error space)
  Eigen::MatrixXd prior_Info; // n x n reduced information
  Eigen::VectorXd prior_grad; // n x 1 reduced gradient
  bool linearization_valid_ = false;
  bool prior_valid_ = false;
  bool used_structured_path_ = false;
};

} // namespace ov_msckf

#endif // OV_MSCKF_MARGININFO_H
