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

#include "MarginInfo.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "Factor_MarginalPrior.h"
#include "utils/colors.h"
#include "utils/print.h"
#include "utils/quat_ops.h"

using namespace ov_msckf;

extern "C" void dgesdd_(char *jobz, int *rows, int *columns, double *matrix, int *leading_dimension,
                         double *singular_values, double *left_vectors, int *left_leading_dimension,
                         double *right_vectors_transpose, int *right_leading_dimension, double *workspace,
                         int *workspace_size, int *integer_workspace, int *info);

namespace {

using DgesddFunction = decltype(&dgesdd_);

template <typename Function> Function lapackSymbol(void *handle, const char *name) {
  void *symbol = dlsym(handle, name);
  if (symbol == nullptr)
    throw std::runtime_error(std::string("[MARG-LAPACK] missing MKL symbol: ") + name);
  return reinterpret_cast<Function>(symbol);
}

/// Read VISTREAM_LAPACK_<suffix>, falling back to the legacy OV_MARGIN_LAPACK_<suffix> name when unset.
const char *lapackEnv(const char *suffix) {
  const char *value = std::getenv((std::string("VISTREAM_LAPACK_") + suffix).c_str());
  if (value != nullptr)
    return value;
  return std::getenv((std::string("OV_MARGIN_LAPACK_") + suffix).c_str());
}

DgesddFunction lapackSvd() {
  static const DgesddFunction function = [] {
    const char *backend = lapackEnv("BACKEND");
    const char *library = lapackEnv("LIBRARY");
    if (backend == nullptr || *backend == '\0' || std::strcmp(backend, "atlas") == 0) {
      if (library != nullptr && *library != '\0')
        throw std::runtime_error("[MARG-LAPACK] VISTREAM_LAPACK_LIBRARY requires backend=mkl");
      return &dgesdd_;
    }
    if (std::strcmp(backend, "mkl") != 0)
      throw std::runtime_error(std::string("[MARG-LAPACK] unsupported backend: ") + backend);
    if (library == nullptr || *library == '\0')
      library = "libmkl_rt.so";
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
    flags |= RTLD_DEEPBIND;
#endif
    void *handle = dlopen(library, flags);
    if (handle == nullptr)
      throw std::runtime_error(std::string("[MARG-LAPACK] cannot load MKL: ") + dlerror());
    try {
      const auto svd = lapackSymbol<DgesddFunction>(handle, "dgesdd_");
      const auto set_interface = lapackSymbol<int (*)(int)>(handle, "MKL_Set_Interface_Layer");
      const auto set_threading = lapackSymbol<int (*)(int)>(handle, "MKL_Set_Threading_Layer");
      const auto set_threads = lapackSymbol<void (*)(int)>(handle, "MKL_Set_Num_Threads");
      const auto get_threads = lapackSymbol<int (*)()>(handle, "MKL_Get_Max_Threads");
      // MKL_INTERFACE_LP64=0, MKL_THREADING_SEQUENTIAL=1; keep the provider loaded.
      if (set_interface(0) != 0 || set_threading(1) != 1)
        throw std::runtime_error("[MARG-LAPACK] MKL rejected LP64/sequential mode");
      set_threads(1);
      if (get_threads() != 1)
        throw std::runtime_error("[MARG-LAPACK] MKL did not select one thread");
      PRINT_INFO(GREEN "[MARG-LAPACK]: backend=mkl library=%s threads=1\n" RESET, library);
      return svd;
    } catch (...) {
      dlclose(handle);
      throw;
    }
  }();
  return function;
}

bool computeLapackThinLeftSvd(const Eigen::MatrixXd &input, Eigen::MatrixXd &left_vectors,
                              Eigen::VectorXd &singular_values, const char *&failure_stage, int &lapack_info,
                              DgesddFunction dgesdd = lapackSvd()) {
  failure_stage = nullptr;
  lapack_info = 0;
  if (input.rows() <= 0 || input.cols() <= 0 || input.rows() > input.cols() || !input.allFinite()) {
    failure_stage = "input";
    return false;
  }

  int rows = static_cast<int>(input.rows());
  int columns = static_cast<int>(input.cols());
  int minimum_dimension = std::min(rows, columns);
  int leading_dimension = std::max(1, rows);
  int left_leading_dimension = std::max(1, rows);
  int right_leading_dimension = std::max(1, minimum_dimension);
  char job = 'S';
  Eigen::MatrixXd working_matrix = input;
  singular_values.resize(minimum_dimension);
  left_vectors.resize(rows, minimum_dimension);
  Eigen::MatrixXd right_vectors_transpose(minimum_dimension, columns);
  std::vector<int> integer_workspace(static_cast<size_t>(8 * minimum_dimension));

  double workspace_query = 0.0;
  int workspace_size = -1;
  dgesdd(&job, &rows, &columns, working_matrix.data(), &leading_dimension, singular_values.data(),
          left_vectors.data(), &left_leading_dimension, right_vectors_transpose.data(), &right_leading_dimension,
          &workspace_query, &workspace_size, integer_workspace.data(), &lapack_info);
  if (lapack_info != 0) {
    failure_stage = "workspace_query";
    return false;
  }
  if (!std::isfinite(workspace_query) || workspace_query < 1.0 ||
      workspace_query > static_cast<double>(std::numeric_limits<int>::max())) {
    failure_stage = "workspace_size";
    return false;
  }

  workspace_size = static_cast<int>(std::ceil(workspace_query));
  std::vector<double> workspace(static_cast<size_t>(workspace_size));
  working_matrix = input;
  dgesdd(&job, &rows, &columns, working_matrix.data(), &leading_dimension, singular_values.data(),
          left_vectors.data(), &left_leading_dimension, right_vectors_transpose.data(), &right_leading_dimension,
          workspace.data(), &workspace_size, integer_workspace.data(), &lapack_info);
  if (lapack_info != 0) {
    failure_stage = "solve";
    return false;
  }
  if (!singular_values.allFinite() || !left_vectors.allFinite()) {
    failure_stage = "output";
    return false;
  }
  return true;
}

struct ProjectedDropSystem {
  Eigen::MatrixXd null_companion;
  int rank = 0;
  double singular_value_cutoff = 0.0;
  bool used_lapack = false;
};

bool projectNormalizedCompactDropSystem(const Eigen::MatrixXd &normalized_drop, const Eigen::MatrixXd &companion,
                                        double original_drop_scale, int full_drop_size,
                                        ProjectedDropSystem &projection) {
  projection = ProjectedDropSystem();
  if (normalized_drop.rows() != companion.rows() || normalized_drop.rows() > normalized_drop.cols() ||
      normalized_drop.cols() != full_drop_size || !normalized_drop.allFinite() || !companion.allFinite() ||
      !std::isfinite(original_drop_scale) || original_drop_scale < 0.0 || full_drop_size <= 0)
    return false;

  if (normalized_drop.rows() == 0) {
    projection.null_companion = companion;
    return true;
  }
  if (original_drop_scale == 0.0) {
    projection.null_companion = companion;
    projection.singular_value_cutoff = std::numeric_limits<double>::infinity();
    return true;
  }

  Eigen::MatrixXd left_vectors;
  Eigen::VectorXd singular_values;
  const char *lapack_failure_stage = nullptr;
  int lapack_info = 0;
  projection.used_lapack =
      computeLapackThinLeftSvd(normalized_drop, left_vectors, singular_values, lapack_failure_stage, lapack_info);
  if (projection.used_lapack && lapackSvd() != &dgesdd_) {
    const double cutoff = std::max(1e-4 / original_drop_scale,
        std::sqrt(std::numeric_limits<double>::epsilon() * full_drop_size) * singular_values(0));
    const double band = 64.0 * std::numeric_limits<double>::epsilon() * full_drop_size *
                        std::max(singular_values(0), cutoff);
    bool near_boundary = !std::isfinite(cutoff) || !std::isfinite(band) || band <= 0.0;
    for (int index = 0; index < singular_values.size() && !near_boundary; ++index)
      near_boundary = std::abs(singular_values(index) - cutoff) <= band;
    // Preserve the linked provider's rank decision at the strict cutoff.
    if (near_boundary)
      projection.used_lapack = computeLapackThinLeftSvd(normalized_drop, left_vectors, singular_values,
                                                       lapack_failure_stage, lapack_info, &dgesdd_);
  }
  if (!projection.used_lapack) {
    if (lapack_info < 0) {
      PRINT_ERROR(RED "[MARG-QR]: LAPACK dgesdd rejected argument %d during %s\n" RESET, -lapack_info,
                  lapack_failure_stage != nullptr ? lapack_failure_stage : "unknown");
      return false;
    }
    PRINT_WARNING(YELLOW "[MARG-QR]: LAPACK dgesdd failed during %s (info=%d); using JacobiSVD fallback\n" RESET,
                  lapack_failure_stage != nullptr ? lapack_failure_stage : "unknown", lapack_info);
    Eigen::JacobiSVD<Eigen::MatrixXd> fallback_svd(normalized_drop, Eigen::ComputeFullU);
    singular_values = fallback_svd.singularValues();
    left_vectors = fallback_svd.matrixU();
  }
  if (singular_values.size() != normalized_drop.rows() || left_vectors.rows() != normalized_drop.rows() ||
      left_vectors.cols() != normalized_drop.rows() || !singular_values.allFinite() || !left_vectors.allFinite())
    return false;

  const double absolute_rank_cutoff = 1e-4 / original_drop_scale;
  const double relative_rank_multiplier =
      std::sqrt(std::numeric_limits<double>::epsilon() * static_cast<double>(std::max(1, full_drop_size)));
  projection.singular_value_cutoff =
      std::max(absolute_rank_cutoff, relative_rank_multiplier * singular_values(0));
  if (!std::isfinite(projection.singular_value_cutoff))
    return false;
  for (int index = 0; index < singular_values.size(); ++index) {
    if (singular_values(index) > projection.singular_value_cutoff)
      ++projection.rank;
  }

  const Eigen::MatrixXd transformed_companion = left_vectors.transpose() * companion;
  if (!transformed_companion.allFinite())
    return false;
  projection.null_companion = transformed_companion.bottomRows(normalized_drop.rows() - projection.rank);
  return projection.null_companion.allFinite();
}

bool projectDenseDropSystem(const Eigen::MatrixXd &normalized_drop, const Eigen::MatrixXd &companion,
                            double original_drop_scale, ProjectedDropSystem &projection) {
  if (normalized_drop.rows() != companion.rows() || normalized_drop.rows() <= 0 || normalized_drop.cols() <= 0 ||
      !normalized_drop.allFinite() || !companion.allFinite())
    return false;

  Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(normalized_drop);
  const int core_rows = std::min(static_cast<int>(normalized_drop.rows()), static_cast<int>(normalized_drop.cols()));
  if (qr.matrixQR().rows() != normalized_drop.rows() || qr.matrixQR().cols() != normalized_drop.cols() ||
      !qr.matrixQR().allFinite())
    return false;
  Eigen::MatrixXd compact_drop = qr.matrixQR().topRows(core_rows);
  compact_drop.template triangularView<Eigen::StrictlyLower>().setZero();
  const Eigen::MatrixXd transformed_companion = qr.householderQ().adjoint() * companion;
  if (!compact_drop.allFinite() || !transformed_companion.allFinite())
    return false;

  ProjectedDropSystem compact_projection;
  if (!projectNormalizedCompactDropSystem(compact_drop, transformed_companion.topRows(core_rows), original_drop_scale,
                                          static_cast<int>(normalized_drop.cols()), compact_projection))
    return false;

  projection = std::move(compact_projection);
  const int trailing_rows = static_cast<int>(normalized_drop.rows()) - core_rows;
  if (trailing_rows > 0) {
    Eigen::MatrixXd complete_null_companion(projection.null_companion.rows() + trailing_rows, companion.cols());
    complete_null_companion.topRows(projection.null_companion.rows()) = projection.null_companion;
    complete_null_companion.bottomRows(trailing_rows) = transformed_companion.bottomRows(trailing_rows);
    projection.null_companion = std::move(complete_null_companion);
  }
  return projection.null_companion.rows() == normalized_drop.rows() - projection.rank &&
         projection.null_companion.allFinite();
}

enum class StructuredProjectionStatus { SUCCESS, NOT_APPLICABLE, NUMERICAL_FAILURE };

struct DropColumnRange {
  long address = 0;
  int global_offset = 0;
  int packed_offset = 0;
  int size = 0;
};

struct StructuredProjectionTiming {
  double local_qr_ms = 0.0;
  double core_qr_ms = 0.0;
  double compact_svd_ms = 0.0;
  int leaf_count = 0;
  int compact_rows = 0;
};

double millisecondsSince(const std::chrono::steady_clock::time_point &start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

StructuredProjectionStatus projectStructuredDropSystem(
    const std::vector<ResidualBlockInfo *> &factors, const std::vector<int> &factor_row_offsets,
    const Eigen::MatrixXd &normalized_drop, const Eigen::MatrixXd &companion, double original_drop_scale,
    const std::unordered_map<long, MargType> &block_type, const std::unordered_set<long> &drop_addrs,
    const std::unordered_set<long> &independent_drop_addrs, const std::unordered_map<long, int> &block_idx,
    ProjectedDropSystem &projection, StructuredProjectionTiming &timing, std::string &fallback_reason) {
  fallback_reason.clear();
  if (independent_drop_addrs.empty()) {
    fallback_reason = "no_marked_leaves";
    return StructuredProjectionStatus::NOT_APPLICABLE;
  }
  if (factor_row_offsets.size() != factors.size() || normalized_drop.rows() != companion.rows() ||
      normalized_drop.cols() <= 0 || !normalized_drop.allFinite() || !companion.allFinite())
    return StructuredProjectionStatus::NUMERICAL_FAILURE;

  std::vector<DropColumnRange> leaf_ranges;
  leaf_ranges.reserve(independent_drop_addrs.size());
  for (long address : independent_drop_addrs) {
    const auto type = block_type.find(address);
    const auto index = block_idx.find(address);
    const int leaf_size = type == block_type.end() ? 0 : marg_local_size(type->second);
    if (type == block_type.end() || index == block_idx.end() || !drop_addrs.count(address) ||
        (type->second != MargType::VEC1 && type->second != MargType::VEC3) ||
        index->second < 0 || index->second + leaf_size > normalized_drop.cols()) {
      fallback_reason = "invalid_marked_leaf";
      return StructuredProjectionStatus::NOT_APPLICABLE;
    }
    leaf_ranges.push_back({address, index->second, 0, leaf_size});
  }
  std::sort(leaf_ranges.begin(), leaf_ranges.end(),
            [](const DropColumnRange &left, const DropColumnRange &right) {
              return left.global_offset < right.global_offset;
            });

  std::vector<DropColumnRange> core_ranges;
  int core_size = 0;
  for (long address : drop_addrs) {
    if (independent_drop_addrs.count(address))
      continue;
    const auto type = block_type.find(address);
    const auto index = block_idx.find(address);
    if (type == block_type.end() || index == block_idx.end()) {
      fallback_reason = "invalid_core_block";
      return StructuredProjectionStatus::NOT_APPLICABLE;
    }
    const int local_size = marg_local_size(type->second);
    if (local_size <= 0 || index->second < 0 || index->second + local_size > normalized_drop.cols()) {
      fallback_reason = "invalid_core_layout";
      return StructuredProjectionStatus::NOT_APPLICABLE;
    }
    core_ranges.push_back({address, index->second, 0, local_size});
  }
  std::sort(core_ranges.begin(), core_ranges.end(),
            [](const DropColumnRange &left, const DropColumnRange &right) {
              return left.global_offset < right.global_offset;
            });
  for (DropColumnRange &range : core_ranges) {
    range.packed_offset = core_size;
    core_size += range.size;
  }
  if (core_size != 15) {
    fallback_reason = "core_not_15d";
    return StructuredProjectionStatus::NOT_APPLICABLE;
  }
  int leaf_size_sum = 0;
  for (const DropColumnRange &range : leaf_ranges)
    leaf_size_sum += range.size;
  if (core_size + leaf_size_sum != normalized_drop.cols()) {
    fallback_reason = "drop_layout_not_partitioned";
    return StructuredProjectionStatus::NOT_APPLICABLE;
  }

  std::unordered_map<long, size_t> leaf_index;
  for (size_t index = 0; index < leaf_ranges.size(); ++index)
    leaf_index.emplace(leaf_ranges[index].address, index);
  std::vector<std::vector<size_t>> leaf_factors(leaf_ranges.size());
  std::vector<size_t> core_factors;
  for (size_t factor_index = 0; factor_index < factors.size(); ++factor_index) {
    const ResidualBlockInfo *factor = factors[factor_index];
    if (factor == nullptr)
      return StructuredProjectionStatus::NUMERICAL_FAILURE;
    long factor_leaf = 0;
    bool has_factor_leaf = false;
    for (double *parameter_block : factor->parameter_blocks) {
      const long address = reinterpret_cast<long>(parameter_block);
      if (!independent_drop_addrs.count(address))
        continue;
      if (has_factor_leaf && address != factor_leaf) {
        fallback_reason = "factor_couples_marked_leaves";
        return StructuredProjectionStatus::NOT_APPLICABLE;
      }
      factor_leaf = address;
      has_factor_leaf = true;
    }
    if (has_factor_leaf) {
      const auto index = leaf_index.find(factor_leaf);
      if (index == leaf_index.end()) {
        fallback_reason = "unindexed_marked_leaf";
        return StructuredProjectionStatus::NOT_APPLICABLE;
      }
      leaf_factors[index->second].push_back(factor_index);
    } else {
      core_factors.push_back(factor_index);
    }
  }
  for (const auto &group : leaf_factors) {
    if (group.empty()) {
      fallback_reason = "marked_leaf_has_no_factor";
      return StructuredProjectionStatus::NOT_APPLICABLE;
    }
  }

  int core_pool_rows = 0;
  for (size_t factor_index : core_factors)
    core_pool_rows += static_cast<int>(factors[factor_index]->residuals.size());
  int compact_rows = 0;
  for (size_t leaf = 0; leaf < leaf_factors.size(); ++leaf) {
    const auto &group = leaf_factors[leaf];
    int group_rows = 0;
    for (size_t factor_index : group)
      group_rows += static_cast<int>(factors[factor_index]->residuals.size());
    const int pivot_rows = std::min(group_rows, leaf_ranges[leaf].size);
    compact_rows += pivot_rows;
    core_pool_rows += group_rows - pivot_rows;
  }
  compact_rows += std::min(core_pool_rows, core_size);

  Eigen::MatrixXd compact_drop = Eigen::MatrixXd::Zero(compact_rows, normalized_drop.cols());
  Eigen::MatrixXd compact_companion = Eigen::MatrixXd::Zero(compact_rows, companion.cols());
  Eigen::MatrixXd core_drop = Eigen::MatrixXd::Zero(core_pool_rows, core_size);
  Eigen::MatrixXd core_companion = Eigen::MatrixXd::Zero(core_pool_rows, companion.cols());
  int core_row_cursor = 0;
  for (size_t factor_index : core_factors) {
    const int rows = static_cast<int>(factors[factor_index]->residuals.size());
    const int source_row = factor_row_offsets[factor_index];
    for (const DropColumnRange &range : core_ranges) {
      core_drop.block(core_row_cursor, range.packed_offset, rows, range.size) =
          normalized_drop.block(source_row, range.global_offset, rows, range.size);
    }
    core_companion.middleRows(core_row_cursor, rows) = companion.middleRows(source_row, rows);
    core_row_cursor += rows;
  }

  const auto local_qr_start = std::chrono::steady_clock::now();
  int compact_row_cursor = 0;
  for (size_t leaf = 0; leaf < leaf_ranges.size(); ++leaf) {
    int group_rows = 0;
    for (size_t factor_index : leaf_factors[leaf])
      group_rows += static_cast<int>(factors[factor_index]->residuals.size());
    const int leaf_size = leaf_ranges[leaf].size;
    Eigen::MatrixXd leaf_drop(group_rows, leaf_size);
    Eigen::MatrixXd leaf_core = Eigen::MatrixXd::Zero(group_rows, core_size);
    Eigen::MatrixXd leaf_companion(group_rows, companion.cols());
    int group_row_cursor = 0;
    for (size_t factor_index : leaf_factors[leaf]) {
      const int rows = static_cast<int>(factors[factor_index]->residuals.size());
      const int source_row = factor_row_offsets[factor_index];
      leaf_drop.middleRows(group_row_cursor, rows) =
          normalized_drop.block(source_row, leaf_ranges[leaf].global_offset, rows, leaf_size);
      for (const DropColumnRange &range : core_ranges) {
        leaf_core.block(group_row_cursor, range.packed_offset, rows, range.size) =
            normalized_drop.block(source_row, range.global_offset, rows, range.size);
      }
      leaf_companion.middleRows(group_row_cursor, rows) = companion.middleRows(source_row, rows);
      group_row_cursor += rows;
    }
    if (group_row_cursor != group_rows || !leaf_drop.allFinite() || !leaf_core.allFinite() ||
        !leaf_companion.allFinite())
      return StructuredProjectionStatus::NUMERICAL_FAILURE;

    Eigen::HouseholderQR<Eigen::MatrixXd> leaf_qr(leaf_drop);
    if (!leaf_qr.matrixQR().allFinite())
      return StructuredProjectionStatus::NUMERICAL_FAILURE;
    Eigen::MatrixXd leaf_system(group_rows, core_size + companion.cols());
    leaf_system << leaf_core, leaf_companion;
    const Eigen::MatrixXd transformed_leaf_system = leaf_qr.householderQ().adjoint() * leaf_system;
    if (!transformed_leaf_system.allFinite())
      return StructuredProjectionStatus::NUMERICAL_FAILURE;

    const int pivot_rows = std::min(group_rows, leaf_size);
    Eigen::MatrixXd leaf_r = leaf_qr.matrixQR().topRows(pivot_rows).leftCols(leaf_size);
    leaf_r.template triangularView<Eigen::StrictlyLower>().setZero();
    compact_drop.block(compact_row_cursor, leaf_ranges[leaf].global_offset, pivot_rows, leaf_size) = leaf_r;
    for (const DropColumnRange &range : core_ranges) {
      compact_drop.block(compact_row_cursor, range.global_offset, pivot_rows, range.size) =
          transformed_leaf_system.block(0, range.packed_offset, pivot_rows, range.size);
    }
    compact_companion.middleRows(compact_row_cursor, pivot_rows) =
        transformed_leaf_system.topRows(pivot_rows).rightCols(companion.cols());
    compact_row_cursor += pivot_rows;

    const int null_rows = group_rows - pivot_rows;
    if (null_rows > 0) {
      core_drop.middleRows(core_row_cursor, null_rows) =
          transformed_leaf_system.bottomRows(null_rows).leftCols(core_size);
      core_companion.middleRows(core_row_cursor, null_rows) =
          transformed_leaf_system.bottomRows(null_rows).rightCols(companion.cols());
      core_row_cursor += null_rows;
    }
  }
  timing.local_qr_ms = millisecondsSince(local_qr_start);
  if (core_row_cursor != core_pool_rows || !compact_drop.allFinite() || !compact_companion.allFinite() ||
      !core_drop.allFinite() || !core_companion.allFinite())
    return StructuredProjectionStatus::NUMERICAL_FAILURE;

  const auto core_qr_start = std::chrono::steady_clock::now();
  Eigen::MatrixXd core_null_companion(0, companion.cols());
  if (core_pool_rows > 0) {
    Eigen::HouseholderQR<Eigen::MatrixXd> core_qr(core_drop);
    if (!core_qr.matrixQR().allFinite())
      return StructuredProjectionStatus::NUMERICAL_FAILURE;
    const Eigen::MatrixXd transformed_core_companion = core_qr.householderQ().adjoint() * core_companion;
    if (!transformed_core_companion.allFinite())
      return StructuredProjectionStatus::NUMERICAL_FAILURE;
    const int core_pivot_rows = std::min(core_pool_rows, core_size);
    Eigen::MatrixXd core_r = core_qr.matrixQR().topRows(core_pivot_rows).leftCols(core_size);
    core_r.template triangularView<Eigen::StrictlyLower>().setZero();
    for (const DropColumnRange &range : core_ranges) {
      compact_drop.block(compact_row_cursor, range.global_offset, core_pivot_rows, range.size) =
          core_r.block(0, range.packed_offset, core_pivot_rows, range.size);
    }
    compact_companion.middleRows(compact_row_cursor, core_pivot_rows) =
        transformed_core_companion.topRows(core_pivot_rows);
    compact_row_cursor += core_pivot_rows;
    core_null_companion = transformed_core_companion.bottomRows(core_pool_rows - core_pivot_rows);
  }
  timing.core_qr_ms = millisecondsSince(core_qr_start);
  if (compact_row_cursor != compact_rows || !compact_drop.allFinite() || !compact_companion.allFinite() ||
      !core_null_companion.allFinite())
    return StructuredProjectionStatus::NUMERICAL_FAILURE;

  const auto compact_svd_start = std::chrono::steady_clock::now();
  ProjectedDropSystem compact_projection;
  if (!projectNormalizedCompactDropSystem(compact_drop, compact_companion, original_drop_scale,
                                          static_cast<int>(normalized_drop.cols()), compact_projection))
    return StructuredProjectionStatus::NUMERICAL_FAILURE;
  timing.compact_svd_ms = millisecondsSince(compact_svd_start);

  projection = std::move(compact_projection);
  if (core_null_companion.rows() > 0) {
    Eigen::MatrixXd complete_null_companion(projection.null_companion.rows() + core_null_companion.rows(),
                                            companion.cols());
    complete_null_companion.topRows(projection.null_companion.rows()) = projection.null_companion;
    complete_null_companion.bottomRows(core_null_companion.rows()) = core_null_companion;
    projection.null_companion = std::move(complete_null_companion);
  }
  timing.leaf_count = static_cast<int>(leaf_ranges.size());
  timing.compact_rows = compact_rows;
  if (projection.null_companion.rows() != normalized_drop.rows() - projection.rank ||
      !projection.null_companion.allFinite())
    return StructuredProjectionStatus::NUMERICAL_FAILURE;
  return StructuredProjectionStatus::SUCCESS;
}

} // namespace

//============================================================================================
// ResidualBlockInfo: linearize one factor at the current estimate (apply robust loss if any)
//============================================================================================
bool ResidualBlockInfo::Evaluate() {

  if (cost_function == nullptr || parameter_blocks.size() != cost_function->parameter_block_sizes().size())
    return false;

  // Allocate residual + per-block Jacobians (row-major, as Ceres writes them)
  residuals.resize(cost_function->num_residuals());
  std::vector<int> block_sizes = cost_function->parameter_block_sizes();
  std::vector<double *> raw_jacobians(block_sizes.size());
  jacobians.resize(block_sizes.size());
  for (size_t i = 0; i < block_sizes.size(); i++) {
    jacobians[i].resize(cost_function->num_residuals(), block_sizes[i]);
    raw_jacobians[i] = jacobians[i].data();
  }

  // Linearize the factor at the current parameter values
  if (!cost_function->Evaluate(parameter_blocks.data(), residuals.data(), raw_jacobians.data()) || !residuals.allFinite())
    return false;
  for (const auto &jacobian : jacobians) {
    if (!jacobian.allFinite())
      return false;
  }

  // Apply the robust loss correction (same form as Ceres / VINS-Mono MarginalizationInfo)
  if (loss_function) {
    double residual_scaling, alpha_sq_norm;
    double sq_norm = residuals.squaredNorm();
    double rho[3];
    loss_function->Evaluate(sq_norm, rho);
    if (!std::isfinite(sq_norm) || !std::isfinite(rho[0]) || !std::isfinite(rho[1]) || !std::isfinite(rho[2]) || rho[1] <= 0.0)
      return false;
    double sqrt_rho1 = std::sqrt(rho[1]);
    if (sq_norm == 0.0 || rho[2] <= 0.0) {
      residual_scaling = sqrt_rho1;
      alpha_sq_norm = 0.0;
    } else {
      double D = 1.0 + 2.0 * sq_norm * rho[2] / rho[1];
      if (!std::isfinite(D) || D <= 0.0)
        return false;
      double alpha = 1.0 - std::sqrt(D);
      if (!std::isfinite(alpha) || std::abs(1.0 - alpha) <= std::numeric_limits<double>::epsilon())
        return false;
      residual_scaling = sqrt_rho1 / (1 - alpha);
      alpha_sq_norm = alpha / sq_norm;
    }
    for (size_t i = 0; i < block_sizes.size(); i++) {
      jacobians[i] = sqrt_rho1 * (jacobians[i] - alpha_sq_norm * residuals * (residuals.transpose() * jacobians[i]));
    }
    residuals *= residual_scaling;
  }
  if (!residuals.allFinite())
    return false;
  for (const auto &jacobian : jacobians) {
    if (!jacobian.allFinite())
      return false;
  }
  return true;
}

//============================================================================================
// MarginInfo
//============================================================================================
MarginInfo::~MarginInfo() {
  for (auto f : factors) {
    delete f->cost_function;
    delete f->loss_function;
    delete f;
  }
}

void MarginInfo::addResidualBlockInfo(ResidualBlockInfo *rbi) {
  factors.push_back(rbi);
  // Record each block's global size (authoritative from the cost function)
  std::vector<int> sizes = rbi->cost_function->parameter_block_sizes();
  for (size_t i = 0; i < rbi->parameter_blocks.size(); i++) {
    long addr = reinterpret_cast<long>(rbi->parameter_blocks[i]);
    block_gsize[addr] = sizes[i];
  }
  // Mark which blocks are to be removed (drop set)
  for (int idx : rbi->drop_set) {
    long addr = reinterpret_cast<long>(rbi->parameter_blocks[idx]);
    drop_addrs.insert(addr);
  }
}

bool MarginInfo::preMarginalize() {
  linearization_valid_ = false;
  for (auto f : factors) {
    if (f == nullptr || !f->Evaluate()) {
      PRINT_ERROR(RED "[MARG]: factor linearization failed\n" RESET);
      return false;
    }
    std::vector<int> sizes = f->cost_function->parameter_block_sizes();
    for (size_t i = 0; i < f->parameter_blocks.size(); i++) {
      long addr = reinterpret_cast<long>(f->parameter_blocks[i]);
      if (block_data.find(addr) == block_data.end()) {
        std::vector<double> d(sizes[i]);
        if (f->parameter_blocks[i] == nullptr)
          return false;
        std::memcpy(d.data(), f->parameter_blocks[i], sizes[i] * sizeof(double));
        if (!std::all_of(d.begin(), d.end(), [](double value) { return std::isfinite(value); }))
          return false;
        block_data[addr] = d;
      }
    }
  }
  linearization_valid_ = true;
  return true;
}

bool MarginInfo::marginalize() {

  prior_valid_ = false;
  used_structured_path_ = false;
  if (!linearization_valid_ || factors.empty())
    return false;

  // ---- 1. Assign local indices: marginalized blocks first (0..m), kept blocks after (m..m+n) ----
  block_idx.clear();
  keep_addr.clear();
  keep_type.clear();
  int pos = 0;
  for (long addr : drop_addrs) {
    if (block_type.find(addr) == block_type.end()) {
      PRINT_ERROR(RED "[MARG]: drop block has no registered MargType!\n" RESET);
      return false;
    }
    block_idx[addr] = pos;
    pos += marg_local_size(block_type.at(addr));
  }
  m = pos;
  for (auto const &kv : block_gsize) {
    long addr = kv.first;
    if (drop_addrs.count(addr))
      continue;
    if (block_type.find(addr) == block_type.end()) {
      PRINT_ERROR(RED "[MARG]: keep block has no registered MargType!\n" RESET);
      return false;
    }
    block_idx[addr] = pos;
    pos += marg_local_size(block_type.at(addr));
    keep_addr.push_back(addr);
    keep_type.push_back(block_type.at(addr));
  }
  n = pos - m;
  if (m == 0 || n == 0)
    return false;

  // ---- 2. Stack the already robustified factor Jacobians as [J_drop | J_keep | residual]. ----
  int residual_count = 0;
  for (const ResidualBlockInfo *factor : factors) {
    if (factor == nullptr || factor->residuals.size() <= 0 || !factor->residuals.allFinite())
      return false;
    residual_count += static_cast<int>(factor->residuals.size());
  }
  if (residual_count <= 0)
    return false;

  Eigen::MatrixXd dropped_jacobian = Eigen::MatrixXd::Zero(residual_count, m);
  Eigen::MatrixXd retained_system = Eigen::MatrixXd::Zero(residual_count, n + 1);
  std::vector<int> factor_row_offsets;
  factor_row_offsets.reserve(factors.size());
  int row_offset = 0;
  for (const ResidualBlockInfo *factor : factors) {
    factor_row_offsets.push_back(row_offset);
    const int factor_rows = static_cast<int>(factor->residuals.size());
    retained_system.block(row_offset, n, factor_rows, 1) = factor->residuals;
    for (size_t block_index = 0; block_index < factor->parameter_blocks.size(); ++block_index) {
      const long address = reinterpret_cast<long>(factor->parameter_blocks[block_index]);
      const auto index = block_idx.find(address);
      const auto type = block_type.find(address);
      if (index == block_idx.end() || type == block_type.end() || block_index >= factor->jacobians.size())
        return false;
      const int local_size = marg_local_size(type->second);
      if (local_size <= 0 || factor->jacobians[block_index].rows() != factor_rows ||
          factor->jacobians[block_index].cols() < local_size)
        return false;
      const Eigen::MatrixXd local_jacobian = factor->jacobians[block_index].leftCols(local_size);
      if (index->second < m) {
        dropped_jacobian.block(row_offset, index->second, factor_rows, local_size) += local_jacobian;
      } else {
        retained_system.block(row_offset, index->second - m, factor_rows, local_size) += local_jacobian;
      }
    }
    row_offset += factor_rows;
  }
  if (row_offset != residual_count || !dropped_jacobian.allFinite() || !retained_system.allFinite())
    return false;

  // ---- 3. OLD-style structure first eliminates independent VEC1/VEC3 leaves and its fixed 15D state core
  //         with local QR transforms. The compact drop system still uses the same global dgesdd cutoff
  //         and left-nullspace projection as the dense tall-QR path. Unsupported structure falls back;
  //         a numerical failure after selecting the structured path rejects the prior fail-closed. ----
  const double dropped_jacobian_scale = dropped_jacobian.cwiseAbs().maxCoeff();
  if (!std::isfinite(dropped_jacobian_scale))
    return false;
  const Eigen::MatrixXd normalized_dropped_jacobian =
      dropped_jacobian_scale > 0.0 ? dropped_jacobian / dropped_jacobian_scale : dropped_jacobian;
  ProjectedDropSystem projection;
  const auto projection_start = std::chrono::steady_clock::now();
  if (!independent_drop_addrs.empty()) {
    StructuredProjectionTiming timing;
    std::string fallback_reason;
    const StructuredProjectionStatus status =
        projectStructuredDropSystem(factors, factor_row_offsets, normalized_dropped_jacobian, retained_system,
                                    dropped_jacobian_scale, block_type, drop_addrs, independent_drop_addrs, block_idx,
                                    projection, timing, fallback_reason);
    if (status == StructuredProjectionStatus::NUMERICAL_FAILURE) {
      PRINT_ERROR(RED "[MARG]: structured projection numerical failure; rejecting prior\n" RESET);
      return false;
    }
    if (status == StructuredProjectionStatus::SUCCESS)
      used_structured_path_ = true;
  }
  if (!used_structured_path_) {
    if (!projectDenseDropSystem(normalized_dropped_jacobian, retained_system, dropped_jacobian_scale, projection))
      return false;
    PRINT_DEBUG(GREEN "[MARG-QR]: dense %s rank audit rows=%d drop=%d keep=%d rank=%d cutoff=%.6e total=%.3fms\n" RESET,
                projection.used_lapack ? "dgesdd" : "JacobiSVD", residual_count, m, n, projection.rank,
                projection.singular_value_cutoff, millisecondsSince(projection_start));
  }

  const int dropped_rank = projection.rank;
  const int projected_rows = static_cast<int>(projection.null_companion.rows());
  if (projected_rows != residual_count - dropped_rank)
    return false;
  if (projected_rows < 0)
    return false;
  if (projected_rows == 0) {
    prior_Info = Eigen::MatrixXd::Zero(n, n);
    prior_grad = Eigen::VectorXd::Zero(n);
  } else {
    const auto projected_jacobian = projection.null_companion.leftCols(n);
    const auto projected_residual = projection.null_companion.col(n);
    prior_Info = projected_jacobian.transpose() * projected_jacobian;
    prior_Info = 0.5 * (prior_Info + prior_Info.transpose());
    prior_grad = projected_jacobian.transpose() * projected_residual;
  }
  if (!prior_Info.allFinite() || !prior_grad.allFinite())
    return false;

  // ---- 4. Only roundoff-scale negative modes may be clipped; material negatives reject the prior. ----
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> prior_solver(prior_Info);
  if (prior_solver.info() != Eigen::Success || !prior_solver.eigenvalues().allFinite() ||
      !prior_solver.eigenvectors().allFinite())
    return false;
  const double maximum_prior_eigenvalue = prior_solver.eigenvalues().cwiseAbs().maxCoeff();
  const double prior_roundoff_scale = std::numeric_limits<double>::epsilon() *
                                      static_cast<double>(std::max({1, residual_count, n})) * maximum_prior_eigenvalue;
  const double prior_negative_tolerance = std::max(1e-10, 10.0 * prior_roundoff_scale);
  if (prior_solver.eigenvalues().minCoeff() < -prior_negative_tolerance) {
    PRINT_ERROR(RED "[MARG]: square-root QR produced a non-PSD prior "
                    "(min=%.6e max=%.6e tol=%.6e rows=%d rank=%d drop=%d keep=%d)\n" RESET,
                prior_solver.eigenvalues().minCoeff(), prior_solver.eigenvalues().maxCoeff(), prior_negative_tolerance,
                residual_count, dropped_rank, m, n);
    return false;
  }
  const Eigen::VectorXd projected_eigenvalues = prior_solver.eigenvalues().cwiseMax(0.0);
  prior_Info = prior_solver.eigenvectors() * projected_eigenvalues.asDiagonal() * prior_solver.eigenvectors().transpose();
  prior_Info = 0.5 * (prior_Info + prior_Info.transpose());
  if (!prior_Info.allFinite())
    return false;
  prior_valid_ = true;
  return true;
}

ceres::CostFunction *MarginInfo::makePriorFactor(const std::unordered_map<long, double *> &addr_shift,
                                                 std::vector<double *> &out_blocks) const {
  out_blocks.clear();
  if (!prior_valid_ || n == 0 || prior_Info.rows() != n || prior_Info.cols() != n || prior_grad.rows() != n ||
      prior_grad.cols() != 1 || keep_addr.size() != keep_type.size())
    return nullptr;
  if (!prior_Info.allFinite() || !prior_grad.allFinite())
    return nullptr;

  // Concatenate the linearization-point values and types of the kept blocks (in prior order)
  int gsize = 0;
  for (auto t : keep_type)
    gsize += marg_global_size(t);
  Eigen::MatrixXd x_lin(gsize, 1);
  std::vector<std::string> x_types;
  std::vector<double *> shifted_blocks;
  Eigen::MatrixXd state_to_factor = Eigen::MatrixXd::Identity(n, n);
  int gpos = 0;
  int lpos = 0;
  for (size_t k = 0; k < keep_addr.size(); k++) {
    long addr = keep_addr[k];
    const auto data = block_data.find(addr);
    if (data == block_data.end())
      return nullptr;
    const std::vector<double> &d = data->second;
    int gs = marg_global_size(keep_type[k]);
    if (static_cast<int>(d.size()) != gs)
      return nullptr;
    for (int j = 0; j < gs; j++) {
      if (!std::isfinite(d[j]))
        return nullptr;
      x_lin(gpos + j, 0) = d[j];
    }
    if (keep_type[k] == MargType::QUAT) {
      const Eigen::Map<const Eigen::Vector4d> quaternion(d.data());
      if (!Factor_MarginalPrior::isValidQuaternion(quaternion))
        return nullptr;
      const Eigen::Matrix3d rotation = ov_core::quat_2_Rot(quaternion);
      if (!rotation.allFinite())
        return nullptr;
      state_to_factor.block<3, 3>(lpos, lpos) = -rotation.transpose();
    }
    gpos += gs;
    lpos += marg_local_size(keep_type[k]);
    x_types.push_back(marg_type_str(keep_type[k]));
    auto it = addr_shift.find(addr);
    double *p = (it != addr_shift.end()) ? it->second : reinterpret_cast<double *>(addr);
    if (p == nullptr)
      return nullptr;
    shifted_blocks.push_back(p);
  }
  if (gpos != gsize || lpos != n || !x_lin.allFinite() || !state_to_factor.allFinite())
    return nullptr;

  Eigen::MatrixXd factor_information = state_to_factor * prior_Info * state_to_factor.transpose();
  factor_information = 0.5 * (factor_information + factor_information.transpose());
  const Eigen::VectorXd factor_gradient = state_to_factor * prior_grad;
  if (!factor_information.allFinite() || !factor_gradient.allFinite())
    return nullptr;

  auto *prior_factor = new Factor_MarginalPrior(x_lin, x_types, factor_information, factor_gradient);
  if (!prior_factor->isValid()) {
    delete prior_factor;
    return nullptr;
  }
  out_blocks = std::move(shifted_blocks);
  return prior_factor;
}
