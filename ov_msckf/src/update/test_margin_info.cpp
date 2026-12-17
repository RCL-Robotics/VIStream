#include "update/MarginInfo.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ceres/Factor_GenericPrior.h"
#include "ceres/State_JPLQuatLocal.h"
#include "update/Factor_MarginalPrior.h"
#include "utils/quat_ops.h"

namespace ov_msckf {
namespace {

using MatrixX3 = Eigen::Matrix<double, Eigen::Dynamic, 3>;

class LinearVec3Cost final : public ceres::CostFunction {
public:
  LinearVec3Cost(std::vector<MatrixX3> jacobians, Eigen::VectorXd offset)
      : jacobians_(std::move(jacobians)), offset_(std::move(offset)) {
    set_num_residuals(static_cast<int>(offset_.size()));
    for (const auto &jacobian : jacobians_) {
      EXPECT_EQ(jacobian.rows(), offset_.size());
      EXPECT_EQ(jacobian.cols(), 3);
      mutable_parameter_block_sizes()->push_back(3);
    }
  }

  bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
    Eigen::Map<Eigen::VectorXd> residual_map(residuals, num_residuals());
    residual_map = offset_;
    for (size_t index = 0; index < jacobians_.size(); ++index) {
      residual_map.noalias() += jacobians_[index] * Eigen::Map<const Eigen::Vector3d>(parameters[index]);
      if (jacobians && jacobians[index]) {
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>> jacobian_map(jacobians[index], num_residuals(), 3);
        jacobian_map = jacobians_[index];
      }
    }
    return true;
  }

private:
  std::vector<MatrixX3> jacobians_;
  Eigen::VectorXd offset_;
};

class CountingIdentityLoss final : public ceres::LossFunction {
public:
  explicit CountingIdentityLoss(int *destruction_count) : destruction_count_(destruction_count) {}
  ~CountingIdentityLoss() override { ++(*destruction_count_); }

  void Evaluate(double squared_norm, double rho[3]) const override {
    rho[0] = squared_norm;
    rho[1] = 1.0;
    rho[2] = 0.0;
  }

private:
  int *destruction_count_;
};

class InvalidCost final : public ceres::CostFunction {
public:
  explicit InvalidCost(bool return_false) : return_false_(return_false) {
    set_num_residuals(1);
    mutable_parameter_block_sizes()->push_back(3);
  }

  bool Evaluate(double const *const *, double *residuals, double **jacobians) const override {
    if (return_false_)
      return false;
    residuals[0] = std::numeric_limits<double>::infinity();
    if (jacobians && jacobians[0]) {
      jacobians[0][0] = 1.0;
      jacobians[0][1] = 0.0;
      jacobians[0][2] = 0.0;
    }
    return true;
  }

private:
  bool return_false_;
};

class ZeroDerivativeLoss final : public ceres::LossFunction {
public:
  void Evaluate(double squared_norm, double rho[3]) const override {
    rho[0] = squared_norm;
    rho[1] = 0.0;
    rho[2] = 0.0;
  }
};

class FixedLinearizationCost final : public ceres::CostFunction {
public:
  FixedLinearizationCost(std::vector<Eigen::MatrixXd> jacobians, Eigen::VectorXd residual)
      : jacobians_(std::move(jacobians)), residual_(std::move(residual)) {
    set_num_residuals(static_cast<int>(residual_.size()));
    for (const Eigen::MatrixXd &jacobian : jacobians_)
      mutable_parameter_block_sizes()->push_back(static_cast<int>(jacobian.cols()));
  }

  bool Evaluate(double const *const *, double *residuals, double **jacobians) const override {
    Eigen::Map<Eigen::VectorXd>(residuals, num_residuals()) = residual_;
    for (size_t index = 0; index < jacobians_.size(); ++index) {
      if (jacobians && jacobians[index]) {
        Eigen::Map<RowMajorXd> jacobian(jacobians[index], num_residuals(), jacobians_[index].cols());
        jacobian = jacobians_[index];
      }
    }
    return true;
  }

private:
  std::vector<Eigen::MatrixXd> jacobians_;
  Eigen::VectorXd residual_;
};

struct MixedLinearSystem {
  MatrixX3 dropped;
  MatrixX3 first_quaternion;
  MatrixX3 second_quaternion;
  MatrixX3 vector;
  Eigen::VectorXd residual;
};

struct FactorEvaluation {
  Eigen::VectorXd residual;
  Eigen::MatrixXd local_jacobian;
};

struct ExpectedSchur {
  Eigen::MatrixXd information;
  Eigen::VectorXd gradient;
};

bool evaluateFactor(const ceres::CostFunction &cost, const std::vector<double *> &blocks, FactorEvaluation &evaluation);

struct CancellationSystem {
  MatrixX3 dropped;
  MatrixX3 kept;
  MatrixX3 orthogonal_component;
  Eigen::VectorXd residual;
};

struct NormalEquationDiagnostics {
  ExpectedSchur reduced;
  double information_cancellation_ratio = 0.0;
  double gradient_cancellation_ratio = 0.0;
  double minimum_drop_eigenvalue = 0.0;
  double drop_negative_tolerance = 0.0;
  double minimum_prior_eigenvalue = 0.0;
  double prior_negative_tolerance = 0.0;
};

Eigen::MatrixXd deterministicMatrix(int rows, int columns, double first_frequency, double second_frequency) {
  Eigen::MatrixXd matrix(rows, columns);
  for (int row = 0; row < rows; ++row) {
    for (int column = 0; column < columns; ++column) {
      matrix(row, column) =
          std::sin(first_frequency * static_cast<double>((row + 1) * (column + 2))) +
          0.3 * std::cos(second_frequency * static_cast<double>((row + 3) * (column + 1))) +
          0.07 * std::sin((first_frequency + second_frequency) * static_cast<double>(row + column + 1));
    }
  }
  return matrix;
}

CancellationSystem makeCancellationSystem(const Eigen::Vector3d &singular_values) {
  constexpr int rows = 120;
  constexpr double first_frequency = 0.07;
  constexpr double second_frequency = 0.11;

  const Eigen::MatrixXd drop_seed = deterministicMatrix(rows, 3, first_frequency, second_frequency);
  Eigen::HouseholderQR<Eigen::MatrixXd> drop_qr(drop_seed);
  const MatrixX3 drop_basis = drop_qr.householderQ() * Eigen::MatrixXd::Identity(rows, 3);

  const Eigen::Matrix3d right_seed = deterministicMatrix(3, 3, second_frequency, first_frequency);
  Eigen::HouseholderQR<Eigen::Matrix3d> right_qr(right_seed);
  const Eigen::Matrix3d right_basis = right_qr.householderQ();

  Eigen::MatrixXd orthogonal_seed =
      deterministicMatrix(rows, 3, first_frequency + second_frequency, first_frequency + 0.5 * second_frequency);
  orthogonal_seed.noalias() -= drop_basis * (drop_basis.transpose() * orthogonal_seed);
  Eigen::HouseholderQR<Eigen::MatrixXd> orthogonal_qr(orthogonal_seed);
  const MatrixX3 orthogonal_basis = orthogonal_qr.householderQ() * Eigen::MatrixXd::Identity(rows, 3);

  CancellationSystem system;
  system.dropped = drop_basis * singular_values.asDiagonal() * right_basis.transpose();
  const Eigen::Matrix3d coupling =
      deterministicMatrix(3, 3, first_frequency + 0.17, second_frequency + 0.13);
  system.orthogonal_component = orthogonal_basis;
  if (singular_values(2) == 0.0) {
    const Eigen::RowVector3d nullspace_coupling(0.5, -0.3, 0.8);
    system.orthogonal_component.noalias() += drop_basis.col(2) * nullspace_coupling;
  }
  system.kept = system.dropped * coupling + system.orthogonal_component;
  system.residual.resize(rows);
  for (int row = 0; row < rows; ++row) {
    system.residual(row) = std::sin(0.13 * static_cast<double>(row + 1)) +
                           0.2 * std::cos(0.29 * static_cast<double>(row + 2));
  }
  return system;
}

double testCancellationRatio(double first_norm, double second_norm, double result_norm) {
  return (first_norm + second_norm) / std::max(result_norm, std::numeric_limits<double>::min());
}

double testCancellationLimit() { return 1.0 / std::sqrt(std::numeric_limits<double>::epsilon()); }

NormalEquationDiagnostics analyzeNormalEquations(const CancellationSystem &system) {
  NormalEquationDiagnostics diagnostics;
  Eigen::MatrixXd stacked(system.dropped.rows(), 6);
  stacked << system.dropped, system.kept;
  const Eigen::Matrix<double, 6, 6> information = stacked.transpose() * stacked;
  const Eigen::Matrix<double, 6, 1> gradient = stacked.transpose() * system.residual;
  const Eigen::Matrix3d dropped_information =
      0.5 * (information.topLeftCorner<3, 3>() + information.topLeftCorner<3, 3>().transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> dropped_solver(dropped_information);
  if (dropped_solver.info() != Eigen::Success) {
    ADD_FAILURE() << "failed to analyze dropped information";
    return diagnostics;
  }
  const double maximum_drop_eigenvalue = dropped_solver.eigenvalues().cwiseAbs().maxCoeff();
  const double drop_roundoff_scale =
      std::numeric_limits<double>::epsilon() * 3.0 * maximum_drop_eigenvalue;
  const double drop_cutoff = std::max(1e-8, drop_roundoff_scale);
  diagnostics.minimum_drop_eigenvalue = dropped_solver.eigenvalues().minCoeff();
  diagnostics.drop_negative_tolerance = std::max(1e-10, 10.0 * drop_roundoff_scale);
  const Eigen::Vector3d inverse_eigenvalues =
      (dropped_solver.eigenvalues().array() > drop_cutoff)
          .select(dropped_solver.eigenvalues().array().inverse(), 0.0);
  const Eigen::Matrix3d dropped_inverse =
      dropped_solver.eigenvectors() * inverse_eigenvalues.asDiagonal() * dropped_solver.eigenvectors().transpose();
  const Eigen::Matrix3d correction =
      information.bottomLeftCorner<3, 3>() * dropped_inverse * information.topRightCorner<3, 3>();
  const Eigen::Vector3d gradient_correction =
      information.bottomLeftCorner<3, 3>() * dropped_inverse * gradient.head<3>();
  diagnostics.reduced.information = information.bottomRightCorner<3, 3>() - correction;
  diagnostics.reduced.information =
      0.5 * (diagnostics.reduced.information + diagnostics.reduced.information.transpose());
  diagnostics.reduced.gradient = gradient.tail<3>() - gradient_correction;
  diagnostics.information_cancellation_ratio =
      testCancellationRatio(information.bottomRightCorner<3, 3>().norm(), correction.norm(),
                            diagnostics.reduced.information.norm());
  diagnostics.gradient_cancellation_ratio =
      testCancellationRatio(gradient.tail<3>().norm(), gradient_correction.norm(), diagnostics.reduced.gradient.norm());

  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> reduced_solver(diagnostics.reduced.information);
  if (reduced_solver.info() != Eigen::Success) {
    ADD_FAILURE() << "failed to analyze reduced information";
    return diagnostics;
  }
  diagnostics.minimum_prior_eigenvalue = reduced_solver.eigenvalues().minCoeff();
  const double operand_scale = information.bottomRightCorner<3, 3>().norm() + correction.norm();
  const double maximum_reduced_eigenvalue = reduced_solver.eigenvalues().cwiseAbs().maxCoeff();
  diagnostics.prior_negative_tolerance =
      std::max(1e-10, 10.0 * std::numeric_limits<double>::epsilon() * 3.0 *
                           std::max(maximum_reduced_eigenvalue, operand_scale));
  return diagnostics;
}

void expectSquareRootElimination(const CancellationSystem &system) {
  Eigen::Vector3d dropped = Eigen::Vector3d::Zero();
  Eigen::Vector3d kept = Eigen::Vector3d::Zero();

  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC3);
  margin.setBlockType(kept.data(), MargType::VEC3);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({system.dropped, system.kept}, system.residual), nullptr,
      {dropped.data(), kept.data()}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks.size(), 1u);
  ASSERT_EQ(prior_blocks.front(), kept.data());

  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  const Eigen::Matrix3d expected_information =
      system.orthogonal_component.transpose() * system.orthogonal_component;
  const Eigen::Vector3d expected_gradient = system.orthogonal_component.transpose() * system.residual;
  const Eigen::MatrixXd actual_information =
      evaluation.local_jacobian.transpose() * evaluation.local_jacobian;
  const Eigen::VectorXd actual_gradient = evaluation.local_jacobian.transpose() * evaluation.residual;
  EXPECT_LT((actual_information - expected_information).norm() / std::max(1.0, expected_information.norm()),
            1e-5);
  EXPECT_LT((actual_gradient - expected_gradient).norm() / std::max(1.0, expected_gradient.norm()), 1e-5);
}

Eigen::Vector4d quaternionFromRotationVector(const Eigen::Vector3d &rotation_vector) {
  return ov_core::rot_2_quat(ov_core::exp_so3(rotation_vector));
}

MixedLinearSystem makeMixedLinearSystem() {
  constexpr int rows = 18;
  Eigen::MatrixXd full_jacobian(rows, 12);
  for (int row = 0; row < rows; ++row) {
    for (int column = 0; column < full_jacobian.cols(); ++column) {
      full_jacobian(row, column) =
          std::sin(0.37 * static_cast<double>((row + 1) * (column + 2))) + 0.3 * std::cos(0.19 * (row + column + 2));
    }
  }
  full_jacobian.topRows<12>() += 2.0 * Eigen::MatrixXd::Identity(12, 12);

  MixedLinearSystem system;
  system.dropped = full_jacobian.middleCols<3>(0);
  system.first_quaternion = full_jacobian.middleCols<3>(3);
  system.second_quaternion = full_jacobian.middleCols<3>(6);
  system.vector = full_jacobian.middleCols<3>(9);
  system.residual.resize(rows);
  for (int row = 0; row < rows; ++row)
    system.residual(row) = 0.15 * static_cast<double>(row + 1) - std::sin(0.41 * static_cast<double>(row + 2));
  return system;
}

void addMixedLinearSystem(MarginInfo &margin, const MixedLinearSystem &system, double *dropped, double *first_quaternion,
                          double *second_quaternion, double *vector) {
  Eigen::MatrixXd first_quaternion_ambient = Eigen::MatrixXd::Zero(system.residual.rows(), 4);
  Eigen::MatrixXd second_quaternion_ambient = Eigen::MatrixXd::Zero(system.residual.rows(), 4);
  first_quaternion_ambient.leftCols<3>() = system.first_quaternion;
  second_quaternion_ambient.leftCols<3>() = system.second_quaternion;

  margin.setBlockType(dropped, MargType::VEC3);
  margin.setBlockType(first_quaternion, MargType::QUAT);
  margin.setBlockType(second_quaternion, MargType::QUAT);
  margin.setBlockType(vector, MargType::VEC3);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({system.dropped, first_quaternion_ambient, second_quaternion_ambient, system.vector},
                                 system.residual),
      nullptr, {dropped, first_quaternion, second_quaternion, vector}, {0}));
}

Eigen::MatrixXd orderedKeepJacobian(const MixedLinearSystem &system, const std::vector<double *> &blocks,
                                    const double *first_quaternion, const double *second_quaternion, const double *vector) {
  Eigen::MatrixXd jacobian(system.residual.rows(), 3 * static_cast<int>(blocks.size()));
  for (size_t index = 0; index < blocks.size(); ++index) {
    if (blocks[index] == first_quaternion) {
      jacobian.middleCols<3>(3 * index) = system.first_quaternion;
    } else if (blocks[index] == second_quaternion) {
      jacobian.middleCols<3>(3 * index) = system.second_quaternion;
    } else if (blocks[index] == vector) {
      jacobian.middleCols<3>(3 * index) = system.vector;
    } else {
      ADD_FAILURE() << "unexpected retained block";
      jacobian.middleCols<3>(3 * index).setZero();
    }
  }
  return jacobian;
}

bool evaluateFactor(const ceres::CostFunction &cost, const std::vector<double *> &blocks, FactorEvaluation &evaluation) {
  if (blocks.size() != cost.parameter_block_sizes().size())
    return false;
  evaluation.residual.resize(cost.num_residuals());
  std::vector<RowMajorXd> ambient_jacobians(blocks.size());
  std::vector<double *> raw_jacobians(blocks.size());
  std::vector<const double *> parameters(blocks.begin(), blocks.end());
  int local_size = 0;
  for (size_t index = 0; index < blocks.size(); ++index) {
    const int global_size = cost.parameter_block_sizes()[index];
    ambient_jacobians[index].resize(cost.num_residuals(), global_size);
    raw_jacobians[index] = ambient_jacobians[index].data();
    local_size += global_size == 4 ? 3 : global_size;
  }
  if (!cost.Evaluate(parameters.data(), evaluation.residual.data(), raw_jacobians.data()))
    return false;

  evaluation.local_jacobian.resize(cost.num_residuals(), local_size);
  int local_offset = 0;
  for (size_t index = 0; index < blocks.size(); ++index) {
    const int global_size = cost.parameter_block_sizes()[index];
    const int block_local_size = global_size == 4 ? 3 : global_size;
    evaluation.local_jacobian.middleCols(local_offset, block_local_size) = ambient_jacobians[index].leftCols(block_local_size);
    local_offset += block_local_size;
  }
  return evaluation.residual.allFinite() && evaluation.local_jacobian.allFinite();
}

struct StructuredTestBlocks {
  std::array<double, 8> core_eight = {};
  std::array<double, 3> core_first = {};
  std::array<double, 3> core_second = {};
  double core_scalar = 0.0;
  std::array<double, 3> first_leaf = {};
  std::array<double, 3> second_leaf = {};
  std::array<double, 3> kept_vector = {};
  double kept_scalar = 0.0;
};

void registerStructuredTestBlocks(MarginInfo &margin, StructuredTestBlocks &blocks) {
  margin.setBlockType(blocks.core_eight.data(), MargType::VEC8);
  margin.setBlockType(blocks.core_first.data(), MargType::VEC3);
  margin.setBlockType(blocks.core_second.data(), MargType::VEC3);
  margin.setBlockType(&blocks.core_scalar, MargType::VEC1);
  margin.setBlockType(blocks.first_leaf.data(), MargType::VEC3);
  margin.setBlockType(blocks.second_leaf.data(), MargType::VEC3);
  margin.setBlockType(blocks.kept_vector.data(), MargType::VEC3);
  margin.setBlockType(&blocks.kept_scalar, MargType::VEC1);
}

std::vector<Eigen::MatrixXd> splitDeterministicJacobian(int rows, const std::vector<int> &block_sizes,
                                                        double first_frequency, double second_frequency) {
  int columns = 0;
  for (int size : block_sizes)
    columns += size;
  const Eigen::MatrixXd full = deterministicMatrix(rows, columns, first_frequency, second_frequency);
  std::vector<Eigen::MatrixXd> blocks;
  blocks.reserve(block_sizes.size());
  int offset = 0;
  for (int size : block_sizes) {
    blocks.push_back(full.middleCols(offset, size));
    offset += size;
  }
  return blocks;
}

Eigen::VectorXd deterministicResidual(int rows, double first_frequency, double second_frequency) {
  return deterministicMatrix(rows, 1, first_frequency, second_frequency).col(0);
}

void addDeterministicFactor(MarginInfo &margin, const std::vector<double *> &parameter_blocks,
                            const std::vector<int> &block_sizes, const std::vector<int> &drop_set, int rows,
                            double first_frequency, double second_frequency) {
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost(splitDeterministicJacobian(rows, block_sizes, first_frequency, second_frequency),
                                 deterministicResidual(rows, first_frequency + 0.17, second_frequency + 0.09)),
      nullptr, parameter_blocks, drop_set));
}

void addWellConditionedStructuredSystem(MarginInfo &margin, StructuredTestBlocks &blocks, bool mark_leaves) {
  registerStructuredTestBlocks(margin, blocks);
  if (mark_leaves) {
    margin.markIndependentDropBlock(blocks.first_leaf.data());
    margin.markIndependentDropBlock(blocks.second_leaf.data());
  }
  addDeterministicFactor(
      margin,
      {blocks.core_eight.data(), blocks.core_first.data(), blocks.core_second.data(), &blocks.core_scalar,
       blocks.kept_vector.data(), &blocks.kept_scalar},
      {8, 3, 3, 1, 3, 1}, {0, 1, 2, 3}, 28, 0.071, 0.113);
  addDeterministicFactor(
      margin,
      {blocks.first_leaf.data(), blocks.core_eight.data(), blocks.core_first.data(), blocks.kept_vector.data(),
       &blocks.kept_scalar},
      {3, 8, 3, 3, 1}, {0, 1, 2}, 11, 0.083, 0.137);
  addDeterministicFactor(
      margin, {blocks.first_leaf.data(), blocks.core_second.data(), &blocks.core_scalar, blocks.kept_vector.data()},
      {3, 3, 1, 3}, {0, 1, 2}, 8, 0.097, 0.149);
  addDeterministicFactor(
      margin,
      {blocks.second_leaf.data(), blocks.core_eight.data(), blocks.core_second.data(), blocks.kept_vector.data(),
       &blocks.kept_scalar},
      {3, 8, 3, 3, 1}, {0, 1, 2}, 10, 0.109, 0.163);
  addDeterministicFactor(margin,
                         {blocks.second_leaf.data(), blocks.core_first.data(), &blocks.core_scalar,
                          blocks.kept_vector.data()},
                         {3, 3, 1, 3}, {0, 1, 2}, 7, 0.127, 0.181);
}

void addIdentityCoreFactor(MarginInfo &margin, StructuredTestBlocks &blocks) {
  const Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(15, 15);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost(
          {identity.leftCols(8), identity.middleCols(8, 3), identity.middleCols(11, 3), identity.rightCols(1)},
          Eigen::VectorXd::Zero(15)),
      nullptr, {blocks.core_eight.data(), blocks.core_first.data(), blocks.core_second.data(), &blocks.core_scalar},
      {0, 1, 2, 3}));
}

struct PriorNormalForm {
  std::vector<double *> blocks;
  Eigen::MatrixXd information;
  Eigen::VectorXd gradient;
};

bool extractPriorNormalForm(const MarginInfo &margin, PriorNormalForm &normal_form) {
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, normal_form.blocks));
  if (cost == nullptr)
    return false;
  FactorEvaluation evaluation;
  if (!evaluateFactor(*cost, normal_form.blocks, evaluation))
    return false;
  normal_form.information = evaluation.local_jacobian.transpose() * evaluation.local_jacobian;
  normal_form.gradient = evaluation.local_jacobian.transpose() * evaluation.residual;
  return normal_form.information.allFinite() && normal_form.gradient.allFinite();
}

template <typename ActualDerived, typename ExpectedDerived>
double relativeError(const Eigen::MatrixBase<ActualDerived> &actual, const Eigen::MatrixBase<ExpectedDerived> &expected) {
  return (actual - expected).norm() / std::max(1.0, expected.norm());
}

ExpectedSchur eliminateBlockFromSystem(const Eigen::MatrixXd &information, const Eigen::VectorXd &gradient,
                                       const std::vector<double *> &input_blocks, double *dropped_block,
                                       const std::vector<double *> &output_blocks) {
  std::vector<int> block_order;
  const auto dropped = std::find(input_blocks.begin(), input_blocks.end(), dropped_block);
  EXPECT_NE(dropped, input_blocks.end());
  block_order.push_back(static_cast<int>(std::distance(input_blocks.begin(), dropped)));
  for (double *output_block : output_blocks) {
    const auto input = std::find(input_blocks.begin(), input_blocks.end(), output_block);
    EXPECT_NE(input, input_blocks.end());
    block_order.push_back(static_cast<int>(std::distance(input_blocks.begin(), input)));
  }

  Eigen::MatrixXd permuted_information(information.rows(), information.cols());
  Eigen::VectorXd permuted_gradient(gradient.rows());
  for (size_t row_block = 0; row_block < block_order.size(); ++row_block) {
    permuted_gradient.segment<3>(3 * row_block) = gradient.segment<3>(3 * block_order[row_block]);
    for (size_t column_block = 0; column_block < block_order.size(); ++column_block) {
      permuted_information.block<3, 3>(3 * row_block, 3 * column_block) =
          information.block<3, 3>(3 * block_order[row_block], 3 * block_order[column_block]);
    }
  }

  const Eigen::Matrix3d drop_information = permuted_information.topLeftCorner<3, 3>();
  const Eigen::MatrixXd drop_keep = permuted_information.topRightCorner(3, information.cols() - 3);
  const Eigen::Vector3d drop_gradient = permuted_gradient.head<3>();
  const Eigen::LDLT<Eigen::Matrix3d> solver(drop_information);

  ExpectedSchur result;
  result.information = permuted_information.bottomRightCorner(information.rows() - 3, information.cols() - 3) -
                       drop_keep.transpose() * solver.solve(drop_keep);
  result.gradient = permuted_gradient.tail(gradient.rows() - 3) - drop_keep.transpose() * solver.solve(drop_gradient);
  return result;
}

MatrixX3 stacked_jacobian(double first, double second, double third) {
  MatrixX3 jacobian = MatrixX3::Zero(9, 3);
  jacobian.block<3, 3>(0, 0) = first * Eigen::Matrix3d::Identity();
  jacobian.block<3, 3>(3, 0) = second * Eigen::Matrix3d::Identity();
  jacobian.block<3, 3>(6, 0) = third * Eigen::Matrix3d::Identity();
  return jacobian;
}

ExpectedSchur eliminate(const MatrixX3 &drop_jacobian, const Eigen::MatrixXd &keep_jacobian, const Eigen::VectorXd &residual) {
  const Eigen::Matrix3d drop_information = drop_jacobian.transpose() * drop_jacobian;
  const Eigen::MatrixXd drop_keep = drop_jacobian.transpose() * keep_jacobian;
  const Eigen::Vector3d drop_gradient = drop_jacobian.transpose() * residual;
  const Eigen::LDLT<Eigen::Matrix3d> solver(drop_information);

  ExpectedSchur result;
  result.information = keep_jacobian.transpose() * keep_jacobian - drop_keep.transpose() * solver.solve(drop_keep);
  result.gradient = keep_jacobian.transpose() * residual - drop_keep.transpose() * solver.solve(drop_gradient);
  return result;
}

TEST(MarginInfo, StructuredIndependentLeavesMatchDenseTallProjection) {
  StructuredTestBlocks blocks;
  MarginInfo dense;
  MarginInfo structured;
  addWellConditionedStructuredSystem(dense, blocks, false);
  addWellConditionedStructuredSystem(structured, blocks, true);
  ASSERT_TRUE(dense.preMarginalize());
  ASSERT_TRUE(structured.preMarginalize());

  const auto dense_start = std::chrono::steady_clock::now();
  ASSERT_TRUE(dense.marginalize());
  const double dense_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dense_start).count();
  const auto structured_start = std::chrono::steady_clock::now();
  ASSERT_TRUE(structured.marginalize());
  const double structured_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - structured_start).count();
  EXPECT_FALSE(dense.usedStructuredPath());
  EXPECT_TRUE(structured.usedStructuredPath());

  PriorNormalForm dense_prior;
  PriorNormalForm structured_prior;
  ASSERT_TRUE(extractPriorNormalForm(dense, dense_prior));
  ASSERT_TRUE(extractPriorNormalForm(structured, structured_prior));
  ASSERT_EQ(dense_prior.blocks, structured_prior.blocks);
  EXPECT_LT(relativeError(structured_prior.information, dense_prior.information), 1e-10);
  EXPECT_LT(relativeError(structured_prior.gradient, dense_prior.gradient), 1e-10);
  std::cout << "[MARG-BENCH] small dense=" << dense_ms << "ms structured=" << structured_ms << "ms\n";
}

TEST(MarginInfo, StructuredScalarInverseDepthLeafMatchesDenseProjection) {
  StructuredTestBlocks blocks;
  double inverse_depth = 0.35;
  MarginInfo dense;
  MarginInfo structured;
  for (MarginInfo *margin : {&dense, &structured}) {
    registerStructuredTestBlocks(*margin, blocks);
    margin->setBlockType(&inverse_depth, MargType::VEC1);
    addIdentityCoreFactor(*margin, blocks);
    addDeterministicFactor(
        *margin,
        {&inverse_depth, blocks.core_first.data(), blocks.kept_vector.data(),
         &blocks.kept_scalar},
        {1, 3, 3, 1}, {0, 1}, 7, 0.081, 0.133);
    addDeterministicFactor(
        *margin,
        {&inverse_depth, blocks.core_second.data(), blocks.kept_vector.data()},
        {1, 3, 3}, {0, 1}, 6, 0.103, 0.157);
  }
  structured.markIndependentDropBlock(&inverse_depth);
  ASSERT_TRUE(dense.preMarginalize());
  ASSERT_TRUE(structured.preMarginalize());
  ASSERT_TRUE(dense.marginalize());
  ASSERT_TRUE(structured.marginalize());
  EXPECT_FALSE(dense.usedStructuredPath());
  EXPECT_TRUE(structured.usedStructuredPath());

  PriorNormalForm dense_prior;
  PriorNormalForm structured_prior;
  ASSERT_TRUE(extractPriorNormalForm(dense, dense_prior));
  ASSERT_TRUE(extractPriorNormalForm(structured, structured_prior));
  ASSERT_EQ(dense_prior.blocks, structured_prior.blocks);
  EXPECT_LT(relativeError(structured_prior.information, dense_prior.information), 1e-10);
  EXPECT_LT(relativeError(structured_prior.gradient, dense_prior.gradient), 1e-10);
}

TEST(MarginInfo, StructuredIndependentLeafPreservesRankDeficientNullspace) {
  StructuredTestBlocks blocks;
  MarginInfo dense;
  MarginInfo structured;
  for (MarginInfo *margin : {&dense, &structured}) {
    registerStructuredTestBlocks(*margin, blocks);
    addIdentityCoreFactor(*margin, blocks);
    Eigen::Matrix<double, 4, 3> leaf_jacobian = Eigen::Matrix<double, 4, 3>::Zero();
    leaf_jacobian(0, 0) = 1.0;
    leaf_jacobian(1, 1) = 1.0;
    Eigen::Matrix<double, 4, 1> kept_jacobian;
    kept_jacobian << 0.0, 0.0, 1.0, 2.0;
    Eigen::Vector4d residual(0.0, 0.0, 0.4, 0.3);
    margin->addResidualBlockInfo(new ResidualBlockInfo(
        new FixedLinearizationCost({leaf_jacobian, kept_jacobian}, residual), nullptr,
        {blocks.first_leaf.data(), &blocks.kept_scalar}, {0}));
  }
  structured.markIndependentDropBlock(blocks.first_leaf.data());
  ASSERT_TRUE(dense.preMarginalize());
  ASSERT_TRUE(structured.preMarginalize());
  ASSERT_TRUE(dense.marginalize());
  ASSERT_TRUE(structured.marginalize());
  EXPECT_TRUE(structured.usedStructuredPath());

  PriorNormalForm dense_prior;
  PriorNormalForm structured_prior;
  ASSERT_TRUE(extractPriorNormalForm(dense, dense_prior));
  ASSERT_TRUE(extractPriorNormalForm(structured, structured_prior));
  ASSERT_EQ(dense_prior.blocks, structured_prior.blocks);
  EXPECT_LT(relativeError(structured_prior.information, dense_prior.information), 1e-12);
  EXPECT_LT(relativeError(structured_prior.gradient, dense_prior.gradient), 1e-12);
  ASSERT_EQ(structured_prior.information.rows(), 1);
  EXPECT_NEAR(structured_prior.information(0, 0), 5.0, 1e-12);
  EXPECT_NEAR(structured_prior.gradient(0), 1.0, 1e-12);
}

TEST(MarginInfo, StructuredCompactSvdOwnsTheNearCutoffRankDecision) {
  StructuredTestBlocks blocks;
  MarginInfo dense;
  MarginInfo structured;
  for (MarginInfo *margin : {&dense, &structured}) {
    registerStructuredTestBlocks(*margin, blocks);
    addIdentityCoreFactor(*margin, blocks);
    Eigen::Matrix3d leaf_jacobian = Eigen::Matrix3d::Identity();
    leaf_jacobian(2, 2) = 5e-5;
    Eigen::Vector3d kept_jacobian(0.0, 0.0, 1.0);
    Eigen::Vector3d residual(0.0, 0.0, 1.0);
    margin->addResidualBlockInfo(new ResidualBlockInfo(
        new FixedLinearizationCost({leaf_jacobian, kept_jacobian}, residual), nullptr,
        {blocks.first_leaf.data(), &blocks.kept_scalar}, {0}));
  }
  structured.markIndependentDropBlock(blocks.first_leaf.data());
  ASSERT_TRUE(dense.preMarginalize());
  ASSERT_TRUE(structured.preMarginalize());
  ASSERT_TRUE(dense.marginalize());
  ASSERT_TRUE(structured.marginalize());
  EXPECT_TRUE(structured.usedStructuredPath());

  PriorNormalForm dense_prior;
  PriorNormalForm structured_prior;
  ASSERT_TRUE(extractPriorNormalForm(dense, dense_prior));
  ASSERT_TRUE(extractPriorNormalForm(structured, structured_prior));
  ASSERT_EQ(dense_prior.blocks, structured_prior.blocks);
  EXPECT_LT(relativeError(structured_prior.information, dense_prior.information), 1e-12);
  EXPECT_LT(relativeError(structured_prior.gradient, dense_prior.gradient), 1e-12);
  EXPECT_NEAR(structured_prior.information(0, 0), 1.0, 1e-12);
  EXPECT_NEAR(structured_prior.gradient(0), 1.0, 1e-12);
}

TEST(MarginInfo, InvalidIndependentLeafTopologyFallsBackToDenseProjection) {
  StructuredTestBlocks blocks;
  MarginInfo dense;
  MarginInfo invalid_structured;
  for (MarginInfo *margin : {&dense, &invalid_structured}) {
    registerStructuredTestBlocks(*margin, blocks);
    addIdentityCoreFactor(*margin, blocks);
    addDeterministicFactor(*margin,
                           {blocks.first_leaf.data(), blocks.second_leaf.data(), &blocks.kept_scalar}, {3, 3, 1},
                           {0, 1}, 9, 0.139, 0.193);
  }
  invalid_structured.markIndependentDropBlock(blocks.first_leaf.data());
  invalid_structured.markIndependentDropBlock(blocks.second_leaf.data());
  ASSERT_TRUE(dense.preMarginalize());
  ASSERT_TRUE(invalid_structured.preMarginalize());
  ASSERT_TRUE(dense.marginalize());
  ASSERT_TRUE(invalid_structured.marginalize());
  EXPECT_FALSE(invalid_structured.usedStructuredPath());

  PriorNormalForm dense_prior;
  PriorNormalForm fallback_prior;
  ASSERT_TRUE(extractPriorNormalForm(dense, dense_prior));
  ASSERT_TRUE(extractPriorNormalForm(invalid_structured, fallback_prior));
  ASSERT_EQ(dense_prior.blocks, fallback_prior.blocks);
  EXPECT_LT(relativeError(fallback_prior.information, dense_prior.information), 1e-12);
  EXPECT_LT(relativeError(fallback_prior.gradient, dense_prior.gradient), 1e-12);
}

TEST(MarginInfo, MarkedBlockMustBeRegisteredAndDroppedOrDenseFallbackIsUsed) {
  StructuredTestBlocks blocks;
  MarginInfo margin;
  registerStructuredTestBlocks(margin, blocks);
  addIdentityCoreFactor(margin, blocks);
  Eigen::Matrix<double, 4, 3> leaf_jacobian = deterministicMatrix(4, 3, 0.151, 0.211);
  Eigen::Matrix<double, 4, 1> kept_jacobian = deterministicMatrix(4, 1, 0.167, 0.223);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({leaf_jacobian, kept_jacobian}, Eigen::VectorXd::Ones(4)), nullptr,
      {blocks.first_leaf.data(), &blocks.kept_scalar}, {0}));
  margin.markIndependentDropBlock(blocks.first_leaf.data());
  margin.markIndependentDropBlock(&blocks.kept_scalar);
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());
  EXPECT_FALSE(margin.usedStructuredPath());
}

TEST(MarginInfo, WellConditionedSquareRootQrMatchesDenseReferenceAndDropsAddress) {
  std::array<double, 3> older = {{0.4, -0.6, 1.2}};
  std::unique_ptr<double[]> middle(new double[3]{-0.3, 0.8, 0.1});
  std::array<double, 3> newest = {{1.1, -0.2, 0.7}};
  std::array<double, 3> shifted_older = older;
  std::array<double, 3> shifted_newest = newest;

  const MatrixX3 older_jacobian = stacked_jacobian(1.0, 0.0, 0.25);
  const MatrixX3 middle_jacobian = stacked_jacobian(2.0, 1.0, 0.0);
  const MatrixX3 newest_jacobian = stacked_jacobian(0.0, -1.0, 1.0);
  Eigen::VectorXd offset(9);
  offset << 0.2, -0.1, 0.4, -0.3, 0.7, -0.2, 0.5, 0.1, -0.6;
  const Eigen::VectorXd residual = older_jacobian * Eigen::Map<const Eigen::Vector3d>(older.data()) +
                                   middle_jacobian * Eigen::Map<const Eigen::Vector3d>(middle.get()) +
                                   newest_jacobian * Eigen::Map<const Eigen::Vector3d>(newest.data()) + offset;

  MarginInfo margin;
  margin.setBlockType(older.data(), MargType::VEC3);
  margin.setBlockType(middle.get(), MargType::VEC3);
  margin.setBlockType(newest.data(), MargType::VEC3);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new LinearVec3Cost({older_jacobian, middle_jacobian, newest_jacobian}, offset), nullptr,
      {older.data(), middle.get(), newest.data()}, {1}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());
  ASSERT_EQ(margin.m, 3);
  ASSERT_EQ(margin.n, 6);

  double *removed_address = middle.get();
  middle.reset();
  const std::unordered_map<long, double *> address_shift = {
      {reinterpret_cast<long>(older.data()), shifted_older.data()},
      {reinterpret_cast<long>(newest.data()), shifted_newest.data()},
  };
  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor(address_shift, prior_blocks));
  auto *prior = dynamic_cast<Factor_MarginalPrior *>(cost.get());
  ASSERT_NE(prior, nullptr);
  ASSERT_EQ(prior_blocks.size(), 2u);

  Eigen::MatrixXd keep_jacobian(9, 6);
  for (size_t index = 0; index < prior_blocks.size(); ++index) {
    EXPECT_NE(prior_blocks[index], removed_address);
    if (prior_blocks[index] == shifted_older.data()) {
      keep_jacobian.block(0, 3 * index, 9, 3) = older_jacobian;
    } else if (prior_blocks[index] == shifted_newest.data()) {
      keep_jacobian.block(0, 3 * index, 9, 3) = newest_jacobian;
    } else {
      FAIL() << "prior references an unexpected parameter block";
    }
  }

  const ExpectedSchur expected = eliminate(middle_jacobian, keep_jacobian, residual);
  EXPECT_TRUE((prior->sqrtInformation().transpose() * prior->sqrtInformation()).isApprox(expected.information, 1e-10));
  EXPECT_TRUE((prior->sqrtInformation().transpose() * prior->constant()).isApprox(expected.gradient, 1e-10));
}

TEST(MarginInfo, SquareRootEliminationRecoversPsdButWrongFullRankSchur) {
  const CancellationSystem system = makeCancellationSystem(Eigen::Vector3d(1e6, 5e5, 2e5));
  const NormalEquationDiagnostics diagnostics = analyzeNormalEquations(system);
  const Eigen::Matrix3d expected_information =
      system.orthogonal_component.transpose() * system.orthogonal_component;
  EXPECT_GE(diagnostics.minimum_drop_eigenvalue, -diagnostics.drop_negative_tolerance);
  EXPECT_GE(diagnostics.minimum_prior_eigenvalue, -diagnostics.prior_negative_tolerance);
  EXPECT_GT(relativeError(diagnostics.reduced.information, expected_information), 1e-5);
  EXPECT_GT(diagnostics.information_cancellation_ratio, testCancellationLimit());
  expectSquareRootElimination(system);
}

TEST(MarginInfo, SquareRootEliminationPreservesRankDeficientDropNullspace) {
  const CancellationSystem system = makeCancellationSystem(Eigen::Vector3d(1e5, 1e3, 0.0));
  const NormalEquationDiagnostics diagnostics = analyzeNormalEquations(system);
  const Eigen::Matrix3d retained_information =
      system.orthogonal_component.transpose() * system.orthogonal_component;
  EXPECT_GT((retained_information - Eigen::Matrix3d::Identity()).norm(), 0.5);
  EXPECT_GE(diagnostics.minimum_drop_eigenvalue, -diagnostics.drop_negative_tolerance);
  EXPECT_GE(diagnostics.minimum_prior_eigenvalue, -diagnostics.prior_negative_tolerance);
  EXPECT_GT(diagnostics.information_cancellation_ratio, testCancellationLimit());
  expectSquareRootElimination(system);
}

TEST(MarginInfo, SquareRootEliminationIsNotMaskedByAnUnrelatedStrongKeptMode) {
  const CancellationSystem system = makeCancellationSystem(Eigen::Vector3d(1e6, 5e5, 2e5));
  constexpr double strong_information = 1e13;
  const int rows = static_cast<int>(system.residual.size()) + 1;

  Eigen::MatrixXd dropped_jacobian = Eigen::MatrixXd::Zero(rows, 3);
  Eigen::MatrixXd weak_jacobian = Eigen::MatrixXd::Zero(rows, 3);
  Eigen::MatrixXd strong_jacobian = Eigen::MatrixXd::Zero(rows, 1);
  Eigen::VectorXd residual = Eigen::VectorXd::Zero(rows);
  dropped_jacobian.topRows(rows - 1) = system.dropped;
  weak_jacobian.topRows(rows - 1) = system.kept;
  strong_jacobian(rows - 1, 0) = std::sqrt(strong_information);
  residual.head(rows - 1) = system.residual;

  Eigen::MatrixXd stacked(rows, 7);
  stacked << dropped_jacobian, weak_jacobian, strong_jacobian;
  const Eigen::MatrixXd information = stacked.transpose() * stacked;
  const Eigen::Matrix3d dropped_information = information.topLeftCorner<3, 3>();
  const Eigen::MatrixXd drop_keep_information = information.topRightCorner(3, 4);
  const Eigen::MatrixXd correction =
      drop_keep_information.transpose() * dropped_information.ldlt().solve(drop_keep_information);
  const Eigen::MatrixXd normal_prior = information.bottomRightCorner(4, 4) - correction;
  const Eigen::Matrix3d expected_weak_information =
      system.orthogonal_component.transpose() * system.orthogonal_component;
  EXPECT_LT(testCancellationRatio(information.bottomRightCorner(4, 4).norm(), correction.norm(), normal_prior.norm()),
            testCancellationLimit());
  EXPECT_GT(relativeError(normal_prior.topLeftCorner<3, 3>(), expected_weak_information), 1e-5);

  Eigen::Vector3d dropped = Eigen::Vector3d::Zero();
  Eigen::Vector3d weak = Eigen::Vector3d::Zero();
  double strong = 0.0;
  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC3);
  margin.setBlockType(weak.data(), MargType::VEC3);
  margin.setBlockType(&strong, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, weak_jacobian, strong_jacobian}, residual), nullptr,
      {dropped.data(), weak.data(), &strong}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks.size(), 2u);
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  const Eigen::MatrixXd actual_information =
      evaluation.local_jacobian.transpose() * evaluation.local_jacobian;
  const Eigen::VectorXd actual_gradient = evaluation.local_jacobian.transpose() * evaluation.residual;

  int weak_offset = -1;
  int strong_offset = -1;
  int offset = 0;
  for (double *block : prior_blocks) {
    if (block == weak.data()) {
      weak_offset = offset;
      offset += 3;
    } else if (block == &strong) {
      strong_offset = offset;
      offset += 1;
    } else {
      FAIL() << "unexpected retained block";
    }
  }
  ASSERT_GE(weak_offset, 0);
  ASSERT_GE(strong_offset, 0);
  const Eigen::Vector3d expected_weak_gradient = system.orthogonal_component.transpose() * system.residual;
  EXPECT_LT(relativeError(actual_information.block<3, 3>(weak_offset, weak_offset), expected_weak_information), 1e-5);
  EXPECT_LT(relativeError(actual_gradient.segment<3>(weak_offset), expected_weak_gradient), 1e-4);
  EXPECT_NEAR(actual_information(strong_offset, strong_offset), strong_information, 1e-10 * strong_information);
  EXPECT_NEAR(actual_gradient(strong_offset), 0.0, 1e-10);
}

TEST(MarginInfo, LegitimateZeroReducedGradientDoesNotLoseInformation) {
  double dropped = 0.0;
  double kept = 0.0;
  Eigen::MatrixXd dropped_jacobian(2, 1);
  Eigen::MatrixXd kept_jacobian(2, 1);
  Eigen::Vector2d residual;
  dropped_jacobian << 1.0, 0.0;
  kept_jacobian << 1.0, 1.0;
  residual << 1e12, 0.0;

  MarginInfo margin;
  margin.setBlockType(&dropped, MargType::VEC1);
  margin.setBlockType(&kept, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, kept_jacobian}, residual), nullptr, {&dropped, &kept}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks, std::vector<double *>({&kept}));
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  ASSERT_EQ(evaluation.local_jacobian.cols(), 1);
  EXPECT_NEAR(evaluation.local_jacobian.squaredNorm(), 1.0, 1e-12);
  EXPECT_NEAR((evaluation.local_jacobian.transpose() * evaluation.residual)(0), 0.0, 1e-8);
}

TEST(MarginInfo, KahanMatrixUsesCoreRankAuditInsteadOfSilentlyDroppingANearCutoffMode) {
  constexpr int dimension = 8;
  constexpr double cosine = 0.9846934673366834;
  const double sine = std::sqrt(1.0 - cosine * cosine);
  Eigen::Matrix<double, dimension, dimension> dropped_jacobian;
  dropped_jacobian.setZero();
  for (int row = 0; row < dimension; ++row) {
    const double row_scale = 1e8 * std::pow(sine, static_cast<double>(row));
    for (int column = row; column < dimension; ++column)
      dropped_jacobian(row, column) = row_scale * (column == row ? 1.0 : -cosine);
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> oracle_svd(dropped_jacobian, Eigen::ComputeFullU);
  const double cutoff = std::max(
      1e-4, std::sqrt(std::numeric_limits<double>::epsilon() * static_cast<double>(dimension)) *
                oracle_svd.singularValues()(0));
  int oracle_rank = 0;
  for (int index = 0; index < oracle_svd.singularValues().size(); ++index) {
    if (oracle_svd.singularValues()(index) > cutoff)
      ++oracle_rank;
  }
  ASSERT_EQ(oracle_rank, dimension - 1);
  const Eigen::VectorXd retained_direction = oracle_svd.matrixU().col(dimension - 1);

  std::array<double, dimension> dropped = {};
  double kept = 0.0;
  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC8);
  margin.setBlockType(&kept, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, retained_direction}, retained_direction), nullptr,
      {dropped.data(), &kept}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks, std::vector<double *>({&kept}));
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  EXPECT_NEAR(evaluation.local_jacobian.squaredNorm(), 1.0, 1e-8);
  EXPECT_NEAR((evaluation.local_jacobian.transpose() * evaluation.residual)(0), 1.0, 1e-8);
}

TEST(MarginInfo, SingularValueExactlyAtTheCutoffRemainsInTheReducedPrior) {
  constexpr int dimension = 8;
  const double relative_cutoff =
      std::sqrt(std::numeric_limits<double>::epsilon() * static_cast<double>(dimension));
  Eigen::Matrix<double, dimension, dimension> dropped_jacobian =
      Eigen::Matrix<double, dimension, dimension>::Zero();
  for (int index = 0; index < dimension - 1; ++index)
    dropped_jacobian(index, index) = 1e8 * (1.0 - 0.05 * static_cast<double>(index));
  dropped_jacobian(dimension - 1, dimension - 1) = 1e8 * relative_cutoff;
  Eigen::Matrix<double, dimension, 1> retained_direction =
      Eigen::Matrix<double, dimension, 1>::Zero();
  retained_direction(dimension - 1) = 1.0;

  std::array<double, dimension> dropped = {};
  double kept = 0.0;
  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC8);
  margin.setBlockType(&kept, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, retained_direction}, retained_direction), nullptr,
      {dropped.data(), &kept}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks, std::vector<double *>({&kept}));
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  EXPECT_NEAR(evaluation.local_jacobian.squaredNorm(), 1.0, 1e-10);
  EXPECT_NEAR((evaluation.local_jacobian.transpose() * evaluation.residual)(0), 1.0, 1e-10);
}

TEST(MarginInfo, CoreRankBasisDoesNotLeakAcrossSeparatedSingularSubspaces) {
  Eigen::Matrix<double, 8, 8> dropped_jacobian;
  dropped_jacobian <<
      -0.026808266861016328, -0.03523067099730734, -1.9542267994641353e-06, -1104.7094133449798,
      1.4449604204983095e-08, 0.005386318738028131, -5075.3349861281777, 0,
      1.4682673530820261e-09, -7.5166472711858748e-06, -1.2563428506069218e-09, 1.2055515227502153e-05,
      -0.0063948166449052509, 0.00017923900846507847, -0.063856395661817278, 0,
      1.1511791378918771e-06, 0.0036017424454960379, -2.3636383905823627e-05, 1.6059368846192923,
      -1.110305602331572e-05, -0.002794397925149357, -25.155770909712604, 0,
      3.519163198391051, -8570.7672144621629, -2.011530975416608e-07, 3467.5129028293431,
      2.388618589777076e-05, -2.2354341880321953e-08, -1.1599820398060139, 0,
      7.5434285681180938e-05, -0.022507063463961832, -5.6284971726992323e-08, 1806.050650856746,
      -4.4430520883133555e-05, -3.8230418101057044e-07, -1417.7246199913914, 0,
      -8.0496415377002405e-08, -8.6324724803256225e-09, -0.023997437910489725, -7.5605192027806707e-07,
      -1.9593847742541552, 3.1041522972432454e-09, -0.084581891793892042, 0,
      -640.82279631515598, 0.0016265858775580812, -5.3167943337030383, 6.1218550583175808e-05,
      -2.3962912788428245e-09, 22777.961429146133, 2.1484608369350326e-09, 0,
      -7.4808188023275206e-08, -0.20748322364063251, 2.5689958986378963e-06, 0.00010185729974392944,
      -3481.7201319073674, 2.8286169115363657e-05, 0.001037197185894724, 0;
  Eigen::Matrix<double, 8, 1> retained_direction;
  retained_direction << 1.8296038521472435e-05, 1.6875638374918428e-06, -0.001011924626059299,
      -1.4154749274658105e-08, 1.2117689743279777e-05, -0.99999932941070624,
      1.1620991313544111e-10, 0.00056276305563335478;
  retained_direction *= 1e6;

  Eigen::JacobiSVD<Eigen::MatrixXd> oracle_svd(dropped_jacobian, Eigen::ComputeFullU);
  const double cutoff = std::max(
      1e-4, std::sqrt(std::numeric_limits<double>::epsilon() * 8.0) * oracle_svd.singularValues()(0));
  int oracle_rank = 0;
  while (oracle_rank < oracle_svd.singularValues().size() && oracle_svd.singularValues()(oracle_rank) > cutoff)
    ++oracle_rank;
  ASSERT_EQ(oracle_rank, 6);
  const Eigen::VectorXd oracle_projection =
      retained_direction - oracle_svd.matrixU().leftCols(oracle_rank) *
                               (oracle_svd.matrixU().leftCols(oracle_rank).transpose() * retained_direction);

  std::array<double, 8> dropped = {};
  double kept = 0.0;
  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC8);
  margin.setBlockType(&kept, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, retained_direction}, retained_direction), nullptr,
      {dropped.data(), &kept}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks, std::vector<double *>({&kept}));
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  const double expected_information = oracle_projection.squaredNorm();
  EXPECT_NEAR(evaluation.local_jacobian.squaredNorm(), expected_information, 1e-10);
  EXPECT_NEAR((evaluation.local_jacobian.transpose() * evaluation.residual)(0), expected_information, 1e-10);
}

TEST(MarginInfo, WideDropSystemUsesItsCombinedSingularValueForRank) {
  std::array<double, 8> dropped = {};
  double kept = 0.0;
  Eigen::Matrix<double, 1, 8> dropped_jacobian = Eigen::Matrix<double, 1, 8>::Constant(4e-5);
  Eigen::Matrix<double, 1, 1> kept_jacobian;
  kept_jacobian(0, 0) = 1.0;
  Eigen::VectorXd residual(1);
  residual(0) = 1.0;
  EXPECT_GT(dropped_jacobian.norm(), 1e-4);
  EXPECT_LT(dropped_jacobian.cwiseAbs().maxCoeff(), 1e-4);

  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC8);
  margin.setBlockType(&kept, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, kept_jacobian}, residual), nullptr, {dropped.data(), &kept}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks, std::vector<double *>({&kept}));
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  EXPECT_LT(evaluation.local_jacobian.squaredNorm(), 1e-20);
  EXPECT_LT(evaluation.residual.squaredNorm(), 1e-20);
}

TEST(MarginInfo, FiniteHugeDropJacobianDoesNotOverflowTheRankCutoff) {
  double dropped = 0.0;
  double kept = 0.0;
  Eigen::Matrix<double, 2, 1> dropped_jacobian;
  Eigen::Matrix<double, 2, 1> kept_jacobian;
  Eigen::Vector2d residual;
  dropped_jacobian << 1e200, 0.0;
  kept_jacobian << 1e200, 1.0;
  residual << 1e200, 1.0;

  MarginInfo margin;
  margin.setBlockType(&dropped, MargType::VEC1);
  margin.setBlockType(&kept, MargType::VEC1);
  margin.addResidualBlockInfo(new ResidualBlockInfo(
      new FixedLinearizationCost({dropped_jacobian, kept_jacobian}, residual), nullptr, {&dropped, &kept}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks, std::vector<double *>({&kept}));
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  EXPECT_NEAR(evaluation.local_jacobian.squaredNorm(), 1.0, 1e-12);
  EXPECT_NEAR((evaluation.local_jacobian.transpose() * evaluation.residual)(0), 1.0, 1e-12);
}

TEST(MarginInfo, DroppedBlockMayBeAbsentFromExistingPriorFactor) {
  std::array<double, 3> older = {{0.2, -0.1, 0.4}};
  std::array<double, 3> middle = {{-0.7, 0.5, 0.3}};
  std::array<double, 3> newest = {{0.6, 0.8, -0.2}};
  const MatrixX3 identity = Eigen::Matrix3d::Identity();
  const MatrixX3 quarter_identity = 0.25 * Eigen::Matrix3d::Identity();
  Eigen::Vector3d prior_offset(0.1, -0.3, 0.2);
  Eigen::Vector3d bridge_offset(-0.4, 0.2, 0.5);

  MarginInfo margin;
  margin.setBlockType(older.data(), MargType::VEC3);
  margin.setBlockType(middle.data(), MargType::VEC3);
  margin.setBlockType(newest.data(), MargType::VEC3);
  margin.addResidualBlockInfo(new ResidualBlockInfo(new LinearVec3Cost({identity, quarter_identity}, prior_offset), nullptr,
                                                    {older.data(), newest.data()}, {}));
  margin.addResidualBlockInfo(new ResidualBlockInfo(new LinearVec3Cost({identity, -identity}, bridge_offset), nullptr,
                                                    {middle.data(), newest.data()}, {0}));
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  auto *prior = dynamic_cast<Factor_MarginalPrior *>(cost.get());
  ASSERT_NE(prior, nullptr);
  ASSERT_EQ(prior_blocks.size(), 2u);
  EXPECT_EQ(std::find(prior_blocks.begin(), prior_blocks.end(), middle.data()), prior_blocks.end());

  Eigen::MatrixXd expected_information = Eigen::MatrixXd::Zero(6, 6);
  Eigen::VectorXd expected_gradient = Eigen::VectorXd::Zero(6);
  const Eigen::Vector3d prior_residual = Eigen::Map<const Eigen::Vector3d>(older.data()) +
                                         0.25 * Eigen::Map<const Eigen::Vector3d>(newest.data()) + prior_offset;
  for (size_t index = 0; index < prior_blocks.size(); ++index) {
    Eigen::Matrix3d jacobian = 0.25 * Eigen::Matrix3d::Identity();
    if (prior_blocks[index] == older.data())
      jacobian.setIdentity();
    expected_gradient.segment<3>(3 * index) = jacobian.transpose() * prior_residual;
    for (size_t other = 0; other < prior_blocks.size(); ++other) {
      Eigen::Matrix3d other_jacobian = 0.25 * Eigen::Matrix3d::Identity();
      if (prior_blocks[other] == older.data())
        other_jacobian.setIdentity();
      expected_information.block<3, 3>(3 * index, 3 * other) = jacobian.transpose() * other_jacobian;
    }
  }
  EXPECT_TRUE((prior->sqrtInformation().transpose() * prior->sqrtInformation()).isApprox(expected_information, 1e-10));
  EXPECT_TRUE((prior->sqrtInformation().transpose() * prior->constant()).isApprox(expected_gradient, 1e-10));
}

TEST(MarginInfo, QuaternionPriorPreservesStateTangentInformationAndGradient) {
  Eigen::Vector3d dropped(0.3, -0.5, 0.8);
  Eigen::Vector4d first_quaternion = quaternionFromRotationVector(Eigen::Vector3d(0.45, -0.25, 0.15));
  Eigen::Vector4d second_quaternion = quaternionFromRotationVector(Eigen::Vector3d(-0.2, 0.35, 0.4));
  Eigen::Vector3d vector(-0.7, 0.2, 1.1);
  const MixedLinearSystem system = makeMixedLinearSystem();

  MarginInfo margin;
  addMixedLinearSystem(margin, system, dropped.data(), first_quaternion.data(), second_quaternion.data(), vector.data());
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> prior_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, prior_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(cost.get()), nullptr);
  ASSERT_EQ(prior_blocks.size(), 3u);

  const Eigen::MatrixXd keep_jacobian =
      orderedKeepJacobian(system, prior_blocks, first_quaternion.data(), second_quaternion.data(), vector.data());
  const ExpectedSchur expected = eliminate(system.dropped, keep_jacobian, system.residual);
  FactorEvaluation evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, prior_blocks, evaluation));
  EXPECT_LT(relativeError(evaluation.local_jacobian.transpose() * evaluation.local_jacobian, expected.information), 1e-8);
  EXPECT_LT(relativeError(evaluation.local_jacobian.transpose() * evaluation.residual, expected.gradient), 1e-8);
}

TEST(MarginInfo, MakePriorFactorIsIdempotent) {
  Eigen::Vector3d dropped(0.3, -0.5, 0.8);
  Eigen::Vector4d first_quaternion = quaternionFromRotationVector(Eigen::Vector3d(0.45, -0.25, 0.15));
  Eigen::Vector4d second_quaternion = quaternionFromRotationVector(Eigen::Vector3d(-0.2, 0.35, 0.4));
  Eigen::Vector3d vector(-0.7, 0.2, 1.1);
  Eigen::Vector4d shifted_first_quaternion = first_quaternion;
  Eigen::Vector4d shifted_second_quaternion = second_quaternion;
  Eigen::Vector3d shifted_vector = vector;
  const MixedLinearSystem system = makeMixedLinearSystem();

  MarginInfo margin;
  addMixedLinearSystem(margin, system, dropped.data(), first_quaternion.data(), second_quaternion.data(), vector.data());
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());

  std::vector<double *> first_blocks;
  std::vector<double *> second_blocks;
  std::vector<double *> shifted_blocks;
  std::unique_ptr<ceres::CostFunction> first_cost(margin.makePriorFactor({}, first_blocks));
  std::unique_ptr<ceres::CostFunction> second_cost(margin.makePriorFactor({}, second_blocks));
  const std::unordered_map<long, double *> address_shift = {
      {reinterpret_cast<long>(first_quaternion.data()), shifted_first_quaternion.data()},
      {reinterpret_cast<long>(second_quaternion.data()), shifted_second_quaternion.data()},
      {reinterpret_cast<long>(vector.data()), shifted_vector.data()},
  };
  std::unique_ptr<ceres::CostFunction> shifted_cost(margin.makePriorFactor(address_shift, shifted_blocks));
  auto *first_prior = dynamic_cast<Factor_MarginalPrior *>(first_cost.get());
  auto *second_prior = dynamic_cast<Factor_MarginalPrior *>(second_cost.get());
  auto *shifted_prior = dynamic_cast<Factor_MarginalPrior *>(shifted_cost.get());
  ASSERT_NE(first_prior, nullptr);
  ASSERT_NE(second_prior, nullptr);
  ASSERT_NE(shifted_prior, nullptr);
  EXPECT_EQ(first_blocks, second_blocks);
  ASSERT_EQ(first_blocks.size(), shifted_blocks.size());
  EXPECT_TRUE(first_prior->linearizationPoint().isApprox(second_prior->linearizationPoint(), 0.0));
  EXPECT_TRUE(first_prior->linearizationPoint().isApprox(shifted_prior->linearizationPoint(), 0.0));
  EXPECT_TRUE(first_prior->sqrtInformation().isApprox(second_prior->sqrtInformation(), 0.0));
  EXPECT_TRUE(first_prior->sqrtInformation().isApprox(shifted_prior->sqrtInformation(), 0.0));
  EXPECT_TRUE(first_prior->constant().isApprox(second_prior->constant(), 0.0));
  EXPECT_TRUE(first_prior->constant().isApprox(shifted_prior->constant(), 0.0));

  for (size_t index = 0; index < first_blocks.size(); ++index) {
    if (first_blocks[index] == first_quaternion.data())
      EXPECT_EQ(shifted_blocks[index], shifted_first_quaternion.data());
    else if (first_blocks[index] == second_quaternion.data())
      EXPECT_EQ(shifted_blocks[index], shifted_second_quaternion.data());
    else if (first_blocks[index] == vector.data())
      EXPECT_EQ(shifted_blocks[index], shifted_vector.data());
    else
      FAIL() << "unexpected retained block";
  }

  FactorEvaluation first_evaluation;
  FactorEvaluation shifted_evaluation;
  ASSERT_TRUE(evaluateFactor(*first_cost, first_blocks, first_evaluation));
  ASSERT_TRUE(evaluateFactor(*shifted_cost, shifted_blocks, shifted_evaluation));
  EXPECT_TRUE(first_evaluation.residual.isApprox(shifted_evaluation.residual, 0.0));
  EXPECT_TRUE(first_evaluation.local_jacobian.isApprox(shifted_evaluation.local_jacobian, 0.0));
}

TEST(MarginInfo, QuaternionPriorSurvivesSecondMarginalization) {
  Eigen::Vector3d dropped(0.3, -0.5, 0.8);
  Eigen::Vector4d first_quaternion = quaternionFromRotationVector(Eigen::Vector3d(0.45, -0.25, 0.15));
  Eigen::Vector4d second_quaternion = quaternionFromRotationVector(Eigen::Vector3d(-0.2, 0.35, 0.4));
  Eigen::Vector3d vector(-0.7, 0.2, 1.1);
  const MixedLinearSystem system = makeMixedLinearSystem();

  MarginInfo first_margin;
  addMixedLinearSystem(first_margin, system, dropped.data(), first_quaternion.data(), second_quaternion.data(), vector.data());
  ASSERT_TRUE(first_margin.preMarginalize());
  ASSERT_TRUE(first_margin.marginalize());

  std::vector<double *> first_blocks;
  std::unique_ptr<ceres::CostFunction> first_cost(first_margin.makePriorFactor({}, first_blocks));
  ASSERT_NE(first_cost, nullptr);
  FactorEvaluation first_evaluation;
  ASSERT_TRUE(evaluateFactor(*first_cost, first_blocks, first_evaluation));
  const Eigen::MatrixXd first_information = first_evaluation.local_jacobian.transpose() * first_evaluation.local_jacobian;
  const Eigen::VectorXd first_gradient = first_evaluation.local_jacobian.transpose() * first_evaluation.residual;
  const auto first_quaternion_block = std::find(first_blocks.begin(), first_blocks.end(), first_quaternion.data());
  ASSERT_NE(first_quaternion_block, first_blocks.end());

  MarginInfo second_margin;
  for (double *block : first_blocks) {
    second_margin.setBlockType(block, block == vector.data() ? MargType::VEC3 : MargType::QUAT);
  }
  const int drop_index = static_cast<int>(std::distance(first_blocks.begin(), first_quaternion_block));
  second_margin.addResidualBlockInfo(new ResidualBlockInfo(first_cost.release(), nullptr, first_blocks, {drop_index}));
  ASSERT_TRUE(second_margin.preMarginalize());
  ASSERT_TRUE(second_margin.marginalize());

  std::vector<double *> second_blocks;
  std::unique_ptr<ceres::CostFunction> second_cost(second_margin.makePriorFactor({}, second_blocks));
  ASSERT_NE(dynamic_cast<Factor_MarginalPrior *>(second_cost.get()), nullptr);
  ASSERT_EQ(second_blocks.size(), 2u);
  const ExpectedSchur expected =
      eliminateBlockFromSystem(first_information, first_gradient, first_blocks, first_quaternion.data(), second_blocks);
  FactorEvaluation second_evaluation;
  ASSERT_TRUE(evaluateFactor(*second_cost, second_blocks, second_evaluation));
  EXPECT_LT(relativeError(second_evaluation.local_jacobian.transpose() * second_evaluation.local_jacobian,
                          expected.information),
            1e-8);
  EXPECT_LT(relativeError(second_evaluation.local_jacobian.transpose() * second_evaluation.residual, expected.gradient), 1e-8);
}

TEST(MarginInfo, RejectsInvalidStoredQuaternionAndNonfinitePriorData) {
  Eigen::Vector3d dropped(0.3, -0.5, 0.8);
  Eigen::Vector4d first_quaternion = 2.0 * quaternionFromRotationVector(Eigen::Vector3d(0.45, -0.25, 0.15));
  Eigen::Vector4d second_quaternion = quaternionFromRotationVector(Eigen::Vector3d(-0.2, 0.35, 0.4));
  Eigen::Vector3d vector(-0.7, 0.2, 1.1);
  const MixedLinearSystem system = makeMixedLinearSystem();

  MarginInfo margin;
  addMixedLinearSystem(margin, system, dropped.data(), first_quaternion.data(), second_quaternion.data(), vector.data());
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());
  std::vector<double *> blocks = {vector.data()};
  EXPECT_EQ(margin.makePriorFactor({}, blocks), nullptr);
  EXPECT_TRUE(blocks.empty());

  Eigen::MatrixXd x_lin(4, 1);
  x_lin.col(0) = second_quaternion;
  Eigen::Matrix3d nonfinite_information = Eigen::Matrix3d::Identity();
  nonfinite_information(0, 0) = std::numeric_limits<double>::quiet_NaN();
  Factor_MarginalPrior invalid_factor(x_lin, {"quat"}, nonfinite_information, Eigen::Vector3d::Zero());
  EXPECT_FALSE(invalid_factor.isValid());
}

TEST(MarginInfo, JplQuaternionPriorChartJacobianMatchesPlusFiniteDifference) {
  const Eigen::Vector4d quaternion = quaternionFromRotationVector(Eigen::Vector3d(0.4, -0.3, 0.2));
  const Eigen::Matrix3d linearized_rotation = ov_core::quat_2_Rot(quaternion);
  ov_init::State_JPLQuatLocal local_parameterization;
  Eigen::Matrix3d numerical_jacobian;
  constexpr double step = 1e-7;
  for (int column = 0; column < 3; ++column) {
    Eigen::Vector3d positive_delta = Eigen::Vector3d::Zero();
    Eigen::Vector3d negative_delta = Eigen::Vector3d::Zero();
    positive_delta(column) = step;
    negative_delta(column) = -step;
    Eigen::Vector4d positive_quaternion;
    Eigen::Vector4d negative_quaternion;
    ASSERT_TRUE(local_parameterization.Plus(quaternion.data(), positive_delta.data(), positive_quaternion.data()));
    ASSERT_TRUE(local_parameterization.Plus(quaternion.data(), negative_delta.data(), negative_quaternion.data()));
    const Eigen::Vector3d positive_error =
        -ov_core::log_so3(ov_core::quat_2_Rot(positive_quaternion).transpose() * linearized_rotation);
    const Eigen::Vector3d negative_error =
        -ov_core::log_so3(ov_core::quat_2_Rot(negative_quaternion).transpose() * linearized_rotation);
    numerical_jacobian.col(column) = (positive_error - negative_error) / (2.0 * step);
  }
  const Eigen::Matrix3d expected_jacobian = -linearized_rotation.transpose();
  EXPECT_LT(relativeError(numerical_jacobian, expected_jacobian), 1e-6);
}

TEST(MarginInfo, MarginalPriorJacobianIsFrozen) {
  Eigen::Vector3d dropped(0.3, -0.5, 0.8);
  Eigen::Vector4d first_quaternion = quaternionFromRotationVector(Eigen::Vector3d(0.45, -0.25, 0.15));
  Eigen::Vector4d second_quaternion = quaternionFromRotationVector(Eigen::Vector3d(-0.2, 0.35, 0.4));
  Eigen::Vector3d vector(-0.7, 0.2, 1.1);
  const MixedLinearSystem system = makeMixedLinearSystem();

  MarginInfo margin;
  addMixedLinearSystem(margin, system, dropped.data(), first_quaternion.data(), second_quaternion.data(), vector.data());
  ASSERT_TRUE(margin.preMarginalize());
  ASSERT_TRUE(margin.marginalize());
  std::vector<double *> linearized_blocks;
  std::unique_ptr<ceres::CostFunction> cost(margin.makePriorFactor({}, linearized_blocks));
  ASSERT_NE(cost, nullptr);
  FactorEvaluation linearized_evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, linearized_blocks, linearized_evaluation));

  ov_init::State_JPLQuatLocal local_parameterization;
  Eigen::Vector4d perturbed_first_quaternion;
  Eigen::Vector4d perturbed_second_quaternion;
  const Eigen::Vector3d first_delta(0.12, -0.06, 0.08);
  const Eigen::Vector3d second_delta(-0.05, 0.09, 0.04);
  ASSERT_TRUE(local_parameterization.Plus(first_quaternion.data(), first_delta.data(), perturbed_first_quaternion.data()));
  ASSERT_TRUE(local_parameterization.Plus(second_quaternion.data(), second_delta.data(), perturbed_second_quaternion.data()));
  Eigen::Vector3d perturbed_vector = vector + Eigen::Vector3d(0.2, -0.1, 0.15);
  std::vector<double *> perturbed_blocks;
  for (double *block : linearized_blocks) {
    if (block == first_quaternion.data())
      perturbed_blocks.push_back(perturbed_first_quaternion.data());
    else if (block == second_quaternion.data())
      perturbed_blocks.push_back(perturbed_second_quaternion.data());
    else if (block == vector.data())
      perturbed_blocks.push_back(perturbed_vector.data());
    else
      FAIL() << "unexpected retained block";
  }
  FactorEvaluation perturbed_evaluation;
  ASSERT_TRUE(evaluateFactor(*cost, perturbed_blocks, perturbed_evaluation));
  EXPECT_TRUE(linearized_evaluation.local_jacobian.isApprox(perturbed_evaluation.local_jacobian, 0.0));
  EXPECT_FALSE(linearized_evaluation.residual.isApprox(perturbed_evaluation.residual, 1e-12));

  Eigen::MatrixXd generic_x_lin(4, 1);
  generic_x_lin.col(0) = first_quaternion;
  ov_init::Factor_GenericPrior generic_prior(generic_x_lin, {"quat"}, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
  FactorEvaluation generic_linearized;
  FactorEvaluation generic_perturbed;
  ASSERT_TRUE(evaluateFactor(generic_prior, {first_quaternion.data()}, generic_linearized));
  ASSERT_TRUE(evaluateFactor(generic_prior, {perturbed_first_quaternion.data()}, generic_perturbed));
  EXPECT_GT((generic_linearized.local_jacobian - generic_perturbed.local_jacobian).norm(), 1e-6);
}

TEST(MarginInfo, OwnsAndDeletesLossFunctionExactlyOnce) {
  int destruction_count = 0;
  {
    std::array<double, 3> dropped = {{0.2, -0.4, 0.7}};
    std::array<double, 3> kept = {{-0.1, 0.3, 0.5}};
    const MatrixX3 identity = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d offset(0.3, -0.2, 0.6);

    MarginInfo margin;
    margin.setBlockType(dropped.data(), MargType::VEC3);
    margin.setBlockType(kept.data(), MargType::VEC3);
    margin.addResidualBlockInfo(new ResidualBlockInfo(new LinearVec3Cost({identity, -identity}, offset),
                                                      new CountingIdentityLoss(&destruction_count), {dropped.data(), kept.data()}, {0}));
    ASSERT_TRUE(margin.preMarginalize());
    ASSERT_TRUE(margin.marginalize());
    EXPECT_EQ(destruction_count, 0);
  }
  EXPECT_EQ(destruction_count, 1);
}

TEST(MarginInfo, RejectsFailedOrNonfiniteFactorLinearization) {
  for (bool return_false : {true, false}) {
    std::array<double, 3> parameter = {{0.1, 0.2, 0.3}};
    MarginInfo margin;
    margin.setBlockType(parameter.data(), MargType::VEC3);
    margin.addResidualBlockInfo(new ResidualBlockInfo(new InvalidCost(return_false), nullptr, {parameter.data()}, {0}));
    EXPECT_FALSE(margin.preMarginalize());
    EXPECT_FALSE(margin.marginalize());
  }
}

TEST(MarginInfo, RejectsDegenerateRobustLossCorrection) {
  std::array<double, 3> dropped = {{0.2, -0.4, 0.7}};
  std::array<double, 3> kept = {{-0.1, 0.3, 0.5}};
  const MatrixX3 identity = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d offset(0.3, -0.2, 0.6);

  MarginInfo margin;
  margin.setBlockType(dropped.data(), MargType::VEC3);
  margin.setBlockType(kept.data(), MargType::VEC3);
  margin.addResidualBlockInfo(new ResidualBlockInfo(new LinearVec3Cost({identity, -identity}, offset), new ZeroDerivativeLoss(),
                                                    {dropped.data(), kept.data()}, {0}));
  EXPECT_FALSE(margin.preMarginalize());
  EXPECT_FALSE(margin.marginalize());
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
