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

#ifndef OV_TYPE_TYPE_BASE_H
#define OV_TYPE_TYPE_BASE_H

#include <Eigen/Eigen>
#include <memory>

namespace ov_type {

/**
 * @brief Base class for estimated variables.
 *
 * This class is used how variables are represented or updated (e.g., vectors or quaternions).
 * Each variable is defined by its error state size.
 * We additionally require all sub-types to have a update procedure.
 */
class Type {

public:
  /**
   * @brief Default constructor for our Type
   *
   * @param size_ degrees of freedom of variable (i.e., the size of the error state)
   */
  Type(int size_) { _size = size_; }

  virtual ~Type(){};

  /**
   * @brief Access to variable size (i.e. its error state size)
   */
  int size() { return _size; }

  /**
   * @brief Update variable due to perturbation of error state
   *
   * @param dx Perturbation used to update the variable through a defined "boxplus" operation
   */
  virtual void update(const Eigen::VectorXd &dx) = 0;

  /**
   * @brief Access variable's estimate
   */
  virtual const Eigen::MatrixXd &value() const { return _value; }

  /**
   * @brief Overwrite value of state's estimate
   * @param new_value New value that will overwrite state's value
   */
  virtual void set_value(const Eigen::MatrixXd &new_value) {
    assert(_value.rows() == new_value.rows());
    assert(_value.cols() == new_value.cols());
    _value = new_value;
  }

  /**
   * @brief Create a clone of this variable
   */
  virtual std::shared_ptr<Type> clone() = 0;

  /**
   * @brief Determine if pass variable is a sub-variable
   *
   * If the passed variable is a sub-variable or the current variable this will return it.
   * Otherwise it will return a nullptr, meaning that it was unable to be found.
   *
   * @param check Type pointer to compare our subvariables to
   */
  virtual std::shared_ptr<Type> check_if_subvariable(const std::shared_ptr<Type> check) { return nullptr; }

protected:
  /// Current best estimate
  Eigen::MatrixXd _value;

  /// Dimension of error state
  int _size = -1;
};

} // namespace ov_type

#endif // OV_TYPE_TYPE_BASE_H