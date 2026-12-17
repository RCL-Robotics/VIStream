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

#ifndef OV_TYPE_TYPE_LANDMARK_H
#define OV_TYPE_TYPE_LANDMARK_H

#include "LandmarkRepresentation.h"
#include "Vec.h"
#include "utils/colors.h"
#include "utils/print.h"

namespace ov_type {

/**
 * @brief Type that stores a 3D landmark position in the global frame.
 *
 * We store the feature ID that should match the IDs in the trackers.
 */
class Landmark : public Vec {

public:
  /// Default constructor (the landmark is a Vec of size 3)
  Landmark(int dim) : Vec(dim) {}

  /// Feature ID of this landmark (corresponds to frontend id)
  size_t _featid;

  /// What feature representation this feature currently has
  LandmarkRepresentation::Representation _feat_representation;

  /**
   * @brief Will return the position of the feature in the global frame of reference.
   * @return Position of feature in the global frame
   */
  Eigen::Matrix<double, 3, 1> get_xyz() const;

  /**
   * @brief Will set the current value based on the representation.
   * @param p_FinG Position of the feature in the global frame
   */
  void set_from_xyz(Eigen::Matrix<double, 3, 1> p_FinG);
};
} // namespace ov_type

#endif // OV_TYPE_TYPE_LANDMARK_H
