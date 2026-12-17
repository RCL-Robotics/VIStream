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

#ifndef OV_TYPE_LANDMARKREPRESENTATION_H
#define OV_TYPE_LANDMARKREPRESENTATION_H

#include <string>

namespace ov_type {

/**
 * @brief Class has useful feature representation types
 */
class LandmarkRepresentation {

public:
  /**
   * @brief What feature representation our state can use
   */
  enum Representation { GLOBAL_3D };

private:
  /**
   * All function in this class should be static.
   * Thus an instance of this class cannot be created.
   */
  LandmarkRepresentation(){};
};

} // namespace ov_type

#endif // OV_TYPE_LANDMARKREPRESENTATION_H