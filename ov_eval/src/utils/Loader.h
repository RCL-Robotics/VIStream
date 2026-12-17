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

#ifndef OV_EVAL_LOADER_H
#define OV_EVAL_LOADER_H

#include <fstream>
#include <iostream>
#include <string>

#include <Eigen/Eigen>
#include <boost/filesystem.hpp>

#include "utils/colors.h"
#include "utils/print.h"

namespace ov_eval {

/**
 * @brief Has helper functions to load text files from disk and process them.
 */
class Loader {

public:
  /**
   * @brief This will load *space* separated trajectory into memory
   * @param path_traj Path to the trajectory file that we want to read in.
   * @param times Timesteps in seconds for each pose
   * @param poses Pose at every timestep [pos,quat]
   */
  static void load_data(std::string path_traj, std::vector<double> &times, std::vector<Eigen::Matrix<double, 7, 1>> &poses);

  /**
   * @brief Will calculate the total trajectory distance
   * @param poses Pose at every timestep [pos,quat]
   * @return Distance travels (meters)
   */
  static double get_total_length(const std::vector<Eigen::Matrix<double, 7, 1>> &poses);

private:
  /**
   * All function in this class should be static.
   * Thus an instance of this class cannot be created.
   */
  Loader() {}
};

} // namespace ov_eval

#endif // OV_EVAL_LOADER_H
