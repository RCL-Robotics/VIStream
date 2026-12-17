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

#include <Eigen/Eigen>
#include <boost/filesystem.hpp>
#include <string>

#include "calc/ResultTrajectory.h"
#include "utils/colors.h"
#include "utils/print.h"

int main(int argc, char **argv) {

  // Verbosity setting
  ov_core::Printer::setPrintLevel("INFO");

  // Ensure we have a path
  if (argc < 4) {
    PRINT_ERROR(RED "ERROR: Please specify a align mode, groudtruth, and algorithm run file\n" RESET);
    PRINT_ERROR(RED "ERROR: ./error_singlerun <align_mode> <file_gt.txt> <file_est.txt>\n" RESET);
    PRINT_ERROR(RED "ERROR: rosrun ov_eval error_singlerun <align_mode> <file_gt.txt> <file_est.txt>\n" RESET);
    std::exit(EXIT_FAILURE);
  }

  // Load it!
  boost::filesystem::path path_gt(argv[2]);
  std::vector<double> times;
  std::vector<Eigen::Matrix<double, 7, 1>> poses;
  ov_eval::Loader::load_data(argv[2], times, poses);
  // Print its length and stats
  double length = ov_eval::Loader::get_total_length(poses);
  PRINT_DEBUG("[COMP]: %d poses in %s => length of %.2f meters\n", (int)times.size(), path_gt.stem().string().c_str(), length);

  // Create our trajectory object
  ov_eval::ResultTrajectory traj(argv[3], argv[2], argv[1]);

  //===========================================================
  // Absolute trajectory error
  //===========================================================

  // Calculate
  ov_eval::Statistics error_ori, error_pos;
  traj.calculate_ate(error_ori, error_pos);

  // Print it
  PRINT_INFO("======================================\n");
  PRINT_INFO("Absolute Trajectory Error\n");
  PRINT_INFO("======================================\n");
  PRINT_INFO("rmse_ori = %.3f | rmse_pos = %.3f\n", error_ori.rmse, error_pos.rmse);
  PRINT_INFO("mean_ori = %.3f | mean_pos = %.3f\n", error_ori.mean, error_pos.mean);
  PRINT_INFO("min_ori  = %.3f | min_pos  = %.3f\n", error_ori.min, error_pos.min);
  PRINT_INFO("max_ori  = %.3f | max_pos  = %.3f\n", error_ori.max, error_pos.max);
  PRINT_INFO("std_ori  = %.3f | std_pos  = %.3f\n", error_ori.std, error_pos.std);

  //===========================================================
  // Relative pose error
  //===========================================================

  // Calculate
  std::vector<double> segments = {8.0, 16.0, 24.0, 32.0, 40.0};
  std::map<double, std::pair<ov_eval::Statistics, ov_eval::Statistics>> error_rpe;
  traj.calculate_rpe(segments, error_rpe);

  // Print it
  PRINT_INFO("======================================\n");
  PRINT_INFO("Relative Pose Error\n");
  PRINT_INFO("======================================\n");
  for (const auto &seg : error_rpe) {
    PRINT_INFO("seg %d - median_ori = %.3f | median_pos = %.3f (%d samples)\n", (int)seg.first, seg.second.first.median,
               seg.second.second.median, (int)seg.second.second.values.size());
  }
  PRINT_INFO("======================================\n");

  // Done!
  return EXIT_SUCCESS;
}
