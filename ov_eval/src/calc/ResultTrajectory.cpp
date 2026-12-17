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

#include "ResultTrajectory.h"

using namespace ov_eval;

ResultTrajectory::ResultTrajectory(std::string path_est, std::string path_gt, std::string alignment_method) {

  // Load from file
  Loader::load_data(path_est, est_times, est_poses);
  Loader::load_data(path_gt, gt_times, gt_poses);

  double len_gt = ov_eval::Loader::get_total_length(gt_poses);
  double len_est = ov_eval::Loader::get_total_length(est_poses);
  double ratio = len_est / len_gt;
  if (ratio > 1.1 || ratio < 0.9) {
    PRINT_WARNING(YELLOW "[TRAJ]: Trajectory is a bad ratio of %.2f length (est %.2f, gt %.2f)\n", ratio, len_est, len_gt);
    PRINT_WARNING(YELLOW "[TRAJ]: %s\n", path_est.c_str());
  }

  // Intersect timestamps
  AlignUtils::perform_association(0, 0.02, est_times, gt_times, est_poses, gt_poses);

  // Return failure if we didn't have any common timestamps
  if (est_poses.size() < 3) {
    PRINT_ERROR(RED "[TRAJ]: unable to get enough common timestamps between trajectories.\n" RESET);
    PRINT_ERROR(RED "[TRAJ]: does the estimated trajectory publish the rosbag timestamps??\n" RESET);
    std::exit(EXIT_FAILURE);
  }

  // Perform alignment of the trajectories
  Eigen::Matrix3d R_ESTtoGT;
  Eigen::Vector3d t_ESTinGT;
  double s_ESTtoGT;
  AlignTrajectory::align_trajectory(est_poses, gt_poses, R_ESTtoGT, t_ESTinGT, s_ESTtoGT, alignment_method);

  // Debug print to the user
  Eigen::Vector4d q_ESTtoGT = ov_core::rot_2_quat(R_ESTtoGT);
  PRINT_DEBUG("[TRAJ]: q_ESTtoGT = %.3f, %.3f, %.3f, %.3f | p_ESTinGT = %.3f, %.3f, %.3f | s = %.2f\n", q_ESTtoGT(0), q_ESTtoGT(1),
              q_ESTtoGT(2), q_ESTtoGT(3), t_ESTinGT(0), t_ESTinGT(1), t_ESTinGT(2), s_ESTtoGT);

  // Finally lets calculate the aligned estimate trajectory
  for (size_t i = 0; i < gt_times.size(); i++) {
    Eigen::Matrix<double, 7, 1> pose_ESTinGT;
    pose_ESTinGT.block(0, 0, 3, 1) = s_ESTtoGT * R_ESTtoGT * est_poses.at(i).block(0, 0, 3, 1) + t_ESTinGT;
    pose_ESTinGT.block(3, 0, 4, 1) = ov_core::quat_multiply(est_poses.at(i).block(3, 0, 4, 1), ov_core::Inv(q_ESTtoGT));
    est_poses_aignedtoGT.push_back(pose_ESTinGT);
  }
}

void ResultTrajectory::calculate_ate(Statistics &error_ori, Statistics &error_pos) {

  // Clear any old data
  error_ori.clear();
  error_pos.clear();

  // Calculate the position and orientation error at every timestep
  for (size_t i = 0; i < est_poses_aignedtoGT.size(); i++) {

    // Calculate orientation error
    Eigen::Matrix3d e_R = ov_core::quat_2_Rot(est_poses_aignedtoGT.at(i).block(3, 0, 4, 1)).transpose() *
                          ov_core::quat_2_Rot(gt_poses.at(i).block(3, 0, 4, 1));
    double ori_err = 180.0 / M_PI * ov_core::log_so3(e_R).norm();

    // Calculate position error
    double pos_err = (gt_poses.at(i).block(0, 0, 3, 1) - est_poses_aignedtoGT.at(i).block(0, 0, 3, 1)).norm();

    // Append this error!
    error_ori.timestamps.push_back(est_times.at(i));
    error_ori.values.push_back(ori_err);
    error_pos.timestamps.push_back(est_times.at(i));
    error_pos.values.push_back(pos_err);
  }

  // Update stat information
  error_ori.calculate();
  error_pos.calculate();
}

void ResultTrajectory::calculate_rpe(const std::vector<double> &segment_lengths,
                                     std::map<double, std::pair<Statistics, Statistics>> &error_rpe) {

  // Distance at each point along the trajectory
  double average_pos_difference = 0;
  std::vector<double> accum_distances(gt_poses.size());
  accum_distances[0] = 0;
  for (size_t i = 1; i < gt_poses.size(); i++) {
    double pos_diff = (gt_poses[i].block(0, 0, 3, 1) - gt_poses[i - 1].block(0, 0, 3, 1)).norm();
    accum_distances[i] = accum_distances[i - 1] + pos_diff;
    average_pos_difference += pos_diff;
  }
  average_pos_difference /= gt_poses.size();

  // Warn if large pos difference
  double max_dist_diff = 0.5;
  if (average_pos_difference > max_dist_diff) {
    PRINT_WARNING(YELLOW "[COMP]: average groundtruth position difference %.2f > %.2f is too large\n" RESET, average_pos_difference,
                  max_dist_diff);
    PRINT_WARNING(YELLOW "[COMP]: this will prevent the RPE from finding valid trajectory segments!!!\n" RESET);
    PRINT_WARNING(YELLOW
                  "[COMP]: the recommendation is to use a higher frequency groundtruth, or relax this trajectory segment logic...\n" RESET);
  }

  // Loop through each segment length
  for (const double &distance : segment_lengths) {

    // Our stats for this length
    Statistics error_ori, error_pos;

    // Get end of subtrajectories for each possible starting point
    // NOTE: is there a better way to select which end pos is a valid segments that are of the correct lenght?
    // NOTE: right now this allows for longer segments to have bigger error in their start-end distance vs the desired segment length
    std::vector<int> comparisons = compute_comparison_indices_length(accum_distances, distance, max_dist_diff);
    assert(comparisons.size() == gt_poses.size());

    // Loop through each relative comparison
    for (size_t id_start = 0; id_start < comparisons.size(); id_start++) {

      // Get the end id (skip if we couldn't find an end)
      int id_end = comparisons[id_start];
      if (id_end == -1)
        continue;

      //===============================================================================
      // Get T I1 to world EST at beginning of subtrajectory (at state idx)
      Eigen::Matrix4d T_c1 = Eigen::Matrix4d::Identity();
      T_c1.block(0, 0, 3, 3) = ov_core::quat_2_Rot(est_poses_aignedtoGT.at(id_start).block(3, 0, 4, 1)).transpose();
      T_c1.block(0, 3, 3, 1) = est_poses_aignedtoGT.at(id_start).block(0, 0, 3, 1);

      // Get T I2 to world EST at end of subtrajectory starting (at state comparisons[idx])
      Eigen::Matrix4d T_c2 = Eigen::Matrix4d::Identity();
      T_c2.block(0, 0, 3, 3) = ov_core::quat_2_Rot(est_poses_aignedtoGT.at(id_end).block(3, 0, 4, 1)).transpose();
      T_c2.block(0, 3, 3, 1) = est_poses_aignedtoGT.at(id_end).block(0, 0, 3, 1);

      // Get T I2 to I1 EST
      Eigen::Matrix4d T_c1_c2 = ov_core::Inv_se3(T_c1) * T_c2;

      //===============================================================================
      // Get T I1 to world GT at beginning of subtrajectory (at state idx)
      Eigen::Matrix4d T_m1 = Eigen::Matrix4d::Identity();
      T_m1.block(0, 0, 3, 3) = ov_core::quat_2_Rot(gt_poses.at(id_start).block(3, 0, 4, 1)).transpose();
      T_m1.block(0, 3, 3, 1) = gt_poses.at(id_start).block(0, 0, 3, 1);

      // Get T I2 to world GT at end of subtrajectory starting (at state comparisons[idx])
      Eigen::Matrix4d T_m2 = Eigen::Matrix4d::Identity();
      T_m2.block(0, 0, 3, 3) = ov_core::quat_2_Rot(gt_poses.at(id_end).block(3, 0, 4, 1)).transpose();
      T_m2.block(0, 3, 3, 1) = gt_poses.at(id_end).block(0, 0, 3, 1);

      // Get T I2 to I1 GT
      Eigen::Matrix4d T_m1_m2 = ov_core::Inv_se3(T_m1) * T_m2;

      //===============================================================================
      // Compute error transform between EST and GT start-end transform
      Eigen::Matrix4d T_error_in_c2 = ov_core::Inv_se3(T_m1_m2) * T_c1_c2;

      Eigen::Matrix4d T_c2_rot = Eigen::Matrix4d::Identity();
      T_c2_rot.block(0, 0, 3, 3) = T_c2.block(0, 0, 3, 3);

      Eigen::Matrix4d T_c2_rot_inv = Eigen::Matrix4d::Identity();
      T_c2_rot_inv.block(0, 0, 3, 3) = T_c2.block(0, 0, 3, 3).transpose();

      // Rotate rotation so that rotation error is in the global frame (allows us to look at yaw error)
      Eigen::Matrix4d T_error_in_w = T_c2_rot * T_error_in_c2 * T_c2_rot_inv;

      //===============================================================================
      // Compute error for position
      error_pos.timestamps.push_back(est_times.at(id_start));
      error_pos.values.push_back(T_error_in_w.block(0, 3, 3, 1).norm());

      // Calculate orientation error
      double ori_err = 180.0 / M_PI * ov_core::log_so3(T_error_in_w.block(0, 0, 3, 3)).norm();
      error_ori.timestamps.push_back(est_times.at(id_start));
      error_ori.values.push_back(ori_err);
    }

    // Update stat information
    error_ori.calculate();
    error_pos.calculate();
    error_rpe.insert({distance, {error_ori, error_pos}});
  }
}
