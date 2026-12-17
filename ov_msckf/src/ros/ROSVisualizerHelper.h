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

#ifndef OV_MSCKF_ROSVISUALIZER_HELPER_H
#define OV_MSCKF_ROSVISUALIZER_HELPER_H

#include <Eigen/Eigen>

#if ROS_AVAILABLE == 1
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/point_cloud2_iterator.h>
#include <tf/transform_broadcaster.h>
#endif

namespace ov_type {
class PoseJPL;
}

namespace ov_msckf {

class State;
class VioManager;
struct OptimizerFrameState;

/**
 * @brief Helper class that handles some common versions into and out of ROS formats
 */
class ROSVisualizerHelper {

public:
#if ROS_AVAILABLE == 1
  /**
   * @brief Will visualize the system if we have new things
   * @param feats Vector of features we will convert into ros format
   * @return ROS pointcloud
   */
  static sensor_msgs::PointCloud2 get_ros_pointcloud(const std::vector<Eigen::Vector3d> &feats);

  /**
   * @brief Given a ov_type::PoseJPL this will convert into the ros format.
   *
   * NOTE: frame ids need to be handled externally!
   *
   * @param pose Pose with JPL quaternion (e.g. q_GtoI, p_IinG)
   * @param flip_trans If we should flip / inverse the translation
   * @return TF of our pose in global (e.g. q_ItoG, p_IinG)
   */
  static tf::StampedTransform get_stamped_transform_from_pose(const std::shared_ptr<ov_type::PoseJPL> &pose, bool flip_trans);
#endif


  /**
   * @brief Append the current pose estimate to the file as one TUM line (t p q)
   * @param state Pointer to the state
   * @param of_state_est Output file for state estimate
   * @param output_state Optimizer-owned output mean (the state's IMU when null)
   */
  static void save_state_to_file(std::shared_ptr<State> state, std::ofstream &of_state_est,
                                 const OptimizerFrameState *output_state = nullptr);

private:
  // Cannot create this class
  ROSVisualizerHelper() = default;
};

} // namespace ov_msckf

#endif // OV_MSCKF_ROSVISUALIZER_HELPER_H
