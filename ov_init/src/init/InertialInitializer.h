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

#ifndef OV_INIT_INERTIALINITIALIZER_H
#define OV_INIT_INERTIALINITIALIZER_H

#include "init/InitializationResult.h"
#include "init/InertialInitializerOptions.h"
#include <fstream>
#include <mutex>
#include <set>

namespace ov_core {
class FeatureDatabase;
struct ImuData;
} // namespace ov_core
namespace ov_type {
class Type;
class IMU;
} // namespace ov_type

namespace ov_init {

class FF3DInitializer;
struct InitializationMetrics;

/**
 * @brief Initializer for visual-inertial system.
 *
 * This runs the model-assisted (FF3D point-cloud) initializer once the platform has moved enough,
 * as judged by the feature disparity over the initialization window.
 */
class InertialInitializer {

public:
  /**
   * @brief Default constructor
   * @param params_ Parameters loaded from either ROS or CMDLINE
   * @param db Feature tracker database with all features in it
   * @param of_state_est_ Output file stream for state estimates (optional)
   */
  explicit InertialInitializer(InertialInitializerOptions &params_, std::shared_ptr<ov_core::FeatureDatabase> db,
                               std::ofstream *of_state_est_ = nullptr);

  /**
   * @brief Feed function for inertial data
   * @param message Contains our timestamp and inertial information
   * @param oldest_time Time that we can discard measurements before
   */
  void feed_imu(const ov_core::ImuData &message, double oldest_time = -1);

  /**
   * @brief Return a detached value copy of the current IMU history.
   */
  std::vector<ov_core::ImuData> snapshot_imu_data() const;

  /**
   * @brief Snapshot all raw inputs needed by an asynchronous initialization attempt.
   */
  InitializationInput snapshot_input(uint64_t init_epoch) const;

  /**
   * @brief Select the identity/source database used for raw pixels and feature IDs.
   *
   * The working database passed to the constructor remains the initializer pixel domain. Passing null restores the working database as
   * the source.
   */
  void set_source_feature_database(const std::shared_ptr<ov_core::FeatureDatabase> &source_db);

  /**
   * @brief Set the output file stream that receives the estimated-trajectory section marker
   * @param of_state_est_ Output file stream for state estimates
   */
  void set_logstreams(std::ofstream *of_state_est_);

  /**
   * @brief Run FF3D initialization into a detached, strictly validated value result.
   *
   * This is a serial process that can take on orders of seconds to complete. The features are cloned from the
   * feature database, so new feature tracks can still be appended while it runs. No caller-owned state object is modified.
   */
  bool initialize_result(uint64_t init_epoch, size_t expected_solve_state_capacity, InitializationResult &result,
                         std::string *diagnostic = nullptr);

  /** Write the result log for an accepted value-result epoch. Returns false for missing or stale epochs. */
  bool commit_result_log(uint64_t init_epoch);

  /// Anchor-frame orientation R_GtoI0 from the last FF3D initialization (identity if no FF3D init was used).
  /// Used by the streaming odometry shared-scale point-cloud constraint model to anchor point clouds to the first frame.
  Eigen::Matrix3d get_anchor_R_GtoI0() const;

  /// Anchor-frame position after the initialized global origin is shifted to the newest IMU frame.
  Eigen::Vector3d get_anchor_p_I0inG() const;

  double get_metric_scale() const;

protected:
  /**
   * @brief Write the "# Est Traj" marker that opens the estimated-trajectory section of the output file.
   *
   * The VIO system appends "<timestamp> <tx> <ty> <tz> <qx> <qy> <qz> <qw>" rows after the marker.
   */
  void write_est_traj_marker();

  void begin_result_log_epoch(uint64_t init_epoch);

  void defer_result_log(uint64_t init_epoch);

  /// Initialization parameters
  InertialInitializerOptions params;

  /// Feature tracker database with all features in it
  std::shared_ptr<ov_core::FeatureDatabase> _db;

  /// Identity/source tracker database; raw and normalized observations are copied from here.
  std::shared_ptr<ov_core::FeatureDatabase> _source_db;

  /// Our history of IMU messages (time, angular, linear)
  std::shared_ptr<std::vector<ov_core::ImuData>> imu_data;

  /// Protects the canonical IMU history copied into each initialization attempt.
  mutable std::mutex imu_data_mutex;

  /// FF3D initialization helper class
  std::shared_ptr<FF3DInitializer> init_ff3d;

  /// Initialization metrics (persists across attempts until success)
  InitializationMetrics init_metrics_;

  /// Result-path metrics are published only after the estimator commits the matching epoch.
  std::mutex pending_result_log_mutex_;
  bool result_log_epoch_started_ = false;
  uint64_t newest_result_log_epoch_started_ = 0;
  std::set<uint64_t> pending_result_logs_;

  /// Output file stream for logging the estimated trajectory
  std::ofstream *of_state_est;
};

} // namespace ov_init

#endif // OV_INIT_INERTIALINITIALIZER_H
