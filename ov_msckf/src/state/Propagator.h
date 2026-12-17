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

#ifndef OV_MSCKF_STATE_PROPAGATOR_H
#define OV_MSCKF_STATE_PROPAGATOR_H

#include <atomic>
#include <memory>
#include <mutex>

#include "utils/sensor_data.h"

#include "utils/NoiseManager.h"

namespace ov_msckf {

class State;

/**
 * @brief Propagates the IMU state mean with imu measurements
 *
 * The optimizer appends each new graph state from the propagated mean of the current state; the visualizer
 * publishes the high-rate mean between updates. No filter covariance is propagated.
 */
class Propagator {
public:
  /**
   * @brief Default constructor
   * @param gravity_mag Global gravity magnitude of the system (normally 9.81)
   */
  explicit Propagator(double gravity_mag) : cache_mean_valid(false) {
    _gravity << 0.0, 0.0, gravity_mag;
  }

  /**
   * @brief Stores incoming inertial readings
   * @param message Contains our timestamp and inertial information
   * @param oldest_time Time that we can discard measurements before (in IMU clock)
   */
  void feed_imu(const ov_core::ImuData &message, double oldest_time = -1) {

    // Append it to our vector
    std::lock_guard<std::mutex> lck(imu_data_mtx);
    imu_data.emplace_back(message);

    // Clean old measurements
    // std::cout << "PROP: imu_data.size() " << imu_data.size() << std::endl;
    clean_old_imu_measurements(oldest_time - 0.10);
  }

  /**
   * @brief This will remove any IMU measurements that are older then the given measurement time
   * @param oldest_time Time that we can discard measurements before (in IMU clock)
   */
  void clean_old_imu_measurements(double oldest_time) {
    if (oldest_time < 0)
      return;
    auto it0 = imu_data.begin();
    while (it0 != imu_data.end()) {
      if (it0->timestamp < oldest_time) {
        it0 = imu_data.erase(it0);
      } else {
        it0++;
      }
    }
  }

  /**
   * @brief Will invalidate the cache used for fast propagation
   */
  void invalidate_cache() { cache_mean_valid = false; }

  /**
   * @brief Gets what the state mean will be at a given timestamp
   *
   * This can be used to find what the state will be in the "future" without propagating it, e.g. to provide high
   * frequency pose estimates between updates. It does not read or propagate any covariance.
   *
   * @param state Pointer to state
   * @param timestamp Time to propagate to (IMU clock frame)
   * @param state_plus The propagated state (q_GtoI, p_IinG, v_IinI, w_IinI)
   * @return True if we were able to propagate the state to the current timestep
   */
  bool fast_state_propagate(std::shared_ptr<State> state, double timestamp, Eigen::Matrix<double, 13, 1> &state_plus);

  /**
   * @brief Propagates the current state mean without using or modifying the fast-publication cache
   *
   * The high-rate odometry publisher advances the fast cache to the newest IMU watermark. Optimizer graph propagation must instead start
   * from the current authoritative state, whose timestamp can be earlier than that watermark.
   *
   * @param state Pointer to the authoritative state
   * @param timestamp Camera-clock timestamp to propagate to
   * @param state_plus The propagated state (q_GtoI, p_IinG, v_IinI, w_IinI)
   * @return True if usable IMU samples were selected for the forward interval
   */
  bool propagate_mean_from_state(std::shared_ptr<State> state, double timestamp, Eigen::Matrix<double, 13, 1> &state_plus);

  /**
   * @brief Helper function that given current imu data, will select imu readings between the two times.
   *
   * This will create measurements that we will integrate with, and an extra measurement at the end.
   * We use the @ref interpolate_data() function to "cut" the imu readings at the begining and end of the integration.
   * The timestamps passed should already take into account the time offset values.
   *
   * @param imu_data IMU data we will select measurements from
   * @param time0 Start timestamp
   * @param time1 End timestamp
   * @param warn If we should warn if we don't have enough IMU to propagate with (e.g. fast prop will get warnings otherwise)
   * @return Vector of measurements (if we could compute them)
   */
  static std::vector<ov_core::ImuData> select_imu_readings(const std::vector<ov_core::ImuData> &imu_data, double time0, double time1,
                                                           bool warn = true);

  /**
   * @brief Nice helper function that will linearly interpolate between two imu messages.
   *
   * This should be used instead of just "cutting" imu messages that bound the camera times
   * Give better time offset if we use this function, could try other orders/splines if the imu is slow.
   *
   * @param imu_1 imu at begining of interpolation interval
   * @param imu_2 imu at end of interpolation interval
   * @param timestamp Timestamp being interpolated to
   */
  static ov_core::ImuData interpolate_data(const ov_core::ImuData &imu_1, const ov_core::ImuData &imu_2, double timestamp) {
    // time-distance lambda
    double lambda = (timestamp - imu_1.timestamp) / (imu_2.timestamp - imu_1.timestamp);
    // PRINT_DEBUG("lambda - %d\n", lambda);
    // interpolate between the two times
    ov_core::ImuData data;
    data.timestamp = timestamp;
    data.am = (1 - lambda) * imu_1.am + lambda * imu_2.am;
    data.wm = (1 - lambda) * imu_1.wm + lambda * imu_2.wm;
    return data;
  }

protected:
  /**
   * @brief Shared fast mean integration
   *
   * Both timestamp arguments are expressed in the IMU clock; cached_state_time is advanced on success.
   */
  bool fast_state_propagate_impl(std::shared_ptr<State> state, double timestamp, Eigen::Matrix<double, 13, 1> &state_plus,
                                 double &cached_state_time, Eigen::MatrixXd &cached_state_estimate);

  /// Our history of IMU messages (time, angular, linear)
  std::vector<ov_core::ImuData> imu_data;
  std::mutex imu_data_mtx;

  /// Gravity vector
  Eigen::Vector3d _gravity;

  // Cache of the last fast propagated state mean; cache_mean_state_time is in the IMU clock.
  std::atomic<bool> cache_mean_valid;
  double cache_mean_state_time;
  Eigen::MatrixXd cache_mean_state_est;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STATE_PROPAGATOR_H
