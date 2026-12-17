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

#include "VioManager.h"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "feat/Feature.h"
#include "feat/FeatureDatabase.h"
#include "utils/print.h"

#include "init/InertialInitializer.h"
#include "init/InitializationResult.h"

#include "state/Propagator.h"
#include "state/State.h"

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

namespace {

bool all_points_finite(const std::vector<Eigen::Vector3d> &points) {
  for (const Eigen::Vector3d &point : points) {
    if (!point.allFinite())
      return false;
  }
  return true;
}

} // namespace

void VioManager::advance_initialization_epoch() {
  const auto async_state = optimizer_initialization_async_;
  async_state->epoch.fetch_add(1, std::memory_order_acq_rel);
  std::lock_guard<std::mutex> lock(async_state->completion_mutex);
  async_state->completion.reset();
}

bool VioManager::try_to_initialize(const ov_core::CameraData &message) {

  {
    const auto async_state = optimizer_initialization_async_;
    const uint64_t epoch = async_state->epoch.load(std::memory_order_acquire);
    const size_t expected_solve_state_capacity = static_cast<size_t>(params.init_options.init_num_pose);
    const auto enqueue_candidate = [&](bool replace_epoch_queue) {
      std::lock_guard<std::mutex> lock(camera_queue_init_mtx);
      if (replace_epoch_queue)
        optimizer_initialization_candidates_.clear();
      const bool duplicate = !optimizer_initialization_candidates_.empty() &&
                             optimizer_initialization_candidates_.back().epoch == epoch &&
                             std::abs(optimizer_initialization_candidates_.back().timestamp - message.timestamp) < 1e-9;
      if (!duplicate) {
        OptimizerInitializationCandidate candidate;
        candidate.epoch = epoch;
        candidate.timestamp = message.timestamp;
        candidate.sensor_ids = message.sensor_ids;
        optimizer_initialization_candidates_.push_back(std::move(candidate));
      }
    };
    enqueue_candidate(false);

    auto consume_completion = [&](bool &had_completion) {
      const auto release_imu_retention = [&] {
        uint64_t retained_epoch = epoch;
        async_state->imu_retention_epoch.compare_exchange_strong(retained_epoch, 0, std::memory_order_acq_rel,
                                                                  std::memory_order_acquire);
      };
      std::shared_ptr<const OptimizerInitializationCompletion> completion;
      {
        std::lock_guard<std::mutex> lock(async_state->completion_mutex);
        if (async_state->completion != nullptr && async_state->completion->epoch == epoch) {
          completion = async_state->completion;
          async_state->completion.reset();
        } else if (async_state->completion != nullptr && async_state->completion->epoch < epoch) {
          async_state->completion.reset();
        }
      }

      had_completion = completion != nullptr;
      if (completion == nullptr)
        return false;
      if (async_state->epoch.load(std::memory_order_acquire) != epoch) {
        release_imu_retention();
        return false;
      }

      if (!completion->success || completion->result == nullptr) {
        release_imu_retention();
        PRINT_DEBUG(YELLOW "[INIT]: failed optimizer initialization in %.4f seconds: %s\n" RESET, completion->elapsed_seconds,
                    completion->diagnostic.empty() ? "initializer returned no result" : completion->diagnostic.c_str());
        return false;
      }

      std::string diagnostic;
      if (!completion->result->validate(expected_solve_state_capacity, &diagnostic)) {
        release_imu_retention();
        PRINT_WARNING(YELLOW "[INIT]: rejected optimizer initialization result: %s\n" RESET, diagnostic.c_str());
        return false;
      }
      if (async_state->epoch.load(std::memory_order_acquire) != epoch) {
        release_imu_retention();
        return false;
      }
      if (!commit_optimizer_initialization_result(*completion->result, message, &diagnostic)) {
        release_imu_retention();
        PRINT_WARNING(YELLOW "[INIT]: optimizer initialization commit failed: %s\n" RESET,
                      diagnostic.empty() ? "unspecified commit failure" : diagnostic.c_str());
        return false;
      }
      if (!initializer->commit_result_log(completion->result->init_epoch)) {
        PRINT_WARNING(YELLOW "[INIT]: committed optimizer state, but no matching initialization log was pending for epoch %llu\n" RESET,
                      static_cast<unsigned long long>(completion->result->init_epoch));
      }

      const ov_init::InitializedFrame &latest_frame = completion->result->frames.back();
      startup_time = completion->result->newest_timestamp;

      PRINT_INFO(GREEN "[INIT]: committed optimizer initialization in %.4f seconds (epoch %llu)\n" RESET, completion->elapsed_seconds,
                 static_cast<unsigned long long>(epoch));
      PRINT_INFO(GREEN "[INIT]: orientation = %.4f, %.4f, %.4f, %.4f\n" RESET, latest_frame.q_GtoI(0), latest_frame.q_GtoI(1),
                 latest_frame.q_GtoI(2), latest_frame.q_GtoI(3));
      PRINT_INFO(GREEN "[INIT]: bias gyro = %.4f, %.4f, %.4f\n" RESET, latest_frame.bg(0), latest_frame.bg(1), latest_frame.bg(2));
      PRINT_INFO(GREEN "[INIT]: velocity = %.4f, %.4f, %.4f\n" RESET, latest_frame.v_IinG(0), latest_frame.v_IinG(1),
                 latest_frame.v_IinG(2));
      PRINT_INFO(GREEN "[INIT]: bias accel = %.4f, %.4f, %.4f\n" RESET, latest_frame.ba(0), latest_frame.ba(1), latest_frame.ba(2));
      PRINT_INFO(GREEN "[INIT]: position = %.4f, %.4f, %.4f\n" RESET, latest_frame.p_IinG(0), latest_frame.p_IinG(1),
                 latest_frame.p_IinG(2));
      return true;
    };

    bool had_completion = false;
    if (consume_completion(had_completion))
      return true;
    if (had_completion)
      return false;

    // Never overlap two initializer workers on the stateful FF3D service. A reset invalidates the
    // old epoch immediately, but the replacement worker waits until that stale worker has returned
    // and released running_epoch. Its own FF3D reset then starts the new model session cleanly.
    uint64_t idle_epoch = 0;
    if (!async_state->running_epoch.compare_exchange_strong(idle_epoch, epoch, std::memory_order_acq_rel,
                                                            std::memory_order_acquire)) {
      return false;
    }
    async_state->imu_retention_epoch.store(epoch, std::memory_order_release);

    enqueue_candidate(true);

    const auto init_ptr = initializer;
    std::thread thread([init_ptr, async_state, epoch, expected_solve_state_capacity] {
      const auto init_rT1 = boost::posix_time::microsec_clock::local_time();
      auto result = std::make_shared<ov_init::InitializationResult>();
      std::string diagnostic;
      const bool success =
          init_ptr->initialize_result(epoch, expected_solve_state_capacity, *result, &diagnostic);
      const auto init_rT2 = boost::posix_time::microsec_clock::local_time();

      auto completion = std::make_shared<OptimizerInitializationCompletion>();
      completion->epoch = epoch;
      completion->success = success;
      completion->result = success ? result : nullptr;
      completion->diagnostic = diagnostic;
      completion->elapsed_seconds = (init_rT2 - init_rT1).total_microseconds() * 1e-6;

      bool completion_published = false;
      if (async_state->epoch.load(std::memory_order_acquire) == epoch) {
        std::lock_guard<std::mutex> lock(async_state->completion_mutex);
        if (async_state->epoch.load(std::memory_order_acquire) == epoch) {
          async_state->completion = completion;
          completion_published = true;
        }
      }

      if (!completion_published) {
        uint64_t retained_epoch = epoch;
        async_state->imu_retention_epoch.compare_exchange_strong(retained_epoch, 0, std::memory_order_acq_rel,
                                                                  std::memory_order_acquire);
      }

      uint64_t expected_running_epoch = epoch;
      async_state->running_epoch.compare_exchange_strong(expected_running_epoch, 0, std::memory_order_acq_rel,
                                                          std::memory_order_acquire);
    });

    // The attempt completes before this camera callback returns.
    thread.join();
    had_completion = false;
    return consume_completion(had_completion);
  }
}

cv::Mat VioManager::get_historical_viz_image() {

  // Return if not ready yet
  if (state == nullptr || trackFEATS == nullptr)
    return cv::Mat();

  // Text we will overlay if needed
  std::string overlay = (!is_initialized_vio) ? "init" : "tracking";
  if (did_reset) {
    overlay = "RESET";
  }

  // Get the current active tracks
  cv::Mat img_history;
  if (is_initialized_vio) {
    trackFEATS->display_history(img_history, 255, 255, 0, 255, 255, 255, overlay);
  } else {
    trackFEATS->display_active(img_history, 255, 255, 0, 255, 255, 255, overlay);
  }

  // When reset occurred and tracker has no image yet, create a placeholder
  if (did_reset && img_history.empty()) {
    img_history = cv::Mat(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    std::string text = "RESET";
    int font = cv::FONT_HERSHEY_SIMPLEX;
    double scale = params.viz_font_scale * 1.67;
    int thickness = params.viz_font_thickness + 1;
    int baseline = 0;
    cv::Size textSize = cv::getTextSize(text, font, scale, thickness, &baseline);
    cv::Point textOrg((img_history.cols - textSize.width) / 2, (img_history.rows + textSize.height) / 2);
    cv::putText(img_history, text, textOrg, font, scale, cv::Scalar(0, 0, 255), thickness, cv::LINE_AA);
  }

  // Note: did_reset is NOT cleared here — it persists until the next feed_measurement_camera() call.
  // This allows the 20Hz publish thread to keep showing the RESET overlay during serial mode sleep.

  // Finally return the image
  return img_history;
}

std::vector<Eigen::Vector3d> VioManager::get_good_features_MSCKF() {
  if (!all_points_finite(good_features_MSCKF))
    return {};
  return good_features_MSCKF;
}
