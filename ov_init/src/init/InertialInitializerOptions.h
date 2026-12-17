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

#ifndef OV_INIT_INERTIALINITIALIZEROPTIONS_H
#define OV_INIT_INERTIALINITIALIZEROPTIONS_H

#include <Eigen/Eigen>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <opencv2/opencv.hpp>

#include "cam/CamEqui.h"
#include "cam/CamRadtan.h"
#include "track/TrackBase.h"
#include "utils/colors.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/ff3d_preprocessing.h"
#include "ff3d/RansacGatePolicy.h"

namespace ov_type {
class IMU;
} // namespace ov_type

namespace ov_init {

/**
 * @brief Initialization failure reason enumeration
 */
enum class InitFailureReason {
  NOT_ENOUGH_FEATURES,      ///< Insufficient feature count for optimization
  NOT_ENOUGH_POINTS,        ///< Insufficient FF3D point cloud count
  LINEAR_RANSAC_FAILED,     ///< RANSAC inlier ratio below threshold
  LINEAR_SYSTEM_FAILED,     ///< Linear system solve failed
  HIGH_LINEAR_RESIDUAL,     ///< Linear system residual too high
  NONLINEAR_NOT_CONVERGED,  ///< Nonlinear optimization did not converge
  DATA_LOAD_FAILED,         ///< External data loading failed (e.g., FF3D data)
  OTHER                     ///< Other unspecified failure
};

/**
 * @brief Initialization evaluation metrics structure
 *
 * Contains the results and metrics from initialization for evaluation purposes.
 * Includes attempt statistics, scale estimation, and pose trajectories.
 */
struct InitializationMetrics {
  // === Attempt statistics ===
  int attempt_count = 0;                                  ///< Total number of attempts before success
  double first_attempt_oldest_time = -1.0;                ///< Oldest camera timestamp at first attempt
  double success_oldest_time = -1.0;                      ///< Oldest camera timestamp at success
  std::map<InitFailureReason, int> failure_counts;        ///< Count of each failure reason

  // === Scale estimation ===
  double linear_scale = 1.0;                              ///< Estimated scale factor from linear system
  double pointcloud_norm_scale = 1.0;                     ///< Pointcloud normalization scale
  std::map<double, double> nonlinear_scales;              ///< Optimized scale factors (timestamp -> scale)

  // === Optimization quality ===
  double linear_avg_residual = -1.0;                      ///< Average residual from linear system (before optimization)
  double nonlinear_avg_residual = -1.0;                   ///< Average residual from nonlinear optimization (-1 = not computed)
  int num_points_used = -1;                               ///< Number of points used in optimization (-1 = not computed)
  double ransac_inlier_ratio = -1.0;                      ///< Best point-inlier ratio for the accepted attempt

  // === Trajectory data ===
  std::map<double, std::shared_ptr<ov_type::IMU>> nonlinear_traj;  ///< Nonlinear optimization trajectory
  std::map<double, std::shared_ptr<ov_type::IMU>> ff3d_traj;       ///< External (FF3D) pose trajectory

  /// Reset attempt statistics (called after successful initialization)
  void reset_attempt_stats() {
    attempt_count = 0;
    first_attempt_oldest_time = -1.0;
    success_oldest_time = -1.0;
    failure_counts.clear();
  }

  /// Clear all data (called before new initialization attempt)
  void clear() {
    reset_attempt_stats();
    linear_scale = 1.0;
    pointcloud_norm_scale = 1.0;
    nonlinear_scales.clear();
    linear_avg_residual = -1.0;
    nonlinear_avg_residual = -1.0;
    num_points_used = -1;
    ransac_inlier_ratio = -1.0;
    nonlinear_traj.clear();
    ff3d_traj.clear();
  }

  /// Record a failure with reason
  void record_failure(InitFailureReason reason) {
    failure_counts[reason]++;
  }

  /// Get time span from first attempt to success
  double get_attempt_time_span() const {
    if (first_attempt_oldest_time < 0 || success_oldest_time < 0)
      return -1.0;
    return success_oldest_time - first_attempt_oldest_time;
  }
};

/**
 * @brief Struct which stores all options needed for state estimation.
 *
 * This is broken into a few different parts: estimator and trackers.
 * If you are going to add a parameter here you will need to add it to the parsers.
 * You will also need to add it to the print statement at the bottom of each.
 */
struct InertialInitializerOptions {

  /**
   * @brief This function will load the parameters of the system and print.
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    print_and_load_initializer(parser);
    print_and_load_noise(parser);
    print_and_load_state(parser);
  }

  // INITIALIZATION ============================

  /// Amount of time we will initialize over (seconds)
  double init_window_time = 1.0;

  /// Max disparity we will consider the unit to be stationary
  double init_max_disparity = 1.0;

  /// Number of features we should try to track
  int init_max_features = 50;

  /// With the optimization backend the model-based initializer sees only the raw tracker's features that fall inside
  /// the model camera's image. When true, the raw tracker extracts init_max_features over the share of the raw image
  /// that the model camera covers (at most num_pts), so about init_max_features of them reach the initializer.
  bool init_max_features_in_model_view = false;

  /// Max number of MLE iterations for the initializer
  int init_mle_max_iter = 20;

  /// Max number of MLE threads for the initializer
  int init_mle_max_threads = 20;

  /// Max time for MLE optimization (seconds)
  double init_mle_max_time = 5.0;

  /// Number of poses to use during initialization (YAML key init_num_pose; max should be cam freq * window)
  int init_num_pose = 5;

  /// Minimum degrees we need to rotate before we try to init (sum of norm)
  double init_min_deg = 45.0;

  /// Initial IMU gyroscope bias values for the initializer (will be optimized)
  Eigen::Vector3d init_bias_g = Eigen::Vector3d::Zero();

  /// Initial IMU accelerometer bias values for the initializer (will be optimized)
  Eigen::Vector3d init_bias_a = Eigen::Vector3d::Zero();

  // FF3D INITIALIZATION =======================

  /// Timeout when waiting for FF3D ROS responses (seconds)
  double init_ff3d_wait_timeout = 30.0;

  /// Stateful model warm-up size; when positive it must equal init_num_pose.
  /// Initialization is exactly one warm-up request, never warm-up plus continuation.
  int init_ff3d_stream_warmup_frames = 0;

  /// Number of FF3D 3D samples to draw per frame
  int init_ff3d_points_per_frame = 20;

  /// FF3D target image size for preprocessing (default 518)
  int ff3d_target_size = 518;

  /// FOV scale for fisheye undistortion (< 1.0 zooms in, > 1.0 zooms out)
  double init_ff3d_fisheye_fov_scale = 0.15;

  /// Pinhole model-input crop: width/height of a full-height crop centred on the principal point (0 = full width, centred, zoomed)
  double init_ff3d_pinhole_crop_aspect = 0.0;

  /// Maximum number of RANSAC iterations
  int init_ff3d_ransac_max_iterations = 200;

  /// RANSAC random seed. Negative values draw a fresh seed from std::random_device.
  int init_ff3d_ransac_seed = -1;

  /// RANSAC inlier threshold for the depth-weighted normalized-image algebraic residual
  double init_ff3d_ransac_inlier_threshold = 3.0;

  /// Minimum inlier ratio to accept RANSAC result
  double init_ff3d_ransac_min_inlier_ratio = 0.6;

  /// Points sampled per timestamp in each RANSAC hypothesis (<= 0 uses 3)
  int init_ff3d_ransac_min_sample_size = -1;

  /// Maximum average residual for linear system acceptance (0 = disabled)
  double init_ff3d_max_linear_avg_residual = 0.0;

  /// Weight of the point-cloud scale constraint in the landmark optimization (must be positive).
  double init_ff3d_feature_pc_constraint_weight = 0.5;

  /// Keep configured initialization and stream warm-up populations identical.
  void validate_ff3d_warmup_options() const {
    if (init_ff3d_stream_warmup_frames < 0)
      throw std::invalid_argument("init_ff3d_stream_warmup_frames must be non-negative");
    if (init_ff3d_stream_warmup_frames > 0 &&
        (init_ff3d_stream_warmup_frames < 4 || init_ff3d_stream_warmup_frames != init_num_pose))
      throw std::invalid_argument(
          "stream initialization requires init_num_pose == init_ff3d_stream_warmup_frames >= 4; "
          "extra continuation frames are not allowed (init_num_pose=" + std::to_string(init_num_pose) +
          ", warmup=" + std::to_string(init_ff3d_stream_warmup_frames) + ")");
  }

  /// Check the selected timestamps before resetting or sending anything to the model.
  void validate_ff3d_request_frame_count(size_t frame_count) const {
    validate_ff3d_warmup_options();
    if (init_ff3d_stream_warmup_frames > 0 &&
        frame_count != static_cast<size_t>(init_ff3d_stream_warmup_frames))
      throw std::invalid_argument("stream initialization request must contain exactly " +
                                  std::to_string(init_ff3d_stream_warmup_frames) + " warm-up frames, got " +
                                  std::to_string(frame_count));
  }

  /// Pre-rename FF3D YAML keys as {legacy key, current key}. A config that still sets any of them must fail loudly
  /// instead of silently running with defaults. The legacy name is the current name with the old model token.
  static std::vector<std::pair<std::string, std::string>> legacy_ff3d_config_keys() {
    static const char *const kCurrentKeys[] = {
        "init_ff3d_wait_timeout",           "init_ff3d_points_per_frame",
        "init_ff3d_fisheye_fov_scale",      "init_ff3d_ransac_max_iterations",
        "init_ff3d_ransac_inlier_threshold", "init_ff3d_ransac_min_inlier_ratio",
        "init_ff3d_ransac_min_sample_size", "init_ff3d_max_linear_avg_residual",
        "init_ff3d_stream_warmup_frames",   "init_ff3d_feature_pc_constraint_weight",
        "init_ff3d_ransac_seed",            "init_ff3d_pinhole_crop_aspect",
        "ff3d_target_size"};
    const std::string current_token = "ff3d";
    const std::string legacy_token = "vggt";
    std::vector<std::pair<std::string, std::string>> keys;
    for (const char *current : kCurrentKeys) {
      std::string legacy(current);
      legacy.replace(legacy.find(current_token), current_token.size(), legacy_token);
      keys.emplace_back(legacy, current);
    }
    return keys;
  }

  /// Throws std::invalid_argument naming the replacement key if the config still uses a legacy FF3D key.
  static void reject_legacy_ff3d_config_keys(const ov_core::YamlParser &parser) {
    parser.reject_renamed_keys(legacy_ff3d_config_keys());
  }

  /**
   * @brief This function will load print out all initializer settings loaded.
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_initializer(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    PRINT_DEBUG("INITIALIZATION SETTINGS:\n");
    if (parser != nullptr) {
      try {
        reject_legacy_ff3d_config_keys(*parser);
      } catch (const std::invalid_argument &error) {
        PRINT_ERROR(RED "%s\n" RESET, error.what());
        std::exit(EXIT_FAILURE);
      }
      parser->parse_config("init_window_time", init_window_time);
      parser->parse_config("init_max_disparity", init_max_disparity);
      parser->parse_config("init_max_features", init_max_features);
      parser->parse_config("init_max_features_in_model_view", init_max_features_in_model_view, false);
      parser->parse_config("init_mle_max_iter", init_mle_max_iter);
      parser->parse_config("init_mle_max_threads", init_mle_max_threads);
      parser->parse_config("init_mle_max_time", init_mle_max_time);
      parser->parse_config("init_num_pose", init_num_pose);
      parser->parse_config("init_min_deg", init_min_deg);
      std::vector<double> bias_g = {0, 0, 0};
      std::vector<double> bias_a = {0, 0, 0};
      parser->parse_config("init_bias_g", bias_g);
      parser->parse_config("init_bias_a", bias_a);
      init_bias_g << bias_g.at(0), bias_g.at(1), bias_g.at(2);
      init_bias_a << bias_a.at(0), bias_a.at(1), bias_a.at(2);
      parser->parse_config("init_ff3d_wait_timeout", init_ff3d_wait_timeout);
      parser->parse_config("init_ff3d_stream_warmup_frames", init_ff3d_stream_warmup_frames, false);
      parser->parse_config("init_ff3d_points_per_frame", init_ff3d_points_per_frame);
      parser->parse_config("ff3d_target_size", ff3d_target_size);
      parser->parse_config("init_ff3d_fisheye_fov_scale", init_ff3d_fisheye_fov_scale);
      parser->parse_config("init_ff3d_pinhole_crop_aspect", init_ff3d_pinhole_crop_aspect, false);
      parser->parse_config("init_ff3d_ransac_max_iterations", init_ff3d_ransac_max_iterations);
      parser->parse_config("init_ff3d_ransac_seed", init_ff3d_ransac_seed, false);
      parser->parse_config("init_ff3d_ransac_inlier_threshold", init_ff3d_ransac_inlier_threshold);
      parser->parse_config("init_ff3d_ransac_min_inlier_ratio", init_ff3d_ransac_min_inlier_ratio);
      parser->parse_config("init_ff3d_ransac_min_sample_size", init_ff3d_ransac_min_sample_size);
      parser->parse_config("init_ff3d_max_linear_avg_residual", init_ff3d_max_linear_avg_residual);
      parser->parse_config("init_ff3d_feature_pc_constraint_weight", init_ff3d_feature_pc_constraint_weight, false);
    }
    PRINT_DEBUG("  - init_window_time: %.2f\n", init_window_time);
    PRINT_DEBUG("  - init_max_disparity: %.2f\n", init_max_disparity);
    PRINT_DEBUG("  - init_max_features: %.2f\n", init_max_features);
    PRINT_DEBUG("  - init_max_features_in_model_view: %d\n", init_max_features_in_model_view);
    if (init_max_features < 15) {
      PRINT_ERROR(RED "number of requested feature tracks to init not enough!!\n" RESET);
      PRINT_ERROR(RED "  init_max_features = %d\n" RESET, init_max_features);
      std::exit(EXIT_FAILURE);
    }
    if (!std::isfinite(init_ff3d_feature_pc_constraint_weight) || init_ff3d_feature_pc_constraint_weight <= 0.0) {
      PRINT_ERROR(RED "init_ff3d_feature_pc_constraint_weight must be finite and positive (got %.6f)!\n" RESET,
                  init_ff3d_feature_pc_constraint_weight);
      std::exit(EXIT_FAILURE);
    }
    try {
      validate_ff3d_warmup_options();
    } catch (const std::invalid_argument &error) {
      PRINT_ERROR(RED "%s\n" RESET, error.what());
      std::exit(EXIT_FAILURE);
    }
    if (!ff3d_ransac_min_inlier_ratio_valid(init_ff3d_ransac_min_inlier_ratio)) {
      PRINT_ERROR(RED "invalid FF3D RANSAC gate: init_ff3d_ransac_min_inlier_ratio must be in [0,1] (got %.6f)!\n" RESET,
                  init_ff3d_ransac_min_inlier_ratio);
      std::exit(EXIT_FAILURE);
    }
    PRINT_DEBUG("  - init_mle_max_iter: %d\n", init_mle_max_iter);
    PRINT_DEBUG("  - init_mle_max_threads: %d\n", init_mle_max_threads);
    PRINT_DEBUG("  - init_mle_max_time: %.2f\n", init_mle_max_time);
    PRINT_DEBUG("  - init_num_pose: %d\n", init_num_pose);
    PRINT_DEBUG("  - init_min_deg: %.2f\n", init_min_deg);
    if (init_num_pose < 4) {
      PRINT_ERROR(RED "number of requested frames to init not enough!!\n" RESET);
      PRINT_ERROR(RED "  init_num_pose = %d (4 min)\n" RESET, init_num_pose);
      std::exit(EXIT_FAILURE);
    }
    PRINT_DEBUG("  - init_bias_g: %.2f, %.2f, %.2f\n", init_bias_g(0), init_bias_g(1), init_bias_g(2));
    PRINT_DEBUG("  - init_bias_a: %.2f, %.2f, %.2f\n", init_bias_a(0), init_bias_a(1), init_bias_a(2));
    PRINT_DEBUG("  - init_ff3d_wait_timeout: %.2f\n", init_ff3d_wait_timeout);
    PRINT_DEBUG("  - init_ff3d_stream_warmup_frames: %d\n", init_ff3d_stream_warmup_frames);
    PRINT_DEBUG("  - init_ff3d_points_per_frame: %d\n", init_ff3d_points_per_frame);
    PRINT_DEBUG("  - ff3d_target_size: %d\n", ff3d_target_size);
    PRINT_DEBUG("  - init_ff3d_fisheye_fov_scale: %.2f\n", init_ff3d_fisheye_fov_scale);
    PRINT_DEBUG("  - init_ff3d_pinhole_crop_aspect: %.3f\n", init_ff3d_pinhole_crop_aspect);
    PRINT_DEBUG("  - init_ff3d_ransac_max_iterations: %d\n", init_ff3d_ransac_max_iterations);
    PRINT_DEBUG("  - init_ff3d_ransac_seed: %d\n", init_ff3d_ransac_seed);
    PRINT_DEBUG("  - init_ff3d_ransac_inlier_threshold: %.2f\n", init_ff3d_ransac_inlier_threshold);
    PRINT_DEBUG("  - init_ff3d_ransac_min_inlier_ratio: %.2f\n", init_ff3d_ransac_min_inlier_ratio);
    PRINT_DEBUG("  - init_ff3d_ransac_min_sample_size: %d\n", init_ff3d_ransac_min_sample_size);
    PRINT_DEBUG("  - init_ff3d_max_linear_avg_residual: %.2f\n", init_ff3d_max_linear_avg_residual);
    PRINT_DEBUG("  - init_ff3d_feature_pc_constraint_weight: %.12g\n", init_ff3d_feature_pc_constraint_weight);
  }

  // NOISE / CHI2 ============================

  /// Gyroscope white noise (rad/s/sqrt(hz))
  double sigma_w = 1.6968e-04;

  /// Gyroscope random walk (rad/s^2/sqrt(hz))
  double sigma_wb = 1.9393e-05;

  /// Accelerometer white noise (m/s^2/sqrt(hz))
  double sigma_a = 2.0000e-3;

  /// Accelerometer random walk (m/s^3/sqrt(hz))
  double sigma_ab = 3.0000e-03;

  /// Pixel noise of the initializer reprojection factors (YAML key init_pixel_sigma_px)
  double sigma_pix = 1;

  /**
   * @brief This function will load print out all noise parameters loaded.
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_noise(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    PRINT_DEBUG("NOISE PARAMETERS:\n");
    if (parser != nullptr) {
      parser->parse_external("relative_config_imu", "imu0", "gyroscope_noise_density", sigma_w);
      parser->parse_external("relative_config_imu", "imu0", "gyroscope_random_walk", sigma_wb);
      parser->parse_external("relative_config_imu", "imu0", "accelerometer_noise_density", sigma_a);
      parser->parse_external("relative_config_imu", "imu0", "accelerometer_random_walk", sigma_ab);
      parser->parse_config("init_pixel_sigma_px", sigma_pix);
    }
    PRINT_DEBUG("  - gyroscope_noise_density: %.6f\n", sigma_w);
    PRINT_DEBUG("  - accelerometer_noise_density: %.5f\n", sigma_a);
    PRINT_DEBUG("  - gyroscope_random_walk: %.7f\n", sigma_wb);
    PRINT_DEBUG("  - accelerometer_random_walk: %.6f\n", sigma_ab);
    PRINT_DEBUG("  - sigma_pix: %.2f\n", sigma_pix);
  }

  // STATE DEFAULTS ==========================

  /// Gravity magnitude in the global frame (i.e. should be 9.81 typically)
  double gravity_mag = 9.81;

  /// Number of distinct cameras that we will observe features in
  int num_cameras = 1;

  /// Time offset between camera and IMU (t_imu = t_cam + t_off)
  double calib_camimu_dt = 0.0;

  /// Map between camid and camera intrinsics (fx, fy, cx, cy, d1...d4, cam_w, cam_h)
  std::unordered_map<size_t, std::shared_ptr<ov_core::CamBase>> camera_intrinsics;

  /// Map between camid and camera extrinsics (q_ItoC, p_IinC).
  std::map<size_t, Eigen::VectorXd> camera_extrinsics;

  /// Complete FF3D preprocessing plan for each processed-image camera domain.
  std::map<size_t, ov_core::FF3DPreprocessPlan> ff3d_preprocess_plans;

  /**
   * @brief This function will load and print all state parameters (e.g. sensor extrinsics)
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_state(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    if (parser != nullptr) {
      parser->parse_config("gravity_mag", gravity_mag);
      parser->parse_config("max_cameras", num_cameras); // might be redundant
      for (int i = 0; i < num_cameras; i++) {

        // Time offset (use the first one)
        // TODO: support multiple time offsets between cameras
        if (i == 0) {
          parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "timeshift_cam_imu", calib_camimu_dt, false);
        }

        // Distortion model
        std::string dist_model = "radtan";
        parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "distortion_model", dist_model);

        // Distortion parameters
        std::vector<double> cam_calib1 = {1, 1, 0, 0};
        std::vector<double> cam_calib2 = {0, 0, 0, 0};
        parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "intrinsics", cam_calib1);
        parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "distortion_coeffs", cam_calib2);
        Eigen::VectorXd cam_calib = Eigen::VectorXd::Zero(8);
        cam_calib << cam_calib1.at(0), cam_calib1.at(1), cam_calib1.at(2), cam_calib1.at(3), cam_calib2.at(0), cam_calib2.at(1),
            cam_calib2.at(2), cam_calib2.at(3);
        // FOV / resolution - get original resolution first
        std::vector<int> matrix_wh = {1, 1};
        parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "resolution", matrix_wh);

        PRINT_DEBUG("[CAM%d] Original intrinsics: fx=%.2f, fy=%.2f, cx=%.2f, cy=%.2f, resolution=%dx%d\n",
                   i, cam_calib(0), cam_calib(1), cam_calib(2), cam_calib(3), matrix_wh.at(0), matrix_wh.at(1));
        PRINT_DEBUG("[CAM%d] Original distortion: d1=%.6f, d2=%.6f, d3=%.6f, d4=%.6f\n",
                   i, cam_calib(4), cam_calib(5), cam_calib(6), cam_calib(7));

        // Apply FF3D-style preprocessing (rectify + square pixels) for the model-assisted initializer.
        ov_core::FF3DPreprocessPlan plan = ov_core::makeFF3DPreprocessPlan(
            i, dist_model, cam_calib, cv::Size(matrix_wh.at(0), matrix_wh.at(1)), ff3d_target_size,
            init_ff3d_fisheye_fov_scale, init_ff3d_pinhole_crop_aspect);
        cam_calib = plan.output_calib;
        matrix_wh.at(0) = plan.output_size().width;
        matrix_wh.at(1) = plan.output_size().height;
        ff3d_preprocess_plans[i] = std::move(plan);

        // Extrinsics
        Eigen::Matrix4d T_CtoI = Eigen::Matrix4d::Identity();
        parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "T_imu_cam", T_CtoI);

        // Load these into our state
        Eigen::Matrix<double, 7, 1> cam_eigen;
        cam_eigen.block(0, 0, 4, 1) = ov_core::rot_2_quat(T_CtoI.block(0, 0, 3, 3).transpose());
        cam_eigen.block(4, 0, 3, 1) = -T_CtoI.block(0, 0, 3, 3).transpose() * T_CtoI.block(0, 3, 3, 1);

        // Create intrinsics model
        // The image is undistorted (post-rect), so always use CamRadtan (pinhole). cam_calib was
        // overwritten to post-rect values with zero distortion above. Using CamEqui here would make
        // the init optimizer treat features as fisheye-projected (wrong projection model).
        camera_intrinsics.insert({i, std::make_shared<ov_core::CamRadtan>(matrix_wh.at(0), matrix_wh.at(1))});
        camera_intrinsics.at(i)->set_value(cam_calib);
        camera_extrinsics.insert({i, cam_eigen});
      }
    }
    PRINT_DEBUG("STATE PARAMETERS:\n");
    PRINT_DEBUG("  - gravity_mag: %.4f\n", gravity_mag);
    PRINT_DEBUG("  - gravity: %.3f, %.3f, %.3f\n", 0.0, 0.0, gravity_mag);
    PRINT_DEBUG("  - num_cameras: %d\n", num_cameras);
    if (num_cameras != (int)camera_intrinsics.size() || num_cameras != (int)camera_extrinsics.size()) {
      PRINT_ERROR(RED "camera calib size does not match max cameras...\n" RESET);
      PRINT_ERROR(RED "got %d but expected %d max cameras (camera_intrinsics)\n" RESET, (int)camera_intrinsics.size(), num_cameras);
      PRINT_ERROR(RED "got %d but expected %d max cameras (camera_extrinsics)\n" RESET, (int)camera_extrinsics.size(), num_cameras);
      std::exit(EXIT_FAILURE);
    }
    PRINT_DEBUG("  - calib_camimu_dt: %.4f\n", calib_camimu_dt);
    for (int n = 0; n < num_cameras; n++) {
      std::stringstream ss;
      ss << "cam_" << n << "_fisheye:" << (std::dynamic_pointer_cast<ov_core::CamEqui>(camera_intrinsics.at(n)) != nullptr) << std::endl;
      ss << "cam_" << n << "_wh:" << std::endl << camera_intrinsics.at(n)->w() << " x " << camera_intrinsics.at(n)->h() << std::endl;
      ss << "cam_" << n << "_intrinsic(0:3):" << std::endl
         << camera_intrinsics.at(n)->get_value().block(0, 0, 4, 1).transpose() << std::endl;
      ss << "cam_" << n << "_intrinsic(4:7):" << std::endl
         << camera_intrinsics.at(n)->get_value().block(4, 0, 4, 1).transpose() << std::endl;
      ss << "cam_" << n << "_extrinsic(0:3):" << std::endl << camera_extrinsics.at(n).block(0, 0, 4, 1).transpose() << std::endl;
      ss << "cam_" << n << "_extrinsic(4:6):" << std::endl << camera_extrinsics.at(n).block(4, 0, 3, 1).transpose() << std::endl;
      Eigen::Matrix4d T_CtoI = Eigen::Matrix4d::Identity();
      T_CtoI.block(0, 0, 3, 3) = ov_core::quat_2_Rot(camera_extrinsics.at(n).block(0, 0, 4, 1)).transpose();
      T_CtoI.block(0, 3, 3, 1) = -T_CtoI.block(0, 0, 3, 3) * camera_extrinsics.at(n).block(4, 0, 3, 1);
      ss << "T_C" << n << "toI:" << std::endl << T_CtoI << std::endl << std::endl;
      PRINT_DEBUG(ss.str().c_str());
    }
  }
};

} // namespace ov_init

#endif // OV_INIT_INERTIALINITIALIZEROPTIONS_H
