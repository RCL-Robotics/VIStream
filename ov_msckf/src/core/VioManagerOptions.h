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

#ifndef OV_MSCKF_VIOMANAGEROPTIONS_H
#define OV_MSCKF_VIOMANAGEROPTIONS_H

#include <Eigen/Eigen>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "state/StateOptions.h"
#include "update/StreamDepthScaleTypes.h"
#include "update/UpdaterOptions.h"
#include "utils/NoiseManager.h"


#include "init/InertialInitializerOptions.h"

#include "cam/CamEqui.h"
#include "cam/CamRadtan.h"
#include "track/TrackBase.h"
#include "utils/colors.h"
#include "utils/opencv_yaml_parse.h"
#include "utils/print.h"
#include "utils/quat_ops.h"
#include "utils/ff3d_preprocessing.h"

namespace ov_msckf {

/**
 * @brief Struct which stores all options needed for state estimation.
 *
 * This is broken into a few different parts: estimator, noise, state, and trackers.
 * If you are going to add a parameter here you will need to add it to the parsers.
 * You will also need to add it to the print statement at the bottom of each.
 */
struct VioManagerOptions {

  /**
   * @brief This function will load the non-simulation parameters of the system and print.
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    print_and_load_estimator(parser);
    print_and_load_trackers(parser);
    print_and_load_noise(parser);

    // needs to be called last
    print_and_load_state(parser);
  }

  // ESTIMATOR ===============================

  /// Core state options (e.g. number of cameras, max clone window size)
  StateOptions state_options;

  /// Our state initialization options (e.g. window size, num features, if we should get the calibration)
  ov_init::InertialInitializerOptions init_options;

  /// Max Ceres iterations per optimization update
  int opt_max_iterations = 15;

  /// Max Ceres solve wall-time per optimization update, seconds
  double opt_max_time = 0.08;

  /// Fraction of opt_max_time used when the VINS policy marginalizes the oldest state. VINS-Mono
  /// uses 4/5 so the remaining wall budget is available to build the marginalization prior.
  double opt_marginalize_old_solver_time_ratio = 1.0;

  /// Number of Ceres solver threads per optimization update
  int opt_num_threads = 16;

  /// --- Model observation options. Model factors stay in the live solve and are discarded when the connected
  /// state retires; the persistent marginalization prior holds sensor information only. ---
  /// Pixel noise (std) for the dense Feature-Free reprojection factor
  double opt_scale_sigma_pix = 1.0;
  /// Lower bound of the metric scale block while the scale random walk is active.
  double opt_scale_minimum = 1e-4;
  /// Random walk of the log shared scale between consecutive solves: standard deviation of its change per
  /// square-root second (0 disables). The prior is centred on the scale after the previous solve.
  double opt_scale_random_walk_sigma = 0.0;
  /// Standard deviation of the log shared scale when it is (re)initialized (0 disables). When positive, the scale
  /// random walk becomes the process model of a filter that carries the variance of the log scale from solve to
  /// solve, so the prior is wide after initialization and narrows with every solve that observes the scale.
  double opt_scale_filter_initial_sigma = 0.0;
  /// Standard deviation of the log shared scale that the scale filter credits to one window of model factors.
  double opt_scale_filter_measurement_sigma = 0.03;
  /// Window-shared Sim(3) alignment: one C0-internal correction before the fixed nominal model anchor.
  /// Near-identity rotation information (rad^-2) and metric displacement s*d_delta information (m^-2).
  double opt_pointcloud_sim3_rotation_prior_weight = 820.701588;
  double opt_pointcloud_sim3_translation_prior_weight = 100.0;
  /// Pose Constraint: camera-local two-pose displacement, sharing the geometry scale; no absolute anchor.
  /// Dimensionless multiplier on the information 1 / sigma_model^2; robust delta applies after whitening.
  double opt_model_relative_translation_weight = 1.0;
  /// Per-axis sigma of the model displacement, in raw model units. The residual compares d_vio / s with it.
  double opt_model_relative_translation_sigma_model = 0.03;
  double opt_model_relative_translation_robust_loss_delta = 1.0;
  double opt_model_relative_translation_maximum_interval = 1.0;
  /// Admission baseline in metres, using the frozen initialization metric scale (not the live optimum).
  double opt_model_relative_translation_minimum_displacement_m = 0.05;
  /// Reconstruction-only Pose-derived Depth scale: VIO/model camera-centre path-length
  /// ratio over the last N intervals between consecutive model predictions of one session, with both VIO
  /// centres of an interval read from one optimizer snapshot. It is published for Depth materialization and
  /// never enters the estimator. N = 20 spans about 4 s at the 0.2 s prediction spacing of full-rate
  /// asynchronous inference.
  int opt_pose_depth_scale_window_intervals = 20;
  double opt_pose_depth_scale_minimum_vio_displacement_m = 0.05;
  /// Depth scale state: one log Depth scale per inference frame, estimated in the optimizer from the
  /// camera-local model depth at its landmarks (opt_depth_scale_* keys, see StreamDepthScaleTypes.h). Its factors
  /// enter the main solve.
  DepthScaleOptions opt_depth_scale;
  /// Weight and robust loss for the dense Feature-Free reprojection factors
  double opt_dense_reprojection_weight = 1.0;
  double opt_dense_reprojection_robust_loss_delta = 1.0;
  /// Online camera-IMU time-offset correction in the KLT factors (anchored inverse depth). The correction is
  /// relative to the configured offset, with a zero-mean Gaussian prior and symmetric bounds. Off by default.
  bool opt_time_offset_online_enabled = false;
  double opt_time_offset_prior_sigma = 0.02;
  double opt_time_offset_max_abs = 0.03;
  /// Online raw-camera intrinsics in the KLT factors, with a per-solve Gaussian prior around the configured
  /// values: focal and centre sigma in px, distortion sigma per coefficient. Off by default.
  bool opt_camera_intrinsics_online_enabled = false;
  double opt_camera_intrinsics_prior_sigma_focal = 5.0;
  double opt_camera_intrinsics_prior_sigma_center = 5.0;
  double opt_camera_intrinsics_prior_sigma_distortion = 0.01;
  /// Online camera-IMU extrinsics with a per-solve Gaussian prior around the configured values: rotation sigma
  /// in rad, translation sigma in m. Off by default.
  bool opt_camera_extrinsics_online_enabled = false;
  double opt_camera_extrinsics_prior_sigma_rotation = 0.01;
  double opt_camera_extrinsics_prior_sigma_translation = 0.01;
  /// Weight and robust loss for the shared KLT reprojection factors
  double opt_shared_reprojection_weight = 1.0;
  double opt_shared_reprojection_robust_loss_delta = 1.0;
  /// Max dense point-cloud points per keyframe
  int opt_points_per_keyframe = 100;
  /// Min confidence to keep a sampled point-cloud point
  double opt_point_conf_thresh = 1.2;
  /// Candidate-state frequency for the delayed VINS-Mono Stream keyframe policy
  double opt_stream_candidate_frequency = 10.0;
  /// Maximum model-inference frequency among final retained Stream keyframes
  double opt_stream_inference_frequency = 10.0;
  /// Minimum number of continuous tracks required before applying the parallax test
  int opt_stream_minimum_continuous_tracks = 20;
  /// VINS-Mono keyframe parallax threshold expressed in reference-camera pixels
  double opt_stream_parallax_pixels = 10.0;
  /// Reference focal length used to normalize the VINS-Mono pixel-parallax threshold
  double opt_stream_reference_focal = 460.0;
  /// Transport watchdog, in seconds, of one asynchronous point-cloud request.
  double opt_pc_wait_timeout = 0.5;
  /// Model inference is asynchronous. Maximum optimizer-candidate lag accepted from a result (inclusive, positive).
  int opt_pc_async_inference_max_lag_frames = 4;
  /// Maximum source-to-consumer sensor-time lag accepted from an asynchronous point-cloud result.
  double opt_pc_async_inference_max_lag_seconds = 1.0;
  /// Wall-time budget for draining one active GPU request and acknowledging a remote session reset.
  double opt_pc_async_reset_timeout = 10.0;

  /// Validate the delayed VINS-Mono Stream candidate and keyframe policy.
  bool valid_stream_keyframe_options() const {
    return std::isfinite(opt_stream_candidate_frequency) && opt_stream_candidate_frequency > 0.0 &&
           std::isfinite(opt_stream_inference_frequency) && opt_stream_inference_frequency > 0.0 &&
           opt_stream_inference_frequency <= opt_stream_candidate_frequency &&
           opt_stream_minimum_continuous_tracks > 0 && std::isfinite(opt_stream_parallax_pixels) &&
           opt_stream_parallax_pixels > 0.0 && std::isfinite(opt_stream_reference_focal) && opt_stream_reference_focal > 0.0;
  }

  /// Validate the optimization solver execution options.
  void validate_optimizer_solver_options() const {
    if (opt_max_iterations < 1)
      throw std::invalid_argument("opt_max_iterations must be at least 1");
    if (!std::isfinite(opt_max_time) || opt_max_time <= 0.0)
      throw std::invalid_argument("opt_max_time must be finite and positive");
    if (!std::isfinite(opt_marginalize_old_solver_time_ratio) || opt_marginalize_old_solver_time_ratio <= 0.0 ||
        opt_marginalize_old_solver_time_ratio > 1.0) {
      throw std::invalid_argument("opt_marginalize_old_solver_time_ratio must be in (0,1]");
    }
    if (opt_num_threads < 1)
      throw std::invalid_argument("opt_num_threads must be at least 1");
    if (!std::isfinite(opt_pointcloud_sim3_rotation_prior_weight) || opt_pointcloud_sim3_rotation_prior_weight <= 0.0 ||
        !std::isfinite(opt_pointcloud_sim3_translation_prior_weight) || opt_pointcloud_sim3_translation_prior_weight <= 0.0)
      throw std::invalid_argument("point-cloud Sim(3) prior weights must be finite and positive");
    if (!std::isfinite(opt_scale_random_walk_sigma) || opt_scale_random_walk_sigma < 0.0)
      throw std::invalid_argument("opt_scale_random_walk_sigma must be finite and non-negative");
    if (opt_scale_random_walk_sigma > 0.0 && (!std::isfinite(opt_scale_minimum) || opt_scale_minimum <= 0.0))
      throw std::invalid_argument("the scale random walk requires a positive opt_scale_minimum");
    if (!std::isfinite(opt_scale_filter_initial_sigma) || opt_scale_filter_initial_sigma < 0.0)
      throw std::invalid_argument("opt_scale_filter_initial_sigma must be finite and non-negative");
    if (opt_scale_filter_initial_sigma > 0.0 && opt_scale_random_walk_sigma <= 0.0)
      throw std::invalid_argument("the scale filter requires the scale random walk as its process model");
    if (!std::isfinite(opt_scale_filter_measurement_sigma) || opt_scale_filter_measurement_sigma <= 0.0)
      throw std::invalid_argument("opt_scale_filter_measurement_sigma must be finite and positive");
  }

  void validate_model_relative_translation_options() const {
    if (!std::isfinite(opt_model_relative_translation_weight) || opt_model_relative_translation_weight <= 0.0 ||
        !std::isfinite(opt_model_relative_translation_robust_loss_delta) || opt_model_relative_translation_robust_loss_delta < 0.0 ||
        !std::isfinite(opt_model_relative_translation_maximum_interval) || opt_model_relative_translation_maximum_interval <= 0.0 ||
        !std::isfinite(opt_model_relative_translation_minimum_displacement_m) || opt_model_relative_translation_minimum_displacement_m < 0.0)
      throw std::invalid_argument("invalid model relative translation weight, robust loss, interval, or displacement threshold");
    if (!std::isfinite(opt_model_relative_translation_sigma_model) || opt_model_relative_translation_sigma_model <= 0.0)
      throw std::invalid_argument("opt_model_relative_translation_sigma_model must be finite and positive");
  }

  void validate_pose_depth_scale_options() const {
    if (opt_pose_depth_scale_window_intervals < 1 || !std::isfinite(opt_pose_depth_scale_minimum_vio_displacement_m) ||
        opt_pose_depth_scale_minimum_vio_displacement_m <= 0.0)
      throw std::invalid_argument("Pose-derived Depth scale needs a positive window and a positive minimum VIO displacement");
  }

  /// Validate the online camera calibration priors of the optimizer (time offset, intrinsics, extrinsics).
  void validate_online_calibration_options() const {
    if (opt_time_offset_online_enabled &&
        (!std::isfinite(opt_time_offset_prior_sigma) || opt_time_offset_prior_sigma <= 0.0 ||
         !std::isfinite(opt_time_offset_max_abs) || opt_time_offset_max_abs <= 0.0))
      throw std::invalid_argument("opt_time_offset_prior_sigma and opt_time_offset_max_abs must be finite and positive");
    if (opt_camera_intrinsics_online_enabled &&
        (!std::isfinite(opt_camera_intrinsics_prior_sigma_focal) || opt_camera_intrinsics_prior_sigma_focal <= 0.0 ||
         !std::isfinite(opt_camera_intrinsics_prior_sigma_center) || opt_camera_intrinsics_prior_sigma_center <= 0.0 ||
         !std::isfinite(opt_camera_intrinsics_prior_sigma_distortion) || opt_camera_intrinsics_prior_sigma_distortion <= 0.0))
      throw std::invalid_argument("opt_camera_intrinsics_prior_sigma_* must be finite and positive");
    if (opt_camera_extrinsics_online_enabled &&
        (!std::isfinite(opt_camera_extrinsics_prior_sigma_rotation) || opt_camera_extrinsics_prior_sigma_rotation <= 0.0 ||
         !std::isfinite(opt_camera_extrinsics_prior_sigma_translation) || opt_camera_extrinsics_prior_sigma_translation <= 0.0))
      throw std::invalid_argument("opt_camera_extrinsics_prior_sigma_* must be finite and positive");
  }

  /// Validate the Depth scale state.
  void validate_depth_scale_options() const {
    std::string diagnostic;
    if (!opt_depth_scale.valid(&diagnostic))
      throw std::invalid_argument(diagnostic);
  }

  /// Validate the asynchronous point-cloud inference freshness limits and reset timeout.
  void validate_async_inference_options() const {
    if (opt_pc_async_inference_max_lag_frames < 1)
      throw std::invalid_argument("opt_pc_async_inference_max_lag_frames must be positive");
    if (!std::isfinite(opt_pc_async_inference_max_lag_seconds) || opt_pc_async_inference_max_lag_seconds <= 0.0)
      throw std::invalid_argument("opt_pc_async_inference_max_lag_seconds must be finite and positive");
    if (!std::isfinite(opt_pc_async_reset_timeout) || opt_pc_async_reset_timeout <= 0.0)
      throw std::invalid_argument("opt_pc_async_reset_timeout must be finite and positive");
  }

  /// Validate the front end, which tracks every admitted frame but publishes observations only on optimizer
  /// candidate frames.
  void validate_candidate_only_publication_options() const {
    if (state_options.num_cameras != 1)
      throw std::invalid_argument("candidate-only front-end publication requires one camera");
    if (num_pts < 1 || min_px_dist < 1)
      throw std::invalid_argument("candidate-only front-end publication requires positive num_pts and min_px_dist");
  }

  /// Pre-rename estimator YAML keys as {legacy key, current key}; a config that still sets one must fail loudly.
  static std::vector<std::pair<std::string, std::string>> legacy_estimator_config_keys() {
    return {{"opt_sc_reprojection_weight", "opt_shared_reprojection_weight"},
            {"opt_sc_reprojection_robust_loss_delta", "opt_shared_reprojection_robust_loss_delta"}};
  }

  /// Throws std::invalid_argument naming the replacement key if the config still uses a legacy estimator key.
  static void reject_legacy_estimator_config_keys(const ov_core::YamlParser &parser) {
    parser.reject_renamed_keys(legacy_estimator_config_keys());
  }

  /**
   * @brief This function will load print out all estimator settings loaded.
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_estimator(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    PRINT_DEBUG("ESTIMATOR PARAMETERS:\n");
    if (parser != nullptr) {
      try {
        reject_legacy_estimator_config_keys(*parser);
      } catch (const std::invalid_argument &error) {
        PRINT_ERROR(RED "%s\n" RESET, error.what());
        std::exit(EXIT_FAILURE);
      }
    }
    state_options.print(parser);
    init_options.print_and_load(parser);
    if (parser != nullptr) {
      parser->parse_config("opt_max_iterations", opt_max_iterations, false);
      parser->parse_config("opt_max_time", opt_max_time, false);
      parser->parse_config("opt_marginalize_old_solver_time_ratio", opt_marginalize_old_solver_time_ratio, false);
      parser->parse_config("opt_num_threads", opt_num_threads, false);
      parser->parse_config("opt_scale_sigma_pix", opt_scale_sigma_pix, false);
      parser->parse_config("opt_scale_minimum", opt_scale_minimum, false);
      parser->parse_config("opt_scale_random_walk_sigma", opt_scale_random_walk_sigma, false);
      parser->parse_config("opt_scale_filter_initial_sigma", opt_scale_filter_initial_sigma, false);
      parser->parse_config("opt_scale_filter_measurement_sigma", opt_scale_filter_measurement_sigma, false);
      parser->parse_config("opt_pointcloud_sim3_rotation_prior_weight",
                           opt_pointcloud_sim3_rotation_prior_weight, false);
      parser->parse_config("opt_pointcloud_sim3_translation_prior_weight",
                           opt_pointcloud_sim3_translation_prior_weight, false);
      parser->parse_config("opt_dense_reprojection_weight", opt_dense_reprojection_weight, false);
      parser->parse_config("opt_time_offset_online_enabled", opt_time_offset_online_enabled, false);
      parser->parse_config("opt_time_offset_prior_sigma", opt_time_offset_prior_sigma, false);
      parser->parse_config("opt_time_offset_max_abs", opt_time_offset_max_abs, false);
      parser->parse_config("opt_camera_intrinsics_online_enabled", opt_camera_intrinsics_online_enabled, false);
      parser->parse_config("opt_camera_intrinsics_prior_sigma_focal", opt_camera_intrinsics_prior_sigma_focal, false);
      parser->parse_config("opt_camera_intrinsics_prior_sigma_center", opt_camera_intrinsics_prior_sigma_center, false);
      parser->parse_config("opt_camera_intrinsics_prior_sigma_distortion", opt_camera_intrinsics_prior_sigma_distortion, false);
      parser->parse_config("opt_camera_extrinsics_online_enabled", opt_camera_extrinsics_online_enabled, false);
      parser->parse_config("opt_camera_extrinsics_prior_sigma_rotation", opt_camera_extrinsics_prior_sigma_rotation, false);
      parser->parse_config("opt_camera_extrinsics_prior_sigma_translation", opt_camera_extrinsics_prior_sigma_translation, false);
      parser->parse_config("opt_dense_reprojection_robust_loss_delta", opt_dense_reprojection_robust_loss_delta, false);
      parser->parse_config("opt_shared_reprojection_weight", opt_shared_reprojection_weight, false);
      parser->parse_config("opt_shared_reprojection_robust_loss_delta", opt_shared_reprojection_robust_loss_delta, false);
      parser->parse_config("opt_points_per_keyframe", opt_points_per_keyframe, false);
      parser->parse_config("opt_point_conf_thresh", opt_point_conf_thresh, false);
      parser->parse_config("opt_stream_candidate_frequency", opt_stream_candidate_frequency, false);
      parser->parse_config("opt_stream_inference_frequency", opt_stream_inference_frequency, false);
      parser->parse_config("opt_stream_minimum_continuous_tracks", opt_stream_minimum_continuous_tracks, false);
      parser->parse_config("opt_stream_parallax_pixels", opt_stream_parallax_pixels, false);
      parser->parse_config("opt_stream_reference_focal", opt_stream_reference_focal, false);
      parser->parse_config("opt_pc_wait_timeout", opt_pc_wait_timeout, false);
      parser->parse_config("opt_model_relative_translation_weight", opt_model_relative_translation_weight, false);
      parser->parse_config("opt_model_relative_translation_sigma_model", opt_model_relative_translation_sigma_model, false);
      parser->parse_config("opt_model_relative_translation_robust_loss_delta", opt_model_relative_translation_robust_loss_delta, false);
      parser->parse_config("opt_model_relative_translation_maximum_interval", opt_model_relative_translation_maximum_interval, false);
      parser->parse_config("opt_model_relative_translation_minimum_displacement_m", opt_model_relative_translation_minimum_displacement_m, false);
      parser->parse_config("opt_pose_depth_scale_window_intervals", opt_pose_depth_scale_window_intervals, false);
      parser->parse_config("opt_pose_depth_scale_minimum_vio_displacement_m", opt_pose_depth_scale_minimum_vio_displacement_m,
                           false);
      parser->parse_config("opt_depth_scale_weight", opt_depth_scale.weight, false);
      parser->parse_config("opt_depth_scale_robust_loss_delta", opt_depth_scale.robust_loss_delta, false);
      parser->parse_config("opt_depth_scale_smoothness_weight", opt_depth_scale.smoothness_weight, false);
      parser->parse_config("opt_depth_scale_min_observations", opt_depth_scale.min_observations, false);
      parser->parse_config("opt_depth_scale_min_parallax_deg", opt_depth_scale.min_parallax_deg, false);
      parser->parse_config("opt_depth_scale_max_reprojection_px", opt_depth_scale.max_reprojection_px, false);
      parser->parse_config("opt_depth_scale_depth_min_m", opt_depth_scale.depth_min_m, false);
      parser->parse_config("opt_depth_scale_depth_max_m", opt_depth_scale.depth_max_m, false);
      parser->parse_config("opt_depth_scale_edge_max_ratio", opt_depth_scale.edge_max_ratio, false);
      parser->parse_config("opt_depth_scale_min_confidence_rank", opt_depth_scale.min_confidence_rank, false);
      parser->parse_config("opt_depth_scale_min_landmarks", opt_depth_scale.min_landmarks, false);
      parser->parse_config("opt_depth_scale_link_sigma", opt_depth_scale.link_sigma, false);
      parser->parse_config("opt_depth_scale_link_offset", opt_depth_scale.link_offset, false);
      parser->parse_config("opt_pc_async_inference_max_lag_frames", opt_pc_async_inference_max_lag_frames, false);
      parser->parse_config("opt_pc_async_inference_max_lag_seconds", opt_pc_async_inference_max_lag_seconds, false);
      parser->parse_config("opt_pc_async_reset_timeout", opt_pc_async_reset_timeout, false);
      // FF3D preprocessing parameters are loaded once by init_options.
    }
    validate_optimizer_solver_options();
    validate_model_relative_translation_options();
    validate_pose_depth_scale_options();
    validate_online_calibration_options();
    validate_async_inference_options();
    if (!valid_stream_keyframe_options())
      throw std::invalid_argument("Optimization Stream keyframe options must be finite and positive");
    {
      PRINT_DEBUG("  - opt_max_iterations: %d\n", opt_max_iterations);
      PRINT_DEBUG("  - opt_max_time: %.3f\n", opt_max_time);
      PRINT_DEBUG("  - opt_marginalize_old_solver_time_ratio: %.3f\n", opt_marginalize_old_solver_time_ratio);
      PRINT_DEBUG("  - opt_num_threads: %d\n", opt_num_threads);
      PRINT_DEBUG("  - opt_depth_scale: weight %.2f, Cauchy %.3f, smoothness %.2f, min landmarks %d\n",
                  opt_depth_scale.weight, opt_depth_scale.robust_loss_delta,
                  opt_depth_scale.smoothness_weight, opt_depth_scale.min_landmarks);
      PRINT_DEBUG("  - opt_scale_dynamics: minimum %.6g, random walk sigma %.4f per sqrt(s), filter initial sigma %.4f, "
                  "filter measurement sigma %.4f, Depth scale link sigma %.4f, offset %.4f\n",
                  opt_scale_minimum, opt_scale_random_walk_sigma, opt_scale_filter_initial_sigma,
                  opt_scale_filter_measurement_sigma, opt_depth_scale.link_sigma, opt_depth_scale.link_offset);
      PRINT_DEBUG("  - opt_pointcloud_sim3: prior %.2f/%.2f\n", opt_pointcloud_sim3_rotation_prior_weight,
                  opt_pointcloud_sim3_translation_prior_weight);
      PRINT_DEBUG("  - opt_dense_reprojection: weight %.3f, Cauchy %.3f\n", opt_dense_reprojection_weight,
                  opt_dense_reprojection_robust_loss_delta);
      PRINT_DEBUG("  - opt_time_offset_online: enabled %d, prior sigma %.4f s, bound %.4f s\n", opt_time_offset_online_enabled,
                  opt_time_offset_prior_sigma, opt_time_offset_max_abs);
      PRINT_DEBUG("  - opt_camera_intrinsics_online: enabled %d, prior sigma focal %.2f px, centre %.2f px, distortion %.4f\n",
                  opt_camera_intrinsics_online_enabled, opt_camera_intrinsics_prior_sigma_focal,
                  opt_camera_intrinsics_prior_sigma_center, opt_camera_intrinsics_prior_sigma_distortion);
      PRINT_DEBUG("  - opt_camera_extrinsics_online: enabled %d, prior sigma rotation %.4f rad, translation %.4f m\n",
                  opt_camera_extrinsics_online_enabled, opt_camera_extrinsics_prior_sigma_rotation,
                  opt_camera_extrinsics_prior_sigma_translation);
      PRINT_DEBUG("  - opt_shared_reprojection: weight %.3f, Cauchy %.3f\n", opt_shared_reprojection_weight,
                  opt_shared_reprojection_robust_loss_delta);
      PRINT_DEBUG("  - opt_points_per_keyframe: %d (conf>%.2f), pc_timeout %.2f\n", opt_points_per_keyframe,
                  opt_point_conf_thresh, opt_pc_wait_timeout);
      PRINT_DEBUG("  - opt_pc_async_inference: max lag %d optimizer frames / %.3f s, reset timeout %.3f s\n",
                  opt_pc_async_inference_max_lag_frames, opt_pc_async_inference_max_lag_seconds, opt_pc_async_reset_timeout);
      PRINT_DEBUG("  - opt_stream_keyframes: candidates %.1f Hz, inference <= %.1f Hz, tracks %d, parallax %.1f px @ focal %.1f\n",
                  opt_stream_candidate_frequency, opt_stream_inference_frequency, opt_stream_minimum_continuous_tracks,
                  opt_stream_parallax_pixels, opt_stream_reference_focal);
    }
  }

  // NOISE / CHI2 ============================

  /// Continuous-time IMU noise (gyroscope and accelerometer)
  NoiseManager imu_noises;

  /// Pixel noise of the KLT reprojection factors (YAML key opt_klt_sigma_px)
  UpdaterOptions msckf_options;

  /**
   * @brief This function will load print out all noise parameters loaded.
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_noise(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    PRINT_DEBUG("NOISE PARAMETERS:\n");
    if (parser != nullptr) {
      parser->parse_external("relative_config_imu", "imu0", "gyroscope_noise_density", imu_noises.sigma_w);
      parser->parse_external("relative_config_imu", "imu0", "gyroscope_random_walk", imu_noises.sigma_wb);
      parser->parse_external("relative_config_imu", "imu0", "accelerometer_noise_density", imu_noises.sigma_a);
      parser->parse_external("relative_config_imu", "imu0", "accelerometer_random_walk", imu_noises.sigma_ab);
    }
    imu_noises.print();
    if (parser != nullptr) {
      parser->parse_config("opt_klt_sigma_px", msckf_options.sigma_pix);
    }
    PRINT_DEBUG("  KLT reprojection:\n");
    msckf_options.print();
  }

  // STATE DEFAULTS ==========================

  /// Gravity magnitude in the global frame (i.e. should be 9.81 typically)
  double gravity_mag = 9.81;

  /// Time offset between camera and IMU.
  double calib_camimu_dt = 0.0;

  /// Map between camid and camera intrinsics (fx, fy, cx, cy, d1...d4, cam_w, cam_h)
  std::unordered_map<size_t, std::shared_ptr<ov_core::CamBase>> camera_intrinsics;

  /// Map between camid and camera extrinsics (q_ItoC, p_IinC).
  std::map<size_t, Eigen::VectorXd> camera_extrinsics;

  /// FF3D-specific camera intrinsics (after undistortion and downsampling, distortion=0)
  std::unordered_map<size_t, std::shared_ptr<ov_core::CamBase>> ff3d_camera_intrinsics;

  /**
   * @brief This function will load and print all state parameters (e.g. sensor extrinsics)
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_state(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    if (parser != nullptr) {
      parser->parse_config("gravity_mag", gravity_mag);
      for (int i = 0; i < state_options.num_cameras; i++) {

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

        // Reuse the processed camera and plan built by init_options. The primary tracker still uses the raw camera below.
        if (init_options.ff3d_preprocess_plans.count(i) == 0 || init_options.camera_intrinsics.count(i) == 0) {
          throw std::runtime_error("initializer did not build the requested FF3D preprocessing camera domain");
        }
        ff3d_camera_intrinsics[i] = init_options.camera_intrinsics.at(i);

        // Extrinsics
        Eigen::Matrix4d T_CtoI = Eigen::Matrix4d::Identity();
        parser->parse_external("relative_config_imucam", "cam" + std::to_string(i), "T_imu_cam", T_CtoI);

        // Load these into our state
        Eigen::Matrix<double, 7, 1> cam_eigen;
        cam_eigen.block(0, 0, 4, 1) = ov_core::rot_2_quat(T_CtoI.block(0, 0, 3, 3).transpose());
        cam_eigen.block(4, 0, 3, 1) = -T_CtoI.block(0, 0, 3, 3).transpose() * T_CtoI.block(0, 3, 3, 1);

        // Create tracking camera intrinsics using ORIGINAL intrinsics (with distortion)
        // Tracking uses the original distorted images, so use the original camera model
        if (dist_model == "equidistant") {
          camera_intrinsics.insert({i, std::make_shared<ov_core::CamEqui>(matrix_wh.at(0), matrix_wh.at(1))});
          camera_intrinsics.at(i)->set_value(cam_calib);
        } else {
          camera_intrinsics.insert({i, std::make_shared<ov_core::CamRadtan>(matrix_wh.at(0), matrix_wh.at(1))});
          camera_intrinsics.at(i)->set_value(cam_calib);
        }
        camera_extrinsics.insert({i, cam_eigen});
      }
    }
    PRINT_DEBUG("STATE PARAMETERS:\n");
    PRINT_DEBUG("  - gravity_mag: %.4f\n", gravity_mag);
    PRINT_DEBUG("  - gravity: %.3f, %.3f, %.3f\n", 0.0, 0.0, gravity_mag);
    if (state_options.num_cameras != (int)camera_intrinsics.size() || state_options.num_cameras != (int)camera_extrinsics.size()) {
      PRINT_ERROR(RED "camera calib size does not match max cameras...\n" RESET);
      PRINT_ERROR(RED "got %d but expected %d max cameras (camera_intrinsics)\n" RESET, (int)camera_intrinsics.size(),
                  state_options.num_cameras);
      PRINT_ERROR(RED "got %d but expected %d max cameras (camera_extrinsics)\n" RESET, (int)camera_extrinsics.size(),
                  state_options.num_cameras);
      std::exit(EXIT_FAILURE);
    }
    PRINT_DEBUG("  - calib_camimu_dt: %.4f\n", calib_camimu_dt);
    PRINT_DEBUG("CAMERA PARAMETERS:\n");
    for (int n = 0; n < state_options.num_cameras; n++) {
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

  // TRACKERS ===============================

  /// Threads our front-end should try to use (opencv uses this also)
  int num_opencv_threads = 4;

  /// The number of points we should extract and track in *each* image frame. This highly effects the computation required for tracking.
  int num_pts = 150;

  /// Fast extraction threshold
  int fast_threshold = 20;

  /// Number of grids we should split column-wise to do feature extraction in
  int grid_x = 5;

  /// Number of grids we should split row-wise to do feature extraction in
  int grid_y = 5;

  /// Will check after doing KLT track and remove any features closer than this
  int min_px_dist = 10;

  /// Frequency we want to track images at (higher freq ones will be dropped)
  double track_frequency = 20.0;

  /// Overlay text font scale (small mode auto ×0.67)
  double viz_font_scale = 1.2;

  /// Overlay text font thickness
  int viz_font_thickness = 2;

  /// rviz published image scale factor
  double viz_image_scale = 1.5;


  /**
   * @brief This function will load print out all parameters related to visual tracking
   * This allows for visual checking that everything was loaded properly from ROS/CMD parsers.
   *
   * @param parser If not null, this parser will be used to load our parameters
   */
  void print_and_load_trackers(const std::shared_ptr<ov_core::YamlParser> &parser = nullptr) {
    if (parser != nullptr) {
      parser->parse_config("num_opencv_threads", num_opencv_threads);
      parser->parse_config("num_pts", num_pts);
      parser->parse_config("fast_threshold", fast_threshold);
      parser->parse_config("grid_x", grid_x);
      parser->parse_config("grid_y", grid_y);
      parser->parse_config("min_px_dist", min_px_dist);
      parser->parse_config("track_frequency", track_frequency);
      parser->parse_config("viz_font_scale", viz_font_scale);
      parser->parse_config("viz_font_thickness", viz_font_thickness);
      parser->parse_config("viz_image_scale", viz_image_scale);
    }
    PRINT_DEBUG("FEATURE TRACKING PARAMETERS:\n");
    PRINT_DEBUG("  - num opencv threads: %d\n", num_opencv_threads);
    PRINT_DEBUG("  - num_pts: %d\n", num_pts);
    PRINT_DEBUG("  - fast threshold: %d\n", fast_threshold);
    PRINT_DEBUG("  - grid X by Y: %d by %d\n", grid_x, grid_y);
    PRINT_DEBUG("  - min px dist: %d\n", min_px_dist);
    PRINT_DEBUG("  - track frequency: %.1f\n", track_frequency);
    PRINT_DEBUG("  - viz_font_scale: %.2f\n", viz_font_scale);
    PRINT_DEBUG("  - viz_font_thickness: %d\n", viz_font_thickness);
    PRINT_DEBUG("  - viz_image_scale: %.2f\n", viz_image_scale);
  }
};

} // namespace ov_msckf

#endif // OV_MSCKF_VIOMANAGEROPTIONS_H
