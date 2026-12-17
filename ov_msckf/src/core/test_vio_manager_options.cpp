#include "core/VioManagerOptions.h"

#include <gtest/gtest.h>

#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace ov_msckf {
namespace {

std::shared_ptr<ov_core::YamlParser> write_config(const std::string &name, const std::string &body) {
  const std::string path = testing::TempDir() + name;
  std::ofstream file(path);
  file << "%YAML:1.0\n" << body;
  file.close();
  return std::make_shared<ov_core::YamlParser>(path);
}

TEST(VioManagerOptions, LegacySharedReprojectionKeysAreRejectedWithRenameHint) {
  const auto keys = VioManagerOptions::legacy_estimator_config_keys();
  ASSERT_EQ(keys.size(), 2u);
  for (const auto &key : keys) {
    EXPECT_EQ(key.second.rfind("opt_shared_reprojection_", 0), 0u) << key.second;
    const auto parser = write_config("legacy_" + key.second + ".yaml", key.first + ": 1.0\n");
    try {
      VioManagerOptions::reject_legacy_estimator_config_keys(*parser);
      ADD_FAILURE() << "legacy key " << key.first << " was accepted";
    } catch (const std::invalid_argument &error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("Legacy config key '" + key.first + "' was renamed to '" + key.second + "'"),
                std::string::npos)
          << message;
    }
  }
}

TEST(VioManagerOptionsDeathTest, LegacySharedReprojectionKeyStopsEstimatorLoad) {
  const auto parser =
      write_config("legacy_shared_weight.yaml", VioManagerOptions::legacy_estimator_config_keys().front().first + ": 2.0\n");
  VioManagerOptions options;
  EXPECT_EXIT(options.print_and_load_estimator(parser), testing::ExitedWithCode(EXIT_FAILURE), "");
}

TEST(VioManagerOptions, SharedReprojectionKeysLoad) {
  std::ofstream imu(testing::TempDir() + "shared_keys_imu.yaml");
  imu << "%YAML:1.0\nimu0:\n  gyroscope_noise_density: 0.001\n  gyroscope_random_walk: 0.0001\n"
         "  accelerometer_noise_density: 0.01\n  accelerometer_random_walk: 0.001\n";
  imu.close();
  const auto parser = write_config("current_shared_keys.yaml", "relative_config_imu: shared_keys_imu.yaml\n"
                                                               "max_cameras: 0\n"
                                                               "opt_shared_reprojection_weight: 2.5\n"
                                                               "opt_shared_reprojection_robust_loss_delta: 0.75\n");
  EXPECT_NO_THROW(VioManagerOptions::reject_legacy_estimator_config_keys(*parser));

  VioManagerOptions options;
  options.print_and_load_estimator(parser);
  EXPECT_DOUBLE_EQ(options.opt_shared_reprojection_weight, 2.5);
  EXPECT_DOUBLE_EQ(options.opt_shared_reprojection_robust_loss_delta, 0.75);
}

TEST(VioManagerOptions, OptimizerThreadCountDefaultsToSixteen) {
  const VioManagerOptions options;

  EXPECT_EQ(options.opt_num_threads, 16);
  EXPECT_DOUBLE_EQ(options.opt_marginalize_old_solver_time_ratio, 1.0);
  EXPECT_NO_THROW(options.validate_optimizer_solver_options());
}

TEST(VioManagerOptions, OptimizerSolveBudgetMustBeFiniteAndPositive) {
  VioManagerOptions options;

  options.opt_max_iterations = 0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_max_iterations = 8;

  options.opt_max_time = 0.0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_max_time = std::numeric_limits<double>::infinity();
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_max_time = 0.04;

  options.opt_marginalize_old_solver_time_ratio = 0.0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_marginalize_old_solver_time_ratio = 1.01;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_marginalize_old_solver_time_ratio = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_marginalize_old_solver_time_ratio = 0.8;
  EXPECT_NO_THROW(options.validate_optimizer_solver_options());
}

TEST(VioManagerOptions, CandidateOnlyPublicationRequiresMonocularKltOptimizer) {
  VioManagerOptions options;
  options.state_options.num_cameras = 1;
  options.num_pts = 150;
  options.min_px_dist = 30;
  EXPECT_NO_THROW(options.validate_candidate_only_publication_options());

  options.state_options.num_cameras = 2;
  EXPECT_THROW(options.validate_candidate_only_publication_options(), std::invalid_argument);
  options.state_options.num_cameras = 1;
  options.num_pts = 0;
  EXPECT_THROW(options.validate_candidate_only_publication_options(), std::invalid_argument);
}

TEST(VioManagerOptions, AsyncInferenceHasBoundedFreshnessDefaults) {
  VioManagerOptions options;

  EXPECT_EQ(options.opt_pc_async_inference_max_lag_frames, 4);
  EXPECT_DOUBLE_EQ(options.opt_pc_async_inference_max_lag_seconds, 1.0);
  EXPECT_DOUBLE_EQ(options.opt_pc_async_reset_timeout, 10.0);
  EXPECT_NO_THROW(options.validate_async_inference_options());
}

TEST(VioManagerOptions, AsyncInferenceFreshnessLimitsMustBeFiniteAndPositive) {
  VioManagerOptions options;
  EXPECT_NO_THROW(options.validate_async_inference_options());

  options.opt_pc_async_inference_max_lag_frames = 0;
  EXPECT_THROW(options.validate_async_inference_options(), std::invalid_argument);
  options.opt_pc_async_inference_max_lag_frames = 4;

  for (double invalid : {0.0, -0.1, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
    options.opt_pc_async_inference_max_lag_seconds = invalid;
    EXPECT_THROW(options.validate_async_inference_options(), std::invalid_argument);
  }
  options.opt_pc_async_inference_max_lag_seconds = 0.5;

  options.opt_pc_async_reset_timeout = 0.0;
  EXPECT_THROW(options.validate_async_inference_options(), std::invalid_argument);
  options.opt_pc_async_reset_timeout = std::numeric_limits<double>::infinity();
  EXPECT_THROW(options.validate_async_inference_options(), std::invalid_argument);
  options.opt_pc_async_reset_timeout = 10.0;
  EXPECT_NO_THROW(options.validate_async_inference_options());
}

TEST(VioManagerOptions, ScaleDynamicsDefaultOffAndRequireAPositiveScale) {
  VioManagerOptions options;
  EXPECT_DOUBLE_EQ(options.opt_scale_minimum, 1e-4);
  EXPECT_DOUBLE_EQ(options.opt_scale_random_walk_sigma, 0.0);
  EXPECT_DOUBLE_EQ(options.opt_depth_scale.link_sigma, 0.0);
  EXPECT_DOUBLE_EQ(options.opt_depth_scale.link_offset, 0.0);

  options.opt_scale_random_walk_sigma = 0.02;
  EXPECT_NO_THROW(options.validate_optimizer_solver_options());
  options.opt_scale_random_walk_sigma = -0.02;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_scale_random_walk_sigma = 0.02;
  options.opt_scale_minimum = 0.0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_scale_minimum = 1e-4;
  EXPECT_DOUBLE_EQ(options.opt_scale_filter_initial_sigma, 0.0);
  options.opt_scale_filter_initial_sigma = 0.5;
  EXPECT_NO_THROW(options.validate_optimizer_solver_options());
  options.opt_scale_filter_initial_sigma = -0.5;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_scale_filter_initial_sigma = 0.5;
  options.opt_scale_random_walk_sigma = 0.0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument)
      << "the filter needs the random walk as its process model";
  options.opt_scale_random_walk_sigma = 0.02;
  EXPECT_DOUBLE_EQ(options.opt_scale_filter_measurement_sigma, 0.03);
  options.opt_scale_filter_measurement_sigma = 0.0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);

  VioManagerOptions linked;
  linked.opt_depth_scale.link_sigma = 0.05;
  EXPECT_NO_THROW(linked.validate_depth_scale_options());
  linked.opt_depth_scale.link_sigma = -0.05;
  EXPECT_THROW(linked.validate_depth_scale_options(), std::invalid_argument);
}

TEST(VioManagerOptions, WindowSharedSim3RejectsInvalidRegularization) {
  VioManagerOptions options;
  EXPECT_NO_THROW(options.validate_optimizer_solver_options());
  options.opt_pointcloud_sim3_rotation_prior_weight = 0.0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
  options.opt_pointcloud_sim3_rotation_prior_weight = 820.701588;
  options.opt_pointcloud_sim3_translation_prior_weight = std::numeric_limits<double>::infinity();
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
}

TEST(VioManagerOptions, OptimizerThreadCountMustBePositive) {
  VioManagerOptions options;

  options.opt_num_threads = 1;
  EXPECT_NO_THROW(options.validate_optimizer_solver_options());

  options.opt_num_threads = 0;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);

  options.opt_num_threads = -1;
  EXPECT_THROW(options.validate_optimizer_solver_options(), std::invalid_argument);
}

TEST(VioManagerOptions, RelativeTranslationDefaultsAreValid) {
  VioManagerOptions options;
  EXPECT_NO_THROW(options.validate_model_relative_translation_options());
}

TEST(VioManagerOptions, OnlineCameraExtrinsicsDefaultsOff) {
  VioManagerOptions options;
  EXPECT_FALSE(options.opt_camera_extrinsics_online_enabled);
  EXPECT_GT(options.opt_camera_extrinsics_prior_sigma_rotation, 0.0);
  EXPECT_GT(options.opt_camera_extrinsics_prior_sigma_translation, 0.0);
  options.opt_camera_extrinsics_online_enabled = true;
  EXPECT_NO_THROW(options.validate_online_calibration_options());
  options.opt_camera_extrinsics_prior_sigma_rotation = -0.01;
  EXPECT_THROW(options.validate_online_calibration_options(), std::invalid_argument);
}

TEST(VioManagerOptions, OnlineCameraIntrinsicsDefaultsOff) {
  VioManagerOptions options;
  EXPECT_FALSE(options.opt_camera_intrinsics_online_enabled);
  EXPECT_GT(options.opt_camera_intrinsics_prior_sigma_focal, 0.0);
  EXPECT_GT(options.opt_camera_intrinsics_prior_sigma_distortion, 0.0);
  options.opt_camera_intrinsics_prior_sigma_center = 0.0;
  EXPECT_NO_THROW(options.validate_online_calibration_options()) << "the priors are checked only when enabled";
  options.opt_camera_intrinsics_online_enabled = true;
  EXPECT_THROW(options.validate_online_calibration_options(), std::invalid_argument);
  options.opt_camera_intrinsics_prior_sigma_center = 5.0;
  EXPECT_NO_THROW(options.validate_online_calibration_options());
}

TEST(VioManagerOptions, OnlineTimeOffsetDefaultsOff) {
  VioManagerOptions options;
  EXPECT_FALSE(options.opt_time_offset_online_enabled);
  EXPECT_GT(options.opt_time_offset_prior_sigma, 0.0);
  EXPECT_GT(options.opt_time_offset_max_abs, 0.0);
  options.opt_time_offset_online_enabled = true;
  EXPECT_NO_THROW(options.validate_online_calibration_options());
  options.opt_time_offset_max_abs = std::numeric_limits<double>::infinity();
  EXPECT_THROW(options.validate_online_calibration_options(), std::invalid_argument);
}

TEST(VioManagerOptions, RelativeTranslationRejectsInvalidWeightsAndPairGates) {
  VioManagerOptions options;
  for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
    options.opt_model_relative_translation_weight = invalid;
    EXPECT_THROW(options.validate_model_relative_translation_options(), std::invalid_argument);
    options.opt_model_relative_translation_weight = 1.0;
    options.opt_model_relative_translation_maximum_interval = invalid;
    EXPECT_THROW(options.validate_model_relative_translation_options(), std::invalid_argument);
    options.opt_model_relative_translation_maximum_interval = 1.0;
  }
  options.opt_model_relative_translation_minimum_displacement_m = -0.1;
  EXPECT_THROW(options.validate_model_relative_translation_options(), std::invalid_argument);
  options.opt_model_relative_translation_minimum_displacement_m = 0.0;
  options.opt_model_relative_translation_robust_loss_delta = -0.1;
  EXPECT_THROW(options.validate_model_relative_translation_options(), std::invalid_argument);
  options.opt_model_relative_translation_robust_loss_delta = 0.0;
  EXPECT_NO_THROW(options.validate_model_relative_translation_options());
}

TEST(VioManagerOptions, RelativeTranslationModelSigmaDefaultsAndMustBePositive) {
  VioManagerOptions options;
  EXPECT_DOUBLE_EQ(options.opt_model_relative_translation_sigma_model, 0.03);
  for (double invalid : {0.0, -0.03, std::numeric_limits<double>::infinity()}) {
    options.opt_model_relative_translation_sigma_model = invalid;
    EXPECT_THROW(options.validate_model_relative_translation_options(), std::invalid_argument);
  }
  options.opt_model_relative_translation_sigma_model = 0.03;
  EXPECT_NO_THROW(options.validate_model_relative_translation_options());
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
