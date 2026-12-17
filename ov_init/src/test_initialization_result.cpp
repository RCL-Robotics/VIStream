#include "init/InitializationResult.h"
#include "init/InertialInitializer.h"
#include "ff3d/FF3DInitializer.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <limits>
#include <memory>
#include <string>

#include "cam/CamRadtan.h"
#include "feat/FeatureDatabase.h"

namespace ov_init {

namespace {

TEST(InertialInitializerWarmup, MatchesModelFrameCountWithoutAddingAFrame) {
  for (const int frame_count : {4, 8, 10, 20}) {
    InertialInitializerOptions options;
    options.init_num_pose = frame_count;
    options.init_ff3d_stream_warmup_frames = frame_count;
    EXPECT_NO_THROW(options.validate_ff3d_warmup_options());
    EXPECT_NO_THROW(options.validate_ff3d_request_frame_count(frame_count));
    EXPECT_THROW(options.validate_ff3d_request_frame_count(frame_count - 1), std::invalid_argument);
    EXPECT_THROW(options.validate_ff3d_request_frame_count(frame_count + 1), std::invalid_argument);
    EXPECT_THROW(options.validate_ff3d_request_frame_count(0), std::invalid_argument);
  }
}

TEST(InertialInitializerWarmup, RejectsMismatchedAndInvalidConfiguration) {
  InertialInitializerOptions options;
  options.init_ff3d_stream_warmup_frames = 10;
  for (const int frame_count : {9, 11, 20}) {
    options.init_num_pose = frame_count;
    EXPECT_THROW(options.validate_ff3d_warmup_options(), std::invalid_argument);
    EXPECT_THROW(options.validate_ff3d_request_frame_count(10), std::invalid_argument);
  }
  options.init_num_pose = 10;
  options.init_ff3d_stream_warmup_frames = -1;
  EXPECT_THROW(options.validate_ff3d_warmup_options(), std::invalid_argument);
  options.init_num_pose = 3;
  options.init_ff3d_stream_warmup_frames = 3;
  EXPECT_THROW(options.validate_ff3d_warmup_options(), std::invalid_argument);
}

TEST(InertialInitializerWarmup, ProgrammaticConstructionCannotBypassTheContract) {
  InertialInitializerOptions options;
  options.init_num_pose = 11;
  options.init_ff3d_stream_warmup_frames = 10;
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  auto imu = std::make_shared<std::vector<ov_core::ImuData>>();
  EXPECT_THROW(FF3DInitializer(options, database, imu), std::invalid_argument);
}

TEST(InertialInitializerWarmup, PreservesNonStreamingInitialization) {
  InertialInitializerOptions options;
  options.init_num_pose = 5;
  options.init_ff3d_stream_warmup_frames = 0;
  EXPECT_NO_THROW(options.validate_ff3d_warmup_options());
  EXPECT_NO_THROW(options.validate_ff3d_request_frame_count(5));
}

class TestableInertialInitializer : public InertialInitializer {
public:
  using InertialInitializer::InertialInitializer;

  void beginResultLogEpoch(uint64_t init_epoch) { begin_result_log_epoch(init_epoch); }

  void stageResultLog(uint64_t init_epoch) { defer_result_log(init_epoch); }
};

ov_core::ImuData imuSample(double timestamp) {
  ov_core::ImuData sample;
  sample.timestamp = timestamp;
  sample.wm = Eigen::Vector3d(timestamp, 0.0, 0.0);
  sample.am = Eigen::Vector3d(0.0, timestamp, 9.81);
  return sample;
}

InitializedCameraCalibration cameraCalibration() {
  InitializedCameraCalibration camera;
  camera.camera_id = 0;
  camera.distortion_model = "radtan";
  camera.image_width = 640;
  camera.image_height = 480;
  camera.intrinsics = Eigen::VectorXd::Zero(8);
  camera.intrinsics.head<4>() << 400.0, 401.0, 320.0, 240.0;
  return camera;
}

InitializedObservation observation(size_t feature_id, double timestamp) {
  InitializedObservation value;
  value.feature_id = feature_id;
  value.camera_id = 0;
  value.timestamp_cam = timestamp;
  value.uv_raw = Eigen::Vector2d(10.0 + timestamp, 20.0 + timestamp);
  value.uv_initializer = Eigen::Vector2d(100.0 + timestamp, 200.0 + timestamp);
  value.uv_normalized = Eigen::Vector2d(0.1 + timestamp, 0.2 + timestamp);
  return value;
}

InitializationInput validInput() {
  InitializationInput input;
  input.init_epoch = 4;
  input.provenance = "unit-test";
  input.solve_state_capacity = 3;
  input.oldest_timestamp = 1.0;
  input.newest_timestamp = 3.0;
  input.calibration.cameras.push_back(cameraCalibration());
  input.observations = {observation(7, 1.0), observation(7, 2.0), observation(7, 3.0)};
  input.raw_imu_samples = {imuSample(1.0), imuSample(2.0), imuSample(3.0)};
  return input;
}

InitializationResult validResult(size_t frame_count = 3) {
  InitializationResult result;
  result.init_epoch = 4;
  result.provenance = "unit-test";
  result.solve_state_capacity = frame_count;
  result.oldest_timestamp = 1.0;
  result.newest_timestamp = static_cast<double>(frame_count);
  result.calibration.cameras.push_back(cameraCalibration());

  for (size_t index = 0; index < frame_count; ++index) {
    InitializedFrame frame;
    frame.timestamp_cam = 1.0 + static_cast<double>(index);
    frame.p_IinG.x() = static_cast<double>(index);
    frame.v_IinG.y() = static_cast<double>(index);
    frame.bg.z() = 0.01 * static_cast<double>(index);
    frame.ba.x() = 0.02 * static_cast<double>(index);
    frame.source_frame_index = 10 + index;
    result.frames.push_back(frame);
    result.observations.push_back(observation(7, frame.timestamp_cam));
  }

  InitializedLandmark landmark;
  landmark.feature_id = 7;
  landmark.global_xyz = Eigen::Vector3d(1.0, 2.0, 3.0);
  landmark.optimized = true;
  landmark.valid = true;
  for (const InitializedFrame &frame : result.frames) {
    InitializedObservationKey key;
    key.camera_id = 0;
    key.timestamp_cam = frame.timestamp_cam;
    landmark.observations_used_by_initializer.push_back(key);
  }
  result.landmarks.push_back(landmark);

  for (size_t index = 0; index + 1 < result.frames.size(); ++index) {
    InitializedImuInterval interval;
    interval.t0_cam = result.frames[index].timestamp_cam;
    interval.t1_cam = result.frames[index + 1].timestamp_cam;
    interval.bg_linearization = result.frames[index].bg;
    interval.ba_linearization = result.frames[index].ba;
    interval.raw_imu_samples = {imuSample(interval.t0_cam), imuSample(interval.t1_cam)};
    result.imu_intervals.push_back(interval);
  }

  result.gauge.origin_timestamp = result.oldest_timestamp;
  return result;
}

TEST(InitializationInputValidation, AcceptsCompleteValueSnapshotAndRejectsInvalidContracts) {
  std::string diagnostic;
  EXPECT_TRUE(validInput().validate(3, &diagnostic)) << diagnostic;

  InitializationInput invalid = validInput();
  invalid.raw_imu_samples[1].timestamp = invalid.raw_imu_samples[0].timestamp;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validInput();
  invalid.observations.pop_back();
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validInput();
  invalid.observations[0].uv_initializer.x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validInput();
  invalid.calibration.schema_version = 99;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));
}

TEST(InitializationResultValidation, AcceptsCompleteVinsWindow) {
  std::string diagnostic;
  const InitializationResult result = validResult();
  EXPECT_TRUE(result.validate(3, &diagnostic)) << diagnostic;
}

TEST(InitializationResultValidation, NominalModelAnchorIsOptionalButMustMatchFrameAndSessionWhenPresent) {
  auto result = validResult();
  std::string diagnostic;
  ASSERT_TRUE(result.validate(&diagnostic)) << diagnostic;
  result.model_session_epoch = 19;
  result.model_anchor.available = true;
  result.model_anchor.timestamp_cam = result.oldest_timestamp;
  result.model_anchor.model_session_epoch = 19;
  result.model_anchor.R_C0toCa = ov_core::exp_so3(Eigen::Vector3d(0.2, -0.1, 0.3));
  result.model_anchor.p_CainC0 = Eigen::Vector3d(1.0, -2.0, 0.5);
  ASSERT_TRUE(result.validate(&diagnostic)) << diagnostic;
  for (int invalid_field = 0; invalid_field < 5; ++invalid_field) {
    auto invalid = result;
    if (invalid_field == 0)
      invalid.model_anchor.timestamp_cam = result.newest_timestamp;
    if (invalid_field == 1)
      invalid.model_anchor.model_session_epoch = 20;
    if (invalid_field == 2)
      invalid.model_anchor.R_C0toCa(0, 0) += 0.2;
    if (invalid_field == 3)
      invalid.model_anchor.p_CainC0.x() = std::numeric_limits<double>::quiet_NaN();
    if (invalid_field == 4)
      invalid.model_anchor.R_C0toCa.col(0) *= -1.0;
    EXPECT_FALSE(invalid.validate(&diagnostic)) << invalid_field;
    EXPECT_NE(diagnostic.find("model anchor"), std::string::npos);
  }
}

TEST(InitializationResultValidation, RejectsFrameAndMetadataViolations) {
  std::string diagnostic;
  InitializationResult invalid = validResult();
  invalid.frames[1].timestamp_cam = invalid.frames[0].timestamp_cam;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.frames[0].q_GtoI *= 2.0;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.frames[1].v_IinG.x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.oldest_timestamp = 0.0;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  EXPECT_FALSE(invalid.validate(4, &diagnostic));
}

TEST(InitializationResultValidation, RejectsObservationAndIntervalViolations) {
  std::string diagnostic;
  InitializationResult invalid = validResult();
  invalid.observations[1].timestamp_cam = 2.5;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.imu_intervals.pop_back();
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.imu_intervals[0].bg_linearization.x() += 1.0;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.imu_intervals[0].raw_imu_samples.back().timestamp = 1.5;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));
}

TEST(InitializationResultValidation, RejectsGaugeAndCalibrationViolations) {
  std::string diagnostic;
  InitializationResult invalid = validResult();
  invalid.gauge.R_GtoI0(0, 0) = 2.0;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));

  invalid = validResult();
  invalid.calibration.cameras[0].q_ItoC.setZero();
  EXPECT_FALSE(invalid.validate(3, &diagnostic));
}

TEST(InitializationResultValidation, RejectsFabricatedOrRepeatedInitializerObservationKeys) {
  std::string diagnostic;
  InitializationResult invalid = validResult();
  invalid.landmarks.front().observations_used_by_initializer.front().timestamp_cam = 2.5;
  EXPECT_FALSE(invalid.validate(3, &diagnostic));
  EXPECT_NE(diagnostic.find("outside the snapshot"), std::string::npos);

  invalid = validResult();
  invalid.landmarks.front().observations_used_by_initializer.push_back(
      invalid.landmarks.front().observations_used_by_initializer.front());
  EXPECT_FALSE(invalid.validate(3, &diagnostic));
  EXPECT_NE(diagnostic.find("repeats"), std::string::npos);
}

TEST(InertialInitializerResultLog, RejectsStaleEpochWithoutWriting) {
  const std::string log_path = "/tmp/ov_init_deferred_result_log_test.txt";
  std::remove(log_path.c_str());
  std::ofstream output(log_path, std::ios::out | std::ios::trunc);
  ASSERT_TRUE(output.is_open());

  InertialInitializerOptions options;
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  TestableInertialInitializer initializer(options, database, &output);
  initializer.beginResultLogEpoch(42);
  initializer.beginResultLogEpoch(43);
  initializer.stageResultLog(43);
  initializer.stageResultLog(42);

  EXPECT_FALSE(initializer.commit_result_log(41));
  output.flush();
  EXPECT_EQ(output.tellp(), std::streampos(0));

  EXPECT_TRUE(initializer.commit_result_log(43));
  output.flush();
  const std::streampos committed_size = output.tellp();
  EXPECT_GT(committed_size, std::streampos(0));
  EXPECT_FALSE(initializer.commit_result_log(42));
  EXPECT_FALSE(initializer.commit_result_log(43));
  output.flush();
  EXPECT_EQ(output.tellp(), committed_size);

  output.close();
  std::remove(log_path.c_str());
}

TEST(InertialInitializerSnapshot, InputAndImuSnapshotsRemainDetachedFromLiveBuffers) {
  InertialInitializerOptions options;
  options.init_num_pose = 3;
  options.init_window_time = 2.0;
  auto camera = std::make_shared<ov_core::CamRadtan>(640, 480);
  Eigen::VectorXd intrinsics(8);
  intrinsics << 400.0, 401.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0;
  camera->set_value(intrinsics);
  options.camera_intrinsics[0] = camera;
  Eigen::VectorXd extrinsics(7);
  extrinsics << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0;
  options.camera_extrinsics[0] = extrinsics;

  auto database = std::make_shared<ov_core::FeatureDatabase>();
  for (double timestamp : {1.0, 2.0, 3.0}) {
    database->update_feature(7, timestamp, 0, 10.0f, 20.0f, 0.1f, 0.2f);
  }
  InertialInitializer initializer(options, database);
  initializer.feed_imu(imuSample(0.9));
  initializer.feed_imu(imuSample(2.0));
  initializer.feed_imu(imuSample(3.0));

  const std::vector<ov_core::ImuData> imu_snapshot = initializer.snapshot_imu_data();
  const InitializationInput input = initializer.snapshot_input(8);
  std::string diagnostic;
  EXPECT_TRUE(input.validate(3, &diagnostic)) << diagnostic;
  EXPECT_EQ(input.init_epoch, 8u);

  initializer.feed_imu(imuSample(4.0));
  database->update_feature(7, 4.0, 0, 30.0f, 40.0f, 0.3f, 0.4f);

  EXPECT_EQ(imu_snapshot.size(), 3u);
  EXPECT_EQ(input.raw_imu_samples.size(), 3u);
  EXPECT_EQ(input.observations.size(), 3u);
  EXPECT_DOUBLE_EQ(input.newest_timestamp, 3.0);
  EXPECT_EQ(initializer.snapshot_imu_data().size(), 4u);
}

TEST(InertialInitializerSnapshot, SeparatesRawAndInitializerPixelDomainsWithoutMutatingWorkingDatabase) {
  InertialInitializerOptions options;
  options.init_num_pose = 3;
  options.init_window_time = 2.0;
  options.init_max_disparity = 0.0;
  auto camera = std::make_shared<ov_core::CamRadtan>(640, 480);
  Eigen::VectorXd intrinsics(8);
  intrinsics << 400.0, 401.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0;
  camera->set_value(intrinsics);
  options.camera_intrinsics[0] = camera;
  Eigen::VectorXd extrinsics(7);
  extrinsics << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0;
  options.camera_extrinsics[0] = extrinsics;

  auto source_database = std::make_shared<ov_core::FeatureDatabase>();
  auto working_database = std::make_shared<ov_core::FeatureDatabase>();
  for (double timestamp : {0.5, 1.0, 2.0, 3.0}) {
    source_database->update_feature(7, timestamp, 0, static_cast<float>(10.0 + timestamp),
                                    static_cast<float>(20.0 + timestamp), static_cast<float>(0.1 + timestamp),
                                    static_cast<float>(0.2 + timestamp));
    working_database->update_feature(7, timestamp, 0, static_cast<float>(110.0 + timestamp),
                                     static_cast<float>(120.0 + timestamp), static_cast<float>(1.1 + timestamp),
                                     static_cast<float>(1.2 + timestamp));
  }

  InertialInitializer initializer(options, working_database);
  initializer.set_source_feature_database(source_database);
  initializer.feed_imu(imuSample(0.8));
  initializer.feed_imu(imuSample(2.0));
  initializer.feed_imu(imuSample(3.1));

  const InitializationInput input = initializer.snapshot_input(9);
  std::string diagnostic;
  ASSERT_TRUE(input.validate(3, &diagnostic)) << diagnostic;
  ASSERT_EQ(input.observations.size(), 3u);
  EXPECT_DOUBLE_EQ(input.observations.front().uv_raw.x(), 11.0);
  EXPECT_DOUBLE_EQ(input.observations.front().uv_initializer.x(), 111.0);
  EXPECT_NEAR(input.observations.front().uv_normalized.x(), 1.1, 1e-6);

  const size_t observations_before = working_database->snapshot_tracks().front().observation_count();
  InitializationResult unused_result;
  EXPECT_FALSE(initializer.initialize_result(9, 3, unused_result, &diagnostic));
  EXPECT_EQ(working_database->snapshot_tracks().front().observation_count(), observations_before);
}

} // namespace
} // namespace ov_init

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
