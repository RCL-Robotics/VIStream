#include "update/UpdaterOptimize.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "cam/CamRadtan.h"
#include "feat/Feature.h"
#include "init/InitializationResult.h"
#include "update/Factor_ImageReprojAnchoredInverseDepthTd.h"
#include "state/State.h"
#include "utils/quat_ops.h"

namespace ov_msckf {
namespace {

/// Retained-state target of the N+1 -> N window: one state fewer than the initializer solved.
size_t one_slide_target(const ov_init::InitializationResult &result) {
  return result.solve_state_capacity > 0 ? result.solve_state_capacity - 1 : 0;
}

ov_core::ImuData imu_sample(double timestamp) {
  ov_core::ImuData sample;
  sample.timestamp = timestamp;
  sample.wm = Eigen::Vector3d(timestamp, 0.1 * timestamp, -0.2 * timestamp);
  sample.am = Eigen::Vector3d(0.3 * timestamp, -0.4 * timestamp, 9.81);
  return sample;
}

ov_core::ImuData stationary_imu_sample(double timestamp) {
  ov_core::ImuData sample;
  sample.timestamp = timestamp;
  sample.wm.setZero();
  sample.am = Eigen::Vector3d(0.0, 0.0, 9.81);
  return sample;
}

ov_init::InitializationResult valid_result(size_t solve_state_capacity = 11) {
  ov_init::InitializationResult result;
  result.init_epoch = 7;
  result.provenance = "updater-install-test";
  result.solve_state_capacity = solve_state_capacity;
  result.oldest_timestamp = 1.0;
  result.newest_timestamp = static_cast<double>(solve_state_capacity);

  ov_init::InitializedCameraCalibration camera;
  camera.camera_id = 0;
  camera.distortion_model = "virtual-model-camera";
  camera.image_width = 640;
  camera.image_height = 480;
  camera.q_ItoC = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
  camera.p_IinC = Eigen::Vector3d(0.1, 0.2, 0.3);
  camera.intrinsics = Eigen::VectorXd::Zero(8);
  camera.intrinsics.head<4>() << 500.0, 501.0, 320.0, 240.0;
  result.calibration.cameras.push_back(camera);

  for (size_t index = 0; index < result.solve_state_capacity; ++index) {
    const double timestamp = 1.0 + static_cast<double>(index);
    ov_init::InitializedFrame frame;
    frame.timestamp_cam = timestamp;
    frame.q_GtoI = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
    frame.p_IinG = Eigen::Vector3d(static_cast<double>(index), 2.0 * index, -3.0 * index);
    frame.v_IinG = Eigen::Vector3d(10.0 + index, 20.0 + index, 30.0 + index);
    frame.bg = Eigen::Vector3d(0.01 * index, 0.02 * index, 0.03 * index);
    frame.ba = Eigen::Vector3d(-0.01 * index, -0.02 * index, -0.03 * index);
    frame.source_frame_index = 100 + index;
    result.frames.push_back(frame);

    ov_init::InitializedObservation observation;
    observation.feature_id = 42;
    observation.camera_id = 0;
    observation.timestamp_cam = timestamp;
    observation.uv_raw = Eigen::Vector2d(100.0 + index, 200.0 + index);
    observation.uv_normalized = Eigen::Vector2d(0.01 * index, 0.02 * index);
    result.observations.push_back(observation);
  }

  ov_init::InitializedLandmark valid_landmark;
  valid_landmark.feature_id = 42;
  valid_landmark.global_xyz = Eigen::Vector3d(4.0, 5.0, 6.0);
  valid_landmark.optimized = true;
  valid_landmark.valid = true;
  for (const ov_init::InitializedFrame &frame : result.frames) {
    ov_init::InitializedObservationKey observation_key;
    observation_key.camera_id = 0;
    observation_key.timestamp_cam = frame.timestamp_cam;
    valid_landmark.observations_used_by_initializer.push_back(observation_key);
  }
  result.landmarks.push_back(valid_landmark);

  ov_init::InitializedLandmark invalid_landmark;
  invalid_landmark.feature_id = 77;
  invalid_landmark.global_xyz = Eigen::Vector3d(7.0, 7.0, 7.0);
  result.landmarks.push_back(invalid_landmark);

  for (size_t index = 0; index + 1 < result.frames.size(); ++index) {
    ov_init::InitializedImuInterval interval;
    interval.t0_cam = result.frames[index].timestamp_cam;
    interval.t1_cam = result.frames[index + 1].timestamp_cam;
    interval.bg_linearization = result.frames[index].bg;
    interval.ba_linearization = result.frames[index].ba;
    interval.raw_imu_samples = {imu_sample(interval.t0_cam), imu_sample(interval.t1_cam)};
    result.imu_intervals.push_back(interval);
  }

  result.gauge.origin_timestamp = result.oldest_timestamp;
  result.gauge.R_GtoI0 = Eigen::Matrix3d::Identity();
  result.gauge.p_I0inG = Eigen::Vector3d::Zero();
  result.gauge.metric_scale = 2.5;
  result.model_anchor.available = true;
  result.model_anchor.timestamp_cam = result.oldest_timestamp;
  result.model_anchor.model_session_epoch = result.model_session_epoch;
  return result;
}

ov_init::InitializationResult stationary_result(size_t solve_state_capacity = 11) {
  ov_init::InitializationResult result = valid_result(solve_state_capacity);
  for (size_t frame_index = 0; frame_index < result.frames.size(); ++frame_index) {
    ov_init::InitializedFrame &frame = result.frames[frame_index];
    frame.p_IinG = Eigen::Vector3d(0.1 * static_cast<double>(frame_index), 0.0, 0.0);
    frame.v_IinG = Eigen::Vector3d(0.1, 0.0, 0.0);
    frame.bg.setZero();
    frame.ba.setZero();
  }
  for (size_t index = 0; index < result.imu_intervals.size(); ++index) {
    ov_init::InitializedImuInterval &interval = result.imu_intervals[index];
    interval.bg_linearization.setZero();
    interval.ba_linearization.setZero();
    interval.raw_imu_samples = {stationary_imu_sample(interval.t0_cam), stationary_imu_sample(interval.t1_cam)};
  }
  result.observations.clear();
  result.landmarks.clear();
  const Eigen::Vector4d intrinsics = result.calibration.cameras.front().intrinsics.head<4>();
  for (size_t feature_index = 0; feature_index < 20; ++feature_index) {
    ov_init::InitializedLandmark landmark;
    landmark.feature_id = 100 + feature_index;
    landmark.global_xyz = Eigen::Vector3d(0.25 * static_cast<double>(feature_index % 5) - 0.5,
                                          0.2 * static_cast<double>(feature_index / 5) - 0.3,
                                          4.0 + 0.1 * static_cast<double>(feature_index % 3));
    landmark.optimized = true;
    landmark.valid = true;
    for (const ov_init::InitializedFrame &frame : result.frames) {
      const Eigen::Vector3d point_in_camera = landmark.global_xyz - frame.p_IinG;
      const Eigen::Vector2d normalized = point_in_camera.head<2>() / point_in_camera.z();
      const Eigen::Vector2d raw(intrinsics.x() * normalized.x() + intrinsics.z(),
                                intrinsics.y() * normalized.y() + intrinsics.w());
      ov_init::InitializedObservation observation;
      observation.feature_id = landmark.feature_id;
      observation.camera_id = 0;
      observation.timestamp_cam = frame.timestamp_cam;
      observation.uv_raw = raw;
      observation.uv_normalized = normalized;
      observation.uv_initializer = raw;
      result.observations.push_back(observation);

      ov_init::InitializedObservationKey key;
      key.camera_id = 0;
      key.timestamp_cam = frame.timestamp_cam;
      landmark.observations_used_by_initializer.push_back(key);
    }
    result.landmarks.push_back(landmark);
  }
  return result;
}

std::vector<std::shared_ptr<ov_core::Feature>> feature_tracks(const ov_init::InitializationResult &result) {
  std::vector<std::shared_ptr<ov_core::Feature>> tracks;
  tracks.reserve(result.landmarks.size());
  for (const ov_init::InitializedLandmark &landmark : result.landmarks) {
    if (!landmark.valid)
      continue;
    std::shared_ptr<ov_core::Feature> feature = std::make_shared<ov_core::Feature>();
    feature->featid = landmark.feature_id;
    feature->p_FinG = landmark.global_xyz;
    for (const ov_init::InitializedObservation &observation : result.observations) {
      if (observation.feature_id != landmark.feature_id)
        continue;
      Eigen::VectorXf raw(2);
      raw = observation.uv_raw.cast<float>();
      Eigen::VectorXf normalized(2);
      normalized = observation.uv_normalized.cast<float>();
      feature->timestamps[observation.camera_id].push_back(observation.timestamp_cam);
      feature->uvs[observation.camera_id].push_back(raw);
      feature->uvs_norm[observation.camera_id].push_back(normalized);
    }
    tracks.push_back(std::move(feature));
  }
  return tracks;
}

std::shared_ptr<State> optimizer_state(const ov_init::InitializationResult &result) {
  StateOptions state_options;
  state_options.num_cameras = 1;
  std::shared_ptr<State> state = std::make_shared<State>(state_options);
  state->_timestamp = result.newest_timestamp;
  Eigen::Matrix<double, 16, 1> newest_imu;
  newest_imu << result.frames.back().q_GtoI, result.frames.back().p_IinG, result.frames.back().v_IinG,
      result.frames.back().bg, result.frames.back().ba;
  state->_imu->set_value(newest_imu);
  state->_cam_intrinsics.at(0)->set_value(result.calibration.cameras.front().intrinsics);
  state->_cam_intrinsics_cameras[0] = std::make_shared<ov_core::CamRadtan>(640, 480);
  return state;
}

class ExposedInitializationUpdater final : public UpdaterOptimize {
public:
  ExposedInitializationUpdater(UpdaterOptions &options)
      : UpdaterOptimize(options, 9.81, 1e-3, 1e-5, 1e-2, 1e-4) {}

  void seed_live_frame(double timestamp) {
    std::shared_ptr<CloneBlocks> block = std::make_shared<CloneBlocks>();
    Eigen::Map<Eigen::Vector4d>(block->ori) = Eigen::Vector4d(0.0, 0.0, 0.0, 1.0);
    Eigen::Map<Eigen::Vector3d>(block->pos).setConstant(timestamp);
    Eigen::Map<Eigen::Vector3d>(block->vel).setZero();
    Eigen::Map<Eigen::Vector3d>(block->bg).setZero();
    Eigen::Map<Eigen::Vector3d>(block->ba).setZero();
    win[timestamp] = block;
    publish_optimizer_state_view();
  }

  void seed_live_session_artifacts() {
    calib_blk[9] = std::make_shared<CalibBlocks>();
    last_marg = std::make_shared<MarginInfo>();
    last_marg_time = 99.0;
    pending_marginalizations_.push_back({StreamVinsMarginalization::MARGIN_OLD, 99.0});
    graph_reset_required_ = true;
    graph_reset_reason_ = "old session";
  }

  void mark_state_marginalized(double timestamp) { marginalized_states_pending_commit_.push_back(timestamp); }

  /// Feed the one dense model observation at the first window frame that the tests start from.
  void feed_dense_observation() {
    PointObs observation;
    observation.uv = Eigen::Vector2d(12.0, 34.0);
    observation.p_c0 = Eigen::Vector3d(1.0, 2.0, 3.0);
    observation.conf = 0.8;
    PointObsVector observations;
    observations.push_back(observation);
    set_keyframe_pc_obs(1.0, std::move(observations));
  }

  void clear_imu_for_test() {
    std::lock_guard<std::mutex> lock(imu_data_mtx);
    imu_data.clear();
  }

  bool attempt_oldest_marginalization_for_test() {
    std::vector<double> timestamps;
    for (const auto &entry : win)
      timestamps.push_back(entry.first);
    MarginalizationContext context;
    return marginalize_oldest(timestamps, timestamps.front(), 0.0, context);
  }

  KltObservationVector observations_for_test(const std::vector<std::pair<size_t, double>> &camera_timestamps) const {
    KltObservationVector observations;
    observations.reserve(camera_timestamps.size());
    for (const auto &camera_timestamp : camera_timestamps) {
      KltObservation observation;
      observation.camera_id = camera_timestamp.first;
      observation.timestamp = camera_timestamp.second;
      observations.push_back(observation);
    }
    std::sort(observations.begin(), observations.end(), [](const KltObservation &left, const KltObservation &right) {
      if (std::abs(left.timestamp - right.timestamp) >= 1e-9)
        return left.timestamp < right.timestamp;
      return left.camera_id < right.camera_id;
    });
    return observations;
  }

  bool live_track_is_eligible_for_test(const std::vector<std::pair<size_t, double>> &camera_timestamps,
                                       const std::vector<double> &) const {
    return klt_track_is_usable(observations_for_test(camera_timestamps));
  }

  bool initialization_track_is_eligible_for_test(const std::vector<std::pair<size_t, double>> &camera_timestamps,
                                                 const std::vector<double> &clonetimes) const {
    return klt_track_is_initializable(observations_for_test(camera_timestamps), clonetimes);
  }

  double pending_solver_time_budget_for_test() const { return pending_action_solver_time_budget(); }

  size_t live_window_size() const { return win.size(); }
  size_t live_calibration_size() const { return calib_blk.size(); }
  bool prior_is_empty() const { return last_marg == nullptr; }
  const MarginInfo *prior_identity() const { return last_marg.get(); }
  Eigen::VectorXd dynamic_prior_information_eigenvalues() const {
    if (last_marg == nullptr)
      return Eigen::VectorXd();
    std::vector<double *> parameter_blocks;
    std::unordered_map<long, double *> no_shift;
    std::unique_ptr<ceres::CostFunction> factor(last_marg->makePriorFactor(no_shift, parameter_blocks));
    if (factor == nullptr || parameter_blocks.size() != factor->parameter_block_sizes().size())
      return Eigen::VectorXd();
    const int residual_size = factor->num_residuals();
    std::vector<RowMajorXd> jacobians(parameter_blocks.size());
    std::vector<double *> raw_jacobians(parameter_blocks.size());
    std::vector<bool> fixed_block(parameter_blocks.size(), false);
    int local_size = 0;
    for (size_t index = 0; index < parameter_blocks.size(); ++index) {
      const int global_size = factor->parameter_block_sizes()[index];
      jacobians[index].resize(residual_size, global_size);
      raw_jacobians[index] = jacobians[index].data();
      for (const auto &calibration : calib_blk) {
        fixed_block[index] = fixed_block[index] || parameter_blocks[index] == calibration.second->ori ||
                             parameter_blocks[index] == calibration.second->pos ||
                             parameter_blocks[index] == calibration.second->cam;
      }
      if (!fixed_block[index])
        local_size += global_size == 4 ? 3 : global_size;
    }
    Eigen::VectorXd residual = Eigen::VectorXd::Zero(residual_size);
    if (!factor->Evaluate(parameter_blocks.data(), residual.data(), raw_jacobians.data()))
      return Eigen::VectorXd();
    Eigen::MatrixXd local_jacobian = Eigen::MatrixXd::Zero(residual_size, local_size);
    int offset = 0;
    for (size_t index = 0; index < jacobians.size(); ++index) {
      if (fixed_block[index])
        continue;
      const int global_size = factor->parameter_block_sizes()[index];
      const int block_local_size = global_size == 4 ? 3 : global_size;
      local_jacobian.middleCols(offset, block_local_size) = jacobians[index].leftCols(block_local_size);
      offset += block_local_size;
    }
    const Eigen::MatrixXd information = local_jacobian.transpose() * local_jacobian;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(0.5 * (information + information.transpose()));
    return solver.info() == Eigen::Success ? solver.eigenvalues() : Eigen::VectorXd();
  }
  bool scale_is_initialized() const { return scale_init_; }
  double installed_metric_scale() const { return initial_metric_scale_; }
  const Eigen::Matrix3d &installed_anchor_rotation() const { return R_GtoI0_; }
  const Eigen::Vector3d &installed_anchor_position() const { return p_I0inG_; }
  void set_pointcloud_sim3_delta_for_test(const Eigen::Matrix3d &rotation, const Eigen::Vector3d &translation) {
    Eigen::Map<Eigen::Vector4d> delta_q(sim3_delta_q_);
    Eigen::Map<Eigen::Vector3d> delta_t(sim3_delta_d_);
    delta_q = ov_core::rot_2_quat(rotation);
    delta_t = translation;
  }
  size_t dense_observation_count() const { return kf_obs_.count(1.0) == 0 ? 0 : kf_obs_.at(1.0).size(); }

  void apply_global_gauge_drift(double yaw, const Eigen::Vector3d &drifted_oldest_position) {
    ASSERT_FALSE(win.empty());
    const Eigen::Matrix3d drift = ov_core::rot_z(yaw);
    const Eigen::Vector3d oldest_position = Eigen::Map<const Eigen::Vector3d>(win.begin()->second->pos);
    for (auto &entry : win) {
      CloneBlocks &block = *entry.second;
      const Eigen::Matrix3d rotation = ov_core::quat_2_Rot(Eigen::Map<const Eigen::Vector4d>(block.ori)) * drift.transpose();
      const Eigen::Vector3d position = Eigen::Map<const Eigen::Vector3d>(block.pos);
      const Eigen::Vector3d velocity = Eigen::Map<const Eigen::Vector3d>(block.vel);
      Eigen::Map<Eigen::Vector4d>(block.ori) = ov_core::rot_2_quat(rotation);
      Eigen::Map<Eigen::Vector3d>(block.pos) = drift * (position - oldest_position) + drifted_oldest_position;
      Eigen::Map<Eigen::Vector3d>(block.vel) = drift * velocity;
    }
    for (auto &entry : landmarks_) {
      if (entry.second == nullptr || !entry.second->initialized)
        continue;
      const Eigen::Vector3d point(entry.second->xyz[0], entry.second->xyz[1], entry.second->xyz[2]);
      const Eigen::Vector3d drifted = drift * (point - oldest_position) + drifted_oldest_position;
      Eigen::Map<Eigen::Vector3d>(entry.second->xyz) = drifted;
    }
    publish_optimizer_state_view();
  }

  void restore_global_gauge_for_test(const Eigen::Matrix3d &oldest_rotation_before,
                                     const Eigen::Vector3d &oldest_position_before) {
    restore_global_gauge(oldest_rotation_before, oldest_position_before, true);
    publish_optimizer_state_view();
  }

  bool synchronize_anchor_for_test() { return synchronize_pointcloud_anchor_from_live_clone(); }

  std::vector<double> imu_timestamps() {
    std::lock_guard<std::mutex> lock(imu_data_mtx);
    std::vector<double> timestamps;
    timestamps.reserve(imu_data.size());
    for (const ov_core::ImuData &sample : imu_data)
      timestamps.push_back(sample.timestamp);
    return timestamps;
  }

  uint64_t seed_new_landmark_generation_for_test(size_t feature_id, const Eigen::Vector3d &global_xyz) {
    std::unique_ptr<LandmarkBlocks> landmark(new LandmarkBlocks());
    landmark->feature_id = feature_id;
    landmark->generation = ++landmark_generations_[feature_id];
    Eigen::Map<Eigen::Vector3d>(landmark->xyz) = global_xyz;
    landmark->status = LandmarkStatus::ACTIVE;
    landmark->initialized = true;
    const uint64_t generation = landmark->generation;
    landmarks_[feature_id] = std::move(landmark);
    return generation;
  }

  bool inverse_depth_initialized_for_test(size_t feature_id) const {
    const auto landmark = landmarks_.find(feature_id);
    return landmark != landmarks_.end() && landmark->second != nullptr &&
           landmark->second->inverse_depth_initialized;
  }

  double landmark_anchor_timestamp_for_test(size_t feature_id) const {
    const auto landmark = landmarks_.find(feature_id);
    return landmark == landmarks_.end() || landmark->second == nullptr
               ? std::numeric_limits<double>::quiet_NaN()
               : landmark->second->anchor_timestamp;
  }

  void mark_landmark_failed_for_test(size_t feature_id) {
    const auto landmark = landmarks_.find(feature_id);
    ASSERT_NE(landmark, landmarks_.end());
    ASSERT_NE(landmark->second, nullptr);
    landmark->second->status = LandmarkStatus::FAILED;
  }

  void erase_pointcloud_timestamp_for_test(double timestamp) { erase_pointcloud_timestamp(timestamp); }

  void republish_view_for_test() { publish_optimizer_state_view(); }
};

TEST(UpdaterOptimizeInitialization, FeatureAdmissionUsesHistoricalInitAndLiveGates) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  const std::vector<double> clonetimes = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};

  // The historical initializer excludes only the newest two states, whereas live factors
  // require only two raw observations and accept a track that begins even later.
  EXPECT_TRUE(updater.initialization_track_is_eligible_for_test({{0, 8.0}, {0, 9.0}}, clonetimes));
  EXPECT_FALSE(updater.initialization_track_is_eligible_for_test({{0, 9.0}, {0, 10.0}}, clonetimes));
  EXPECT_TRUE(updater.live_track_is_eligible_for_test({{0, 9.0}, {0, 10.0}}, clonetimes));

  // Legacy admission counts raw observations, not distinct frames, and supports N=3.
  EXPECT_TRUE(updater.initialization_track_is_eligible_for_test({{0, 7.0}, {1, 7.0}}, clonetimes));
  EXPECT_TRUE(updater.live_track_is_eligible_for_test({{0, 7.0}, {1, 7.0}}, clonetimes));
  EXPECT_TRUE(updater.initialization_track_is_eligible_for_test({{0, 0.0}, {0, 1.0}}, {0.0, 1.0, 2.0}));
}

TEST(UpdaterOptimizeInitialization, OldMarginalizationUsesConfiguredSolverTimeRatioOnlyForOldAction) {
  UpdaterOptions options;

  ExposedInitializationUpdater no_action(options);
  no_action.max_solver_time = 0.04;
  no_action.marginalize_old_solver_time_ratio = 0.8;
  EXPECT_NEAR(no_action.pending_solver_time_budget_for_test(), 0.04, 1e-12);

  ExposedInitializationUpdater second_new(options);
  second_new.max_solver_time = 0.04;
  second_new.marginalize_old_solver_time_ratio = 0.8;
  ASSERT_TRUE(second_new.queue_marginalization(StreamVinsMarginalization::MARGIN_SECOND_NEW, 9.0));
  EXPECT_NEAR(second_new.pending_solver_time_budget_for_test(), 0.04, 1e-12);

  ExposedInitializationUpdater oldest(options);
  oldest.max_solver_time = 0.04;
  oldest.marginalize_old_solver_time_ratio = 0.8;
  ASSERT_TRUE(oldest.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, 0.0));
  EXPECT_NEAR(oldest.pending_solver_time_budget_for_test(), 0.032, 1e-12);
}

void expect_same_imu_snapshot(const UpdaterOptimize::ImuBufferSnapshot &actual,
                              const UpdaterOptimize::ImuBufferSnapshot &expected) {
  ASSERT_EQ(actual.samples.size(), expected.samples.size());
  for (size_t index = 0; index < actual.samples.size(); ++index) {
    EXPECT_DOUBLE_EQ(actual.samples[index].timestamp, expected.samples[index].timestamp);
    EXPECT_TRUE(actual.samples[index].wm.isApprox(expected.samples[index].wm, 0.0));
    EXPECT_TRUE(actual.samples[index].am.isApprox(expected.samples[index].am, 0.0));
  }
}

TEST(UpdaterOptimizeInitialization, DetachedCandidateFailurePreservesLiveGraphAndImuBuffer) {
  UpdaterOptions options;
  ExposedInitializationUpdater live(options);
  live.seed_live_frame(50.0);
  live.feed_imu(imu_sample(50.0));
  const std::shared_ptr<const OptimizerStateView> live_view_before = live.optimizer_state_view();
  const UpdaterOptimize::ImuBufferSnapshot initial_live_imu = live.imu_buffer_snapshot();

  ExposedInitializationUpdater candidate(options);
  std::string diagnostic;
  ASSERT_TRUE(candidate.load_imu_buffer_snapshot(initial_live_imu, &diagnostic)) << diagnostic;
  ASSERT_TRUE(candidate.seed_optimizer_state_revision(live_view_before->revision, &diagnostic)) << diagnostic;
  live.feed_imu(imu_sample(51.0));
  const UpdaterOptimize::ImuBufferSnapshot live_imu_before_failure = live.imu_buffer_snapshot();
  ASSERT_TRUE(candidate.merge_imu_buffer_snapshot(live_imu_before_failure, &diagnostic)) << diagnostic;

  ov_init::InitializationResult invalid = valid_result();
  invalid.frames[4].v_IinG.x() = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(candidate.stage_initialization(invalid, one_slide_target(invalid), &diagnostic));
  EXPECT_FALSE(diagnostic.empty());

  EXPECT_EQ(live.optimizer_state_view().get(), live_view_before.get());
  EXPECT_EQ(live.active_state_count(), 1u);
  expect_same_imu_snapshot(live.imu_buffer_snapshot(), live_imu_before_failure);

  UpdaterOptimize::ImuBufferSnapshot candidate_imu = candidate.imu_buffer_snapshot();
  ASSERT_EQ(candidate_imu.samples.size(), 2u);
  EXPECT_TRUE(candidate_imu.samples.front().wm.isApprox(initial_live_imu.samples.front().wm, 0.0));
  EXPECT_DOUBLE_EQ(candidate_imu.samples.back().timestamp, 51.0);
  candidate_imu.samples.front().wm.setConstant(999.0);
  EXPECT_TRUE(candidate.imu_buffer_snapshot().samples.front().wm.isApprox(initial_live_imu.samples.front().wm, 0.0));
}

TEST(UpdaterOptimizeInitialization, DetachedCandidatePublishesRevisionNewerThanLive) {
  UpdaterOptions options;
  ExposedInitializationUpdater candidate(options);
  std::string diagnostic;
  ASSERT_TRUE(candidate.seed_optimizer_state_revision(41, &diagnostic)) << diagnostic;
  const ov_init::InitializationResult result = valid_result();
  ASSERT_TRUE(candidate.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  candidate.commit_staged_initialization();
  ASSERT_NE(candidate.optimizer_state_view(), nullptr);
  EXPECT_GT(candidate.optimizer_state_view()->revision, 41u);
}

TEST(UpdaterOptimizeInitialization, InvalidResultDoesNotMutateLiveGraph) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.seed_live_frame(50.0);
  updater.feed_imu(imu_sample(50.0));
  const std::shared_ptr<const OptimizerStateView> before = updater.optimizer_state_view();

  ov_init::InitializationResult invalid = valid_result();
  invalid.frames[4].v_IinG.x() = std::numeric_limits<double>::quiet_NaN();
  std::string diagnostic;
  EXPECT_FALSE(updater.stage_initialization(invalid, one_slide_target(invalid), &diagnostic));
  EXPECT_FALSE(diagnostic.empty());
  EXPECT_FALSE(updater.has_staged_initialization());
  EXPECT_EQ(updater.live_window_size(), 1u);
  EXPECT_EQ(updater.optimizer_state_view().get(), before.get());
  EXPECT_EQ(updater.imu_timestamps(), std::vector<double>({50.0}));
}

TEST(UpdaterOptimizeInitialization, CommitPublishesFullWindowAndPreservesPostStageImuTail) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.seed_live_frame(50.0);
  updater.feed_imu(imu_sample(0.5));
  updater.seed_live_session_artifacts();
  updater.set_pointcloud_sim3_delta_for_test(
      Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()).toRotationMatrix(), Eigen::Vector3d(0.3, -0.2, 0.1));

  const ov_init::InitializationResult result = valid_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  EXPECT_TRUE(updater.has_staged_initialization());
  EXPECT_EQ(updater.live_window_size(), 1u);

  updater.feed_imu(imu_sample(12.0), 20.0);
  updater.commit_staged_initialization();
  updater.feed_dense_observation();

  EXPECT_FALSE(updater.has_staged_initialization());
  EXPECT_EQ(updater.live_window_size(), 11u);
  EXPECT_EQ(updater.live_calibration_size(), 0u);
  EXPECT_TRUE(updater.prior_is_empty());
  EXPECT_EQ(updater.pending_marginalization_count(), 0u);
  EXPECT_FALSE(updater.graph_reset_required());
  EXPECT_TRUE(updater.anchor_set());
  EXPECT_TRUE(updater.installed_anchor_rotation().isApprox(Eigen::Matrix3d::Identity(), 0.0));
  EXPECT_TRUE(updater.installed_anchor_position().isZero(0.0));
  EXPECT_TRUE(updater.scale_is_initialized());
  EXPECT_DOUBLE_EQ(updater.installed_metric_scale(), 2.5);
  EXPECT_TRUE(updater.pointcloud_sim3_delta_rotation().isIdentity(0.0));
  EXPECT_TRUE(updater.pointcloud_sim3_delta_translation_model_units().isZero(0.0));
  EXPECT_EQ(updater.dense_observation_count(), 1u);

  const std::shared_ptr<const OptimizerStateView> view = updater.optimizer_state_view();
  ASSERT_NE(view, nullptr);
  ASSERT_EQ(view->frames.size(), 11u);
  ASSERT_EQ(view->landmarks.size(), 1u);
  EXPECT_DOUBLE_EQ(view->oldest_timestamp(), 1.0);
  EXPECT_DOUBLE_EQ(view->newest_timestamp(), 11.0);
  const OptimizerFrameState *frame = view->find_frame(6.0);
  ASSERT_NE(frame, nullptr);
  EXPECT_TRUE(frame->p_IinG.isApprox(result.frames[5].p_IinG, 0.0));
  EXPECT_TRUE(frame->v_IinG.isApprox(result.frames[5].v_IinG, 0.0));
  EXPECT_TRUE(frame->bias_g.isApprox(result.frames[5].bg, 0.0));
  EXPECT_TRUE(frame->bias_a.isApprox(result.frames[5].ba, 0.0));
  EXPECT_EQ(view->landmarks.front().feature_id, 42u);
  EXPECT_TRUE(view->landmarks.front().global_xyz.isApprox(Eigen::Vector3d(4.0, 5.0, 6.0), 0.0));

  const uint64_t revision_before_retirement = view->revision;
  updater.retire_landmarks({42});
  EXPECT_TRUE(updater.optimizer_state_view()->landmarks.empty());
  EXPECT_GT(updater.optimizer_state_view()->revision, revision_before_retirement);

  const std::vector<double> imu_timestamps = updater.imu_timestamps();
  ASSERT_FALSE(imu_timestamps.empty());
  EXPECT_DOUBLE_EQ(imu_timestamps.front(), 1.0);
  EXPECT_DOUBLE_EQ(imu_timestamps.back(), 12.0);
  EXPECT_EQ(std::count(imu_timestamps.begin(), imu_timestamps.end(), 2.0), 1);
}

TEST(UpdaterOptimizeInitialization, SourceSim3RequiresExactModelAnchorAndPreservesDirectStartupMapping) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  auto result = valid_result();
  result.model_anchor.available = false;
  std::string diagnostic;
  EXPECT_FALSE(updater.stage_initialization(result, one_slide_target(result), &diagnostic));
  EXPECT_NE(diagnostic.find("model anchor"), std::string::npos);
  EXPECT_FALSE(updater.has_staged_initialization());
  result.model_anchor.available = true;
  result.model_anchor.R_C0toCa = ov_core::exp_so3(Eigen::Vector3d(0.2, -0.3, 0.1));
  result.model_anchor.p_CainC0 = Eigen::Vector3d(0.4, -0.2, 0.3);
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  // The pending graph owns a value snapshot, not a reference to a mutable initializer result.
  const auto expected_anchor = result.model_anchor;
  result.model_anchor.p_CainC0.setZero();
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  const auto context = updater.pointcloud_context_snapshot();
  EXPECT_TRUE(context.model_anchor.p_CainC0.isApprox(expected_anchor.p_CainC0, 0.0));
  const Eigen::Vector3d point(0.5, -0.2, 3.0);
  const auto mapped = ov_core::evaluate_pointcloud_sim3(context.model_anchor, point, updater.pointcloud_sim3_delta_rotation(),
                                                       updater.pointcloud_sim3_delta_translation_model_units(), 2.5);
  EXPECT_LT((mapped.point_Ca - 2.5 * point).norm(), 1e-12);
  updater.reset();
  EXPECT_FALSE(updater.pointcloud_context_snapshot().model_anchor.available);
  EXPECT_TRUE(updater.pointcloud_sim3_delta_rotation().isIdentity());
  EXPECT_TRUE(updater.pointcloud_sim3_delta_translation_model_units().isZero());
}

TEST(UpdaterOptimizeInitialization, ResetClearsLiveAndPendingInitializationState) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  std::string diagnostic;
  const ov_init::InitializationResult result = valid_result();
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.reset();

  EXPECT_FALSE(updater.has_staged_initialization());
  EXPECT_EQ(updater.live_window_size(), 0u);
  EXPECT_TRUE(updater.imu_timestamps().empty());
  EXPECT_FALSE(updater.anchor_set());
  const std::shared_ptr<const OptimizerStateView> view = updater.optimizer_state_view();
  ASSERT_NE(view, nullptr);
  EXPECT_TRUE(view->empty());
}

TEST(UpdaterOptimizeInitialization, MarginalizationCommitAndAppendOwnTheHistoricalWindow) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  std::string diagnostic;
  const ov_init::InitializationResult result = valid_result();
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  ASSERT_EQ(updater.active_state_count(), 11u);
  ASSERT_EQ(updater.retained_state_capacity(), 10u);

  EXPECT_FALSE(updater.commit_marginalized_state(1.0, &diagnostic));
  EXPECT_FALSE(diagnostic.empty());
  EXPECT_EQ(updater.active_state_count(), 11u);

  updater.mark_state_marginalized(1.0);
  ASSERT_TRUE(updater.commit_marginalized_state(1.0, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.active_state_count(), 10u);
  EXPECT_EQ(updater.optimizer_state_view()->find_frame(1.0), nullptr);

  const Eigen::Vector4d quaternion(0.0, 0.0, 0.0, 1.0);
  const Eigen::Vector3d position(12.0, 13.0, 14.0);
  const Eigen::Vector3d velocity(15.0, 16.0, 17.0);
  const Eigen::Vector3d gyro_bias(0.1, 0.2, 0.3);
  const Eigen::Vector3d accel_bias(-0.1, -0.2, -0.3);
  ASSERT_TRUE(updater.append_state(12.0, quaternion, position, velocity, gyro_bias, accel_bias, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.active_state_count(), 11u);
  const OptimizerFrameState *appended = updater.optimizer_state_view()->find_frame(12.0);
  ASSERT_NE(appended, nullptr);
  EXPECT_TRUE(appended->p_IinG.isApprox(position, 0.0));
  EXPECT_TRUE(appended->v_IinG.isApprox(velocity, 0.0));
  EXPECT_TRUE(appended->bias_g.isApprox(gyro_bias, 0.0));
  EXPECT_TRUE(appended->bias_a.isApprox(accel_bias, 0.0));

  EXPECT_FALSE(updater.append_state(12.0, quaternion, position, velocity, gyro_bias, accel_bias, &diagnostic));
  EXPECT_EQ(updater.active_state_count(), 11u);
}

void check_initialization_retention_before_first_slide(size_t initial_capacity) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;

  constexpr size_t runtime_target = 10;
  const ov_init::InitializationResult result = stationary_result(initial_capacity);
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, runtime_target, &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  ASSERT_EQ(updater.active_state_count(), initial_capacity);
  ASSERT_EQ(updater.retained_state_capacity(), initial_capacity);
  ASSERT_TRUE(updater.window_transaction_idle());

  StateOptions state_options;
  state_options.num_cameras = 1;
  std::shared_ptr<State> state = std::make_shared<State>(state_options);
  state->_timestamp = result.newest_timestamp;
  Eigen::Matrix<double, 16, 1> initial_imu;
  initial_imu << result.frames.back().q_GtoI, result.frames.back().p_IinG, result.frames.back().v_IinG,
      result.frames.back().bg, result.frames.back().ba;
  state->_imu->set_value(initial_imu);
  state->_cam_intrinsics.at(0)->set_value(result.calibration.cameras.front().intrinsics);
  state->_cam_intrinsics_cameras[0] = std::make_shared<ov_core::CamRadtan>(640, 480);
  std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
  updater.update(state, features);
  ASSERT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_GT(updater.last_klt_reprojection_factor_count(), 0u);
  EXPECT_EQ(updater.active_state_count(), initial_capacity);
  EXPECT_EQ(updater.retained_state_capacity(), initial_capacity);
  EXPECT_TRUE(updater.consume_marginalization_results().empty());
  EXPECT_TRUE(updater.consume_retained_window_growth_results().empty());

  const Eigen::Vector4d orientation(0.0, 0.0, 0.0, 1.0);
  const Eigen::Vector3d velocity(0.1, 0.0, 0.0);
  for (size_t expected_capacity = initial_capacity + 1; expected_capacity <= runtime_target; ++expected_capacity) {
    const double timestamp = static_cast<double>(expected_capacity);
    const Eigen::Vector3d position(0.1 * (timestamp - 1.0), 0.0, 0.0);
    ASSERT_TRUE(updater.append_state(timestamp, orientation, position, velocity, Eigen::Vector3d::Zero(),
                                     Eigen::Vector3d::Zero(), &diagnostic))
        << diagnostic;
    updater.feed_imu(stationary_imu_sample(timestamp));
    ASSERT_TRUE(updater.queue_retained_window_growth(&diagnostic)) << diagnostic;

    state->_timestamp = timestamp;
    Eigen::Matrix<double, 16, 1> newest_imu;
    newest_imu << orientation, position, velocity, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
    state->_imu->set_value(newest_imu);
    updater.update(state, features);

    ASSERT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
    EXPECT_TRUE(updater.consume_marginalization_results().empty());
    const std::vector<UpdaterOptimize::RetainedWindowGrowthResult> growth =
        updater.consume_retained_window_growth_results();
    ASSERT_EQ(growth.size(), 1u);
    EXPECT_EQ(growth.front().old_capacity, expected_capacity - 1);
    EXPECT_EQ(growth.front().new_capacity, expected_capacity);
    EXPECT_EQ(updater.active_state_count(), expected_capacity);
    EXPECT_EQ(updater.retained_state_capacity(), expected_capacity);
  }

  const double overfull_timestamp = 11.0;
  const Eigen::Vector3d overfull_position(1.0, 0.0, 0.0);
  ASSERT_TRUE(updater.append_state(overfull_timestamp, orientation, overfull_position, velocity,
                                   Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), &diagnostic))
      << diagnostic;
  updater.feed_imu(stationary_imu_sample(overfull_timestamp));
  ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, result.oldest_timestamp));
  state->_timestamp = overfull_timestamp;
  Eigen::Matrix<double, 16, 1> newest_imu;
  newest_imu << orientation, overfull_position, velocity, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero();
  state->_imu->set_value(newest_imu);
  updater.update(state, features);

  ASSERT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_TRUE(updater.consume_retained_window_growth_results().empty());
  const std::vector<UpdaterOptimize::MarginalizationResult> marginalized = updater.consume_marginalization_results();
  ASSERT_EQ(marginalized.size(), 1u);
  EXPECT_DOUBLE_EQ(marginalized.front().timestamp, result.oldest_timestamp);
  ASSERT_TRUE(updater.commit_marginalized_state(result.oldest_timestamp, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.active_state_count(), runtime_target);
  EXPECT_EQ(updater.retained_state_capacity(), runtime_target);
}

TEST(UpdaterOptimizeInitialization, UnderfilledInitializationGrowsToRuntimeTargetBeforeSliding) {
  check_initialization_retention_before_first_slide(8);
}

TEST(UpdaterOptimizeInitialization, TenFrameWarmupRetainsAllTenUntilTheFirstRuntimeAppend) {
  check_initialization_retention_before_first_slide(10);
}

TEST(UpdaterOptimizeInitialization, StagedWindowRunsFirstSolveAndSecondNewSlideWithoutHostClones) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;

  const ov_init::InitializationResult result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  updater.mark_landmark_failed_for_test(100);
  const double target_timestamp = result.frames[result.frames.size() - 2].timestamp_cam;
  ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_SECOND_NEW, target_timestamp));

  StateOptions state_options;
  state_options.num_cameras = 1;
  std::shared_ptr<State> state = std::make_shared<State>(state_options);
  state->_timestamp = result.newest_timestamp;
  Eigen::Matrix<double, 16, 1> newest_imu;
  newest_imu << result.frames.back().q_GtoI, result.frames.back().p_IinG, result.frames.back().v_IinG,
      result.frames.back().bg, result.frames.back().ba;
  state->_imu->set_value(newest_imu);
  state->_cam_intrinsics.at(0)->set_value(result.calibration.cameras.front().intrinsics);
  state->_cam_intrinsics_cameras[0] = std::make_shared<ov_core::CamRadtan>(640, 480);
  ASSERT_TRUE(state->_clones_IMU.empty());

  std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
  updater.update(state, features);

  EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_EQ(updater.last_eligible_klt_track_count(), 20u);
  // The host observation of an anchored inverse-depth landmark carries no residual.
  EXPECT_EQ(updater.last_klt_reprojection_factor_count(), 19u * (result.solve_state_capacity - 1));
  EXPECT_DOUBLE_EQ(updater.last_solver_time_budget(), 1.0);
  EXPECT_GT(updater.last_solver_iteration_count(), 0u);
  EXPECT_NE(updater.last_solver_termination(), "NOT_RUN");
  EXPECT_TRUE(std::isfinite(updater.last_solver_wall_time()));
  EXPECT_GE(updater.last_solver_wall_time(), 0.0);
  EXPECT_EQ(updater.last_solver_attempted_step_count(),
            static_cast<size_t>(
                std::max(0, updater.last_solver_successful_step_count() + updater.last_solver_unsuccessful_step_count() - 1)));
  EXPECT_EQ(updater.last_solver_iteration_count(), updater.last_solver_attempted_step_count() + 1);
  EXPECT_EQ(updater.last_solver_action(), "MARGIN_SECOND_NEW");
  EXPECT_NE(updater.last_solver_stop_reason(), "NOT_RUN");
  EXPECT_FALSE(updater.last_solver_summary_message().empty());
  EXPECT_TRUE(updater.last_marginalization_attempted());
  EXPECT_TRUE(updater.last_marginalization_success());
  EXPECT_TRUE(std::isfinite(updater.last_marginalization_wall_time()));
  EXPECT_GE(updater.last_marginalization_wall_time(), 0.0);
  EXPECT_EQ(updater.last_marginalization_reason(), "SUCCESS");
  EXPECT_DOUBLE_EQ(updater.last_marginalization_target_timestamp(), target_timestamp);
  const std::vector<UpdaterOptimize::MarginalizationResult> marginalized = updater.consume_marginalization_results();
  ASSERT_EQ(marginalized.size(), 1u);
  EXPECT_EQ(marginalized.front().mode, StreamVinsMarginalization::MARGIN_SECOND_NEW);
  EXPECT_DOUBLE_EQ(marginalized.front().timestamp, target_timestamp);
  EXPECT_TRUE(state->_clones_IMU.empty());
  EXPECT_EQ(updater.active_state_count(), 11u);

  ASSERT_TRUE(updater.commit_marginalized_state(target_timestamp, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.active_state_count(), 10u);
  EXPECT_EQ(updater.optimizer_state_view()->find_frame(target_timestamp), nullptr);
  EXPECT_TRUE(state->_imu->value().allFinite());
}

TEST(UpdaterOptimizeInitialization, AnchoredInverseDepthSecondNewSlideReanchorsRemovedHost) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;

  const ov_init::InitializationResult result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();

  const double target_timestamp =
      result.frames[result.frames.size() - 2].timestamp_cam;
  const double surviving_timestamp = result.frames.back().timestamp_cam;
  ASSERT_TRUE(updater.queue_marginalization(
      StreamVinsMarginalization::MARGIN_SECOND_NEW, target_timestamp));

  std::shared_ptr<State> state = optimizer_state(result);
  std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
  const auto hosted_feature =
      std::find_if(features.begin(), features.end(), [](const auto &feature) {
        return feature != nullptr && feature->featid == 100;
      });
  ASSERT_NE(hosted_feature, features.end());
  auto &timestamps = (*hosted_feature)->timestamps.at(0);
  auto &uvs = (*hosted_feature)->uvs.at(0);
  auto &uvs_norm = (*hosted_feature)->uvs_norm.at(0);
  ASSERT_EQ(timestamps.size(), result.frames.size());
  timestamps.erase(timestamps.begin(), timestamps.end() - 2);
  uvs.erase(uvs.begin(), uvs.end() - 2);
  uvs_norm.erase(uvs_norm.begin(), uvs_norm.end() - 2);

  updater.update(state, features);

  ASSERT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_DOUBLE_EQ(updater.landmark_anchor_timestamp_for_test(100),
                   surviving_timestamp);
  const std::vector<UpdaterOptimize::MarginalizationResult> marginalized =
      updater.consume_marginalization_results();
  ASSERT_EQ(marginalized.size(), 1u);
  EXPECT_EQ(marginalized.front().mode,
            StreamVinsMarginalization::MARGIN_SECOND_NEW);
  EXPECT_TRUE(marginalized.front().retired_feature_ids.empty());

  ASSERT_TRUE(updater.commit_marginalized_state(target_timestamp, &diagnostic))
      << diagnostic;
  const std::shared_ptr<const OptimizerStateView> post_slide_view =
      updater.optimizer_state_view();
  ASSERT_NE(post_slide_view, nullptr);
  EXPECT_EQ(post_slide_view->find_frame(target_timestamp), nullptr);
  const auto retained_landmark = std::find_if(
      post_slide_view->landmarks.begin(), post_slide_view->landmarks.end(),
      [](const OptimizerLandmarkState &landmark) {
        return landmark.feature_id == 100;
      });
  ASSERT_NE(retained_landmark, post_slide_view->landmarks.end());
  EXPECT_TRUE(retained_landmark->global_xyz.allFinite());
}

TEST(UpdaterOptimizeInitialization, StagedWindowRunsFirstSolveAndOldSlideWithoutSyntheticPrior) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;

  const ov_init::InitializationResult result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  ASSERT_TRUE(updater.prior_is_empty());
  const double target_timestamp = result.frames.front().timestamp_cam;
  ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, target_timestamp));

  StateOptions state_options;
  state_options.num_cameras = 1;
  std::shared_ptr<State> state = std::make_shared<State>(state_options);
  state->_timestamp = result.newest_timestamp;
  Eigen::Matrix<double, 16, 1> newest_imu;
  newest_imu << result.frames.back().q_GtoI, result.frames.back().p_IinG, result.frames.back().v_IinG,
      result.frames.back().bg, result.frames.back().ba;
  state->_imu->set_value(newest_imu);
  state->_cam_intrinsics.at(0)->set_value(result.calibration.cameras.front().intrinsics);
  state->_cam_intrinsics_cameras[0] = std::make_shared<ov_core::CamRadtan>(640, 480);
  ASSERT_TRUE(state->_clones_IMU.empty());

  std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
  updater.update(state, features);

  EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  const std::vector<UpdaterOptimize::MarginalizationResult> marginalized = updater.consume_marginalization_results();
  ASSERT_EQ(marginalized.size(), 1u);
  EXPECT_EQ(marginalized.front().mode, StreamVinsMarginalization::MARGIN_OLD);
  EXPECT_DOUBLE_EQ(marginalized.front().timestamp, target_timestamp);
  EXPECT_FALSE(updater.prior_is_empty());
  EXPECT_TRUE(state->_clones_IMU.empty());
  EXPECT_EQ(updater.active_state_count(), 11u);
  const Eigen::VectorXd prior_eigenvalues = updater.dynamic_prior_information_eigenvalues();
  ASSERT_GT(prior_eigenvalues.size(), 4);
  const double rank_tolerance = std::max(
      1e-8, std::numeric_limits<double>::epsilon() * static_cast<double>(prior_eigenvalues.size()) *
                prior_eigenvalues.cwiseAbs().maxCoeff());
  const int prior_rank = (prior_eigenvalues.array() > rank_tolerance).count();
  const int prior_nullity = prior_eigenvalues.size() - prior_rank;
  EXPECT_GE(prior_eigenvalues.minCoeff(), -rank_tolerance);
  EXPECT_GT(prior_rank, 0);
  EXPECT_GE(prior_nullity, 4) << "rank=" << prior_rank << " dimension=" << prior_eigenvalues.size()
                              << " tolerance=" << rank_tolerance;

  const MarginInfo *prior_before_restore = updater.prior_identity();
  // Publish the landmarks after the slide's re-anchoring, which moves them onto their new host rays.
  updater.republish_view_for_test();
  const std::shared_ptr<const OptimizerStateView> gauge_before = updater.optimizer_state_view();
  ASSERT_NE(gauge_before, nullptr);
  ASSERT_FALSE(gauge_before->frames.empty());
  const Eigen::Matrix3d oldest_rotation_before = ov_core::quat_2_Rot(gauge_before->frames.front().q_GtoI);
  const Eigen::Vector3d oldest_position_before = gauge_before->frames.front().p_IinG;

  updater.apply_global_gauge_drift(0.37, Eigen::Vector3d(3.0, -2.0, 1.0));
  const std::shared_ptr<const OptimizerStateView> gauge_drifted = updater.optimizer_state_view();
  ASSERT_NE(gauge_drifted, nullptr);
  ASSERT_FALSE(gauge_drifted->frames.empty());
  const Eigen::Matrix3d oldest_rotation_after = ov_core::quat_2_Rot(gauge_drifted->frames.front().q_GtoI);
  const Eigen::Vector3d oldest_position_after = gauge_drifted->frames.front().p_IinG;
  const Eigen::Matrix3d body_to_global_before = oldest_rotation_before.transpose();
  const Eigen::Matrix3d body_to_global_after = oldest_rotation_after.transpose();
  const double yaw_before = std::atan2(body_to_global_before(1, 0), body_to_global_before(0, 0));
  const double yaw_after = std::atan2(body_to_global_after(1, 0), body_to_global_after(0, 0));
  const Eigen::Matrix3d global_restore = ov_core::rot_z(yaw_before - yaw_after);
  const Eigen::Matrix3d anchor_rotation_during_solve = updater.installed_anchor_rotation();
  const Eigen::Vector3d anchor_position_during_solve = updater.installed_anchor_position();
  const Eigen::Matrix3d expected_anchor_rotation = anchor_rotation_during_solve * global_restore.transpose();
  const Eigen::Vector3d expected_anchor_position =
      global_restore * (anchor_position_during_solve - oldest_position_after) + oldest_position_before;

  updater.restore_global_gauge_for_test(oldest_rotation_before, oldest_position_before);

  const std::shared_ptr<const OptimizerStateView> gauge_after = updater.optimizer_state_view();
  ASSERT_NE(gauge_after, nullptr);
  ASSERT_EQ(gauge_after->frames.size(), gauge_before->frames.size());
  ASSERT_EQ(gauge_after->landmarks.size(), gauge_before->landmarks.size());
  for (size_t index = 0; index < gauge_before->frames.size(); ++index) {
    EXPECT_TRUE(ov_core::quat_2_Rot(gauge_after->frames[index].q_GtoI)
                    .isApprox(ov_core::quat_2_Rot(gauge_before->frames[index].q_GtoI), 1e-10));
    EXPECT_TRUE(gauge_after->frames[index].p_IinG.isApprox(gauge_before->frames[index].p_IinG, 1e-10));
    EXPECT_TRUE(gauge_after->frames[index].v_IinG.isApprox(gauge_before->frames[index].v_IinG, 1e-10));
  }
  for (size_t index = 0; index < gauge_before->landmarks.size(); ++index) {
    EXPECT_EQ(gauge_after->landmarks[index].feature_id, gauge_before->landmarks[index].feature_id);
    EXPECT_TRUE(gauge_after->landmarks[index].global_xyz.isApprox(gauge_before->landmarks[index].global_xyz, 1e-10));
  }
  EXPECT_TRUE(updater.installed_anchor_rotation().isApprox(expected_anchor_rotation, 1e-10));
  EXPECT_TRUE(updater.installed_anchor_position().isApprox(expected_anchor_position, 1e-10))
      << "expected=" << expected_anchor_position.transpose()
      << " after=" << updater.installed_anchor_position().transpose();
  EXPECT_EQ(updater.prior_identity(), prior_before_restore);

  ASSERT_TRUE(updater.commit_marginalized_state(target_timestamp, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.active_state_count(), 10u);
  EXPECT_EQ(updater.optimizer_state_view()->find_frame(target_timestamp), nullptr);
  EXPECT_TRUE(state->_imu->value().allFinite());
}

TEST(UpdaterOptimizeInitialization, AnchoredInverseDepthOldSlideEliminatesScalarAndReanchorsLikeVins) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;

  const ov_init::InitializationResult result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  EXPECT_FALSE(updater.inverse_depth_initialized_for_test(100));
  ASSERT_TRUE(updater.queue_marginalization(
      StreamVinsMarginalization::MARGIN_OLD, result.oldest_timestamp));

  std::shared_ptr<State> state = optimizer_state(result);
  std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
  updater.update(state, features);

  ASSERT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_EQ(updater.last_klt_reprojection_factor_count(),
            result.landmarks.size() * (result.solve_state_capacity - 1));
  EXPECT_EQ(updater.last_marginalized_klt_factor_count(),
            result.landmarks.size() * (result.solve_state_capacity - 1));
  ASSERT_TRUE(updater.inverse_depth_initialized_for_test(100));
  EXPECT_DOUBLE_EQ(updater.landmark_anchor_timestamp_for_test(100), 2.0);

  const std::shared_ptr<const OptimizerStateView> before_reanchor_view =
      updater.optimizer_state_view();
  ASSERT_NE(before_reanchor_view, nullptr);
  const std::vector<UpdaterOptimize::LandmarkSnapshot> after_reanchor =
      updater.landmark_snapshot();
  ASSERT_EQ(after_reanchor.size(), before_reanchor_view->landmarks.size());
  for (const UpdaterOptimize::LandmarkSnapshot &landmark : after_reanchor) {
    const auto before = std::find_if(
        before_reanchor_view->landmarks.begin(), before_reanchor_view->landmarks.end(),
        [&](const OptimizerLandmarkState &candidate) {
          return candidate.feature_id == landmark.feature_id;
        });
    ASSERT_NE(before, before_reanchor_view->landmarks.end());
    EXPECT_TRUE(landmark.xyz.isApprox(before->global_xyz, 1e-5))
        << "feature=" << landmark.feature_id << " before="
        << before->global_xyz.transpose() << " after=" << landmark.xyz.transpose();
  }

  const std::vector<UpdaterOptimize::MarginalizationResult> marginalized =
      updater.consume_marginalization_results();
  ASSERT_EQ(marginalized.size(), 1u);
  EXPECT_TRUE(marginalized.front().retired_feature_ids.empty());
  ASSERT_TRUE(updater.commit_marginalized_state(result.oldest_timestamp, &diagnostic))
      << diagnostic;
  EXPECT_EQ(updater.active_state_count(), 10u);
  EXPECT_EQ(updater.optimizer_state_view()->find_frame(result.oldest_timestamp), nullptr);
  EXPECT_EQ(updater.optimizer_state_view()->landmarks.size(), result.landmarks.size());
}

TEST(UpdaterOptimizeInitialization, CameraFormScaleConstraintLinksTheDepthScalesToThePoseScale) {
  for (const bool filtered : {false, true}) {
    UpdaterOptions options;
    ExposedInitializationUpdater updater(options);
    updater.max_iterations = 5;
    updater.max_solver_time = 1.0;
    updater.scale_random_walk_sigma = 0.02;
    updater.depth_scale.link_sigma = 0.05;
    if (filtered)
      updater.scale_filter_initial_sigma = 0.5;

    const ov_init::InitializationResult result = stationary_result();
      std::string diagnostic;
    ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
    updater.commit_staged_initialization();
    updater.feed_dense_observation();

    // The model's camera-local depth of every landmark at two inference frames, 3 % short of the pose scale.
    const std::array<double, 2> inference_times = {5.0, 6.0};
    for (const double timestamp : inference_times) {
      for (const ov_init::InitializedLandmark &landmark : result.landmarks) {
        StreamDepthSample sample;
        sample.depth_camera = landmark.global_xyz.z() / (result.gauge.metric_scale * 0.97);
        sample.confidence = 1.0f;
        ASSERT_TRUE(updater.set_feature_depth_sample(timestamp, landmark.feature_id, sample));
      }
    }
    ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, result.oldest_timestamp));

    std::shared_ptr<State> state = optimizer_state(result);
    std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
    updater.update(state, features);

    EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
    EXPECT_GT(updater.last_dense_factor_count(), 0u) << "the Feature-Free factors stay";
    EXPECT_EQ(updater.last_depth_scale_factor_count(), inference_times.size() * result.landmarks.size());
    EXPECT_EQ(updater.last_depth_scale_link_factor_count(), inference_times.size());
    if (!filtered) {
      EXPECT_NEAR(updater.last_scale_random_walk_sigma(),
                  0.02 * std::sqrt(result.newest_timestamp - result.oldest_timestamp), 1e-12)
          << "before the first solve the window span stands in for the elapsed time";
      EXPECT_TRUE(std::isnan(updater.scale_filter_sigma()));
    } else {
      // Before the first solve the variance is sigma_0^2 and the newest clone interval stands in for the time
      // between solves, so the prior is sqrt(N) narrower than the predicted standard deviation.
      std::vector<double> frame_times;
      for (const auto &frame : result.frames)
        frame_times.push_back(frame.timestamp_cam);
      std::sort(frame_times.begin(), frame_times.end());
      ASSERT_GT(frame_times.size(), 1u);
      const double interval = frame_times.back() - frame_times[frame_times.size() - 2];
      const double predicted_variance = 0.25 + 0.02 * 0.02 * interval;
      const double solve_count = (frame_times.back() - frame_times.front()) / interval;
      EXPECT_NEAR(updater.last_scale_random_walk_sigma(), std::sqrt(predicted_variance / solve_count), 1e-9);
      EXPECT_NEAR(updater.scale_filter_sigma(), std::sqrt(1.0 / (1.0 / predicted_variance + 1.0 / (solve_count * 0.03 * 0.03))),
                  1e-9)
          << "the solve observed the scale, so the window is credited with the default 3 %";
    }
  }
}

TEST(UpdaterOptimizeInitialization, KltOnlySolveSynchronizesPointcloudAnchorBeforeOldestMarginalization) {
  {
    UpdaterOptions options;
    ExposedInitializationUpdater updater(options);
    updater.max_iterations = 5;
    updater.max_solver_time = 1.0;

    ov_init::InitializationResult result = stationary_result();
    result.model_anchor.R_C0toCa = ov_core::exp_so3(Eigen::Vector3d(0.2, -0.1, 0.3));
    result.model_anchor.p_CainC0 = Eigen::Vector3d(0.4, -0.3, 0.2);
    std::string diagnostic;
    ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
    updater.commit_staged_initialization();
    const Eigen::Matrix3d stale_anchor_rotation =
        Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX()).toRotationMatrix() *
        Eigen::AngleAxisd(-0.08, Eigen::Vector3d::UnitY()).toRotationMatrix();
    updater.set_anchor(stale_anchor_rotation, Eigen::Vector3d(0.4, -0.3, 0.2), result.oldest_timestamp);
    const OptimizerFrameState *anchor_frame_before = updater.optimizer_state_view()->find_frame(result.oldest_timestamp);
    ASSERT_NE(anchor_frame_before, nullptr);
    const UpdaterOptimize::PointcloudContextSnapshot stale_context = updater.pointcloud_context_snapshot();
    EXPECT_FALSE(stale_context.R_GtoI0.isApprox(ov_core::quat_2_Rot(anchor_frame_before->q_GtoI), 1e-10));
    EXPECT_FALSE(stale_context.p_I0inG.isApprox(anchor_frame_before->p_IinG, 1e-10));
    ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, result.oldest_timestamp));

    std::shared_ptr<State> state = optimizer_state(result);
    std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
    updater.update(state, features);

    EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
    EXPECT_GT(updater.last_klt_reprojection_factor_count(), 0u);
    EXPECT_EQ(updater.last_dense_factor_count(), 0u);
    const std::shared_ptr<const OptimizerStateView> view = updater.optimizer_state_view();
    ASSERT_NE(view, nullptr);
    const OptimizerFrameState *anchor_frame = view->find_frame(result.oldest_timestamp);
    ASSERT_NE(anchor_frame, nullptr);
    const Eigen::Matrix3d optimized_anchor_rotation = ov_core::quat_2_Rot(anchor_frame->q_GtoI);
    const Eigen::Vector3d optimized_anchor_position = anchor_frame->p_IinG;
    const UpdaterOptimize::PointcloudContextSnapshot context = updater.pointcloud_context_snapshot();
    EXPECT_TRUE(context.R_GtoI0.isApprox(optimized_anchor_rotation, 1e-10));
    EXPECT_TRUE(context.p_I0inG.isApprox(optimized_anchor_position, 1e-10));
    const std::vector<UpdaterOptimize::MarginalizationResult> marginalized = updater.consume_marginalization_results();
    ASSERT_EQ(marginalized.size(), 1u);
    EXPECT_DOUBLE_EQ(marginalized.front().timestamp, result.oldest_timestamp);
    ASSERT_TRUE(updater.commit_marginalized_state(result.oldest_timestamp, &diagnostic)) << diagnostic;
    EXPECT_EQ(updater.optimizer_state_view()->find_frame(result.oldest_timestamp), nullptr);
    const UpdaterOptimize::PointcloudContextSnapshot context_after_commit = updater.pointcloud_context_snapshot();
    EXPECT_TRUE(context_after_commit.R_GtoI0.isApprox(optimized_anchor_rotation, 1e-10));
    EXPECT_TRUE(context_after_commit.p_I0inG.isApprox(optimized_anchor_position, 1e-10));
    EXPECT_FALSE(updater.synchronize_anchor_for_test());
    EXPECT_TRUE(context_after_commit.model_anchor.R_C0toCa.isApprox(result.model_anchor.R_C0toCa, 0.0));
    EXPECT_TRUE(context_after_commit.model_anchor.p_CainC0.isApprox(result.model_anchor.p_CainC0, 0.0));
    EXPECT_DOUBLE_EQ(context_after_commit.model_anchor.timestamp_cam, result.oldest_timestamp);
    EXPECT_TRUE(updater.pointcloud_sim3_delta_rotation().isApprox(result.model_anchor.R_C0toCa.transpose(), 1e-12));
    EXPECT_TRUE(updater.pointcloud_sim3_delta_translation_model_units().isApprox(result.model_anchor.p_CainC0, 0.0));
  }
}

TEST(UpdaterOptimizeInitialization, ModelPriorExclusionDiscardsDenseFactorsWhileKeepingKltHistory) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;

  const ov_init::InitializationResult result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();

  const Eigen::Vector4d intrinsics = result.calibration.cameras.front().intrinsics.head<4>();
  constexpr size_t dense_sample_count = 8;
  std::map<double, UpdaterOptimize::PointObsVector> dense_observations;
  for (size_t index = 0; index < dense_sample_count; ++index) {
    UpdaterOptimize::PointObs observation;
    observation.p_c0 = Eigen::Vector3d(0.15 * static_cast<double>(index % 4) - 0.2,
                                       0.18 * static_cast<double>(index / 4) - 0.09,
                                       3.5 + 0.1 * static_cast<double>(index));
    observation.uv = Eigen::Vector2d(intrinsics.x() * observation.p_c0.x() / observation.p_c0.z() + intrinsics.z(),
                                     intrinsics.y() * observation.p_c0.y() / observation.p_c0.z() + intrinsics.w());
    observation.conf = 1.0;
    const double timestamp = index < dense_sample_count / 2 ? result.oldest_timestamp : result.frames[1].timestamp_cam;
    dense_observations[timestamp].push_back(observation);
  }
  for (auto &frame_observations : dense_observations)
    updater.set_keyframe_pc_obs(frame_observations.first, std::move(frame_observations.second));
  ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, result.oldest_timestamp));

  std::shared_ptr<State> state = optimizer_state(result);
  std::vector<std::shared_ptr<ov_core::Feature>> features = feature_tracks(result);
  updater.update(state, features);

  EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_EQ(updater.last_dense_factor_count(), dense_sample_count) << "dense factors must remain active in the live solve";
  EXPECT_GT(updater.last_marginalized_klt_factor_count(), 0u);
  EXPECT_EQ(updater.last_marginalized_model_factor_count(), 0u);
  EXPECT_EQ(updater.last_discarded_model_factor_count(), dense_sample_count / 2);
  EXPECT_EQ(updater.last_marginalized_visual_factor_count(), updater.last_marginalized_klt_factor_count());

  const std::vector<UpdaterOptimize::MarginalizationResult> marginalized = updater.consume_marginalization_results();
  ASSERT_EQ(marginalized.size(), 1u);
  ASSERT_TRUE(updater.commit_marginalized_state(marginalized.front().timestamp, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.dense_observation_count(), 0u) << "the retired frame's dense observations leave with it";
}

TEST(UpdaterOptimizeInitialization, RelativeTranslationLiveOldDiscardAndRetirement) {
  {
    {
      UpdaterOptions options;
      ExposedInitializationUpdater updater(options);
      updater.max_iterations = 5;
      updater.max_solver_time = 1.0;
      const ov_init::InitializationResult result = stationary_result();
      std::string diagnostic;
      ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
      updater.commit_staged_initialization();
      updater.feed_dense_observation();
      ASSERT_TRUE(updater.record_model_relative_translation_pose(1.0, result.model_session_epoch,
          Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), &diagnostic)) << diagnostic;
      ASSERT_TRUE(updater.record_model_relative_translation_pose(2.0, result.model_session_epoch,
          Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.04, 0.0, 0.0), &diagnostic)) << diagnostic;
      ASSERT_EQ(updater.pending_model_relative_translations(), 1u);
      ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, 1.0));
      auto state = optimizer_state(result);
      auto features = feature_tracks(result);
      updater.update(state, features);
      EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
      EXPECT_EQ(updater.last_model_relative_translation_factor_count(), 1u);
      EXPECT_EQ(updater.last_marginalized_relative_translation_factor_count(), 0u);
      EXPECT_EQ(updater.last_discarded_relative_translation_factor_count(), 1u);
      ASSERT_EQ(updater.consume_marginalization_results().size(), 1u);
      EXPECT_EQ(updater.pending_model_relative_translations(), 1u);
      ASSERT_TRUE(updater.commit_marginalized_state(1.0, &diagnostic)) << diagnostic;
      EXPECT_EQ(updater.pending_model_relative_translations(), 0u);
      EXPECT_FALSE(updater.record_model_relative_translation_pose(1.0, result.model_session_epoch,
          Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero()));
      updater.reset();
      EXPECT_EQ(updater.pending_model_relative_translations(), 0u);
      EXPECT_EQ(updater.last_model_relative_translation_factor_count(), 0u);
    }
  }
}

TEST(UpdaterOptimizeInitialization, RelativeTranslationSecondNewDiscardsWithoutReconnecting) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;
  const ov_init::InitializationResult result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  for (double t : {9.0, 10.0})
    ASSERT_TRUE(updater.record_model_relative_translation_pose(t, result.model_session_epoch,
        Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.04 * t, 0.0, 0.0)));
  ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_SECOND_NEW, 10.0));
  auto state = optimizer_state(result);
  auto features = feature_tracks(result);
  updater.update(state, features);
  EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_EQ(updater.last_model_relative_translation_factor_count(), 1u);
  EXPECT_EQ(updater.last_discarded_relative_translation_factor_count(), 1u);
  ASSERT_EQ(updater.consume_marginalization_results().size(), 1u);
  ASSERT_TRUE(updater.commit_marginalized_state(10.0, &diagnostic)) << diagnostic;
  EXPECT_EQ(updater.pending_model_relative_translations(), 0u);
  ASSERT_TRUE(updater.record_model_relative_translation_pose(11.0, result.model_session_epoch,
      Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.44, 0.0, 0.0)));
  EXPECT_EQ(updater.pending_model_relative_translations(), 0u);
}

TEST(UpdaterOptimizeInitialization, RelativeTranslationRejectsUnavailableSourcesAndEpochs) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  const auto add = [&](double t, uint32_t epoch) {
    return updater.record_model_relative_translation_pose(t, epoch, Eigen::Matrix3d::Identity(), Eigen::Vector3d(t, 0.0, 0.0));
  };
  EXPECT_FALSE(add(1.0, 0));
  const auto result = stationary_result();
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result)));
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  EXPECT_FALSE(add(1.0, result.model_session_epoch + 1));
  EXPECT_FALSE(add(20.0, result.model_session_epoch));
  ASSERT_TRUE(add(1.0, result.model_session_epoch));
  updater.mark_state_marginalized(2.0);
  EXPECT_FALSE(add(2.0, result.model_session_epoch));
  EXPECT_EQ(updater.pending_model_relative_translations(), 0u);
}

TEST(UpdaterOptimizeInitialization, RelativeTranslationAndSourceSim3CoexistWithInverseDepth) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;
  const auto result = stationary_result();
  std::string diagnostic;
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result), &diagnostic)) << diagnostic;
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  for (double t : {1.0, 2.0})
    ASSERT_TRUE(updater.record_model_relative_translation_pose(t, result.model_session_epoch,
        Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.04 * t, 0.0, 0.0)));
  ASSERT_TRUE(updater.queue_marginalization(StreamVinsMarginalization::MARGIN_OLD, 1.0));
  auto state = optimizer_state(result);
  auto features = feature_tracks(result);
  updater.update(state, features);
  EXPECT_FALSE(updater.graph_reset_required()) << updater.graph_reset_reason();
  EXPECT_GT(updater.last_dense_factor_count(), 0u);
  EXPECT_EQ(updater.last_model_relative_translation_factor_count(), 1u);
  EXPECT_EQ(updater.last_marginalized_model_factor_count(), 0u);
  EXPECT_TRUE(std::isfinite(updater.pointcloud_context_snapshot().metric_scale));
  ASSERT_EQ(updater.consume_marginalization_results().size(), 1u);
  ASSERT_TRUE(updater.commit_marginalized_state(1.0));
  EXPECT_EQ(updater.pending_model_relative_translations(), 0u);
}

TEST(UpdaterOptimizeInitialization, RelativeTranslationSurvivesFailedMarginalization) {
  UpdaterOptions options;
  ExposedInitializationUpdater updater(options);
  updater.max_iterations = 5;
  updater.max_solver_time = 1.0;
  const auto result = stationary_result();
  ASSERT_TRUE(updater.stage_initialization(result, one_slide_target(result)));
  updater.commit_staged_initialization();
  updater.feed_dense_observation();
  for (double t : {1.0, 2.0})
    ASSERT_TRUE(updater.record_model_relative_translation_pose(t, result.model_session_epoch,
        Eigen::Matrix3d::Identity(), Eigen::Vector3d(0.04 * t, 0.0, 0.0)));
  updater.clear_imu_for_test();
  EXPECT_FALSE(updater.attempt_oldest_marginalization_for_test());
  EXPECT_TRUE(updater.consume_marginalization_results().empty());
  EXPECT_FALSE(updater.commit_marginalized_state(1.0));
  EXPECT_EQ(updater.pending_model_relative_translations(), 1u);
}

TEST(UpdaterOptimizeInitialization, ProjectedGaugeYawStaysDefinedWhenBodyXIsAlongGravity) {
  const double degree = std::acos(-1.0) / 180.0;
  const double drift = 0.37;
  // ScaRF mounting: body x is the camera's up axis, here 1 deg from gravity. The solve tilts the oldest body by
  // 0.3 deg (gravity-observable) and the gauge drifts by 0.37 rad about gravity; the restore must undo the drift.
  const Eigen::Matrix3d before = Eigen::AngleAxisd(-(90.0 - 1.0) * degree, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Matrix3d after = ov_core::rot_z(drift) *
                                Eigen::AngleAxisd(0.3 * degree, Eigen::Vector3d::UnitX()).toRotationMatrix() * before;
  ASSERT_GT(before(2, 0), std::cos(1.5 * degree)) << "body x must lie close to gravity";
  EXPECT_NEAR(UpdaterOptimize::global_gauge_restore_yaw(before, after), -drift, 1e-6);

  const Eigen::Matrix3d level = Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Matrix3d level_after = ov_core::rot_z(drift) *
                                      Eigen::AngleAxisd(0.3 * degree, Eigen::Vector3d::UnitX()).toRotationMatrix() * level;
  EXPECT_NEAR(UpdaterOptimize::global_gauge_restore_yaw(level, level_after), -drift, 1e-6);
  // A pure gauge rotation is undone exactly.
  EXPECT_NEAR(UpdaterOptimize::global_gauge_restore_yaw(before, ov_core::rot_z(-1.2) * before), 1.2, 1e-12);
}

TEST(UpdaterOptimizeInitialization, TimeOffsetReprojectionMatchesBaseAndFiniteDifferences) {
  const Eigen::Vector2d uv(330.0, 250.0);
  const Eigen::Vector3d bearing = Eigen::Vector3d(0.1, -0.05, 1.0).normalized();
  const Eigen::Vector4d q_ItoC = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.02, -0.01, 0.03)));
  const Eigen::Vector3d p_IinC(0.01, -0.02, 0.015);
  const Eigen::Vector3d omega_h(0.3, -0.5, 0.8), omega_t(-0.6, 0.2, 0.4);
  std::vector<std::vector<double>> blocks = {
      std::vector<double>(4), {0.1, -0.2, 0.3}, std::vector<double>(4), {0.15, -0.18, 0.32}, {0.4},
      std::vector<double>(4), {p_IinC.x(), p_IinC.y(), p_IinC.z()}, {460.0, 458.0, 320.0, 240.0, 0.03, -0.01, 0.002, 0.0},
      {0.004}};
  const Eigen::Vector3d v_h(0.4, 0.1, -0.2), v_t(-0.3, 0.25, 0.1);
  const Eigen::Vector4d q_h = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.05, 0.02, -0.03)));
  const Eigen::Vector4d q_t = ov_core::rot_2_quat(ov_core::exp_so3(Eigen::Vector3d(0.08, -0.01, -0.06)));
  for (int j = 0; j < 4; ++j) {
    blocks[0][j] = q_h(j);
    blocks[2][j] = q_t(j);
    blocks[5][j] = q_ItoC(j);
  }
  Factor_ImageReprojAnchoredInverseDepthTd factor(uv, 1.0, true, bearing, q_ItoC, p_IinC, omega_h, omega_t, v_h, v_t);
  Factor_ImageReprojAnchoredInverseDepth base(uv, 1.0, true, bearing, q_ItoC, p_IinC, false);
  const auto evaluate = [&](const std::vector<std::vector<double>> &b, Eigen::Vector2d &r, double **jac) {
    std::vector<const double *> ptr;
    for (const auto &block : b)
      ptr.push_back(block.data());
    return factor.Evaluate(ptr.data(), r.data(), jac);
  };

  // With a zero correction the factor is the base factor.
  auto zero = blocks;
  zero[8][0] = 0.0;
  Eigen::Vector2d r_td, r_base;
  ASSERT_TRUE(evaluate(zero, r_td, nullptr));
  std::vector<const double *> base_ptr;
  for (int k = 0; k < 8; ++k)
    base_ptr.push_back(zero[k].data());
  ASSERT_TRUE(base.Evaluate(base_ptr.data(), r_base.data(), nullptr));
  EXPECT_TRUE(r_td.isApprox(r_base, 1e-12));

  // Analytic Jacobians against central differences; quaternions use the local left JPL perturbation. The
  // camera model projects in single precision, so the steps stay well above its rounding (~3e-5 px).
  const std::vector<int> sizes = {4, 3, 4, 3, 1, 4, 3, 8, 1};
  std::vector<std::vector<double>> jac_storage;
  std::vector<double *> jac;
  for (int size : sizes) {
    jac_storage.emplace_back(2 * size, 0.0);
    jac.push_back(jac_storage.back().data());
  }
  Eigen::Vector2d r0;
  ASSERT_TRUE(evaluate(blocks, r0, jac.data()));
  for (int k : {0, 1, 2, 3, 4, 8}) {
    const bool quaternion = sizes[k] == 4;
    const int dof = quaternion ? 3 : sizes[k];
    const double h = k == 8 ? 1e-4 : 1e-3;
    for (int d = 0; d < dof; ++d) {
      auto plus = blocks, minus = blocks;
      if (quaternion) {
        Eigen::Vector3d theta = Eigen::Vector3d::Zero();
        theta(d) = h;
        const Eigen::Vector4d q = Eigen::Map<const Eigen::Vector4d>(blocks[k].data());
        const Eigen::Vector4d qp = ov_core::rot_2_quat(ov_core::exp_so3(-theta) * ov_core::quat_2_Rot(q));
        const Eigen::Vector4d qm = ov_core::rot_2_quat(ov_core::exp_so3(theta) * ov_core::quat_2_Rot(q));
        for (int j = 0; j < 4; ++j) {
          plus[k][j] = qp(j);
          minus[k][j] = qm(j);
        }
      } else {
        plus[k][d] += h;
        minus[k][d] -= h;
      }
      Eigen::Vector2d rp, rm;
      ASSERT_TRUE(evaluate(plus, rp, nullptr));
      ASSERT_TRUE(evaluate(minus, rm, nullptr));
      const Eigen::Vector2d numeric = (rp - rm) / (2.0 * h);
      const Eigen::Vector2d analytic(jac[k][d], jac[k][sizes[k] + d]);
      EXPECT_NEAR(analytic(0), numeric(0), 2e-3 * std::max(1.0, numeric.norm())) << "block " << k << " dof " << d;
      EXPECT_NEAR(analytic(1), numeric(1), 2e-3 * std::max(1.0, numeric.norm())) << "block " << k << " dof " << d;
    }
  }
}

} // namespace
} // namespace ov_msckf

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
