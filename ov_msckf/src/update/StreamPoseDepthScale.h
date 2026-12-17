#ifndef OV_MSCKF_STREAM_POSE_DEPTH_SCALE_H
#define OV_MSCKF_STREAM_POSE_DEPTH_SCALE_H

#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>

#include <Eigen/Eigen>

namespace ov_msckf {

/// One model prediction's Pose-derived Depth scale decision.
struct StreamPoseDepthScaleRecord {
  enum class Decision : int { NO_PREVIOUS_PAIR = 0, ACCEPTED = 1, NO_ADMISSIBLE_STEP = 2, OUT_OF_ORDER = 3, INVALID_INPUT = 4 };

  double timestamp = -1.0;
  uint32_t session_epoch = 0;
  bool step_available = false; ///< Both VIO camera centres came from the same optimizer snapshot.
  double vio_displacement_m = std::numeric_limits<double>::quiet_NaN();
  double model_displacement = std::numeric_limits<double>::quiet_NaN();
  bool step_admissible = false;
  int window_admissible_steps = 0;
  double window_scale = std::numeric_limits<double>::quiet_NaN();
  double applied_scale = std::numeric_limits<double>::quiet_NaN();
  bool applied_valid = false;
  Decision decision = Decision::NO_PREVIOUS_PAIR;
};

/**
 * @brief Causal Pose-derived Depth scale with a sliding path-length window.
 *
 * For consecutive model predictions in one model session, dv is the VIO camera-centre displacement in metres and dh the model
 * camera-centre displacement in model output units. A step is admissible when dv, dh and
 * dv/dh are finite and positive and dv >= minimum_vio_displacement_m (inclusive). The applied
 * scale is sum(dv)/sum(dh) over admissible steps among the last window_intervals intervals;
 * without one, the last applied scale is held, and before the first there is none. One
 * interval reproduces the single-pair motion-only hold. A new model session restarts the
 * timeline because its output units may differ. Both VIO centres of a step are read from one
 * optimizer snapshot when the newer prediction arrives; a missing centre makes the step
 * inadmissible. Every complete prediction enters the timeline, including one that arrives
 * too late for the graph, so its Depth frame takes the window's scale or the held one.
 * The scale converts camera-local model Depth only and never changes the estimator.
 * Manager-thread only.
 */
class StreamPoseDepthScale {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  using CameraCentreLookup = std::function<bool(double timestamp, Eigen::Vector3d *p_CinG)>;

  int window_intervals = 20;
  double minimum_vio_displacement_m = 0.05;

  /// Start an empty timeline for this model session.
  void reset(uint32_t session_epoch) {
    session_epoch_ = session_epoch;
    started_ = true;
    previous_timestamp_ = -1.0;
    previous_p_CinC0_.setZero();
    steps_.clear();
    applied_scale_ = std::numeric_limits<double>::quiet_NaN();
    applied_valid_ = false;
  }

  /// Returns false and leaves the timeline unchanged for invalid options, inputs or out-of-order predictions.
  bool add(double timestamp, uint32_t session_epoch, const Eigen::Vector3d &p_CinC0, const CameraCentreLookup &vio_centre,
           StreamPoseDepthScaleRecord *record) {
    StreamPoseDepthScaleRecord result;
    result.timestamp = timestamp;
    result.session_epoch = session_epoch;
    if (window_intervals < 1 || !std::isfinite(minimum_vio_displacement_m) || minimum_vio_displacement_m <= 0.0 ||
        !std::isfinite(timestamp) || !p_CinC0.allFinite()) {
      result.decision = StreamPoseDepthScaleRecord::Decision::INVALID_INPUT;
      result.applied_scale = applied_scale_;
      result.applied_valid = applied_valid_;
      if (record)
        *record = result;
      return false;
    }
    if (!started_ || session_epoch != session_epoch_)
      reset(session_epoch);
    if (previous_timestamp_ >= 0.0 && timestamp <= previous_timestamp_ + 1e-9) {
      result.decision = StreamPoseDepthScaleRecord::Decision::OUT_OF_ORDER;
      result.applied_scale = applied_scale_;
      result.applied_valid = applied_valid_;
      if (record)
        *record = result;
      return false;
    }

    if (previous_timestamp_ < 0.0) {
      result.decision = StreamPoseDepthScaleRecord::Decision::NO_PREVIOUS_PAIR;
    } else {
      Step step;
      step.model = (p_CinC0 - previous_p_CinC0_).norm();
      Eigen::Vector3d current = Eigen::Vector3d::Zero();
      Eigen::Vector3d previous = Eigen::Vector3d::Zero();
      step.available = vio_centre && vio_centre(timestamp, &current) && vio_centre(previous_timestamp_, &previous) &&
                       current.allFinite() && previous.allFinite();
      if (step.available)
        step.vio = (current - previous).norm();
      step.admissible = step.available && admissible(step.vio, step.model);
      steps_.push_back(step);
      while (static_cast<int>(steps_.size()) > window_intervals)
        steps_.pop_front();

      result.step_available = step.available;
      result.vio_displacement_m = step.vio;
      result.model_displacement = step.model;
      result.step_admissible = step.admissible;

      double vio_sum = 0.0;
      double model_sum = 0.0;
      for (const Step &entry : steps_) {
        if (!entry.admissible)
          continue;
        vio_sum += entry.vio;
        model_sum += entry.model;
        result.window_admissible_steps++;
      }
      const double candidate = result.window_admissible_steps > 0 ? vio_sum / model_sum
                                                                  : std::numeric_limits<double>::quiet_NaN();
      if (result.window_admissible_steps > 0 && std::isfinite(candidate) && candidate > 0.0) {
        result.window_scale = candidate;
        applied_scale_ = candidate;
        applied_valid_ = true;
        result.decision = StreamPoseDepthScaleRecord::Decision::ACCEPTED;
      } else {
        result.decision = StreamPoseDepthScaleRecord::Decision::NO_ADMISSIBLE_STEP;
      }
    }
    previous_timestamp_ = timestamp;
    previous_p_CinC0_ = p_CinC0;
    result.applied_scale = applied_scale_;
    result.applied_valid = applied_valid_;
    if (record)
      *record = result;
    return true;
  }

  bool valid() const { return applied_valid_; }
  double scale() const { return applied_scale_; }
  uint32_t session_epoch() const { return session_epoch_; }

private:
  struct Step {
    bool available = false;
    bool admissible = false;
    double vio = std::numeric_limits<double>::quiet_NaN();
    double model = std::numeric_limits<double>::quiet_NaN();
  };

  bool admissible(double vio, double model) const {
    if (!std::isfinite(vio) || !std::isfinite(model) || vio <= 0.0 || model <= 0.0)
      return false;
    const double ratio = vio / model;
    if (!std::isfinite(ratio) || ratio <= 0.0)
      return false;
    return vio >= minimum_vio_displacement_m;
  }

  bool started_ = false;
  uint32_t session_epoch_ = 0;
  double previous_timestamp_ = -1.0;
  Eigen::Vector3d previous_p_CinC0_ = Eigen::Vector3d::Zero();
  std::deque<Step> steps_;
  double applied_scale_ = std::numeric_limits<double>::quiet_NaN();
  bool applied_valid_ = false;
};

} // namespace ov_msckf

#endif // OV_MSCKF_STREAM_POSE_DEPTH_SCALE_H
