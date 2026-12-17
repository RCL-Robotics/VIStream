#ifndef OV_MSCKF_CAMERAUPDATESCHEDULER_H
#define OV_MSCKF_CAMERAUPDATESCHEDULER_H

#include <algorithm>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <utility>

namespace ov_msckf {

/**
 * @brief Serializes camera-queue processing against the latest IMU timestamp.
 *
 * The callback runs on the notifying thread. Camera notifications reuse the newest
 * IMU watermark so a late camera can be processed without waiting for another IMU callback.
 */
class CameraUpdateScheduler {

public:
  using UpdateCallback = std::function<void(double)>;
  using ErrorCallback = std::function<void(const std::string &)>;

  explicit CameraUpdateScheduler(UpdateCallback update_callback, ErrorCallback error_callback = ErrorCallback())
      : update_callback_(std::move(update_callback)), error_callback_(std::move(error_callback)) {}

  ~CameraUpdateScheduler() { shutdown(); }

  CameraUpdateScheduler(const CameraUpdateScheduler &) = delete;
  CameraUpdateScheduler &operator=(const CameraUpdateScheduler &) = delete;

  /// Publish a newer IMU watermark and request camera-queue processing.
  void update_imu_watermark(double timestamp) {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (stopping_)
        return;
      latest_imu_watermark_ = has_imu_watermark_ ? std::max(latest_imu_watermark_, timestamp) : timestamp;
      has_imu_watermark_ = true;
    }
    dispatch_notification();
  }

  /// Request processing after a camera enqueue using the current IMU watermark.
  void notify_camera() {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (stopping_ || !has_imu_watermark_)
        return;
    }
    dispatch_notification();
  }

  /// Stop accepting work and wait for any running callback. Safe to call repeatedly.
  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      stopping_ = true;
    }
    std::lock_guard<std::mutex> callback_lock(callback_mutex_);
  }

private:
  void dispatch_notification() {
    std::lock_guard<std::mutex> callback_lock(callback_mutex_);
    double watermark = 0.0;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (stopping_ || !has_imu_watermark_)
        return;
      watermark = latest_imu_watermark_;
    }
    invoke_callback(watermark);
  }

  void invoke_callback(double watermark) noexcept {
    try {
      update_callback_(watermark);
    } catch (const std::exception &error) {
      report_error(error.what());
    } catch (...) {
      report_error("unknown exception");
    }
  }

  void report_error(const std::string &message) noexcept {
    if (!error_callback_)
      return;
    try {
      error_callback_(message);
    } catch (...) {
    }
  }

  UpdateCallback update_callback_;
  ErrorCallback error_callback_;

  std::mutex state_mutex_;
  bool stopping_ = false;
  bool has_imu_watermark_ = false;
  double latest_imu_watermark_ = 0.0;

  std::mutex callback_mutex_;
};

} // namespace ov_msckf

#endif // OV_MSCKF_CAMERAUPDATESCHEDULER_H
