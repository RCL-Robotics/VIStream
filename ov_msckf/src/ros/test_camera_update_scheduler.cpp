#include "ros/CameraUpdateScheduler.h"

#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

using namespace ov_msckf;

TEST(CameraUpdateScheduler, RunsInlineAndCameraReusesWatermark) {
  const std::thread::id caller_id = std::this_thread::get_id();
  std::vector<std::thread::id> callback_ids;
  std::vector<double> watermarks;
  CameraUpdateScheduler scheduler([&](double watermark) {
    callback_ids.push_back(std::this_thread::get_id());
    watermarks.push_back(watermark);
  });

  scheduler.notify_camera();
  scheduler.update_imu_watermark(1.0);
  scheduler.notify_camera();
  scheduler.update_imu_watermark(0.5);

  ASSERT_EQ(3u, callback_ids.size());
  for (const std::thread::id &callback_id : callback_ids)
    EXPECT_EQ(caller_id, callback_id);
  EXPECT_DOUBLE_EQ(1.0, watermarks.at(0));
  EXPECT_DOUBLE_EQ(1.0, watermarks.at(1));
  EXPECT_DOUBLE_EQ(1.0, watermarks.at(2)) << "the watermark never moves backwards";
}

TEST(CameraUpdateScheduler, SurvivesCallbackExceptionAndShutdownIsIdempotent) {
  size_t callback_count = 0;
  size_t error_count = 0;
  CameraUpdateScheduler scheduler(
      [&](double) {
        callback_count++;
        if (callback_count == 1)
          throw std::runtime_error("test failure");
      },
      [&](const std::string &message) {
        EXPECT_EQ("test failure", message);
        error_count++;
      });

  scheduler.update_imu_watermark(1.0);
  scheduler.update_imu_watermark(2.0);
  scheduler.shutdown();
  scheduler.shutdown();
  scheduler.update_imu_watermark(3.0);
  scheduler.notify_camera();

  EXPECT_EQ(2u, callback_count);
  EXPECT_EQ(1u, error_count);
}

int main(int argc, char **argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
