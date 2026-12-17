#ifndef OV_INIT_FF3DINITIALIZER_H
#define OV_INIT_FF3DINITIALIZER_H

#include "init/InitializationResult.h"
#include "init/InertialInitializerOptions.h"
#include "utils/ff3d_topics.h"
#include "cpi/CpiV1.h"
#include <Eigen/Eigen>
#include <opencv2/opencv.hpp>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <unordered_map>
#include <mutex>
#include <unordered_set>
#include <ceres/ceres.h> 

#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/UInt64.h>
namespace ov_core {
class FeatureDatabase;
class TrackBase;
struct ImuData;
} // namespace ov_core
namespace ov_type {
class Type;
class IMU;
class PoseJPL;
class Landmark;
class Vec;
} // namespace ov_type

namespace ov_init {
class FF3DInitializerTestAccess;

struct FF3DInitializationAttemptSnapshot {
  std::map<size_t, std::vector<InitializedObservationKey>> feature_observations_used;
};

// InitializationMetrics is defined in InertialInitializerOptions.h

/**
 * @brief FF3D-enhanced initializer for dynamic visual-inertial system.
 *
 * This implementation extends the dynamic initialization approach by incorporating
 * the model's point clouds and camera poses, received over ROS topics, to improve
 * the initialization accuracy and robustness.
 */
class FF3DInitializer {
public:
  friend class FF3DInitializerTestAccess;

  /**
   * @brief Default constructor
   * @param params_ Parameters loaded from either ROS or CMDLINE
   * @param db Feature tracker database with all features in it
   * @param imu_data_ Shared pointer to our IMU vector of historical information
   */
  explicit FF3DInitializer(const InertialInitializerOptions &params_, std::shared_ptr<ov_core::FeatureDatabase> db,
                          std::shared_ptr<std::vector<ov_core::ImuData>> imu_data_);

  /// Orientation of the anchor (first) frame in the global frame, R_GtoI0 (set during init). Used by the
  /// streaming odometry shared-scale point-cloud constraint, where point clouds stay anchored to this same first frame.
  Eigen::Matrix3d get_anchor_R_GtoI0() const { return R_GtoI0; }

  /// Position of the anchor (first) IMU frame after the initialized global origin is shifted to the newest IMU frame.
  Eigen::Vector3d get_anchor_p_I0inG() const { return p_I0inG; }

  /// Acknowledged server session containing the initializer's stateful warmup cache.
  uint32_t get_model_session_epoch() const;

  /**
   * @brief Main entry point - runs the point-cloud initialization
   */
  bool initialize(std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &_features_SLAM,
                  InitializationMetrics &metrics, FF3DInitializationAttemptSnapshot &attempt_snapshot);

  void set_imu_data_snapshot(const std::shared_ptr<std::vector<ov_core::ImuData>> &snapshot) { imu_data = snapshot; }

  /// Bind the detached working feature database for one value-result attempt.
  void set_working_feature_database(const std::shared_ptr<ov_core::FeatureDatabase> &database) { _db = database; }

  /**
   * @brief Try to get the initialized system with FF3D pointcloud data
   *
   * @param _features_SLAM Optimized landmarks (3d positions)
   * @param[out] metrics Initialization evaluation metrics (scale, nonlinear_traj, ff3d_traj)
   * @param[out] attempt_snapshot Feature observations used by the nonlinear optimization (set on success)
   * @return True if we have successfully initialized our system
   */
  bool initialize_pointcloud(std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &_features_SLAM,
                             InitializationMetrics &metrics, FF3DInitializationAttemptSnapshot &attempt_snapshot);
private:
  /**
   * @brief Load FF3D auxiliary data (ROS) needed for initialization
   * @param map_camera_times Camera timestamps involved in the initialization window
   * @param oldest_camera_time Oldest camera timestamp in the window
   * @return True if data successfully prepared
   */
  bool load_ff3d_data(const std::map<double, bool> &map_camera_times, double oldest_camera_time);
  /**
   * @brief Invalidate degenerate point-cloud samples
   * @param pointcloud CV_32FC4 point cloud [x, y, z, confidence/validity]
   * @return Number of points marked as invalid
   *
   * Sets the 4th channel to 0 for non-finite points, points at the origin, and points whose
   * confidence is not positive. The 4th channel acts as a validity flag: 0 = invalid, non-zero = valid.
   */
  int invalidate_degenerate_pointcloud_samples(cv::Mat &pointcloud);

  /**
   * @brief Get 3D point coordinates at specific pixel coordinates for given timestamp
   * @param timestamp Target timestamp
   * @param u Pixel coordinate u (horizontal)
   * @param v Pixel coordinate v (vertical)
   * @param point3d Output 3D point coordinates (X, Y, Z)
   * @param confidence Output confidence value (optional, from 4th channel)
   * @return True if 3D point retrieval was successful (returns false if 4th channel is 0)
   */
  bool get_point3d(double timestamp, double u, double v, Eigen::Vector3f &point3d, float *confidence = nullptr);

  /**
   * @brief Sample FF3D pointcloud by splitting image into patches and returning patch centers.
   * @param timestamp Target timestamp
   * @param pixels_uv Output vector of pixel coordinates (u, v) for each sampled patch center
   * @param points_3d Output vector of corresponding 3D points (X, Y, Z)
   * @param confidences Output vector of confidence values for each point
   * @return True if at least one valid sample was retrieved
   */
  bool samlpe_pointcloud(double timestamp,
                                       std::vector<Eigen::Vector2d> &pixels_uv,
                                       std::vector<Eigen::Vector3d> &points_3d,
                                       std::vector<float> &confidences);

  /**
   * @brief Build linear system matrix A and vector b from sampled points at a given timestamp
   * @param timestamp Timestamp for this frame
   * @param frame_pixels Pixel coordinates (u, v) for sampled points
   * @param frame_points 3D point coordinates (X, Y, Z) in camera frame
   * @param cam_id Camera ID
   * @param R_ItoC Rotation matrix from IMU to camera frame
   * @param p_IinC Translation from IMU to camera frame
   * @param map_camera_cpi_I0toIi Preintegration data map
   * @param system_size Total number of unknowns in the system
   * @param A Output matrix A (will be resized to [2*num_points x system_size])
   * @param b Output vector b (will be resized to [2*num_points x 1])
   * @return Number of measurements added (2 * number of valid points)
   */
  int build_linear_system_from_points(
      double timestamp,
      const std::vector<Eigen::Vector2d> &frame_pixels,
      const std::vector<Eigen::Vector3d> &frame_points,
      const std::vector<float> &frame_confidences,
      size_t cam_id,
      const Eigen::Matrix3d &R_ItoC,
      const Eigen::Vector3d &p_IinC,
      const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
      int system_size,
      Eigen::MatrixXd &A,
      Eigen::VectorXd &b);
  /**
   * @brief Solve linear system with gravity magnitude constraint |g| = gravity_mag
   * @param A Linear system matrix [num_measurements x system_size]
   * @param b Linear system vector [num_measurements x 1]
   * @param x_hat Output state vector [system_size x 1]
   * @param v_I0inI0 Output velocity in I0 frame
   * @param gravity_inI0 Output gravity in I0 frame
   * @return True if solve succeeded with valid solution
   */
  bool LLSsolver_with_gravity_constraint(
      const Eigen::MatrixXd &A,
      const Eigen::VectorXd &b,
      Eigen::VectorXd &x_hat,
      Eigen::Vector3d &v_I0inI0,
      Eigen::Vector3d &gravity_inI0);

  /**
   * @brief Validate features visible in first frame and collect camera poses for initialization
   * @param features Feature database to validate
   * @param newest_cam_time Latest camera timestamp
   * @param have_stereo Output flag indicating if stereo features exist
   * @param map_features_num_meas Output map of feature measurement counts
   * @param num_measurements Output total number of measurements
   * @param oldest_camera_time Output oldest camera timestamp (first frame time)
   * @param map_camera_times Output map of camera timestamps
   * @param map_camera_ids Output map of camera IDs
   * @return True if sufficient features for initialization
   */
  bool select_features_and_keyframes_firstanchored(const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
                                               double newest_cam_time, bool &have_stereo, 
                                               std::map<size_t, int> &map_features_num_meas, int &num_measurements,
                                               double &oldest_camera_time, std::map<double, bool> &map_camera_times,
                                               std::map<size_t, bool> &map_camera_ids);  

  /**
   * @brief Get first frame 3D point in C0 frame for a feature (point cloud mode)
   * @param feat Feature data
   * @param features_point3d_c0_ Output 3D point in C0 frame
   * @return True if 3D point was successfully obtained
   */
  bool get_pFinC0(const std::shared_ptr<ov_core::Feature> &feat,
                  Eigen::Vector3d &features_point3d_c0_);

  /**
   * Linear least squares with gravity-norm constraint.
   * Constructs A/b, logs anchor points to file, applies the Dong-SI polynomial constraint,
   * and solves for x_hat / v_I0inI0 / g_inI0.
   */
  bool build_and_solve_linear_system_pointcloud(
      const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
      const std::map<size_t, int> &map_features_num_meas,
      const std::map<double, bool> &map_camera_times,
      const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
      double oldest_camera_time,
      int num_measurements,
      Eigen::VectorXd &x_hat,
      Eigen::Vector3d &v_I0inI0,
      Eigen::Vector3d &gravity_inI0,
      InitializationMetrics &metrics,
      std::map<double, std::vector<Eigen::Vector2d>> &sampled_pixels_per_time,
      std::map<double, std::vector<Eigen::Vector3d>> &sampled_points_per_time,
      std::map<double, std::vector<float>> &sampled_confidences_per_time);
  /**
   * @brief Extract IMU states and transform features to global frame
   * @param features Feature database
   * @param map_features_num_meas Feature measurement counts
   * @param map_camera_times Camera timestamps
   * @param map_camera_cpi_I0toIi IMU preintegration from I0 to Ii
   * @param x_hat State estimate from linear system
   * @param v_I0inI0 Velocity in I0 frame
   * @param gravity_inI0 Gravity in I0 frame
   * @param ori_GtoIi Output: orientation from global to Ii
   * @param pos_IiinG Output: position of Ii in global
   * @param vel_IiinG Output: velocity of Ii in global
   * @param features_inG Output: features in global frame
   * @return True if successful
   */
  bool recover_states_in_global(
      const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
      const std::map<size_t, int> &map_features_num_meas,
      const std::map<double, bool> &map_camera_times,
      const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
      const Eigen::VectorXd &x_hat,
      const Eigen::Vector3d &v_I0inI0,
      const Eigen::Vector3d &gravity_inI0,
      std::map<double, Eigen::VectorXd> &ori_GtoIi,
      std::map<double, Eigen::VectorXd> &pos_IiinG,
      std::map<double, Eigen::VectorXd> &vel_IiinG,
      std::map<size_t, Eigen::Vector3d> &features_inG);

  /**
   * Nonlinear Ceres optimization of the initialization window. The optimizer handoff takes the complete
   * nonlinear window, so no initializer covariance is recovered.
   */
  bool run_nonlinear_optimization_with_feature(
      const std::map<double, bool> &map_camera_times,
      const std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_IitoIi1,
      const std::map<double, Eigen::VectorXd> &ori_GtoIi,
      const std::map<double, Eigen::VectorXd> &pos_IiinG,
      const std::map<double, Eigen::VectorXd> &vel_IiinG,
      const Eigen::Vector3d &gyroscope_bias,
      const Eigen::Vector3d &accelerometer_bias,
      const std::unordered_map<size_t, std::shared_ptr<ov_core::Feature>> &features,
      const std::map<size_t,int> &map_features_num_meas,
      const std::map<size_t, Eigen::Vector3d> &features_inG,
      const std::map<size_t, bool> &map_camera_ids,
      double newest_cam_time,
      double oldest_camera_time,
      std::unordered_map<size_t, std::shared_ptr<ov_type::Landmark>> &_features_SLAM,
      InitializationMetrics &metrics,
      std::map<size_t, std::vector<InitializedObservationKey>> &feature_observations_used);

  /// Initialization parameters
  InertialInitializerOptions params;

  /// Feature tracker database with all features in it
  std::shared_ptr<ov_core::FeatureDatabase> _db;

  /// Our history of IMU messages (time, angular, linear)
  std::shared_ptr<std::vector<ov_core::ImuData>> imu_data;

  /// Pointcloud normalization scale (to restore original scale after estimation)
  float pointcloud_norm_scale_ = 1.0f;

  int size_pointcloud_scale = 1;
  int size_velocity = 3;
  int size_gravity = 3;
  int size_pose_scale = 0;
  int system_size = 0;
  int min_num_meas_to_optimize = 0;
  int min_valid_features = 8;
  int count_valid_features = 0;

  /// Rotation from gravity-aligned global frame to first IMU frame (I0)
  Eigen::Matrix3d R_GtoI0 = Eigen::Matrix3d::Identity();

  /// Position of the first IMU frame after shifting the initialized global origin to the newest IMU frame
  Eigen::Vector3d p_I0inG = Eigen::Vector3d::Zero();
  void ff3dPointcloudCallback(const sensor_msgs::PointCloud2ConstPtr &msg);
  void ff3dCameraCallback(const std_msgs::Float64MultiArrayConstPtr &msg);
  void ff3dResetEpochAckCallback(const std_msgs::UInt64ConstPtr &msg);
  void ff3dRequestTerminalCallback(const std_msgs::Float64MultiArrayConstPtr &msg);
  std::shared_ptr<ros::NodeHandle> ros_node_;
  ros::Publisher ff3d_request_pub_;
  ros::Publisher ff3d_reset_epoch_pub_;
  ros::Subscriber ff3d_pointcloud_sub_;
  ros::Subscriber ff3d_camera_sub_;
  ros::Subscriber ff3d_reset_epoch_ack_sub_;
  ros::Subscriber ff3d_request_terminal_sub_;
  bool ros_topics_ready_ = false;
  mutable std::mutex ff3d_ros_mutex_;
  uint32_t ff3d_model_session_epoch_ = 0;
  uint32_t ff3d_expected_session_epoch_ = 0;
  uint32_t ff3d_awaited_reset_epoch_ = 0;
  bool ff3d_awaited_reset_epoch_acknowledged_ = false;
  std::unordered_set<double> ff3d_requested_timestamps_;
  std::map<double, cv::Mat> ff3d_received_pointclouds_;  // CV_32FC4 format
  std::map<double, bool> ff3d_received_terminal_success_;

  /// FF3D camera extrinsic and intrinsic data structure
  struct FF3DCameraData {
    Eigen::Vector4d quat;        // Quaternion JPL format [qx, qy, qz, qw]
    Eigen::Vector3d pos;         // Position/Translation vector
    Eigen::Vector4d intrinsic;   // [fx, fy, cx, cy]
  };
  std::map<double, FF3DCameraData> ff3d_received_cameras_;

  /// Loaded FF3D 3D point data: timestamp -> 4D point image (CV_32FC4)
  /// Channel layout: [x, y, z, confidence]
  /// confidence channel stores validity/confidence value (0.0-1.0)
  std::map<double, cv::Mat> ff3d_point3d_data;

  /// Loaded FF3D intensity data: timestamp -> grayscale image (CV_8UC1)
  /// Stores grayscale intensity values (0-255) for each point
  std::map<double, cv::Mat> ff3d_point_intensity_;

  std::map<double, FF3DCameraData> ff3d_camera_data;


  /// Raw point cloud in the C0 frame (for the point-cloud scale constraint)
  /// Key: feature ID, Value: 3D position in C0 frame
  std::map<size_t, Eigen::Vector3d> features_point3d_c0_;

  const std::string ff3d_request_topic_ = ov_core::ff3d_topics::kRequestTimestamps;
  const std::string ff3d_reset_epoch_topic_ = ov_core::ff3d_topics::kResetEpoch;
  const std::string ff3d_reset_epoch_ack_topic_ = ov_core::ff3d_topics::kResetAckEpoch;
  const std::string ff3d_request_terminal_topic_ = ov_core::ff3d_topics::kRequestTerminal;
  const std::string ff3d_pointcloud_topic_ = ov_core::ff3d_topics::kPointcloud;
  const std::string ff3d_pose_topic_ = ov_core::ff3d_topics::kPoses;

  /**
   * @brief Compute IMU preintegration for initialization
   * @param map_camera_times Camera timestamp map
   * @param oldest_camera_time Oldest camera timestamp
   * @param gyroscope_bias Gyroscope bias
   * @param accelerometer_bias Accelerometer bias
   * @param imu_data IMU measurements
   * @param map_camera_cpi_I0toIi Output: preintegration from I0 to Ii
   * @param map_camera_cpi_IitoIi1 Output: preintegration from Ii to Ii+1
   * @return True if successful, false otherwise
   */
  bool compute_camera_imu_preintegration(const std::map<double, bool> &map_camera_times, double oldest_camera_time,
                                         const Eigen::Vector3d &gyroscope_bias, const Eigen::Vector3d &accelerometer_bias,
                                         const std::shared_ptr<std::vector<ov_core::ImuData>> &imu_data,
                                         std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_I0toIi,
                                         std::map<double, std::shared_ptr<ov_core::CpiV1>> &map_camera_cpi_IitoIi1);
};

} // namespace ov_init

#endif // OV_INIT_FF3DINITIALIZER_H
