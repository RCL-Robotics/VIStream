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

#ifndef OV_CORE_FEATURE_DATABASE_H
#define OV_CORE_FEATURE_DATABASE_H

#include <Eigen/Eigen>
#include <Eigen/StdVector>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ov_core {

class Feature;

/**
 * @brief Detached, read-only copy of one feature track.
 *
 * All observation arrays are copied while the owning FeatureDatabase mutex is held. The snapshot therefore remains unchanged while the
 * tracker continues to append to, clean, or retire the live feature.
 */
class FeatureTrackSnapshot {

public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  FeatureTrackSnapshot(const FeatureTrackSnapshot &) = default;
  FeatureTrackSnapshot(FeatureTrackSnapshot &&) = default;
  FeatureTrackSnapshot &operator=(const FeatureTrackSnapshot &) = default;
  FeatureTrackSnapshot &operator=(FeatureTrackSnapshot &&) = default;

  size_t feature_id() const { return feature_id_; }
  bool marked_for_deletion() const { return marked_for_deletion_; }
  const std::unordered_map<size_t, std::vector<Eigen::VectorXf>> &uvs() const { return uvs_; }
  const std::unordered_map<size_t, std::vector<Eigen::VectorXf>> &uvs_norm() const { return uvs_norm_; }
  const std::unordered_map<size_t, std::vector<double>> &timestamps() const { return timestamps_; }
  int anchor_camera_id() const { return anchor_camera_id_; }
  double anchor_timestamp() const { return anchor_timestamp_; }
  const Eigen::Vector3d &position_anchor() const { return position_anchor_; }
  const Eigen::Vector3d &position_global() const { return position_global_; }
  size_t observation_count() const;

private:
  friend class FeatureDatabase;
  explicit FeatureTrackSnapshot(const Feature &feature);

  size_t feature_id_ = 0;
  bool marked_for_deletion_ = false;
  std::unordered_map<size_t, std::vector<Eigen::VectorXf>> uvs_;
  std::unordered_map<size_t, std::vector<Eigen::VectorXf>> uvs_norm_;
  std::unordered_map<size_t, std::vector<double>> timestamps_;
  int anchor_camera_id_ = -1;
  double anchor_timestamp_ = -1.0;
  Eigen::Vector3d position_anchor_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d position_global_ = Eigen::Vector3d::Zero();
};

using FeatureTrackSnapshots = std::vector<FeatureTrackSnapshot, Eigen::aligned_allocator<FeatureTrackSnapshot>>;

/**
 * @brief Result of an atomic feature-window slide.
 */
struct FeatureSlideResult {
  size_t observations_removed = 0;
  std::vector<size_t> retired_feature_ids;
};

/**
 * @brief Database containing features we are currently tracking.
 *
 * Each visual tracker has this database in it and it contains all features that we are tracking.
 * The trackers will insert information into this database when they get new measurements from doing tracking.
 * A user would then query this database for features that can be used for update and remove them after they have been processed.
 *
 *
 * @m_class{m-note m-warning}
 *
 * @par A Note on Multi-Threading Support
 * There is some support for asynchronous multi-threaded access.
 * Since each feature is a pointer just directly returning and using them is not thread safe.
 * Thus, to be thread safe, use the "remove" flag for each function which will remove it from this feature database.
 * This prevents the trackers from adding new measurements and editing the feature information.
 * For example, if you are asynchronous tracking cameras and you chose to update the state, then remove all features you will use in update.
 * The feature trackers will continue to add features while you update, whose measurements can be used in the next update step!
 *
 */
class FeatureDatabase {

public:
  /**
   * @brief Default constructor
   */
  FeatureDatabase() {}

  /**
   * @brief Get a specified feature
   * @param id What feature we want to get
   * @param remove Set to true if you want to remove the feature from the database (you will need to handle the freeing of memory)
   * @return Either a feature object, or null if it is not in the database.
   */
  std::shared_ptr<Feature> get_feature(size_t id, bool remove = false);

  /**
   * @brief Get a specified feature clone (pointer is thread safe)
   * @param id What feature we want to get
   * @param feat Feature with data in it
   * @return True if the feature was found
   */
  bool get_feature_clone(size_t id, Feature &feat);

  /**
   * @brief Take a detached deep copy of all feature tracks under the database lock.
   * @param skip_deleted If true, omit tracks already marked for cleanup.
   */
  FeatureTrackSnapshots snapshot_tracks(bool skip_deleted = false) const;

  /**
   * @brief Update a feature object
   * @param id ID of the feature we will update
   * @param timestamp time that this measurement occured at
   * @param cam_id which camera this measurement was from
   * @param u raw u coordinate
   * @param v raw v coordinate
   * @param u_n undistorted/normalized u coordinate
   * @param v_n undistorted/normalized v coordinate
   *
   * This will update a given feature based on the passed ID it has.
   * It will create a new feature, if it is an ID that we have not seen before.
   */
  void update_feature(size_t id, double timestamp, size_t cam_id, float u, float v, float u_n, float v_n);

  /**
   * @brief Get features that has measurements at the specified time.
   *
   * This function will return all features that have the specified time in them.
   * This would be used to get all features that occurred at a specific clone/state.
   */
  std::vector<std::shared_ptr<Feature>> features_containing(double timestamp, bool remove = false, bool skip_deleted = false);

  /**
   * @brief This function will delete all feature measurements that are older then the specified timestamp
   */
  void cleanup_measurements(double timestamp);

  /**
   * @brief Delete observations strictly older than the specified timestamp.
   * @return Number of observations removed. Tracks that become empty are retired.
   */
  size_t cleanup_measurements_before(double timestamp);

  /**
   * @brief Commit a VINS MARGIN_OLD observation slide atomically.
   *
   * All observations at or before the old timestamp are deleted. Only tracks that actually contained an observation exactly at the old
   * timestamp use the VINS remaining-observation retirement rule (remaining < 2). Tracks emptied solely by stale pre-window cleanup are
   * also retired so the database never retains an empty track.
   */
  FeatureSlideResult slide_old_and_report(double timestamp);

  /**
   * @brief Commit a VINS MARGIN_SECOND_NEW observation slide atomically.
   *
   * Exact observations at the target timestamp are deleted. A touched track is retired only when it has no remaining observations.
   */
  FeatureSlideResult slide_second_new_and_report(double timestamp);

  /**
   * @brief Retire one complete feature track explicitly.
   * @return True if the track existed and was retired.
   */
  bool retire_feature(size_t id);

  /**
   * @brief Retire a set of complete feature tracks explicitly.
   * @return Sorted IDs that existed and were retired.
   */
  std::vector<size_t> retire_features(const std::vector<size_t> &ids);

  /**
   * @brief Returns the size of the feature database
   */
  size_t size() const {
    std::lock_guard<std::mutex> lck(mtx);
    return features_idlookup.size();
  }

  /**
   * @brief Returns the internal data (should not normally be used)
   */
  std::unordered_map<size_t, std::shared_ptr<Feature>> get_internal_data() const {
    std::lock_guard<std::mutex> lck(mtx);
    return features_idlookup;
  }

protected:
  /// Mutex lock for our map
  mutable std::mutex mtx;

  /// Our lookup array that allow use to query based on ID
  std::unordered_map<size_t, std::shared_ptr<Feature>> features_idlookup;
};

} // namespace ov_core

#endif /* OV_CORE_FEATURE_DATABASE_H */
