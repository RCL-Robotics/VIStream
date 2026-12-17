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

#include "FeatureDatabase.h"

#include "Feature.h"

#include <algorithm>
#include <cassert>
#include <unordered_set>

using namespace ov_core;

namespace {

size_t observation_count(const Feature &feature) {
  size_t count = 0;
  for (const auto &camera_timestamps : feature.timestamps) {
    count += camera_timestamps.second.size();
  }
  return count;
}

struct ObservationRemovalResult {
  size_t removed = 0;
  bool removed_exact_timestamp = false;
};

template <typename Predicate>
ObservationRemovalResult remove_observations(Feature &feature, double exact_timestamp, const Predicate &should_remove) {
  ObservationRemovalResult result;
  for (auto &camera_timestamps : feature.timestamps) {
    const size_t camera_id = camera_timestamps.first;
    auto &timestamps = camera_timestamps.second;
    auto &uvs = feature.uvs[camera_id];
    auto &uvs_norm = feature.uvs_norm[camera_id];
    assert(timestamps.size() == uvs.size());
    assert(timestamps.size() == uvs_norm.size());

    size_t index = 0;
    while (index < timestamps.size()) {
      if (!should_remove(timestamps[index])) {
        ++index;
        continue;
      }
      result.removed_exact_timestamp = result.removed_exact_timestamp || timestamps[index] == exact_timestamp;
      timestamps.erase(timestamps.begin() + static_cast<std::ptrdiff_t>(index));
      uvs.erase(uvs.begin() + static_cast<std::ptrdiff_t>(index));
      uvs_norm.erase(uvs_norm.begin() + static_cast<std::ptrdiff_t>(index));
      ++result.removed;
    }
  }
  return result;
}

void finalize_slide_result(FeatureSlideResult &result) {
  std::sort(result.retired_feature_ids.begin(), result.retired_feature_ids.end());
  result.retired_feature_ids.erase(
      std::unique(result.retired_feature_ids.begin(), result.retired_feature_ids.end()), result.retired_feature_ids.end());
}

} // namespace

FeatureTrackSnapshot::FeatureTrackSnapshot(const Feature &feature)
    : feature_id_(feature.featid), marked_for_deletion_(feature.to_delete), uvs_(feature.uvs), uvs_norm_(feature.uvs_norm),
      timestamps_(feature.timestamps), anchor_camera_id_(feature.anchor_cam_id), anchor_timestamp_(feature.anchor_clone_timestamp),
      position_anchor_(feature.p_FinA), position_global_(feature.p_FinG) {}

size_t FeatureTrackSnapshot::observation_count() const {
  size_t count = 0;
  for (const auto &camera_timestamps : timestamps_) {
    count += camera_timestamps.second.size();
  }
  return count;
}

std::shared_ptr<Feature> FeatureDatabase::get_feature(size_t id, bool remove) {
  std::lock_guard<std::mutex> lck(mtx);
  if (features_idlookup.find(id) != features_idlookup.end()) {
    std::shared_ptr<Feature> temp = features_idlookup.at(id);
    if (remove)
      features_idlookup.erase(id);
    return temp;
  } else {
    return nullptr;
  }
}

bool FeatureDatabase::get_feature_clone(size_t id, Feature &feat) {
  std::lock_guard<std::mutex> lck(mtx);
  if (features_idlookup.find(id) == features_idlookup.end())
    return false;
  // TODO: should probably have a copy constructor function in feature class
  std::shared_ptr<Feature> temp = features_idlookup.at(id);
  feat.featid = temp->featid;
  feat.to_delete = temp->to_delete;
  feat.uvs = temp->uvs;
  feat.uvs_norm = temp->uvs_norm;
  feat.timestamps = temp->timestamps;
  feat.anchor_cam_id = temp->anchor_cam_id;
  feat.anchor_clone_timestamp = temp->anchor_clone_timestamp;
  feat.p_FinA = temp->p_FinA;
  feat.p_FinG = temp->p_FinG;
  return true;
}

FeatureTrackSnapshots FeatureDatabase::snapshot_tracks(bool skip_deleted) const {
  std::lock_guard<std::mutex> lck(mtx);
  FeatureTrackSnapshots snapshots;
  snapshots.reserve(features_idlookup.size());
  for (const auto &feature : features_idlookup) {
    if (skip_deleted && feature.second->to_delete) {
      continue;
    }
    FeatureTrackSnapshot snapshot(*feature.second);
    snapshots.push_back(std::move(snapshot));
  }
  std::sort(snapshots.begin(), snapshots.end(),
            [](const FeatureTrackSnapshot &lhs, const FeatureTrackSnapshot &rhs) { return lhs.feature_id() < rhs.feature_id(); });
  return snapshots;
}

void FeatureDatabase::update_feature(size_t id, double timestamp, size_t cam_id, float u, float v, float u_n, float v_n) {

  // Find this feature using the ID lookup
  std::lock_guard<std::mutex> lck(mtx);
  if (features_idlookup.find(id) != features_idlookup.end()) {
    // Get our feature
    std::shared_ptr<Feature> feat = features_idlookup.at(id);
    // Append this new information to it!
    feat->uvs[cam_id].push_back(Eigen::Vector2f(u, v));
    feat->uvs_norm[cam_id].push_back(Eigen::Vector2f(u_n, v_n));
    feat->timestamps[cam_id].push_back(timestamp);
    return;
  }

  // Else we have not found the feature, so lets make it be a new one!
  std::shared_ptr<Feature> feat = std::make_shared<Feature>();
  feat->featid = id;
  feat->uvs[cam_id].push_back(Eigen::Vector2f(u, v));
  feat->uvs_norm[cam_id].push_back(Eigen::Vector2f(u_n, v_n));
  feat->timestamps[cam_id].push_back(timestamp);

  // Append this new feature into our database
  features_idlookup[id] = feat;
}

std::vector<std::shared_ptr<Feature>> FeatureDatabase::features_containing(double timestamp, bool remove, bool skip_deleted) {

  // Our vector of old features
  std::vector<std::shared_ptr<Feature>> feats_has_timestamp;

  // Now lets loop through all features, and just make sure they are not
  std::lock_guard<std::mutex> lck(mtx);
  for (auto it = features_idlookup.begin(); it != features_idlookup.end();) {
    // Skip if already deleted
    if (skip_deleted && (*it).second->to_delete) {
      it++;
      continue;
    }
    // Boolean if it has the timestamp
    // Break out if we found a single timestamp that is equal to the specified time
    bool has_timestamp = false;
    for (auto const &pair : (*it).second->timestamps) {
      has_timestamp = (std::find(pair.second.begin(), pair.second.end(), timestamp) != pair.second.end());
      if (has_timestamp) {
        break;
      }
    }
    // Remove this feature if it contains the specified timestamp
    if (has_timestamp) {
      feats_has_timestamp.push_back((*it).second);
      if (remove)
        features_idlookup.erase(it++);
      else
        it++;
    } else {
      it++;
    }
  }

  // Return the features
  return feats_has_timestamp;
}

void FeatureDatabase::cleanup_measurements(double timestamp) {
  std::lock_guard<std::mutex> lck(mtx);
  for (auto it = features_idlookup.begin(); it != features_idlookup.end();) {
    // Remove the older measurements
    (*it).second->clean_older_measurements(timestamp);
    // Count how many measurements
    int ct_meas = 0;
    for (const auto &pair : (*it).second->timestamps) {
      ct_meas += (int)(pair.second.size());
    }
    // If delete flag is set, then delete it
    if (ct_meas < 1) {
      features_idlookup.erase(it++);
    } else {
      it++;
    }
  }
}

size_t FeatureDatabase::cleanup_measurements_before(double timestamp) {
  std::lock_guard<std::mutex> lck(mtx);
  size_t observations_removed = 0;
  for (auto it = features_idlookup.begin(); it != features_idlookup.end();) {
    const ObservationRemovalResult removal =
        remove_observations(*it->second, timestamp, [timestamp](double observation_time) { return observation_time < timestamp; });
    observations_removed += removal.removed;
    if (observation_count(*it->second) == 0) {
      it = features_idlookup.erase(it);
    } else {
      ++it;
    }
  }
  return observations_removed;
}

FeatureSlideResult FeatureDatabase::slide_old_and_report(double timestamp) {
  std::lock_guard<std::mutex> lck(mtx);
  FeatureSlideResult result;
  for (auto it = features_idlookup.begin(); it != features_idlookup.end();) {
    const ObservationRemovalResult removal =
        remove_observations(*it->second, timestamp, [timestamp](double observation_time) { return observation_time <= timestamp; });
    result.observations_removed += removal.removed;
    const size_t remaining_observations = observation_count(*it->second);
    const bool retire_for_old_slide = removal.removed_exact_timestamp && remaining_observations < 2;
    const bool retire_empty_stale_track = !removal.removed_exact_timestamp && remaining_observations == 0;
    if (retire_for_old_slide || retire_empty_stale_track) {
      result.retired_feature_ids.push_back(it->first);
      it = features_idlookup.erase(it);
    } else {
      ++it;
    }
  }
  finalize_slide_result(result);
  return result;
}

FeatureSlideResult FeatureDatabase::slide_second_new_and_report(double timestamp) {
  std::lock_guard<std::mutex> lck(mtx);
  FeatureSlideResult result;
  for (auto it = features_idlookup.begin(); it != features_idlookup.end();) {
    const ObservationRemovalResult removal =
        remove_observations(*it->second, timestamp, [timestamp](double observation_time) { return observation_time == timestamp; });
    result.observations_removed += removal.removed;
    if (removal.removed > 0 && observation_count(*it->second) == 0) {
      result.retired_feature_ids.push_back(it->first);
      it = features_idlookup.erase(it);
    } else {
      ++it;
    }
  }
  finalize_slide_result(result);
  return result;
}

bool FeatureDatabase::retire_feature(size_t id) {
  std::lock_guard<std::mutex> lck(mtx);
  return features_idlookup.erase(id) > 0;
}

std::vector<size_t> FeatureDatabase::retire_features(const std::vector<size_t> &ids) {
  std::lock_guard<std::mutex> lck(mtx);
  std::unordered_set<size_t> unique_ids(ids.begin(), ids.end());
  std::vector<size_t> retired_ids;
  retired_ids.reserve(unique_ids.size());
  for (const size_t id : unique_ids) {
    if (features_idlookup.erase(id) > 0) {
      retired_ids.push_back(id);
    }
  }
  std::sort(retired_ids.begin(), retired_ids.end());
  return retired_ids;
}
