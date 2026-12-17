/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2026 Yuantai-Z
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_CORE_FF3D_MODEL_SESSION_H
#define OV_CORE_FF3D_MODEL_SESSION_H

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <random>
#include <string>

namespace ov_core {

/// PointCloud2/Image Header.seq is owned by the ROS publisher. Carry the
/// internal model session in frame_id while retaining the camera identity.
inline std::string make_ff3d_model_session_frame_id(int camera_index, uint32_t session_epoch) {
  return "cam" + std::to_string(camera_index) + ";session=" + std::to_string(session_epoch);
}

/// Parse `cam<non-negative decimal>;session=<uint32 decimal>`.
inline bool parse_ff3d_model_session_frame_id(const std::string &frame_id, uint32_t &session_epoch) {
  constexpr char kCameraPrefix[] = "cam";
  constexpr char kSessionDelimiter[] = ";session=";
  constexpr size_t kCameraPrefixLength = sizeof(kCameraPrefix) - 1;
  constexpr size_t kSessionDelimiterLength = sizeof(kSessionDelimiter) - 1;

  if (frame_id.compare(0, kCameraPrefixLength, kCameraPrefix) != 0)
    return false;
  const size_t delimiter = frame_id.find(kSessionDelimiter, kCameraPrefixLength);
  if (delimiter == std::string::npos || delimiter == kCameraPrefixLength)
    return false;
  for (size_t index = kCameraPrefixLength; index < delimiter; ++index) {
    if (frame_id[index] < '0' || frame_id[index] > '9')
      return false;
  }

  const size_t session_begin = delimiter + kSessionDelimiterLength;
  if (session_begin == frame_id.size())
    return false;
  uint64_t parsed = 0;
  for (size_t index = session_begin; index < frame_id.size(); ++index) {
    if (frame_id[index] < '0' || frame_id[index] > '9')
      return false;
    const uint64_t digit = static_cast<uint64_t>(frame_id[index] - '0');
    if (parsed > (std::numeric_limits<uint32_t>::max() - digit) / 10)
      return false;
    parsed = parsed * 10 + digit;
  }
  session_epoch = static_cast<uint32_t>(parsed);
  return true;
}

inline uint64_t mix_ff3d_model_session_entropy(uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

/// Map entropy into one of the disjoint initializer/runtime uint32 namespaces.
inline uint32_t ff3d_model_session_epoch_from_entropy(uint64_t entropy, bool initializer_namespace) {
  uint32_t payload = static_cast<uint32_t>(mix_ff3d_model_session_entropy(entropy) & 0x7fffffffULL);
  if (!initializer_namespace && payload == 0)
    payload = 1;
  return initializer_namespace ? (0x80000000U | payload) : payload;
}

/// Seed each process at a non-deterministic epoch so restarting a C++ client
/// while retaining the Python server cannot systematically replay an old ACK.
inline uint32_t random_ff3d_model_session_epoch(bool initializer_namespace) {
  static std::atomic<uint64_t> nonce(0);
  uint64_t entropy = static_cast<uint64_t>(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
  entropy ^= static_cast<uint64_t>(
                 std::chrono::steady_clock::now().time_since_epoch().count())
             << 1;
  entropy ^= nonce.fetch_add(0x9e3779b97f4a7c15ULL, std::memory_order_relaxed);
  try {
    std::random_device source;
    entropy ^= (static_cast<uint64_t>(source()) << 32) ^ source();
  } catch (...) {
    // Independent clock sources plus the process-local nonce remain a safe
    // availability fallback; epochs are correlation IDs, not secrets.
  }
  return ff3d_model_session_epoch_from_entropy(entropy, initializer_namespace);
}

} // namespace ov_core

#endif // OV_CORE_FF3D_MODEL_SESSION_H
