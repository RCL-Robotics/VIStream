/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2026 Yuantai-Z
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

#ifndef OV_CORE_FF3D_TOPICS_H
#define OV_CORE_FF3D_TOPICS_H

namespace ov_core {
namespace ff3d_topics {

/// Single C++ definition of the feed-forward 3D model ROS protocol namespace.
/// Shared by the ov_init initializer and the ov_msckf streaming client.
#define OV_CORE_FF3D_TOPIC_NAMESPACE "/ff3d"

constexpr char kNamespace[] = OV_CORE_FF3D_TOPIC_NAMESPACE;
constexpr char kRequestTimestamps[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/request_timestamps";
constexpr char kResetEpoch[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/reset_epoch";
constexpr char kResetAckEpoch[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/reset_ack_epoch";
constexpr char kRequestTerminal[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/request_terminal";
constexpr char kPointcloud[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/pointcloud";
constexpr char kPoses[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/poses";
constexpr char kDepth[] = OV_CORE_FF3D_TOPIC_NAMESPACE "/depth";

#undef OV_CORE_FF3D_TOPIC_NAMESPACE

} // namespace ff3d_topics
} // namespace ov_core

#endif // OV_CORE_FF3D_TOPICS_H
