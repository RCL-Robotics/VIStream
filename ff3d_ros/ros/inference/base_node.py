"""Model-agnostic ROS runtime: image buffering, request dispatch, and message
building. Adapters provide model output via
UnifiedPrediction; everything below this line is identical for every model.
"""

import math
import threading
import time
from collections import deque
from queue import Empty, Queue
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import (
    Float64MultiArray,
    MultiArrayDimension,
    UInt64,
)

from .adapter import ModelAdapter
from .schema import UnifiedPrediction, camera_z_depth_from_world_points

# Topic namespace shared with the C++ estimator (FF3DInitializer, FF3DStreamClient).
FF3D_TOPIC_NAMESPACE = "/ff3d"
REQUEST_TIMESTAMPS_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/request_timestamps"
RESET_EPOCH_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/reset_epoch"
RESET_ACK_EPOCH_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/reset_ack_epoch"
REQUEST_TERMINAL_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/request_terminal"
POINTCLOUD_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/pointcloud"
POSES_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/poses"
DEPTH_TOPIC = f"{FF3D_TOPIC_NAMESPACE}/depth"
DEFAULT_CAMERA_TOPIC = "/vistream_estimator/camera_raw/cam0"


class BufferedImage:
    __slots__ = ("timestamp", "rgb_image")

    def __init__(self, timestamp: float, rgb_image: np.ndarray) -> None:
        self.timestamp = timestamp
        self.rgb_image = rgb_image


class BaseInferenceNode:
    def __init__(self, adapter: ModelAdapter, model_label: str = "model") -> None:
        self.adapter = adapter
        self.model_label = model_label

        # --- ROS params (common to every model) ---
        self.buffer_size = int(rospy.get_param("~buffer_size", 500))
        self.camera_topics: List[str] = rospy.get_param(
            "~camera_topics", [DEFAULT_CAMERA_TOPIC]
        )
        self.timestamp_tolerance = float(rospy.get_param("~timestamp_tolerance", 1e-3))
        self.request_wait_timeout = float(rospy.get_param("~request_wait_timeout", 5.0))

        # Optional per-camera intrinsics in pixels of the received image — list
        # parallel to camera_topics, passed to the adapter with each request.
        self.camera_intrinsics_K: List[Optional[np.ndarray]] = (
            self._parse_camera_intrinsics(len(self.camera_topics))
        )

        self.image_sub_queue_size = int(rospy.get_param("~image_sub_queue_size", 1000))
        self.pub_queue_size = int(rospy.get_param("~pub_queue_size", 20))


        # --- Buffers ---
        self.image_buffers: Dict[int, "deque[BufferedImage]"] = {
            cam_idx: deque(maxlen=self.buffer_size)
            for cam_idx in range(len(self.camera_topics))
        }
        self.buffer_lock = threading.Lock()
        self.new_image_event = threading.Event()
        self.request_queue: Queue = Queue()
        # Epoch resets linearize the complete server request lifecycle, including
        # queued work and image waits that have not entered adapter.run() yet.
        self._request_condition = threading.Condition()
        self._request_generation = 0
        self._next_request_token = 1
        self._occupied_request_token: Optional[int] = None
        self._active_request_token: Optional[int] = None
        self._active_request_generation: Optional[int] = None
        self._reset_in_progress = False
        self._reset_serial_lock = threading.Lock()
        # Session 0 means no session yet. Epoch resets install a non-zero uint32
        # session which is echoed on every request/output.
        self._session_epoch = 0
        # Epoch reset delivery is at-least-once. Remember successful ACKs so a
        # duplicate or delayed reset command can be acknowledged without
        # resetting the model or rolling the active session backwards.
        self._acknowledged_reset_epochs = set()

        # --- Publishers ---
        self.pointcloud_pub = rospy.Publisher(
            POINTCLOUD_TOPIC, PointCloud2, queue_size=self.pub_queue_size
        )
        self.pose_pub = rospy.Publisher(
            POSES_TOPIC,
            Float64MultiArray,
            queue_size=self.pub_queue_size,
        )
        self.depth_pub = rospy.Publisher(
            DEPTH_TOPIC, Image, queue_size=self.pub_queue_size
        )
        self.request_terminal_pub = rospy.Publisher(
            REQUEST_TERMINAL_TOPIC,
            Float64MultiArray,
            queue_size=self.pub_queue_size,
        )
        self.reset_epoch_ack_pub = rospy.Publisher(
            RESET_ACK_EPOCH_TOPIC, UInt64, queue_size=1
        )

        # --- Subscribers ---
        for cam_idx, topic in enumerate(self.camera_topics):
            rospy.Subscriber(
                topic,
                Image,
                self.image_callback,
                callback_args=cam_idx,
                queue_size=self.image_sub_queue_size,
            )
            rospy.loginfo(f"[{model_label}] subscribed to '{topic}' as cam{cam_idx}")

        rospy.Subscriber(
            REQUEST_TIMESTAMPS_TOPIC,
            Float64MultiArray,
            self.request_callback,
            queue_size=10,
        )

        # Stateful adapters (HorizonStream) are reset through the acknowledged
        # epoch protocol, e.g. when the C++ side starts a new odometry session.
        rospy.Subscriber(
            RESET_EPOCH_TOPIC,
            UInt64,
            self._reset_epoch_callback,
            queue_size=1,
        )

        # --- Worker thread ---
        self.worker_thread = threading.Thread(
            target=self.request_worker,
            name=f"{model_label}_request_worker",
            daemon=True,
        )
        self.worker_thread.start()

        rospy.loginfo(
            f"[{model_label}] inference node initialised "
            f"(buffer={self.buffer_size})"
        )

    # ------------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------------
    def image_callback(self, msg: Image, camera_idx: int) -> None:
        img = self._to_rgb_image(msg)
        timestamp = msg.header.stamp.to_sec()
        frame = BufferedImage(timestamp=timestamp, rgb_image=img)

        with self.buffer_lock:
            if (
                self.image_buffers[camera_idx]
                and timestamp < self.image_buffers[camera_idx][-1].timestamp
            ):
                rospy.logdebug(f"[cam{camera_idx}] ts {timestamp:.6f} out of order")
            self.image_buffers[camera_idx].append(frame)
            self.new_image_event.set()

    def _reset_epoch_callback(self, msg: UInt64) -> None:
        epoch = int(msg.data)
        if epoch <= 0 or epoch > 0xFFFFFFFF:
            rospy.logerr(
                f"[{self.model_label}] invalid reset epoch {epoch}; expected uint32"
            )
            return
        rospy.loginfo(f"[{self.model_label}] reset epoch {epoch} received")
        try:
            self._ordered_epoch_reset(epoch)
        except Exception as e:
            # Fail closed: without an acknowledgement the requester must not
            # start a new model session whose ordering cannot be guaranteed.
            rospy.logerr(
                f"[{self.model_label}] adapter.reset() failed for epoch {epoch}: {e}",
                exc_info=True,
            )
            return

        rospy.loginfo(f"[{self.model_label}] reset epoch {epoch} acknowledged")

    def _ordered_epoch_reset(self, epoch: int) -> None:
        """Install an acknowledged, tagged model session.

        Invalidate old work, drain its handler, reset the adapter, then reopen.
        """
        with self._reset_serial_lock:
            with self._request_condition:
                if epoch in self._acknowledged_reset_epochs:
                    # ACK replay is idempotent. In particular, a delayed older
                    # epoch must not replace a newer active model session.
                    self.reset_epoch_ack_pub.publish(UInt64(data=epoch))
                    return

            with self._request_condition:
                self._request_generation += 1
                self._reset_in_progress = True
                self.new_image_event.set()

                # Remove old requests that the worker has not taken. If the worker
                # already took one, its generation check below discards it.
                while True:
                    try:
                        request_token, _, _, _ = self.request_queue.get_nowait()
                    except Empty:
                        break
                    else:
                        if self._occupied_request_token == request_token:
                            self._occupied_request_token = None
                        self.request_queue.task_done()

                # A dequeued handler sees the generation change and releases its
                # admission token. A handler inside adapter.run()/publication
                # remains occupied until the complete old response path has exited.
                while (
                    self._occupied_request_token is not None
                    and not rospy.is_shutdown()
                ):
                    self._request_condition.wait(timeout=0.05)
                if rospy.is_shutdown():
                    raise RuntimeError("ROS shutdown while draining the old model session")

            try:
                self.adapter.reset()
            except Exception:
                # Leave the request gate closed. A later epoch reset may retry;
                # inference never resumes after an unacknowledged failed reset.
                raise

            with self._request_condition:
                self._session_epoch = epoch
                self._reset_in_progress = False
                self._request_condition.notify_all()

            # The gate opens before ACK. A legitimate requester cannot send
            # the new session until it receives this ACK, while any late old
            # command is rejected by its stale session tag. Keep the serial
            # lock through publication so resets cannot interleave open/ACK.
            try:
                self.reset_epoch_ack_pub.publish(UInt64(data=epoch))
            except Exception:
                # Publish failure means no requester can prove admission is
                # ordered. Restore the closed gate before propagating.
                with self._request_condition:
                    self._reset_in_progress = True
                raise
            with self._request_condition:
                self._acknowledged_reset_epochs.add(epoch)

    def request_callback(self, msg: Float64MultiArray) -> None:
        timestamps = [float(t) for t in msg.data]
        if not timestamps:
            return
        finite = [t for t in timestamps if math.isfinite(t)]
        if finite:
            reject_busy = False
            with self._request_condition:
                request_session_epoch = int(msg.layout.data_offset)
                if (
                    self._reset_in_progress
                    or request_session_epoch != self._session_epoch
                ):
                    rospy.logwarn(
                        f"[{self.model_label}] dropping request for session "
                        f"{request_session_epoch}; active session is "
                        f"{self._session_epoch} (reset={self._reset_in_progress})"
                    )
                    return
                if self._occupied_request_token is not None:
                    reject_busy = True
                else:
                    request_generation = self._request_generation
                    request_token = self._next_request_token
                    self._next_request_token += 1
                    self._occupied_request_token = request_token
                    self.request_queue.put(
                        (
                            request_token,
                            request_generation,
                            request_session_epoch,
                            finite,
                        )
                    )
            if reject_busy:
                rospy.logwarn(
                    f"[{self.model_label}] rejecting request while the capacity-one "
                    "inference slot is occupied"
                )
                try:
                    self._publish_request_terminal(
                        finite,
                        {timestamp: False for timestamp in finite},
                        request_session_epoch,
                    )
                except Exception as e:
                    # ROS callbacks must not leak a publisher exception into the
                    # spinner. The requester still fails closed via its finite
                    # watchdog if this best-effort rejection terminal is lost.
                    rospy.logerr(
                        f"[{self.model_label}] busy-rejection terminal publication "
                        f"failed: {e}",
                        exc_info=True,
                    )

    def request_worker(self) -> None:
        while not rospy.is_shutdown():
            try:
                request_token, request_generation, request_session_epoch, timestamps = (
                    self.request_queue.get(timeout=0.1)
                )
            except Empty:
                continue
            accepted_request = False
            outcomes = {timestamp: False for timestamp in timestamps}
            try:
                with self._request_condition:
                    while (
                        self._reset_in_progress
                        and request_generation == self._request_generation
                        and not rospy.is_shutdown()
                    ):
                        self._request_condition.wait(timeout=0.05)
                    if rospy.is_shutdown():
                        return
                    if (
                        request_generation != self._request_generation
                        or request_session_epoch != self._session_epoch
                    ):
                        continue
                    self._active_request_token = request_token
                    self._active_request_generation = request_generation
                    accepted_request = True
                outcomes = self.handle_request_batch(
                    timestamps, request_generation, request_session_epoch
                )
            except Exception as e:
                rospy.logerr(
                    f"[{self.model_label}] request batch failed: {e}", exc_info=True
                )
            finally:
                # All GPU work and payload publication has finished. Release the
                # capacity-one admission token before publishing the terminal;
                # every in-tree requester treats that terminal as its completion
                # barrier, so its next command cannot race this slot release.
                with self._request_condition:
                    if self._active_request_token == request_token:
                        self._active_request_token = None
                        self._active_request_generation = None
                    if self._occupied_request_token == request_token:
                        self._occupied_request_token = None
                    self._request_condition.notify_all()
                try:
                    if accepted_request:
                        self._publish_request_terminal(
                            timestamps, outcomes, request_session_epoch
                        )
                except Exception as e:
                    rospy.logerr(
                        f"[{self.model_label}] terminal publication failed: {e}",
                        exc_info=True,
                    )
                finally:
                    self.request_queue.task_done()

    # ------------------------------------------------------------------
    # Request → batch resolution
    # ------------------------------------------------------------------
    def handle_request_batch(
        self,
        request_timestamps: List[float],
        request_generation: Optional[int] = None,
        request_session_epoch: int = 0,
    ) -> Dict[float, bool]:
        outcomes = {timestamp: False for timestamp in request_timestamps}
        if not request_timestamps:
            return outcomes

        max_requested_ts = max(request_timestamps)
        deadline = time.time() + self.request_wait_timeout
        while time.time() < deadline and not rospy.is_shutdown():
            if not self._request_generation_is_current(request_generation):
                return outcomes
            with self.buffer_lock:
                latest = [b[-1].timestamp for b in self.image_buffers.values() if b]
                if (
                    latest
                    and max(latest) >= max_requested_ts - self.timestamp_tolerance
                ):
                    break
            self.new_image_event.wait(timeout=0.01)
            self.new_image_event.clear()

        unique_ts = list(set(request_timestamps))
        if not self._request_generation_is_current(request_generation):
            return outcomes
        matches: Dict[int, List[Tuple[float, BufferedImage]]] = {
            idx: [] for idx in self.image_buffers
        }
        missing: List[float] = []

        for ts in unique_ts:
            found = False
            with self.buffer_lock:
                for cam_idx, buf in self.image_buffers.items():
                    frame = self._find_frame(buf, ts)
                    if frame is not None:
                        matches[cam_idx].append((ts, frame))
                        found = True
            if not found:
                missing.append(ts)

        for ts in sorted(missing):
            rospy.logwarn(f"No image within tolerance for requested ts {ts:.6f}")

        for cam_idx, cam_matches in matches.items():
            if not cam_matches:
                continue
            if not self._request_generation_is_current(request_generation):
                return outcomes
            cam_matches.sort(key=lambda item: item[0])
            timestamps = [item[0] for item in cam_matches]
            images = [item[1].rgb_image for item in cam_matches]
            try:
                processed = self._process_batch(
                    cam_idx, timestamps, images, request_session_epoch
                )
            except Exception as e:
                rospy.logerr(
                    f"[{self.model_label}] cam{cam_idx} response construction failed: {e}",
                    exc_info=True,
                )
                processed = False
            if processed:
                for timestamp in timestamps:
                    outcomes[timestamp] = True
        return outcomes

    def _request_generation_is_current(
        self, request_generation: Optional[int]
    ) -> bool:
        if request_generation is None:
            return True
        with self._request_condition:
            return (
                not self._reset_in_progress
                and request_generation == self._request_generation
            )

    # ------------------------------------------------------------------
    # Per-batch processing: call adapter, publish
    # ------------------------------------------------------------------
    def _process_batch(
        self,
        cam_idx: int,
        timestamps: List[float],
        images: List[np.ndarray],
        session_epoch: int = 0,
    ) -> bool:
        K = (
            self.camera_intrinsics_K[cam_idx]
            if cam_idx < len(self.camera_intrinsics_K)
            else None
        )
        try:
            pred: UnifiedPrediction = self.adapter.run(images, camera_intrinsics=K)
        except Exception as e:
            rospy.logerr(f"[{self.model_label}] adapter.run failed: {e}", exc_info=True)
            return False

        depth = pred.depth
        if depth is None:
            depth = camera_z_depth_from_world_points(pred.world_points, pred.extr_w2c)
        depth_conf = pred.depth_conf if pred.depth_conf is not None else pred.conf

        for idx, ts in enumerate(timestamps):
            cloud_msg = self._build_pointcloud_msg(
                pred.world_points[idx],
                pred.conf[idx] if pred.conf is not None else None,
                ts,
                cam_idx,
                pred.intensity[idx] if pred.intensity is not None else None,
                session_epoch,
            )
            self.pointcloud_pub.publish(cloud_msg)

            depth_msg = self._build_depth_msg(
                depth[idx],
                depth_conf[idx] if depth_conf is not None else None,
                ts,
                cam_idx,
                session_epoch,
            )
            self.depth_pub.publish(depth_msg)

        pose_msg = self._build_pose_msg(
            timestamps, pred.extr_w2c, pred.intr, cam_idx, session_epoch
        )
        self.pose_pub.publish(pose_msg)

        rospy.loginfo(
            f"[{self.model_label}] cam{cam_idx} infer={pred.inference_time_ms:.0f}ms "
            f"N={len(timestamps)} (published {len(timestamps)} cloud/depth + 1 pose)"
        )
        return True

    def _publish_request_terminal(
        self,
        request_timestamps: List[float],
        outcomes: Dict[float, bool],
        session_epoch: int,
    ) -> None:
        """Publish one final success/failure record for every accepted request."""
        unique_timestamps = list(dict.fromkeys(request_timestamps))
        msg = Float64MultiArray()
        msg.layout.dim = [
            MultiArrayDimension(
                label="requests", size=len(unique_timestamps), stride=len(unique_timestamps) * 2
            ),
            MultiArrayDimension(label="timestamp_status", size=2, stride=2),
        ]
        msg.layout.data_offset = session_epoch
        for timestamp in unique_timestamps:
            msg.data.extend([timestamp, 1.0 if outcomes.get(timestamp, False) else 0.0])
        self.request_terminal_pub.publish(msg)

    # ------------------------------------------------------------------
    # Message builders
    # ------------------------------------------------------------------
    def _build_pointcloud_msg(
        self,
        points: np.ndarray,
        confidence: Optional[np.ndarray],
        timestamp: float,
        cam_idx: int,
        intensity_hw: Optional[np.ndarray],
        session_epoch: int = 0,
    ) -> PointCloud2:
        points = np.asarray(points)
        if points.ndim != 3 or points.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) point cloud, got {points.shape}")

        height, width, _ = points.shape
        points_f32 = points.astype(np.float32, copy=False)
        flat_points = points_f32.reshape(-1, 3)

        if confidence is not None and confidence.shape != (height, width):
            rospy.logwarn(
                f"Confidence shape mismatch: {confidence.shape} vs ({height},{width})"
            )
            confidence = None

        intensity = None
        if intensity_hw is not None and intensity_hw.shape == (height, width):
            intensity = intensity_hw.reshape(-1, 1)

        if confidence is not None:
            conf_f32 = confidence.astype(np.float32, copy=False).reshape(-1, 1)
            if intensity is not None:
                # xyz + conf + intensity (vectorised via structured dtype, ~50x faster than per-point loop)
                point_step = 17
                fields = [
                    PointField(
                        name="x", offset=0, datatype=PointField.FLOAT32, count=1
                    ),
                    PointField(
                        name="y", offset=4, datatype=PointField.FLOAT32, count=1
                    ),
                    PointField(
                        name="z", offset=8, datatype=PointField.FLOAT32, count=1
                    ),
                    PointField(
                        name="confidence",
                        offset=12,
                        datatype=PointField.FLOAT32,
                        count=1,
                    ),
                    PointField(
                        name="intensity", offset=16, datatype=PointField.UINT8, count=1
                    ),
                ]
                packed = np.empty(
                    len(flat_points),
                    dtype=np.dtype(
                        [
                            ("x", np.float32),
                            ("y", np.float32),
                            ("z", np.float32),
                            ("confidence", np.float32),
                            ("intensity", np.uint8),
                        ]
                    ),
                )
                packed["x"] = flat_points[:, 0]
                packed["y"] = flat_points[:, 1]
                packed["z"] = flat_points[:, 2]
                packed["confidence"] = conf_f32[:, 0]
                packed["intensity"] = intensity[:, 0]
                data_bytes = packed.tobytes()
            else:
                data_with_conf = np.column_stack([flat_points, conf_f32])
                point_step = 16
                fields = [
                    PointField(
                        name="x", offset=0, datatype=PointField.FLOAT32, count=1
                    ),
                    PointField(
                        name="y", offset=4, datatype=PointField.FLOAT32, count=1
                    ),
                    PointField(
                        name="z", offset=8, datatype=PointField.FLOAT32, count=1
                    ),
                    PointField(
                        name="confidence",
                        offset=12,
                        datatype=PointField.FLOAT32,
                        count=1,
                    ),
                ]
                data_bytes = data_with_conf.tobytes()
        else:
            point_step = 12
            fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            ]
            data_bytes = flat_points.tobytes()

        msg = PointCloud2()
        msg.header.stamp = self._stamp_from_sec(timestamp)
        # rospy owns Header.seq and overwrites it at serialization time. This
        # internal topic does not use TF frame semantics, so preserve both the
        # camera identity and model session in a strict frame_id tag.
        msg.header.frame_id = f"cam{cam_idx};session={session_epoch}"
        msg.height = height
        msg.width = width
        msg.is_bigendian = False
        msg.is_dense = False
        msg.point_step = point_step
        msg.row_step = point_step * width
        msg.fields = fields
        msg.data = data_bytes
        return msg

    def _build_depth_msg(
        self,
        depth: np.ndarray,
        confidence: Optional[np.ndarray],
        timestamp: float,
        cam_idx: int,
        session_epoch: int = 0,
    ) -> Image:
        height, width = depth.shape
        depth_f32 = depth.astype(np.float32)
        conf_f32 = (
            confidence.astype(np.float32)
            if confidence is not None
            else np.ones((height, width), dtype=np.float32)
        )
        depth_with_conf = np.stack([depth_f32, conf_f32], axis=-1)

        msg = Image()
        msg.header.stamp = self._stamp_from_sec(timestamp)
        msg.header.frame_id = f"cam{cam_idx};session={session_epoch}"
        msg.height = height
        msg.width = width
        msg.encoding = "32FC2"
        msg.is_bigendian = False
        msg.step = width * 2 * 4
        msg.data = depth_with_conf.tobytes()
        return msg

    def _build_pose_msg(
        self,
        timestamps: List[float],
        extrinsics: np.ndarray,
        intrinsics: np.ndarray,
        cam_idx: int,
        session_epoch: int = 0,
    ) -> Float64MultiArray:
        """Per-frame layout (17 doubles): [ts, R(9, row-major), t(3), fx, fy, cx, cy]."""
        msg = Float64MultiArray()
        msg.layout.dim = [
            MultiArrayDimension(
                label="frames", size=len(timestamps), stride=len(timestamps) * 17
            ),
            MultiArrayDimension(label="data_per_frame", size=17, stride=17),
        ]
        # Internal VIStream protocol: data_offset carries the uint32 model
        # session; consumers still read the complete data payload directly.
        msg.layout.data_offset = session_epoch

        data: List[float] = []
        for idx, ts in enumerate(timestamps):
            ext = extrinsics[idx]
            R = ext[:, :3]
            t = ext[:, 3]
            K = intrinsics[idx]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            data.extend(
                [
                    ts,
                    float(R[0, 0]),
                    float(R[0, 1]),
                    float(R[0, 2]),
                    float(R[1, 0]),
                    float(R[1, 1]),
                    float(R[1, 2]),
                    float(R[2, 0]),
                    float(R[2, 1]),
                    float(R[2, 2]),
                    float(t[0]),
                    float(t[1]),
                    float(t[2]),
                    float(fx),
                    float(fy),
                    float(cx),
                    float(cy),
                ]
            )
        msg.data = data
        return msg

    @staticmethod
    def _parse_camera_intrinsics(n_cameras: int) -> List[Optional[np.ndarray]]:
        """Parse ~camera_intrinsics into a list of (3,3) K matrices.

        Accepts either form:
            camera_intrinsics:
              - {fx: ..., fy: ..., cx: ..., cy: ...}
              - {fx: ..., fy: ..., cx: ..., cy: ...}
        Or a single dict (broadcast to all cameras):
            camera_intrinsics: {fx: ..., fy: ..., cx: ..., cy: ...}
        Missing entries → None for that camera.
        """
        raw = rospy.get_param("~camera_intrinsics", None)
        result: List[Optional[np.ndarray]] = [None] * n_cameras
        if raw is None:
            return result

        entries = raw if isinstance(raw, list) else [raw] * n_cameras
        for i in range(min(n_cameras, len(entries))):
            d = entries[i]
            if not d:
                continue
            try:
                K = np.array(
                    [
                        [float(d["fx"]), 0.0, float(d["cx"])],
                        [0.0, float(d["fy"]), float(d["cy"])],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                )
                result[i] = K
                rospy.loginfo(
                    f"cam{i} intrinsics from yaml: fx={K[0,0]:.2f} fy={K[1,1]:.2f} "
                    f"cx={K[0,2]:.2f} cy={K[1,2]:.2f}"
                )
            except (KeyError, TypeError, ValueError) as e:
                rospy.logwarn(
                    f"cam{i} ~camera_intrinsics entry invalid ({e}); leaving as None"
                )
        return result

    @staticmethod
    def _stamp_from_sec(timestamp: float) -> rospy.Time:
        """Build rospy.Time using round() for nsec — matches C++ ros::Time(double).

        rospy.Time.from_sec() truncates with int() and can lose 1 ns; the C++
        side matches stamps with a 1 us window, but rounding here keeps the
        two ends bitwise identical.
        """
        secs = int(timestamp)
        nsecs = int(round((timestamp - secs) * 1e9))
        if nsecs >= 1_000_000_000:
            secs += 1
            nsecs -= 1_000_000_000
        elif nsecs < 0:
            secs -= 1
            nsecs += 1_000_000_000
        return rospy.Time(secs, nsecs)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _to_rgb_image(self, msg: Image) -> np.ndarray:
        encoding = msg.encoding.lower()
        if encoding in {"mono8", "8uc1"}:
            cv_image = self._image_buffer_view(msg, channels=1)
            return cv2.cvtColor(cv_image, cv2.COLOR_GRAY2RGB)
        if encoding in {"bgr8", "rgb8"}:
            cv_image = self._image_buffer_view(msg, channels=3)
            return (
                cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
                if encoding == "bgr8"
                else cv_image.copy()
            )
        if encoding in {"bgra8", "rgba8"}:
            cv_image = self._image_buffer_view(msg, channels=4)
            return (
                cv2.cvtColor(cv_image, cv2.COLOR_BGRA2RGB)
                if encoding == "bgra8"
                else cv2.cvtColor(cv_image, cv2.COLOR_RGBA2RGB)
            )
        rospy.logwarn_once(f"Unsupported image encoding '{msg.encoding}'")
        raise ValueError(f"Unsupported encoding: {msg.encoding}")

    @staticmethod
    def _image_buffer_view(msg: Image, channels: int) -> np.ndarray:
        row_bytes = int(msg.width) * channels
        step = int(msg.step)
        if msg.height <= 0 or msg.width <= 0 or step < row_bytes:
            raise ValueError(
                f"Invalid image layout: {msg.width}x{msg.height}, step={step}, channels={channels}"
            )

        data = np.frombuffer(msg.data, dtype=np.uint8)
        required_bytes = int(msg.height) * step
        if data.size < required_bytes:
            raise ValueError(
                f"Truncated image data: got {data.size} bytes, expected at least {required_bytes}"
            )

        rows = data[:required_bytes].reshape(int(msg.height), step)
        pixels = rows[:, :row_bytes]
        if channels == 1:
            return pixels.reshape(int(msg.height), int(msg.width))
        return pixels.reshape(int(msg.height), int(msg.width), channels)

    def _find_frame(
        self, buffer: "deque[BufferedImage]", target_timestamp: float
    ) -> Optional[BufferedImage]:
        tol = self.timestamp_tolerance
        for frame in reversed(buffer):
            if abs(frame.timestamp - target_timestamp) <= tol:
                return frame
            if frame.timestamp + tol < target_timestamp:
                break

        if buffer:
            buf_list = list(buffer)
            closest = min(buf_list, key=lambda f: abs(f.timestamp - target_timestamp))
            rospy.logwarn(
                f"Frame not found for target={target_timestamp:.6f}, tol={tol:.6f}. "
                f"Closest ts={closest.timestamp:.6f}, "
                f"buffer range=[{buf_list[0].timestamp:.6f}, {buf_list[-1].timestamp:.6f}], size={len(buf_list)}"
            )
        else:
            rospy.logwarn(
                f"Frame not found for target={target_timestamp:.6f}: empty buffer"
            )
        return None
