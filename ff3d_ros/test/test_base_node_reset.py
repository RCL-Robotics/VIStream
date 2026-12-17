import sys
import threading
import types
import unittest
from collections import deque
from io import BytesIO
from queue import Queue
from unittest.mock import patch

import numpy as np
from rospy.msg import serialize_message
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Float64MultiArray, UInt64

# The reset callback depends only on the ModelAdapter interface. Keep this
# ROS-master-free unit test runnable in the base Noetic environment, which does
# not install the heavyweight model runtime (PyTorch).
adapter_module = types.ModuleType("inference.adapter")
adapter_module.ModelAdapter = object
sys.modules.setdefault("inference.adapter", adapter_module)

from inference.base_node import BaseInferenceNode


class RecordingPublisher:
    def __init__(self, events):
        self.events = events
        self.messages = []

    def publish(self, message):
        self.events.append(("ack", int(message.data)))
        self.messages.append(message)


class MessagePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FailingPublisher:
    def publish(self, _message):
        raise RuntimeError("publish failed")


class ResetAdapter:
    def __init__(self, events, error=None):
        self.events = events
        self.error = error

    def reset(self):
        self.events.append(("reset", None))
        if self.error is not None:
            raise self.error


def make_node(events, error=None):
    node = BaseInferenceNode.__new__(BaseInferenceNode)
    node.adapter = ResetAdapter(events, error=error)
    node.model_label = "test-model"
    node.reset_epoch_ack_pub = RecordingPublisher(events)
    node.request_terminal_pub = MessagePublisher()
    node.request_queue = Queue()
    node.new_image_event = threading.Event()
    node._request_condition = threading.Condition()
    node._request_generation = 0
    node._next_request_token = 1
    node._occupied_request_token = None
    node._active_request_token = None
    node._active_request_generation = None
    node._reset_in_progress = False
    node._reset_serial_lock = threading.Lock()
    node._session_epoch = 0
    node._acknowledged_reset_epochs = set()
    return node


class ResetEpochCallbackTest(unittest.TestCase):
    @patch("inference.base_node.rospy.loginfo")
    def test_acknowledges_only_after_adapter_reset(self, _loginfo):
        events = []
        node = make_node(events)

        node._reset_epoch_callback(UInt64(data=42))

        self.assertEqual(events, [("reset", None), ("ack", 42)])
        self.assertEqual(len(node.reset_epoch_ack_pub.messages), 1)
        self.assertIsInstance(node.reset_epoch_ack_pub.messages[0], UInt64)
        self.assertEqual(node._session_epoch, 42)
        self.assertFalse(node._reset_in_progress)

    @patch("inference.base_node.rospy.logerr")
    @patch("inference.base_node.rospy.loginfo")
    def test_fails_closed_when_adapter_reset_raises(self, _loginfo, _logerr):
        events = []
        node = make_node(events, error=RuntimeError("reset failed"))

        node._reset_epoch_callback(UInt64(data=99))

        self.assertEqual(events, [("reset", None)])
        self.assertEqual(node.reset_epoch_ack_pub.messages, [])
        self.assertTrue(node._reset_in_progress)

    @patch("inference.base_node.rospy.logerr")
    @patch("inference.base_node.rospy.loginfo")
    def test_failed_reset_can_be_retried_with_a_new_epoch(
        self, _loginfo, _logerr
    ):
        events = []
        node = make_node(events, error=RuntimeError("reset failed"))
        node._reset_epoch_callback(UInt64(data=5))
        self.assertTrue(node._reset_in_progress)

        node.adapter.error = None
        node._reset_epoch_callback(UInt64(data=6))

        self.assertEqual(events, [("reset", None), ("reset", None), ("ack", 6)])
        self.assertEqual(node._session_epoch, 6)
        self.assertFalse(node._reset_in_progress)

    @patch("inference.base_node.rospy.logerr")
    @patch("inference.base_node.rospy.loginfo")
    def test_ack_publish_failure_restores_closed_gate(self, _loginfo, _logerr):
        events = []
        node = make_node(events)
        node.reset_epoch_ack_pub = FailingPublisher()

        node._reset_epoch_callback(UInt64(data=8))

        self.assertEqual(events, [("reset", None)])
        self.assertEqual(node._session_epoch, 8)
        self.assertTrue(node._reset_in_progress)

    @patch("inference.base_node.rospy.loginfo")
    def test_invalidates_queued_requests_before_acknowledging(self, _loginfo):
        events = []
        node = make_node(events)
        node._occupied_request_token = 1
        node.request_queue.put((1, 0, 0, [1.0]))

        node._reset_epoch_callback(UInt64(data=7))

        self.assertTrue(node.request_queue.empty())
        self.assertEqual(node.request_queue.unfinished_tasks, 0)
        self.assertEqual(node._request_generation, 1)
        self.assertEqual(events, [("reset", None), ("ack", 7)])

    @patch("inference.base_node.rospy.loginfo")
    def test_waits_for_active_handler_before_reset_and_ack(self, _loginfo):
        events = []
        node = make_node(events)
        with node._request_condition:
            node._occupied_request_token = 1
            node._active_request_token = 1
            node._active_request_generation = 0

        reset_thread = threading.Thread(
            target=node._reset_epoch_callback, args=(UInt64(data=9),)
        )
        reset_thread.start()
        with node._request_condition:
            self.assertTrue(
                node._request_condition.wait_for(
                    lambda: node._reset_in_progress, timeout=1.0
                )
            )
        self.assertTrue(reset_thread.is_alive())
        self.assertEqual(events, [])

        with node._request_condition:
            node._occupied_request_token = None
            node._active_request_token = None
            node._active_request_generation = None
            node._request_condition.notify_all()
        reset_thread.join(timeout=1.0)

        self.assertFalse(reset_thread.is_alive())
        self.assertEqual(events, [("reset", None), ("ack", 9)])

    @patch("inference.base_node.rospy.logwarn")
    def test_accepts_only_the_active_session_when_gate_is_open(self, _logwarn):
        node = make_node([])
        node._session_epoch = 17

        stale = Float64MultiArray(data=[1.0])
        stale.layout.data_offset = 16
        node.request_callback(stale)
        self.assertTrue(node.request_queue.empty())

        current = Float64MultiArray(data=[2.0])
        current.layout.data_offset = 17
        node.request_callback(current)
        self.assertEqual(node.request_queue.get_nowait(), (1, 0, 17, [2.0]))
        node.request_queue.task_done()
        node._occupied_request_token = None

        node._reset_in_progress = True
        node.request_callback(current)
        self.assertTrue(node.request_queue.empty())

    @patch("inference.base_node.rospy.logwarn")
    def test_capacity_one_gate_rejects_without_enqueuing(self, _logwarn):
        node = make_node([])
        node._session_epoch = 17
        first = Float64MultiArray(data=[2.0])
        first.layout.data_offset = 17
        second = Float64MultiArray(data=[3.0])
        second.layout.data_offset = 17

        node.request_callback(first)
        node.request_callback(second)

        self.assertEqual(node.request_queue.qsize(), 1)
        self.assertEqual(node.request_queue.get_nowait(), (1, 0, 17, [2.0]))
        node.request_queue.task_done()
        self.assertEqual(node._occupied_request_token, 1)
        self.assertEqual(len(node.request_terminal_pub.messages), 1)
        terminal = node.request_terminal_pub.messages[0]
        self.assertEqual(terminal.layout.data_offset, 17)
        self.assertEqual(terminal.data, [3.0, 0.0])

    @patch("inference.base_node.rospy.logwarn")
    @patch("inference.base_node.rospy.logerr")
    def test_busy_rejection_publish_failure_does_not_escape_callback(
        self, _logerr, _logwarn
    ):
        node = make_node([])
        node._session_epoch = 17
        node._occupied_request_token = 1
        node.request_terminal_pub = FailingPublisher()
        request = Float64MultiArray(data=[3.0])
        request.layout.data_offset = 17

        node.request_callback(request)

        self.assertTrue(node.request_queue.empty())
        _logerr.assert_called_once()

    def test_worker_releases_capacity_before_terminal_and_accepts_10_plus_1(self):
        node = make_node([])
        node._session_epoch = 17
        shutdown = threading.Event()
        batches = []
        occupied_at_terminal = []

        def handle_batch(timestamps, _generation, _session_epoch):
            batches.append(list(timestamps))
            return {timestamp: True for timestamp in timestamps}

        class ChainedTerminalPublisher:
            def __init__(self):
                self.messages = []

            def publish(self, message):
                occupied_at_terminal.append(node._occupied_request_token)
                self.messages.append(message)
                if len(self.messages) == 1:
                    continuation = Float64MultiArray(data=[11.0])
                    continuation.layout.data_offset = 17
                    node.request_callback(continuation)
                else:
                    shutdown.set()

        node.handle_request_batch = handle_batch
        node.request_terminal_pub = ChainedTerminalPublisher()
        warmup = Float64MultiArray(data=[float(i) for i in range(1, 11)])
        warmup.layout.data_offset = 17
        node.request_callback(warmup)

        with patch(
            "inference.base_node.rospy.is_shutdown",
            side_effect=lambda: shutdown.is_set(),
        ):
            worker = threading.Thread(target=node.request_worker)
            worker.start()
            worker.join(timeout=1.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(batches, [[float(i) for i in range(1, 11)], [11.0]])
        self.assertEqual(occupied_at_terminal, [None, None])
        self.assertEqual(len(node.request_terminal_pub.messages), 2)
        self.assertEqual(node.request_queue.unfinished_tasks, 0)

    @patch("inference.base_node.rospy.logerr")
    def test_rejects_epochs_that_cannot_be_carried_by_protocol(self, _logerr):
        events = []
        node = make_node(events)

        node._reset_epoch_callback(UInt64(data=1 << 32))

        self.assertEqual(events, [])
        self.assertEqual(node._session_epoch, 0)

    def test_session_tags_survive_rospy_header_serialization(self):
        node = make_node([])
        session_epoch = 0x80000000
        points = np.ones((1, 1, 3), dtype=np.float32)
        confidence = np.ones((1, 1), dtype=np.float32)
        depth = np.ones((1, 1), dtype=np.float32)
        extrinsics = np.concatenate(
            [np.eye(3, dtype=np.float32), np.zeros((3, 1), dtype=np.float32)],
            axis=1,
        )[None, ...]
        intrinsics = np.eye(3, dtype=np.float32)[None, ...]

        cloud = node._build_pointcloud_msg(
            points, confidence, 1.0, 0, None, session_epoch
        )
        depth_message = node._build_depth_msg(
            depth, confidence, 1.0, 0, session_epoch
        )
        poses = node._build_pose_msg(
            [1.0], extrinsics, intrinsics, 0, session_epoch
        )

        cloud_wire = BytesIO()
        serialize_message(cloud_wire, 37, cloud)
        decoded_cloud = PointCloud2()
        decoded_cloud.deserialize(cloud_wire.getvalue()[4:])

        depth_wire = BytesIO()
        serialize_message(depth_wire, 38, depth_message)
        decoded_depth = Image()
        decoded_depth.deserialize(depth_wire.getvalue()[4:])

        # rospy replaces seq with its publisher counter. frame_id is preserved.
        self.assertEqual(decoded_cloud.header.seq, 37)
        self.assertEqual(decoded_cloud.header.frame_id, "cam0;session=2147483648")
        self.assertEqual(decoded_depth.header.seq, 38)
        self.assertEqual(decoded_depth.header.frame_id, "cam0;session=2147483648")
        self.assertEqual(poses.layout.data_offset, session_epoch)

    def test_xyz_only_cloud_is_identical_without_dead_intensity_input(self):
        node = make_node([])
        points = np.arange(18, dtype=np.float32).reshape(2, 3, 3)
        intensity = np.arange(6, dtype=np.uint8).reshape(2, 3)

        legacy = node._build_pointcloud_msg(points, None, 1.0, 0, intensity)
        trimmed = node._build_pointcloud_msg(points, None, 1.0, 0, None)

        self.assertEqual([field.name for field in legacy.fields], ["x", "y", "z"])
        self.assertEqual(legacy.fields, trimmed.fields)
        self.assertEqual(legacy.point_step, trimmed.point_step)
        self.assertEqual(legacy.row_step, trimmed.row_step)
        self.assertEqual(legacy.data, trimmed.data)

    @patch("inference.base_node.rospy.loginfo")
    def test_duplicate_epoch_replays_ack_without_reset(self, _loginfo):
        events = []
        node = make_node(events)
        node._reset_epoch_callback(UInt64(data=11))

        node._reset_epoch_callback(UInt64(data=11))

        self.assertEqual(
            events, [("reset", None), ("ack", 11), ("ack", 11)]
        )
        self.assertEqual(node._session_epoch, 11)
        self.assertFalse(node._reset_in_progress)

    @patch("inference.base_node.rospy.loginfo")
    def test_delayed_old_epoch_replays_ack_without_rolling_back_session(
        self, _loginfo
    ):
        events = []
        node = make_node(events)
        node._reset_epoch_callback(UInt64(data=11))
        node._reset_epoch_callback(UInt64(data=12))

        node._reset_epoch_callback(UInt64(data=11))

        self.assertEqual(
            events,
            [
                ("reset", None),
                ("ack", 11),
                ("reset", None),
                ("ack", 12),
                ("ack", 11),
            ],
        )
        self.assertEqual(node._session_epoch, 12)
        self.assertFalse(node._reset_in_progress)

    def test_terminal_echoes_session_and_per_timestamp_outcome(self):
        node = make_node([])

        node._publish_request_terminal(
            [1.0, 2.0, 1.0], {1.0: True, 2.0: False}, 23
        )

        self.assertEqual(len(node.request_terminal_pub.messages), 1)
        terminal = node.request_terminal_pub.messages[0]
        self.assertEqual(terminal.layout.data_offset, 23)
        self.assertEqual(terminal.data, [1.0, 1.0, 2.0, 0.0])

    @patch("inference.base_node.rospy.is_shutdown", return_value=False)
    def test_missing_image_returns_a_failed_outcome(self, _is_shutdown):
        node = make_node([])
        node.request_wait_timeout = 0.0
        node.timestamp_tolerance = 1e-3
        node.image_buffers = {0: deque()}
        node.buffer_lock = threading.Lock()

        outcomes = node.handle_request_batch([4.0], 0, 0)

        self.assertEqual(outcomes, {4.0: False})


if __name__ == "__main__":
    unittest.main()
