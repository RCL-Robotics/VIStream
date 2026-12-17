# ff3d_ros

This catkin package owns the ROS request/response bridge used by the
initializer and VIStream: one streaming model node, `ros/inference_node.py`,
with the HorizonStream adapter and its configuration. Model implementations,
checkpoints, and datasets are intentionally not vendored here.

The adapter locates HorizonStream through `HORIZONSTREAM_SOURCE_PATH` (a clone
of <https://github.com/3DAgentWorld/HorizonStream>); an importable
`horizonstream` installation also works. Run the node with HorizonStream's own
Python environment, given by `MODEL_PYTHON` (the same variable as in
`vistream.env.example`; `vistream.sh` reads both from `vistream.env`). The
legacy name `HS_PYTHON` is still accepted when `MODEL_PYTHON` is unset:

```bash
export MODEL_PYTHON=/absolute/path/to/horizonstream-env/bin/python3
export HORIZONSTREAM_SOURCE_PATH=/absolute/path/to/HorizonStream
roslaunch ff3d_ros inference.launch camera_topic:=/my/cam0 fx:=... fy:=... cx:=... cy:=...
```

`inference.launch` arguments:

| Argument | Default | Meaning |
|---|---|---|
| `python_executable` | `$MODEL_PYTHON`, else legacy `$HS_PYTHON`, else `python3` | Interpreter that runs the node |
| `params_file` | `config/horizonstream_params.yaml` | Base node parameters |
| `camera_topic` | `/vistream_estimator/camera_raw/cam0` | cam0 image topic (`~camera_topics`) |
| `fx`, `fy`, `cx`, `cy` | empty (`fy` defaults to `fx`) | cam0 intrinsics in pixels of the image on `camera_topic` (`~camera_intrinsics`); leave `fx` empty to use the intrinsics HorizonStream predicts |
| `checkpoint_path` | empty | HorizonStream checkpoint; empty keeps the one named by its config |
| `horizonstream_cfg` | empty | HorizonStream model config; empty uses `configs/horizonstream_infer.yaml` in the source tree |

## Protocol (developers)

The wrapper subscribes to the processed cam0 stream and
`/ff3d/request_timestamps`. It publishes point clouds, camera
poses, and depth on `/ff3d/pointcloud`, `/ff3d/poses`, and `/ff3d/depth`. To clear the
stateful model session, publish a monotonically increasing `std_msgs/UInt64`
on `/ff3d/reset_epoch`. The node waits for the adapter reset to
finish, then publishes the same epoch on `/ff3d/reset_ack_epoch`.
It emits no acknowledgement when reset fails, so a requester can fail closed
instead of submitting inference into an ambiguously ordered session.
The requester must first drain any request it already published and must not
publish the new session until the matching acknowledgement arrives; the C++
runtime and initializer implement both sides of that ordering contract.
Within this in-tree protocol, `Float64MultiArray.layout.data_offset` carries
the uint32 session on requests, poses, and request terminals. Point clouds and
depth images carry `cam<index>;session=<uint32>` in `Header.frame_id`, because
rospy overwrites `Header.seq` while serializing. These internal topics do not
use TF frame semantics, and consumers read the complete data payload directly.
After every accepted request, the server publishes
`[timestamp, success]` pairs on `/ff3d/request_terminal`. The
initializer and the asynchronous client require that tagged terminal in
addition to the requested outputs. Missing images and inference/publication
failures in the async path end as KLT-only, and the C++ transport watchdog also
recovers a slot if a terminal or required cross-topic payload is lost. The
current server admits only one request at a time, so a watchdog expiry cannot
build an inference FIFO behind still-running GPU work.

HorizonStream is stateful: one model sequence persists across requests until
a reset. The first request after start or reset must contain exactly the
model's window size (10 frames by default), so set `init_num_pose` and
`init_ff3d_stream_warmup_frames` to that count; later requests usually carry
one keyframe.

## Confidence filtering

HorizonStream exposes an unbounded expp1 depth-confidence score. Its adapter
uses that score only as a hard point gate, never as an optimizer weight. It
converts `depth_conf` back to its raw logit with
`log(max(depth_conf - 1, epsilon))`. The first stream warm-up batch sets one
global percentile threshold, which remains frozen until reset. Later frames
below the calibrated retained-point ratio are rejected instead of
renormalized. The adapter invalidates rejected point geometry before
publication, omits the uncalibrated point-confidence field, and retains
native-scale confidence on the depth topic for diagnostics. The initializer
and live optimizer therefore reject gated geometry while assigning every
accepted point unit confidence.

## Tests

The pytest suite loads no model; it needs `pytest`, NumPy, OpenCV, PyTorch, and
rospy, which the `MODEL_PYTHON` environment provides. Source ROS and the catkin
workspace that built this package, then run from this package directory:

```bash
source /opt/ros/noetic/setup.bash
source /path/to/catkin_ws/devel/setup.bash
cd ff3d_ros
PYTHONPATH="$PWD/ros${PYTHONPATH:+:$PYTHONPATH}" "$MODEL_PYTHON" -m pytest -q test
```

If the interpreter fails to start with a libffi `ImportError` (the conda
environment and ROS disagree on libffi), prefix the command with
`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libffi.so.7`. The runners and
`vistream.sh` apply the library named by `LD_PRELOAD_MODEL` (legacy
`LD_PRELOAD_HS` is still accepted) when they start the node.

Catkin also registers the suite as the `ff3d_ros` run-tests target. Its
interpreter is the CMake cache variable `FF3D_ROS_TEST_PYTHON_EXECUTABLE`,
which defaults to catkin's `PYTHON_EXECUTABLE`; configure it with
`-DFF3D_ROS_TEST_PYTHON_EXECUTABLE="$MODEL_PYTHON"`.
