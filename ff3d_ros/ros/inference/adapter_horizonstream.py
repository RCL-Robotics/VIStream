"""HorizonStream model adapter (streaming).

A single sequence persists across ROS requests. Each request appends a chunk
to the existing state and the model's KV/GLA caches carry long-horizon
context; the initializer sends the warm-up chunk and the odometry path then
streams one keyframe per request. The acknowledged
`/ff3d/reset_epoch` protocol drops the state when starting a new
session / changing dataset.

Streaming protocol (contract with the C++ side):
  1. WARM-UP: first request after start/reset MUST contain EXACTLY
     window_size frames (default 10). Less = the model lacks context;
     more = motion_averaging's reshape fails. The C++ side has to buffer
     keyframes before sending the first stream request.
  2. STREAMING: subsequent requests can be any size (typically 1 keyframe).
     The model's attention window remains window_size; previous frames live
     in the cache.
  3. ORDER: keyframes must be sent in capture-time order. No real-time clock
     required — the model only sees ordinal frame index.
  4. RESET: use reset_epoch/reset_ack_epoch, which guarantees ordering.

Pose decoding pipeline (matches horizonstream/core/infer.py exactly):
  model.forward_chunk → outputs["chunk_cam_map"] of shape (B, X, Win, cam_dim)
  ↓ online_motion_averaging, fed one chunk at a time into adapter-held
    buffers (the incremental form of compute_motion_averaged_camera_maps)
  ↓ compose the pose encoding of the last S frames → this chunk's new frames
  pose_encoding_to_extri_intri → (extri (B, S, 3, 4), intri (B, S, 3, 3))
"""
import os
import threading
import time
from typing import List, Optional

import numpy as np
import rospy
import torch
import yaml

from .source_paths import ensure_source_importable

_hs_root = str(
    ensure_source_importable(
        import_name="horizonstream",
        environment_name="HORIZONSTREAM_SOURCE_PATH",
        repository_names=("HorizonStream",),
    )
)

from horizonstream.core.model import HorizonStreamModel
from horizonstream.runtime.motion_averaging import online_motion_averaging
from horizonstream.utils.vendor.models.components.utils.pose_enc import (
    pose_encoding_to_extri_intri,
)
from horizonstream.utils.vendor.models.components.utils.rotation import mat_to_quat

from .adapter import ModelAdapter, resize_to_target
from .confidence import apply_confidence_gate_to_points, expp1_confidence_to_logit
from .horizonstream_rope import RopeSyncOptimization
from .schema import UnifiedPrediction


class HorizonStreamAdapter(ModelAdapter):
    def __init__(self) -> None:
        # HorizonStream's model factory needs the same nested cfg as the
        # official inference yaml — load it verbatim and let the user
        # override the checkpoint path via ~checkpoint_path if needed.
        default_cfg_path = os.path.join(_hs_root, "configs", "horizonstream_infer.yaml")
        cfg_path = rospy.get_param("~horizonstream_cfg", default_cfg_path)
        with open(cfg_path) as f:
            full_cfg = yaml.safe_load(f)
        model_cfg = full_cfg.get("model", {})

        ckpt_override = rospy.get_param("~checkpoint_path", None)
        if ckpt_override:
            model_cfg["checkpoint"] = ckpt_override
        ck = model_cfg.get("checkpoint")
        if ck and not os.path.isabs(ck):
            model_cfg["checkpoint"] = os.path.join(_hs_root, ck)

        # The model's attention window. Trained at 10 frames; chunks beyond the
        # first inherit this as their *logical* window even when only 1 new
        # frame is being streamed in. Reading from HorizonStream's own cfg
        # avoids drift if upstream changes its default.
        self.window_size = int(full_cfg.get("inference", {}).get("window_size", 10))

        self.target_width = int(rospy.get_param("~target_width", 518))
        self.preprocess_mode = rospy.get_param("~preprocess_mode", "crop")
        self.point_confidence_filter_enabled = bool(
            rospy.get_param("~point_confidence_filter_enabled", True)
        )
        self.point_confidence_calibration_percentile = float(
            rospy.get_param("~point_confidence_calibration_percentile", 20.0)
        )
        if not 0.0 <= self.point_confidence_calibration_percentile <= 100.0:
            raise ValueError("~point_confidence_calibration_percentile must be in [0, 100]")
        self.point_confidence_frame_quality_ratio = float(
            rospy.get_param("~point_confidence_frame_quality_ratio", 0.5)
        )
        if not 0.0 <= self.point_confidence_frame_quality_ratio <= 1.0:
            raise ValueError("~point_confidence_frame_quality_ratio must be in [0, 1]")
        self._point_confidence_logit_threshold = None
        self._point_confidence_min_retained_ratio = None

        rospy.loginfo(
            f"[HS] confidence_filter={self.point_confidence_filter_enabled}; "
            f"calibration_percentile={self.point_confidence_calibration_percentile:.1f}; "
            f"frame_quality_ratio={self.point_confidence_frame_quality_ratio:.2f}"
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        capability = torch.cuda.get_device_capability() if self.device.type == "cuda" else None
        self.amp_dtype = torch.bfloat16 if capability and capability[0] >= 8 else torch.float16

        rospy.loginfo(f"[HS] loading HorizonStream from {model_cfg.get('checkpoint')} ...")
        self.model = HorizonStreamModel(model_cfg).to(self.device)
        self.model.eval()
        # Activation checkpointing only saves memory in training; inference runs without it.
        for module in self.model.modules():
            for flag in ("use_checkpoint", "use_chunkwise_checkpoint"):
                if getattr(module, flag, None) is True:
                    setattr(module, flag, False)
        self._rope_sync = RopeSyncOptimization(self.model)
        rospy.loginfo("[HS] streaming RoPE optimization: %s (%s)",
                      self._rope_sync.enabled, self._rope_sync.reason)
        rospy.loginfo("[HS] model ready")

        # Persistent stream state. Lazily built on first call; mutated by
        # run() and externally cleared by reset(). Lock guards all — reset()
        # arrives on the ROS subscriber thread while run() executes on the
        # request_worker thread.
        #
        # _anchor_w2c (4x4) is the W2C of the SEQUENCE's first frame (chunk 0
        # frame 0 right after build_sequence_state). All published extrinsics
        # and point clouds are normalized so this frame is the "C0" world —
        # matching the C++ side's convention (R_C0toCi). It is set once at
        # chunk 0 and reused for every later chunk so that all point clouds
        # across the sequence live in the same coordinate frame.
        self._state = None
        self._chunk_idx = 0
        self._anchor_w2c = None
        self._total_frames = 0
        self._state_lock = threading.Lock()

        # Pre-allocated buffers for INCREMENTAL motion averaging.
        # HS only exposes compute_motion_averaged_camera_maps() (batch wrapper)
        # which re-loops every chunk on each call -> O(N) per chunk, O(N^2)
        # cumulative across a stream. We sidestep that by calling
        # online_motion_averaging() directly with these buffers held in adapter
        # state, advancing the pointers in place. Per-chunk cost becomes O(1).
        # Allocated in __init__ (not lazily) so the first stream call is fast.
        self._max_stream_frames = int(rospy.get_param("~max_stream_frames", 10000))
        Win = self.window_size
        N = self._max_stream_frames
        B = 1
        self._buf_online_w2c = torch.empty(B, N, 3, 4, device=self.device, dtype=torch.float32)
        self._buf_last_w2c = torch.empty(B, N, 3, 4, device=self.device, dtype=torch.float32)
        # online_S defaults to 1.0; online_motion_averaging only overwrites
        # specific entries — uninitialized slots must read as identity scale.
        self._buf_online_S = torch.ones(B, max(1, N - (Win - 1)), 1, device=self.device, dtype=torch.float32)
        self._buf_valid_relative = torch.empty(B, max(1, N - (Win - 1)), Win, 3, 4, device=self.device, dtype=torch.float32)
        self._buf_valid_focals = torch.empty(B, max(1, N - (Win - 1)), Win, 4, device=self.device, dtype=torch.float32)
        self._online_ptr = 0
        self._valid_ptr = 0

    def reset(self) -> None:
        """Drop persistent stream state and the cached anchor."""
        with self._state_lock:
            self._state = None
            self._chunk_idx = 0
            self._anchor_w2c = None
            self._total_frames = 0
            # Pointers reset; buffer contents become "stale" but are overwritten
            # on the next chunk before being read. online_S must go back to 1.0
            # because online_motion_averaging only writes specific entries.
            self._online_ptr = 0
            self._valid_ptr = 0
            self._buf_online_S.fill_(1.0)
            self._point_confidence_logit_threshold = None
            self._point_confidence_min_retained_ratio = None
        rospy.loginfo("[HS] stream state cleared")

    def _build_point_confidence_gate(
        self,
        depth_confidence: np.ndarray,
        depth_maps: np.ndarray,
    ) -> np.ndarray:
        confidence_logits = expp1_confidence_to_logit(depth_confidence)
        valid = (
            np.isfinite(confidence_logits)
            & np.isfinite(depth_maps)
            & (depth_maps > 0.0)
        )
        valid_counts = np.count_nonzero(valid, axis=(1, 2))
        if not valid.any():
            rospy.logwarn("[HS] confidence calibration has no valid depth-confidence samples")
            return np.zeros(valid.shape, dtype=np.float32)

        calibrating = self._point_confidence_logit_threshold is None
        if calibrating:
            threshold = float(
                np.percentile(
                    confidence_logits[valid],
                    self.point_confidence_calibration_percentile,
                )
            )
            calibration_gate = valid & (confidence_logits >= threshold)
            calibration_ratios = np.divide(
                np.count_nonzero(calibration_gate, axis=(1, 2)),
                valid_counts,
                out=np.zeros(valid_counts.shape, dtype=np.float64),
                where=valid_counts > 0,
            )
            reference_ratio = float(np.median(calibration_ratios[valid_counts > 0]))
            min_retained_ratio = self.point_confidence_frame_quality_ratio * reference_ratio
            self._point_confidence_logit_threshold = threshold
            self._point_confidence_min_retained_ratio = min_retained_ratio
            rospy.loginfo(
                "[HS] calibrated fixed confidence gate: logit >= %.4f "
                "(confidence >= %.4f), reference retained ratio %.3f, frame minimum %.3f",
                threshold,
                1.0 + np.exp(threshold),
                reference_ratio,
                min_retained_ratio,
            )
        else:
            threshold = self._point_confidence_logit_threshold
            min_retained_ratio = self._point_confidence_min_retained_ratio

        gate = valid & (confidence_logits >= threshold)
        retained_counts = np.count_nonzero(gate, axis=(1, 2))
        retained_ratios = np.divide(
            retained_counts,
            valid_counts,
            out=np.zeros(valid_counts.shape, dtype=np.float64),
            where=valid_counts > 0,
        )
        rejected_frames = (valid_counts == 0) | (retained_ratios < min_retained_ratio)
        gate[rejected_frames] = False
        if rejected_frames.any():
            rospy.logwarn(
                "[HS] confidence gate rejected %d/%d frame(s); retained ratios=%s, minimum=%.3f",
                int(np.count_nonzero(rejected_frames)),
                int(rejected_frames.size),
                np.array2string(retained_ratios, precision=3, separator=","),
                min_retained_ratio,
            )
        return gate.astype(np.float32)

    def run(
        self,
        images: List[np.ndarray],
        camera_intrinsics: Optional[np.ndarray] = None,
    ) -> UnifiedPrediction:
        t0 = time.perf_counter()
        image_tensor, (orig_h, orig_w), (H, W) = resize_to_target(
            images, self.target_width, self.preprocess_mode
        )
        S = image_tensor.shape[0]
        images_device = image_tensor.unsqueeze(0).to(self.device, non_blocking=True)
        t_preprocess_ms = (time.perf_counter() - t0) * 1000

        t_start = time.perf_counter()

        with torch.no_grad():
            with self._state_lock:
                if self._state is None:
                    # Fresh state: the FIRST call after init/reset lands here.
                    state = self.model.build_sequence_state()
                    chunk_idx = 0
                    # Stream warm-up MUST be exactly window_size frames:
                    #   1. The model trained chunk 0 on window_size frames; fewer
                    #      means insufficient context to establish the reference
                    #      frame, KV cache, and metric scale.
                    #   2. compute_motion_averaged_camera_maps' multi-chunk path
                    #      reshapes every chunk's cam_map with the configured
                    #      window_size — so chunk 0's inner dim must match,
                    #      i.e. S == window_size.
                    # The C++ side should buffer until it has window_size
                    # keyframes before sending the first stream request.
                    if S != self.window_size:
                        raise ValueError(
                            f"[HS] stream warm-up requires exactly {self.window_size} "
                            f"frame(s), got {S}. Caller must buffer keyframes before "
                            f"the first stream request, or send a /ff3d/reset_epoch "
                            f"reset and try again with the right count."
                        )
                else:
                    state = self._state
                    chunk_idx = self._chunk_idx

                # forward_chunk's window_size is the model's attention window:
                #   chunk 0     -> equals the actual #frames (S)
                #   chunk >= 1  -> equals the configured window_size, regardless
                #                  of how many new frames this chunk brings
                # See horizonstream/core/infer.py: current_window_size = (
                #     end - start if chunk_idx == 0 else window_size
                # )
                win = S if chunk_idx == 0 else self.window_size

                with self._rope_sync.chunk(images_device, window_size=win, chunk_idx=chunk_idx):
                    if self.device.type == "cuda":
                        with torch.cuda.amp.autocast(dtype=self.amp_dtype):
                            outputs = self.model.forward_chunk(
                                images_device, window_size=win, chunk_idx=chunk_idx, state=state,
                            )
                    else:
                        outputs = self.model.forward_chunk(
                            images_device, window_size=win, chunk_idx=chunk_idx, state=state,
                        )
                t_forward_ms = (time.perf_counter() - t_start) * 1000

                # Pose decoding. `outputs["chunk_cam_map"]` is (B, X, Win, cam_dim)
                # where X = refinement iters (chunk 0) or new-frame count (chunk N>=1).
                # See horizonstream/runtime/motion_averaging.py for the reshape.
                chunk_cam_map_t = outputs["chunk_cam_map"].detach().to(dtype=torch.float32)

                t_motion0 = time.perf_counter()
                # INCREMENTAL: feed only this chunk into online_motion_averaging
                # using adapter-held buffers. Per-chunk cost O(1) instead of O(N).
                self._online_ptr, self._valid_ptr = online_motion_averaging(
                    chunk_cam_map=chunk_cam_map_t,
                    chunk_idx=chunk_idx,
                    B=1,
                    Win=self.window_size,
                    online_absolute_poses=self._buf_online_w2c,
                    online_S=self._buf_online_S,
                    valid_relative_poses=self._buf_valid_relative,
                    valid_focals_scales_shifts=self._buf_valid_focals,
                    online_ptr=self._online_ptr,
                    valid_ptr=self._valid_ptr,
                    last_absolute_poses=self._buf_last_w2c,
                    dtype=torch.float32,
                )
                self._total_frames += S
                pose_enc = self._compose_pose_enc_for_last_S(S)   # (1, S, 9)
                t_motion_ms = (time.perf_counter() - t_motion0) * 1000

                extri, intri = pose_encoding_to_extri_intri(pose_enc, image_size_hw=(H, W))
                extr_model = extri.squeeze(0).cpu().numpy()    # (S, 3, 4) W2C in MODEL world

                # Roll caches forward for the next streaming chunk.
                self.model.advance_sequence_state(state, is_last_chunk=False)
                self._state = state
                self._chunk_idx = chunk_idx + 1
                # Establish anchor on the FIRST chunk of the sequence; reuse
                # it for every subsequent chunk so the whole stream lives in
                # one consistent C0 frame. After motion averaging, the first
                # frame of online_cam_map IS the sequence frame 0 — but the
                # model world it lives in is fixed once we cache it.
                if self._anchor_w2c is None:
                    # First chunk — sequence's frame 0 is THIS chunk's frame 0.
                    w2c_anchor = np.eye(4, dtype=np.float32)
                    w2c_anchor[:3, :] = extr_model[0]
                    self._anchor_w2c = w2c_anchor.copy()
                else:
                    w2c_anchor = self._anchor_w2c

                depth_t = outputs["depth"]
                depth_conf_t = outputs.get("depth_conf")
                depth_maps = depth_t.squeeze(0).squeeze(-1).to(torch.float32).cpu().numpy()
                depth_conf = (
                    depth_conf_t.squeeze(0).to(torch.float32).cpu().numpy()
                    if depth_conf_t is not None else None
                )
                point_gate = None
                if self.point_confidence_filter_enabled:
                    if depth_conf is None:
                        rospy.logwarn_once(
                            "[HS] point-confidence filtering is enabled, but depth_conf is unavailable"
                        )
                    else:
                        point_gate = self._build_point_confidence_gate(
                            depth_conf,
                            depth_maps,
                        )
                if depth_conf is not None:
                    depth_conf = np.nan_to_num(depth_conf, nan=0.0, posinf=0.0, neginf=0.0)

        t_post0 = time.perf_counter()
        inference_time_ms = (time.perf_counter() - t_start) * 1000

        # Intrinsics. The model predicts intrinsics with cx/cy fixed at image
        # center. If the user provided a calibrated K via ~camera_intrinsics,
        # scale it to the processed image size and override — both for
        # unprojection (so ray directions match the real camera) and for the
        # published pose msg.
        if camera_intrinsics is not None:
            sx, sy = W / float(orig_w), H / float(orig_h)
            K_user = camera_intrinsics.astype(np.float32).copy()
            K_user[0, 0] *= sx
            K_user[0, 2] *= sx
            K_user[1, 1] *= sy
            K_user[1, 2] *= sy
            intr_np = np.tile(K_user, (S, 1, 1))
            rospy.loginfo_once(
                f"[HS] overriding predicted K with user-provided intrinsics "
                f"(scaled fx={K_user[0,0]:.2f} fy={K_user[1,1]:.2f} "
                f"cx={K_user[0,2]:.2f} cy={K_user[1,2]:.2f})"
            )
        else:
            intr_np = intri.squeeze(0).cpu().numpy()

        # Normalize extrinsics to the sequence's C0 frame:
        #   new_W2C[i] = W2C_i @ inv(W2C_anchor)   (maps C0 -> cam_i)
        # For chunk 0 frame 0 this is identity by construction. Every chunk
        # uses the SAME anchor so the entire sequence shares one consistent
        # C0 frame.
        c2w_anchor = np.linalg.inv(w2c_anchor)
        extr_np = np.zeros_like(extr_model)
        for i in range(S):
            w2c_i = np.eye(4, dtype=np.float32)
            w2c_i[:3, :] = extr_model[i]
            new_w2c = w2c_i @ c2w_anchor
            extr_np[i] = new_w2c[:3, :]

        # Unproject depth into the same C0 frame.
        world_points = self._unproject_to_anchor(
            depth_maps, extr_model, intr_np, w2c_anchor,
        )
        if point_gate is not None:
            world_points = apply_confidence_gate_to_points(world_points, point_gate)
            rospy.logdebug(
                "[HS] fixed confidence gate kept %d/%d points",
                int(np.count_nonzero(point_gate)),
                int(point_gate.size),
            )

        t_post_ms = (time.perf_counter() - t_post0) * 1000
        # self._online_ptr is the running total frame count of the stream.
        running_frames = self._online_ptr
        rospy.loginfo(
            f"[HS-TIME] S={S} chunk_idx={chunk_idx} "
            f"preprocess={t_preprocess_ms:.0f}ms forward={t_forward_ms:.0f}ms "
            f"motion_avg={t_motion_ms:.0f}ms (running_frames={running_frames}) "
            f"post={t_post_ms:.0f}ms total={inference_time_ms + t_post_ms + t_preprocess_ms:.0f}ms"
            + " clock=host_submission"
        )

        return UnifiedPrediction(
            world_points=world_points,
            extr_w2c=extr_np,
            intr=intr_np,
            intensity=None,
            depth=depth_maps,
            # Raw expp1 confidence remains on the depth topic for diagnostics.
            # Rejected xyz were invalidated above; omitting point confidence
            # keeps every accepted optimizer observation at unit weight.
            conf=None,
            depth_conf=depth_conf,
            inference_time_ms=inference_time_ms,
            model_name="HorizonStream",
        )

    def _compose_pose_enc_for_last_S(self, S: int) -> torch.Tensor:
        """Build pose_enc (B=1, S, 9) for the last S frames written to the
        adapter's buffers. Mirrors the post-loop math in
        compute_motion_averaged_camera_maps but slices to only the new frames,
        so cost is O(S * Win) per call instead of O(total_frames).
        """
        ptr = self._online_ptr
        valid_ptr = self._valid_ptr
        Win = self.window_size
        start = ptr - S

        # Anchor: sequence frame 0 (chunk-0 frame 0 in model world).
        R0 = self._buf_online_w2c[:, 0:1, :3, :3]    # (1, 1, 3, 3)
        t0 = self._buf_online_w2c[:, 0:1, :3, 3:]    # (1, 1, 3, 1)
        C0 = -R0.mT @ t0                              # (1, 1, 3, 1)

        new_R = self._buf_online_w2c[:, start:ptr, :3, :3]   # (1, S, 3, 3)
        new_t = self._buf_online_w2c[:, start:ptr, :3, 3:]   # (1, S, 3, 1)
        new_C = -new_R.mT @ new_t                             # (1, S, 3, 1)
        new_T = (-new_R @ (new_C - C0)).squeeze(-1)           # (1, S, 3)
        new_Q = mat_to_quat(new_R @ R0.mT)                    # (1, S, 4)

        # Per-frame median focal — re-implements the LAST S diagonals from
        # get_4d_anti_diagonal_medians, avoiding the O(total_frames) full pass.
        focals = self._buf_valid_focals[:, :valid_ptr, :, :2]  # (1, valid_ptr, Win, 2)
        new_focal_rows = []
        for c in range(start, ptr):
            i_start = max(0, c - Win + 1)
            i_end = min(c, valid_ptr - 1)
            i_idx = torch.arange(i_start, i_end + 1, device=focals.device)
            j_idx = c - i_idx
            diag = focals[:, i_idx, j_idx, :]                  # (1, k, 2)
            new_focal_rows.append(diag.median(dim=1).values)   # (1, 2)
        new_focal = torch.stack(new_focal_rows, dim=1)         # (1, S, 2)

        return torch.cat([new_T, new_Q, new_focal], dim=-1)    # (1, S, 9)

    @staticmethod
    def _unproject_to_anchor(
        depth: np.ndarray,       # (S, H, W) metric depth
        extr_model: np.ndarray,  # (S, 3, 4) W2C in model's internal world
        intr: np.ndarray,        # (S, 3, 3) per-frame K
        w2c_anchor: np.ndarray,  # (4, 4) W2C of sequence frame 0 in model's world
    ) -> np.ndarray:
        """Unproject every pixel to the C0 frame defined by `w2c_anchor`.

        Math: P_cam_i = unproject(depth_i, K_i) in cam_i coords;
              P_model = C2W_i @ P_cam_i;
              P_C0    = W2C_anchor @ P_model = (W2C_anchor @ C2W_i) @ P_cam_i.

        For chunk 0 (anchor==extr_model[0]), frame 0's points come out in
        identity-cam coords (i.e. P_C0 == P_cam_0). For any later chunk
        sharing the same anchor, points are still expressed in C0. This is
        what gives the C++ side a single consistent world across the entire
        streaming sequence.
        """
        S, H, W = depth.shape
        u = np.arange(W, dtype=np.float32)
        v = np.arange(H, dtype=np.float32)
        u, v = np.meshgrid(u, v)

        world_points = np.zeros((S, H, W, 3), dtype=np.float32)
        for i in range(S):
            K = intr[i]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            z = depth[i]
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)

            w2c_i = np.eye(4, dtype=np.float32)
            w2c_i[:3, :] = extr_model[i]
            c2w_i = np.linalg.inv(w2c_i)
            transform = w2c_anchor @ c2w_i              # cam_i → C0
            pts_homo = np.concatenate([points_cam, np.ones((points_cam.shape[0], 1))], axis=-1)
            world_points[i] = (transform @ pts_homo.T).T[:, :3].reshape(H, W, 3)

        return world_points
