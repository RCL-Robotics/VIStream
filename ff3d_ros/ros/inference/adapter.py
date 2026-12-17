"""Adapter base class and shared preprocessing helpers.

Adapters own the entire model-specific path: load weights, preprocess images,
run inference, normalize outputs into UnifiedPrediction. The base ROS node
only calls `run()`.
"""
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .schema import UnifiedPrediction


class ModelAdapter(ABC):
    """Each model implements this. `run` takes ROS-decoded RGB images and
    returns a UnifiedPrediction. Everything else (ROS topics, threading,
    msg building) lives in BaseInferenceNode.

    `camera_intrinsics` is the (3,3) K of the current camera in *original*
    image pixel coords (i.e. before any preprocessing resize); may be None
    if the user did not set ~camera_intrinsics. An adapter that needs it must
    validate it; one that predicts its own intrinsics ignores it.
    """

    @abstractmethod
    def run(
        self,
        images: List[np.ndarray],
        camera_intrinsics: Optional[np.ndarray] = None,
    ) -> UnifiedPrediction:
        ...

    def reset(self) -> None:
        """Drop any per-sequence state. Default no-op; only stateful adapters
        (e.g. HorizonStream) need to override."""
        return


def resize_to_target(
    images: List[np.ndarray],
    target_width: int,
    mode: str = "crop",
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """Resize/crop/pad RGB images to `target_width`, with H/W as multiples of 14.

    Returns:
        tensor       : (N, 3, H_proc, W_proc) float32, range [0, 1]
        orig_hw      : (H, W) of the *first* input image; all images are
                       assumed to share size.
        proc_hw      : (H_proc, W_proc) after preprocessing
    """
    if not images:
        raise ValueError("No images provided for preprocessing")

    processed: List[torch.Tensor] = []
    target_size = target_width
    orig_hw = (images[0].shape[0], images[0].shape[1])

    for image in images:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {image.shape}")

        height, width = image.shape[:2]
        if mode == "pad":
            if width >= height:
                new_width = target_size
                scale = new_width / width
                new_height = max(14, int(round(height * scale / 14)) * 14)
            else:
                new_height = target_size
                scale = new_height / height
                new_width = max(14, int(round(width * scale / 14)) * 14)
        else:
            new_width = target_size
            scale = new_width / width
            new_height = max(14, int(round(height * scale / 14)) * 14)

        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1)

        if mode == "crop" and new_height > target_size:
            start_y = (tensor.shape[1] - target_size) // 2
            tensor = tensor[:, start_y : start_y + target_size, :]

        if mode == "pad":
            pad_h = target_size - tensor.shape[1]
            pad_w = target_size - tensor.shape[2]
            if pad_h > 0 or pad_w > 0:
                pad_top = pad_h // 2
                pad_bottom = pad_h - pad_top
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                tensor = F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), value=1.0)

        processed.append(tensor)

    stacked = torch.stack(processed)
    proc_hw = (stacked.shape[2], stacked.shape[3])
    return stacked, orig_hw, proc_hw
