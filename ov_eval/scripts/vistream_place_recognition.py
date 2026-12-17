#!/usr/bin/env python3
"""Place recognition for loop closure: one global descriptor per picture, so that a revisit is found by appearance
however far the odometry has drifted.

The descriptor is SALAD (Izquierdo and Civera, "Optimal Transport Aggregation for Visual Place Recognition", CVPR
2024; https://github.com/serizba/salad, GPL-3.0) on a DINOv2 ViT-B/14 backbone (https://github.com/facebookresearch/
dinov2, Apache-2.0). This module rebuilds the inference part of the reference model, its aggregator and the way it
reads the backbone, without the training code; the DINOv2 code comes from the torch hub (a local copy in the hub cache
when there is one), and both weight files are obtained separately:

  backbone   dinov2_vitb14_pretrain.pth   DINOv2 ViT-B/14 weights
  weights    dino_salad.ckpt              the SALAD checkpoint of the reference implementation (backbone and aggregator)

model(backbone, weights) returns a function from pictures (n, H, W, 3) uint8 to unit descriptor rows (n, 8448).
Pictures are cropped to whole 14-pixel patches and normalised as for ImageNet. Needs PyTorch.
"""

import contextlib
import io
import math
from pathlib import Path
import warnings

import numpy as np

BACKBONE = "dinov2_vitb14"
CHANNELS = 768
PATCH = 14


def _modules(torch):
    """(SALAD model, its aggregator) as PyTorch module classes, made here so that importing this file needs no
    PyTorch."""

    def log_optimal_transport(log_a, log_b, scores, iterations):
        """Sinkhorn iterations in log space."""
        rows, columns = torch.zeros_like(log_a), torch.zeros_like(log_b)
        for _ in range(iterations):
            rows = log_a - torch.logsumexp(scores + columns.unsqueeze(1), dim=2)
            columns = log_b - torch.logsumexp(scores + rows.unsqueeze(2), dim=1)
        return scores + rows.unsqueeze(2) + columns.unsqueeze(1)

    def assignment(scores, dustbin, iterations=3):
        """Log-probabilities of assigning each patch to each cluster, with a dustbin row for patches of no cluster."""
        batch, clusters, patches = scores.size()
        augmented = torch.empty(batch, clusters + 1, patches, dtype=scores.dtype, device=scores.device)
        augmented[:, :clusters, :] = scores
        augmented[:, clusters, :] = dustbin
        norm = -torch.tensor(math.log(patches + clusters), device=scores.device)
        log_a = norm.expand(clusters + 1).contiguous()
        log_a[-1] = log_a[-1] + math.log(patches - clusters)
        log_b = norm.expand(patches).contiguous()
        return log_optimal_transport(log_a.expand(batch, -1), log_b.expand(batch, -1), augmented, iterations) - norm

    class Aggregator(torch.nn.Module):
        """SALAD's aggregation: the global token plus the patch features assigned to 64 clusters by optimal
        transport, each part normalised, 256 + 64 x 128 = 8448 values."""

        def __init__(self, channels=CHANNELS, clusters=64, cluster_dim=128, token_dim=256, dropout=0.3):
            super().__init__()
            drop = torch.nn.Dropout(dropout) if dropout > 0 else torch.nn.Identity()
            self.clusters, self.cluster_dim = clusters, cluster_dim
            self.token_features = torch.nn.Sequential(torch.nn.Linear(channels, 512), torch.nn.ReLU(),
                                                      torch.nn.Linear(512, token_dim))
            self.cluster_features = torch.nn.Sequential(torch.nn.Conv2d(channels, 512, 1), drop, torch.nn.ReLU(),
                                                        torch.nn.Conv2d(512, cluster_dim, 1))
            self.score = torch.nn.Sequential(torch.nn.Conv2d(channels, 512, 1), drop, torch.nn.ReLU(),
                                             torch.nn.Conv2d(512, clusters, 1))
            self.dust_bin = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, features, token):
            local = self.cluster_features(features).flatten(2)
            probabilities = torch.exp(assignment(self.score(features).flatten(2), self.dust_bin))[:, :-1, :]
            probabilities = probabilities.unsqueeze(1).repeat(1, self.cluster_dim, 1, 1)
            local = local.unsqueeze(2).repeat(1, 1, self.clusters, 1)
            descriptor = torch.cat([torch.nn.functional.normalize(self.token_features(token), p=2, dim=-1),
                                    torch.nn.functional.normalize((local * probabilities).sum(dim=-1), p=2, dim=1).flatten(1)],
                                   dim=-1)
            return torch.nn.functional.normalize(descriptor, p=2, dim=-1)

    class Backbone(torch.nn.Module):
        """DINOv2 ViT-B/14: the patch tokens as a feature map and the class token."""

        def __init__(self, weights):
            super().__init__()
            hub = sorted(p for p in Path(torch.hub.get_dir()).glob("facebookresearch_dinov2*") if (p / "hubconf.py").is_file())
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                warnings.filterwarnings("ignore", message=".*xFormers is not available.*")
                self.model = (torch.hub.load(str(hub[-1]), BACKBONE, pretrained=False, source="local") if hub
                              else torch.hub.load("facebookresearch/dinov2", BACKBONE, pretrained=False))
            self.model.load_state_dict(torch.load(weights, map_location="cpu"), strict=True)

        def forward(self, images):
            batch, _, height, width = images.shape
            tokens = self.model.prepare_tokens_with_masks(images)
            for block in self.model.blocks:
                tokens = block(tokens)
            tokens = self.model.norm(tokens)
            features = tokens[:, 1:].reshape(batch, height // PATCH, width // PATCH, CHANNELS).permute(0, 3, 1, 2)
            return features, tokens[:, 0]

    class Salad(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone, self.aggregator = Backbone(backbone), Aggregator()

        def forward(self, images):
            return self.aggregator(*self.backbone(images))

    return Salad, Aggregator


def load_checkpoint(model, weights, torch):
    """The SALAD checkpoint's weights into the model; it must hold the whole aggregator."""
    payload = torch.load(weights, map_location="cpu")
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    cleaned = {}
    for key, value in state.items():
        key = str(key)
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    if any(key.startswith("aggregator.") for key in missing):
        raise RuntimeError("the SALAD checkpoint lacks aggregator weights: " + ", ".join(list(missing)[:5]))
    if unexpected:
        warnings.warn("the SALAD checkpoint holds unexpected keys: " + ", ".join(map(str, list(unexpected)[:5])), RuntimeWarning)


def model(backbone, weights, device=None):
    """(describe, device): describe maps pictures (n, H, W, 3) uint8 to unit descriptor rows (n, 8448) float32."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    salad = _modules(torch)[0](str(backbone))
    load_checkpoint(salad, str(weights), torch)
    salad = salad.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def describe(pictures):
        pictures = np.asarray(pictures)
        if pictures.ndim != 4 or pictures.shape[-1] != 3 or pictures.dtype != np.uint8:
            raise ValueError("pictures must be (n, H, W, 3) uint8")
        height, width = pictures.shape[1] // PATCH * PATCH, pictures.shape[2] // PATCH * PATCH
        images = torch.from_numpy(np.array(pictures[:, :height, :width])).permute(0, 3, 1, 2).float() / 255.0   # a writable copy
        with torch.no_grad():
            rows = salad(((images - mean) / std).to(device)).float().cpu().numpy()
        return (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
    return describe, device
