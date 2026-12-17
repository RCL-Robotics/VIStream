"""Instance-local RoPE bounds for audited single-frame streaming calls."""
from __future__ import annotations

import ast
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import inspect
from numbers import Integral
import textwrap


_AUDITED_AST = {
    "core": "8ca32f1be66930bf6fc092d10630bb15c5ea3b29d5d2324524f76647a19ee8c9",
    "aggregator": "f795d7faad555dfbfde202aae2a7a531b3089fd7703e21fbbf10b2ed716e2d3d",
    "positions": "e358848c5a85ea93355c509371fdc518d59015ac4e593abcced82176e44d442c",
    "rope": "032a93e057931672061a7803f395a8012cfa26c3fd7b5c045c522c5e0ca6240e",
}


def _cpu_int(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a CPU integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def chunk_table_length(image_shape, *, patch_size, chunk_idx, temporal_period):
    if len(image_shape) != 5:
        raise ValueError("expected B,S,3,H,W")
    b, s, c, h, w = [_cpu_int(x, "image dimension", 1) for x in image_shape]
    patch = _cpu_int(patch_size, "patch_size", 1)
    idx = _cpu_int(chunk_idx, "chunk_idx")
    period = _cpu_int(temporal_period, "temporal_period")
    if b != 1 or s != 1 or c != 3 or h < patch or w < patch:
        raise ValueError("unsupported image/grid shape")
    offset = (idx * s) % period if period else 0
    return max(h // patch, w // patch, offset + s) + 1


def _ast_digest(method):
    node = ast.parse(textwrap.dedent(inspect.getsource(method))).body[0]
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def _wrap_rope(original, owner):
    import torch

    class MetadataBoundedRoPE3D(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.original = original
            self.train(original.training)

        def forward(self, tokens, positions):
            length = owner._length.get()
            if length is None:
                return self.original(tokens, positions)
            assert positions.ndim == 3 and positions.shape[-1] == 3
            dim = tokens.size(-1)
            d1 = d2 = dim // 3

            def rotate_part(part, axis):
                width = part.size(-1)
                rotate_width = (width // 2) * 2
                if rotate_width == 0:
                    return part
                cos, sin = self.original._compute_frequency_components(
                    rotate_width, length, part.device, part.dtype
                )
                rotated = self.original._apply_1d_rope(
                    part[..., :rotate_width], positions[..., axis], cos, sin
                )
                if rotate_width < width:
                    return torch.cat([rotated, part[..., rotate_width:]], dim=-1)
                return rotated

            return torch.cat([
                rotate_part(tokens[..., :d1], 0),
                rotate_part(tokens[..., d1:d1 + d2], 1),
                rotate_part(tokens[..., d1 + d2:], 2),
            ], dim=-1)

    return MetadataBoundedRoPE3D()


class RopeSyncOptimization:
    def __init__(self, model):
        self.enabled = False
        self.reason = "not applied"
        self._length = ContextVar(f"horizonstream_rope_bound_{id(self)}", default=None)
        self.core = getattr(model, "horizonstream", None)
        try:
            from horizonstream.models.horizonstream import HorizonStream
            from horizonstream.runtime.models.horizonstream import HorizonStreamAggregator
            from horizonstream.runtime.layers.rope import PositionGetter3D, RotaryPositionEmbedding3D
            agg = self.core.agg_regator
            if (type(self.core) is not HorizonStream or type(agg) is not HorizonStreamAggregator
                    or type(agg.position_getter) is not PositionGetter3D
                    or type(agg.rope) is not RotaryPositionEmbedding3D):
                raise ValueError("unsupported model/coordinate producer")
            methods = {"core": self.core.forward_chunk, "aggregator": agg.forward,
                       "positions": agg.position_getter.__call__, "rope": agg.rope.forward}
            for name, method in methods.items():
                if _ast_digest(method) != _AUDITED_AST[name]:
                    raise ValueError(f"unaudited {name} source; retain original RoPE")
            wrappers = {}
            seen = set()

            def replace(parent):
                if id(parent) in seen:
                    return
                seen.add(id(parent))
                for name, child in list(parent._modules.items()):
                    if type(child) is RotaryPositionEmbedding3D:
                        if id(child) not in wrappers:
                            wrappers[id(child)] = _wrap_rope(child, self)
                        parent._modules[name] = wrappers[id(child)]
                    elif child is not None:
                        replace(child)

            replace(agg)
            self.enabled = bool(wrappers)
            self.reason = "audited metadata bound" if self.enabled else "no eligible RoPE modules"
        except (AttributeError, ImportError, OSError, TypeError, ValueError) as exc:
            self.reason = str(exc)

    @contextmanager
    def chunk(self, images, *, window_size, chunk_idx):
        length = None
        if self.enabled:
            try:
                idx = _cpu_int(chunk_idx, "chunk_idx")
                win = _cpu_int(window_size, "window_size", 1)
                shape = tuple(images.shape)
                if idx == 0 and shape[1] != win:
                    raise ValueError("bootstrap must contain window_size frames")
                if idx > 0 and shape[1] == 1:
                    length = chunk_table_length(shape, patch_size=self.core.agg_regator.patch_size,
                                                chunk_idx=idx, temporal_period=self.core.rope_temporal_period)
            except (AttributeError, IndexError, TypeError, ValueError):
                length = None
        token = self._length.set(length)
        try:
            yield
        finally:
            self._length.reset(token)
