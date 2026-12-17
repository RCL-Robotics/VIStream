#!/usr/bin/env python3
"""Make the Depth frames of a finished run agree: one scale per frame, then one surface per place.

Steps 2 and 3 of the offline refinement (vistream_offline.py, which holds their parameters and writes their results).
Every Depth frame carries the whole surface it saw, so two frames that overlap measure the same surface twice. Once
the poses are fixed (after loop closure), what still separates the two copies is each frame's scale error and the
model's own per-pixel depth error. Both steps read a full-resolution export and start from what the run estimated:

frame_scales   One scale correction per Depth frame. Sampled pixels of frame i are moved into frame j and compared
               with j's surface where they land (point-to-plane distance). All pairs of overlapping frames together
               give the corrections in a few Gauss-Newton iterations, each of which looks the pixels up again. Pairs
               are temporal neighbours at growing gaps and revisits, chosen by measured overlap. Every correction is
               pulled towards 1, the frame's input scale (the estimator's), and the mean correction over all frames
               is held at 1: agreement between frames fixes their relative scales, while their common level stays
               the estimator's, which the agreement cannot observe.
fuse           One surface per place. The point of every pixel is looked up in the overlapping frames; their
               observations of the same surface (within a gate of the pixel's own depth, with agreeing normals) are
               averaged along the pixel's ray, weighted by 1 / distance^2, and the point moves there, so it stays
               within the gate of where its own frame saw it. A pixel that fewer than fusion_min_views other frames
               support is dropped, and so are pixels at depth edges and on surfaces seen at a grazing angle. More
               passes pull the copies of a wall closer onto one sheet. Pixels beyond fusion_max_depth_m are left as
               they are.

Needs PyTorch; a GPU is used when there is one.
"""

import time

import numpy as np

OVERLAP_SAMPLES = 200           # pixels of a frame that measure how much of it another frame sees


# ---- frames as depth images ------------------------------------------------------------------------------------
def torch_device(name=None):
    import torch
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def shared_intrinsics(export):
    if not np.allclose(export.K, export.K[0], rtol=1e-9, atol=1e-9):
        raise ValueError("the export's frames have different intrinsics, which this tool does not handle")
    return export.K[0]


def grid_rays(K, height, width, stride=1):
    """Ray directions (z = 1) of every stride-th pixel as (h * w, 3), the grid's (h, w), and its intrinsics
    (fx, fy, cx, cy) in grid pixels."""
    v, u = np.mgrid[0:height:stride, 0:width:stride]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    return rays.reshape(-1, 3), u.shape, (K[0, 0] / stride, K[1, 1] / stride, K[0, 2] / stride, K[1, 2] / stride)


def frame_depth(export, k, confidence=None, percentile=0.0, scale=1.0):
    """Frame k on the Depth grid: camera depth in metres of every exported pixel, times scale (0 elsewhere), and
    whether the pixel may be used (in the export's keep mask and, with a percentile, at least that confident among
    the frame's pixels)."""
    frame = export.frames[k]
    rows = slice(frame["start"], frame["start"] + frame["count"])
    pixels = np.asarray(export.pixels[rows]).astype(np.int64)
    z = scale * ((np.asarray(export.xyz[rows], dtype=np.float64) - export.T[k, :3, 3]) @ export.T[k, :3, 2])
    ok = np.ones(len(pixels), bool) if export.keep is None else np.array(export.keep[rows])
    if confidence is not None and percentile > 0 and len(pixels):
        values = np.asarray(confidence[rows])
        ok &= values >= np.percentile(values, percentile)
    depth = np.zeros(export.height * export.width, np.float32)
    usable = np.zeros(export.height * export.width, bool)
    depth[pixels], usable[pixels] = z, ok
    return depth.reshape(export.height, export.width), usable.reshape(export.height, export.width)


def surfaces(depth, usable, rays, shape, step, edge_rel, max_depth):
    """Normals (towards the camera) and validity of depth images given as (n, h * w) tensors.

    A pixel is valid when it may be used, lies within max_depth (0: no limit), has no depth jump larger than
    edge_rel (relative) to the pixel step away on any side, has valid neighbours on all four sides for its normal,
    and its surface is not seen at a grazing angle."""
    import torch
    n, (h, w) = depth.shape[0], shape
    d = depth.reshape(n, h, w)
    ok = usable.reshape(n, h, w) & (d > 1e-3)
    if max_depth > 0:
        ok &= d < max_depth
    grid = rays.reshape(h, w, 3)
    normals = torch.zeros((n, h, w, 3), dtype=d.dtype, device=d.device)
    inner = torch.zeros_like(ok)
    if h > 2 * step and w > 2 * step:
        jump_x = (d[:, :, step:] - d[:, :, :-step]).abs() / torch.minimum(d[:, :, step:], d[:, :, :-step]).clamp_min(1e-6) > edge_rel
        jump_y = (d[:, step:] - d[:, :-step]).abs() / torch.minimum(d[:, step:], d[:, :-step]).clamp_min(1e-6) > edge_rel
        ok[:, :, step:] &= ~jump_x
        ok[:, :, :-step] &= ~jump_x
        ok[:, step:] &= ~jump_y
        ok[:, :-step] &= ~jump_y
        points = d[..., None] * grid
        centre = (slice(None), slice(step, -step), slice(step, -step))
        dx = points[:, step:-step, 2 * step:] - points[:, step:-step, :-2 * step]
        dy = points[:, 2 * step:, step:-step] - points[:, :-2 * step, step:-step]
        normal = torch.cross(dx, dy, dim=-1)
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        normal = torch.where((normal * points[centre]).sum(-1, keepdim=True) > 0, -normal, normal)
        normals[centre] = normal
        inner[centre] = (ok[:, step:-step, 2 * step:] & ok[:, step:-step, :-2 * step]
                         & ok[:, 2 * step:, step:-step] & ok[:, :-2 * step, step:-step])
    ok &= inner
    ok &= (normals * grid).sum(-1).abs() > 0.15
    return normals.reshape(n, h * w, 3), ok.reshape(n, h * w)


class Stack:
    """All frames of an export on the grid of every stride-th pixel, on one device: depth D (n, h * w; metres),
    validity V, normals N, and per frame `samples` randomly drawn valid pixels (src) with their points and normals.
    Frames with fewer than 50 valid pixels give no samples (src_ok). scales: one factor per frame on its depth."""

    def __init__(self, export, stride, samples, edge_rel, max_depth, seed, device, confidence_percentile=0.0,
                 scales=None, chunk=64):
        import torch
        self.device, self.n = device, len(export)
        rays, (self.h, self.w), self.K = grid_rays(shared_intrinsics(export), export.height, export.width, stride)
        self.rays = torch.tensor(rays, dtype=torch.float32, device=device)
        confidence = None
        if confidence_percentile > 0:
            confidence = np.load(export.directory / export.manifest["arrays"]["confidence"]["path"], mmap_mode="r",
                                 allow_pickle=False)
        D, V, N = [], [], []
        for start in range(0, self.n, chunk):
            images = [frame_depth(export, k, confidence, confidence_percentile, 1.0 if scales is None else scales[k])
                      for k in range(start, min(start + chunk, self.n))]
            depth = torch.tensor(np.stack([d[::stride, ::stride] for d, _ in images]), device=device)
            usable = torch.tensor(np.stack([u[::stride, ::stride] for _, u in images]), device=device)
            depth = depth.reshape(len(images), -1)
            normals, valid = surfaces(depth, usable.reshape(len(images), -1), self.rays, (self.h, self.w), 1, edge_rel, max_depth)
            D.append(depth), V.append(valid), N.append(normals)
        self.D, self.V, self.N = torch.cat(D), torch.cat(V), torch.cat(N)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.src = torch.zeros((self.n, samples), dtype=torch.long, device=device)
        self.src_ok = torch.zeros(self.n, dtype=torch.bool, device=device)
        for k in range(self.n):
            valid = torch.nonzero(self.V[k]).squeeze(1)
            if len(valid) >= 50:
                self.src[k] = valid[torch.randint(len(valid), (samples,), generator=generator).to(device)]
                self.src_ok[k] = True
        frame = torch.arange(self.n, device=device)[:, None]
        self.src_p = self.D[frame, self.src][..., None] * self.rays[self.src]
        self.src_n = self.N[frame, self.src]

    def project(self, I, J, R, t, s, count=None):
        """The samples of frames I seen from frames J (index tensors of one length), with poses R, t and scales s:
        the samples in camera i, the same in camera j, j's surface point and normal at the pixel each lands on, and
        whether it lands on a valid pixel."""
        use = slice(None) if count is None else slice(0, count)
        pc = self.src_p[I][:, use] * s[I][:, None, None]
        world = pc @ R[I].transpose(1, 2) + t[I][:, None]
        q = (world - t[J][:, None]) @ R[J]
        z = q[..., 2]
        fx, fy, cx, cy = self.K
        u = (fx * q[..., 0] / z.clamp_min(1e-3) + cx).round().long()
        v = (fy * q[..., 1] / z.clamp_min(1e-3) + cy).round().long()
        inside = (z > 0.15) & (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h) & self.src_ok[I][:, None]
        pixel = v.clamp(0, self.h - 1) * self.w + u.clamp(0, self.w - 1)
        frame = J[:, None].expand_as(pixel)
        m = self.rays[pixel] * (self.D[frame, pixel] * s[J][:, None])[..., None]
        return pc, q, m, self.N[frame, pixel], inside & self.V[frame, pixel]

    def overlap(self, R, t, s, rel=0.1):
        """O[i, j]: the share of frame i's first OVERLAP_SAMPLES samples that land on frame j's surface, within rel
        of the depth."""
        import torch
        out = torch.zeros((self.n, self.n), device=self.device)
        everyone = torch.arange(self.n, device=self.device)
        for i in range(self.n):
            _, q, m, _, ok = self.project(torch.full_like(everyone, i), everyone, R, t, s, OVERLAP_SAMPLES)
            out[i] = (ok & ((q[..., 2] - m[..., 2]).abs() < rel * q[..., 2])).float().mean(1)
        return out

    def pairs(self, R, t, s, times, gaps, min_overlap, revisit_gap_s, revisit_overlap, revisits, revisit_spacing):
        """Frame pairs (i < j) that see the same surface, and how many of them are revisits: temporal neighbours
        at the given frame gaps, and per frame its best-overlapping later frames beyond revisit_gap_s."""
        import torch
        overlap = self.overlap(R, t, s)
        overlap = torch.minimum(overlap, overlap.T).cpu().numpy()
        chosen = set()
        for i in range(self.n):
            for gap in gaps:
                if i + gap < self.n and overlap[i, i + gap] >= min_overlap:
                    chosen.add((i, i + gap))
            later = np.flatnonzero((times > times[i] + revisit_gap_s) & (overlap[i] >= revisit_overlap))
            taken = []
            for j in later[np.argsort(-overlap[i, later], kind="stable")]:
                if len(taken) >= revisits:
                    break
                if all(abs(j - other) >= revisit_spacing for other in taken):
                    taken.append(j)
                    chosen.add((i, int(j)))
        pairs = np.array(sorted(chosen), dtype=np.int64).reshape(-1, 2)
        return pairs, int(np.count_nonzero(times[pairs[:, 1]] - times[pairs[:, 0]] > revisit_gap_s))


def pose_tensors(T, device):
    import torch
    T = torch.tensor(np.asarray(T), dtype=torch.float32, device=device)
    return T[:, :3, :3].contiguous(), T[:, :3, 3].contiguous()


# ---- scale -----------------------------------------------------------------------------------------------------
def frame_scales(export, T, p, log=print, device=None):
    """One scale correction per Depth frame of the export, with the frames at poses T (n, 4, 4): the factor each
    frame's points are multiplied by about its camera centre. Returns (sigma, record)."""
    import torch
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    started = time.monotonic()
    device = torch_device(device)
    stack = Stack(export, p["scale_pixel_stride"], p["scale_samples"], p["scale_edge_rel"], p["scale_max_depth_m"],
                  p["seed"], device, p["scale_confidence_percentile"])
    n = stack.n
    R, t = pose_tensors(T, device)
    scale = lambda log_scale: torch.tensor(np.exp(log_scale), dtype=torch.float32, device=device)
    l = np.zeros(n)
    pairs, revisit_pairs = stack.pairs(R, t, scale(l), export.time, p["scale_gaps"], p["scale_min_overlap"],
                                       p["scale_revisit_gap_s"], p["scale_revisit_overlap"], p["scale_revisits"],
                                       p["scale_revisit_spacing"])
    record = dict(pairs=len(pairs), revisit_pairs=revisit_pairs, frames_with_samples=int(stack.src_ok.sum()), iterations=[])
    log("scale: %d frame pairs (%d revisits), %d of %d frames with samples"
        % (len(pairs), revisit_pairs, record["frames_with_samples"], n))
    if not len(pairs):
        return np.ones(n), record
    directed = np.concatenate([pairs, pairs[:, ::-1]])
    index = torch.tensor(directed, device=device)
    rows = np.concatenate([directed[:, 0], directed[:, 0], directed[:, 1], directed[:, 1]])
    cols = np.concatenate([directed[:, 0], directed[:, 1], directed[:, 0], directed[:, 1]])
    prior = 1.0 / p["scale_prior_sigma"] ** 2
    gates, iterations, effective = p["scale_gate_m"], int(p["scale_iterations"]), float(p["scale_effective_residuals"])
    for iteration in range(iterations):
        gate = gates[min(iteration * len(gates) // iterations, len(gates) - 1)]
        s = scale(l)
        blocks, vectors, used, squares = [], [], 0, 0.0
        for start in range(0, len(index), 400):
            I, J = index[start:start + 400, 0], index[start:start + 400, 1]
            pc, q, m, normal, ok = stack.project(I, J, R, t, s)
            z = q[..., 2]
            residual = (normal * (q - m)).sum(-1)                              # point-to-plane, in camera j
            own = (stack.src_n[I] @ R[I].transpose(1, 2)) @ R[J]               # the samples' own normals, in camera j
            ok = ok & ((z - m[..., 2]).abs() < torch.clamp(p["scale_gate_rel"] * z, min=gate)) & ((own * normal).sum(-1) > 0.6)
            sigma = torch.clamp(p["scale_sigma_rel"] * z, min=p["scale_sigma_m"])
            whitened = (residual / sigma).abs()
            robust = torch.where(whitened <= p["scale_huber"], torch.ones_like(whitened), p["scale_huber"] / whitened.clamp_min(1e-9))
            count = ok.sum(1)
            # a pair's residuals are far from independent: they count as at most `effective` ones
            weight = (ok * robust / sigma ** 2 * (effective / count.clamp_min(effective))[:, None]).double()
            # d residual / d log scale of frame i and of frame j
            d_i = (normal * (q + ((t[J] - t[I])[:, None, :] @ R[J]))).sum(-1).double()
            d_j = -(normal * m).sum(-1).double()
            r = residual.double()
            blocks.append(torch.stack([(weight * d_i * d_i).sum(1), (weight * d_i * d_j).sum(1),
                                       (weight * d_j * d_i).sum(1), (weight * d_j * d_j).sum(1)]).cpu().numpy())
            vectors.append(torch.stack([(weight * d_i * r).sum(1), (weight * d_j * r).sum(1)]).cpu().numpy())
            used += int(count.sum())
            squares += float((ok * residual ** 2).sum())
        blocks, vectors = np.concatenate(blocks, 1), np.concatenate(vectors, 1)
        gradient = prior * l
        np.add.at(gradient, directed[:, 0], vectors[0])
        np.add.at(gradient, directed[:, 1], vectors[1])
        H = (coo_matrix((blocks.ravel(), (rows, cols)), shape=(n, n)) + diags(np.full(n, prior))).tocsc()
        H = H + diags(p["scale_damping"] * H.diagonal() + 1e-9)
        step = -spsolve(H.tocsc(), gradient)
        l = l + step
        l -= l.mean()               # the common level stays the input's
        rms = float(np.sqrt(squares / max(used, 1)))
        record["iterations"].append(dict(gate_m=gate, residuals=used, rms_m=rms, step=float(np.abs(step).max())))
        log("scale: iteration %d, gate %.2f m, %.1f M residuals, rms %.2f cm, largest step %.2f %%"
            % (iteration, gate, used / 1e6, rms * 100, np.abs(step).max() * 100))
    record["seconds"] = time.monotonic() - started
    return np.exp(l), record


# ---- fusion ----------------------------------------------------------------------------------------------------
class Fusion:
    """Result of fuse(): per frame, on the Depth grid, the fused depth of the fused pixels and the pixels that stay
    (the fused ones and the usable ones beyond the depth limit). record: counts and timing."""

    def __init__(self, depth, fused, beyond, rays, record):
        self.depth, self.fused, self.beyond, self.rays, self.record = depth, fused, beyond, rays, record

    def frame(self, k, pixel):
        """For the pixel indices of frame k's exported points: which of them fusion moved, the camera-frame points
        of those, and which of all of them stay."""
        moved = self.fused[k].cpu().numpy()[pixel]
        depth = self.depth[k].cpu().numpy()[pixel][moved].astype(np.float64)
        return moved, self.rays[pixel][moved] * depth[:, None], moved | self.beyond[k].cpu().numpy()[pixel]


def fuse(export, T, sigma, p, log=print, device=None):
    """Fuse the export's frames, placed at poses T (n, 4, 4) with their depths multiplied by sigma (n): every valid
    pixel goes to the weighted mean of the overlapping frames' observations of its surface. Returns a Fusion."""
    import torch
    started = time.monotonic()
    device = torch_device(device)
    n, pixels = len(export), export.height * export.width
    R, t = pose_tensors(T, device)
    sigma = np.asarray(sigma, dtype=np.float64)

    # which frames see the same surfaces
    stack = Stack(export, p["fusion_overlap_stride"], OVERLAP_SAMPLES, p["fusion_edge_rel"], p["fusion_max_depth_m"],
                  p["seed"], device, scales=sigma)
    pairs, revisit_pairs = stack.pairs(R, t, torch.ones(n, device=device), export.time, p["fusion_gaps"],
                                       p["fusion_min_overlap"], p["fusion_revisit_gap_s"], p["fusion_revisit_overlap"],
                                       p["fusion_revisits"], p["fusion_revisit_spacing"])
    del stack
    partners = [[] for _ in range(n)]
    for i, j in pairs:
        partners[i].append(int(j))
        partners[j].append(int(i))
    log("fusion: %d frames, %d frame pairs (%d revisits)" % (n, len(pairs), revisit_pairs))

    # every frame at full resolution: depth, validity and normals; on the GPU when they fit there
    store = device
    if device.type == "cuda" and 14 * n * pixels > 0.6 * torch.cuda.mem_get_info(device)[0]:
        store = torch.device("cpu")
    rays_np, shape, (fx, fy, cx, cy) = grid_rays(shared_intrinsics(export), export.height, export.width)
    rays = torch.tensor(rays_np, dtype=torch.float32, device=device)
    Z = torch.zeros((n, pixels), dtype=torch.float32, device=store)
    V = torch.zeros((n, pixels), dtype=torch.bool, device=store)
    N = torch.zeros((n, pixels, 3), dtype=torch.int8, device=store)
    beyond = torch.zeros((n, pixels), dtype=torch.bool, device=store)      # usable pixels past fusion_max_depth_m
    usable_pixels = 0
    for start in range(0, n, 16):
        images = [frame_depth(export, k, scale=sigma[k]) for k in range(start, min(start + 16, n))]
        depth = torch.tensor(np.stack([d for d, _ in images]), device=device).reshape(len(images), -1)
        usable = torch.tensor(np.stack([u for _, u in images]), device=device).reshape(len(images), -1)
        normals, valid = surfaces(depth, usable, rays, shape, int(p["fusion_normal_step"]), p["fusion_edge_rel"],
                                  p["fusion_max_depth_m"])
        rows = slice(start, start + len(images))
        Z[rows], V[rows], N[rows] = depth.to(store), valid.to(store), (normals * 127).round().to(torch.int8).to(store)
        if p["fusion_max_depth_m"] > 0:
            beyond[rows] = (usable & (depth >= p["fusion_max_depth_m"])).to(store)
        usable_pixels += int(usable.sum())
    Z_in = Z.clone()

    ray_square = (rays * rays).sum(-1)
    support = torch.zeros((n, pixels), dtype=torch.uint8, device=store)
    chunk = int(p["fusion_partner_chunk"])
    for number in range(int(p["fusion_passes"])):
        fused = Z.clone()
        for i in range(n):
            if not partners[i]:
                continue
            z_i, valid_i, normal_i = Z[i].to(device), V[i].to(device), N[i].to(device).float() / 127
            world = (rays * z_i[:, None]) @ R[i].T + t[i]
            total, weight_sum = torch.zeros(pixels, device=device), torch.zeros(pixels, device=device)
            views = torch.zeros(pixels, dtype=torch.long, device=device)
            for a in range(0, len(partners[i]), chunk):
                J = torch.tensor(partners[i][a:a + chunk], device=device)
                J_store = J.to(store)
                z_all, valid_all, normal_all = Z[J_store].to(device), V[J_store].to(device), N[J_store].to(device)
                q = (world[None] - t[J][:, None]) @ R[J]                       # the pixel's point in camera j
                depth_j = q[..., 2]
                u = (fx * q[..., 0] / depth_j.clamp_min(1e-3) + cx).round().long()
                v = (fy * q[..., 1] / depth_j.clamp_min(1e-3) + cy).round().long()
                ok = (depth_j > 0.15) & (u >= 0) & (u < export.width) & (v >= 0) & (v < export.height) & valid_i[None]
                pixel = v.clamp(0, export.height - 1) * export.width + u.clamp(0, export.width - 1)
                z_j = z_all.gather(1, pixel)
                seen = rays[pixel] * z_j[..., None]                            # j's surface there, in camera j
                seen = (seen @ R[J].transpose(1, 2) + (t[J] - t[i])[:, None]) @ R[i]      # in camera i
                along = (seen * rays[None]).sum(-1) / ray_square[None]         # its depth along the pixel's own ray
                normal_j = normal_all.gather(1, pixel[..., None].expand(-1, -1, 3)).float() / 127
                normal_j = (normal_j @ R[J].transpose(1, 2)) @ R[i]
                ok &= (valid_all.gather(1, pixel)
                       & ((along - z_i[None]).abs() < torch.clamp(p["fusion_gate_rel"] * z_i[None], min=p["fusion_gate_m"]))
                       & ((normal_j * normal_i[None]).sum(-1) > p["fusion_normal_cos"]))
                weight = ok / z_j.clamp_min(0.2) ** 2
                total += (weight * along).sum(0)
                weight_sum += weight.sum(0)
                views += ok.sum(0)
            own = 1.0 / z_i.clamp_min(0.2) ** 2
            fused[i] = ((own * z_i + total) / (own + weight_sum)).to(store)
            support[i] = views.clamp(max=255).to(torch.uint8).to(store)
        Z = fused
    fused_pixels = V & (support >= int(p["fusion_min_views"]))
    moved = (Z - Z_in).abs()[fused_pixels].cpu().numpy()
    valid_pixels = int(V.sum())
    record = dict(
        frames=n, pairs=len(pairs), revisit_pairs=revisit_pairs, passes=int(p["fusion_passes"]),
        pixels=dict(usable=usable_pixels, valid=valid_pixels, fused=int(fused_pixels.sum()),
                    beyond_depth_limit=int(beyond.sum()), kept=int((fused_pixels | beyond).sum())),
        views_median=float(support[V].float().median()) if valid_pixels else 0.0,
        moved_m=dict(median=float(np.median(moved)) if len(moved) else 0.0,
                     p90=float(np.percentile(moved, 90)) if len(moved) else 0.0),
        storage=store.type, seconds=time.monotonic() - started)
    log("fusion: %d passes, %.1f M of %.1f M usable pixels fused, %.1f M beyond the depth limit, median %d views, "
        "moved %.1f cm in the median, %.0f s" % (
            record["passes"], record["pixels"]["fused"] / 1e6, usable_pixels / 1e6, record["pixels"]["beyond_depth_limit"] / 1e6,
            record["views_median"], record["moved_m"]["median"] * 100, record["seconds"]))
    return Fusion(Z, fused_pixels, beyond, rays_np, record)
