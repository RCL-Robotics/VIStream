# Page media

Point clouds and videos for the page, made from existing VIStream runs.

## Point clouds (`static/scenes/<scene>/`)

Five scenes are shown (decided 2026-11-19, after the reference pages: HorizonStream shows 4, Pi4 and VGGT 7). A
scene that is re-exported replaces its old files; superseded clouds are deleted, not kept beside the new ones.
Each is `scene.json` (schema 2) + `scene.bin.gz`, exported per Zelda's web point-cloud export spec: one point per
occupied voxel (centroid position, per-channel median colour, at least 2 supporting points), in the order of the
frame that first observed it, about 5 M points per scene, positions as `uint16` after an origin shift.

| Scene | Loop closure | Points | Voxel | `scene.bin.gz` |
| --- | --- | --- | --- | --- |
| `oxford-keble02` | yes | 4.87 M | 8.8 cm | 37.7 MB |
| `oxford-observatory01` | yes | 5.00 M | 10.0 cm | 40.1 MB |
| `oxford-blenheim05` | yes | 4.91 M | 9.2 cm | 37.5 MB |
| `kitti360-0009` | yes, with place recognition | 5.09 M | 36.0 cm | 39.6 MB |
| `kitti360-0006` | yes, with place recognition | 5.14 M | 35.0 cm | 39.4 MB |

- Oxford: the stable version's maps after the final-map loop closure, with the display keep mask (sky, confidence,
  range, radius and cluster filters) minus overexposed points. The page shows only the map after loop closure (the user,
  2026-11-24); the before-loop-closure twins (`odometry.bin.gz`) stay with the export, not in the page.
- KITTI-360: the two drives of the paper's reconstruction figure, from the paper's runs with the feature-anchored
  scale and the live chain's filters, after the same final-map loop closure with place recognition (camera error
  against ground truth: 14.9 → 3.9 m on 0009, 13.0 → 5.8 m on 0006). Depth frames for which the estimator recorded
  no scale take the newest earlier scale (the hold-scale rule), so the map covers the whole path; without it 0009
  lost about 1.4 km of streets. Points farther than 30 m from their camera are
  dropped, which keeps the roadside trees and removes the long streaks of far Depth. The drives are 10 and 8 km long,
  so their voxels are coarser than Oxford's at the same budget. `kitti360-0009` has no video yet, and the viewer hides the 3D/video switch for it (`data-video="false"`).
- Scene cards show `static/scenes/<scene>/card.webp`, a render of the final cloud without trajectory, camera or
  inset image (the user, 2026-11-24), cropped to the reconstruction. The video posters stay for the video mode.
- The viewer revalidates `scene.json` on every load and requests `scene.bin.gz?v=<sha256 prefix>`, so a re-export
  is never read from a stale browser cache (a stale 0009 cloud once showed the old gaps beside a new manifest).
- `scene.json` lists every array (`dtype`, `shape`, `offset`, `bytes` in the decompressed binary): `position`,
  `color`, `frame_end` (points `[0, frame_end[k])` are the map after frame k), `frame_time`, `camera_position`,
  `camera_quaternion` (`[x, y, z, w]`, camera-to-world, camera +X right, +Y down, +Z forward). Metres, +z up,
  `origin` already subtracted.

## Baseline comparison (`static/compare/<scene>/`)

The results section's comparison viewer shows the final maps of VIStream, HorizonStream, LingBot-Map and ScaRF-SLAM
for the five scenes in a 2 × 2 grid under one shared camera (`static/js/compare.js`).

| Scene | Voxel | Points (VIStream / HorizonStream / LingBot-Map / ScaRF-SLAM, M) | Size |
| --- | --- | --- | --- |
| `oxford-keble02` | 16 cm | 1.00 / 1.33 / 0.92 / 0.29 | 26.6 MB |
| `oxford-observatory01` | 18 cm | 1.00 / 1.55 / 0.77 / 0.26 | 27.6 MB |
| `oxford-blenheim05` | 17 cm | 1.00 / 0.89 / 0.45 / 0.19 | 18.8 MB |
| `kitti360-0009` | 75 cm | 1.00 / 0.86 / 1.31 / 0.52 | 29.8 MB |
| `kitti360-0006` | 72 cm | 1.00 / 0.30 / 0.62 / 0.42 | 18.5 MB |

- Each scene is `compare.json` + one `<method>.bin.gz` per method (`position` uint16 in one box shared by the four
  methods, `color`, `trajectory` float32), in the page scene's shifted frame.
- VIStream is the page scene itself. HorizonStream and LingBot-Map are their native runs, Sim(3)-aligned to VIStream's
  loop-closed camera trajectory; ScaRF-SLAM ran on VIStream's poses, so it needs no alignment. On KITTI-360,
  HorizonStream is the run behind the paper's table (every fifth image).
- Every method keeps its own point filtering (HorizonStream's sky removal, LingBot-Map's confidence > 1.5, ScaRF-SLAM's
  range filter); shared rules are a 30 m camera-distance cap and dropping overexposed points.
- All methods of a scene are re-voxelised with one voxel size, chosen so that VIStream has about 1 M points, so the four
  are shown at equal density; a method above 1.6 M points is thinned evenly.

## Videos (`static/videos/`)

| File | Length | Size | Content |
| --- | --- | --- | --- |
| `oxford-keble02.mp4` | 48 s | 15 MB | Keble College 02 |
| `oxford-observatory01.mp4` | 47 s | 15 MB | Observatory Quarter 01 |
| `oxford-blenheim05.mp4` | 53 s | 17 MB | Blenheim Palace 05 |
| `oxford-bodleian02.mp4` | 73 s | 23 MB | Bodleian Library 02 |
| `kitti360-0003.mp4` | 24 s | 7 MB | KITTI-360 drive 0003 |
| `kitti360-0010.mp4` | 60 s | 20 MB | KITTI-360 drive 0010 |
| `kitti360-0006.mp4` | 137 s | 47 MB | KITTI-360 drive 0006 |
| `vistream-supplementary.mp4` | 237 s | 96 MB | The paper's supplementary video (1080p30, H.264/AAC, faststart), shown in the hero stage (it replaced the autoplaying `oxford-grid.mp4` teaser, removed on 2026-11-25); the two-pass 3 Mb/s copy of the 2026-11-25 final, re-cut on 2026-11-26 with page titles on the results pages and the reconstruction page opening on KITTI-360 drive 0003, and on 2026-11-27 with the overview figure's model-adaptation alignment relabelled Sim(3); the URL carries a `?v=` key. Poster: its title card at 2.75 s |

- Each video follows the camera at 8× on the images' own clock while the map grows, glides to an overview and turns
  around the scene; the camera image is inset at the lower right. `<name>-poster.webp` is the last frame.
- H.264 1080p30, no audio, `faststart`; use `autoplay muted loop playsinline`.
- `oxford-bodleian02`, `kitti360-0003` and `kitti360-0010` belong to scenes that are no longer shown; their videos
  are unused but kept.
- These are streaming (online) reconstructions from the paper's Oxford and KITTI-360 runs, so they show the map
  before loop closure and do not come from the same Oxford runs as the clouds. The single-scene videos use the
  feature-anchored scale; the grid uses the earlier processing of the paper figures. Their burned-in title line
  names these internal labels ("feature-anchored scale", "paper-figure processing"); a re-render without the
  title is possible.
