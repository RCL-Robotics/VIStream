# Third-Party Notices

This file records the origin and licensing notices for third-party material
retained in this repository. The repository as a combined work is distributed
under the terms in [`LICENSE`](LICENSE); the notices and license terms below
continue to apply to their respective components.

## OpenVINS origin and modification notice

This repository is a modified derivative of
[OpenVINS](https://github.com/rpng/open_vins). The upstream baseline is commit
[`d0075dd86f2d96618f14829e6c33425f9278610a`](https://github.com/rpng/open_vins/commit/d0075dd86f2d96618f14829e6c33425f9278610a).
The derivative changes were made during 2025-2026.

The retained OpenVINS file headers identify the following copyright notices:

```text
Copyright (C) 2018-2023 Patrick Geneva
Copyright (C) 2018-2023 Guoquan Huang
Copyright (C) 2018-2023 OpenVINS Contributors
Copyright (C) 2018-2019 Kevin Eckenhoff
```

The retained OpenVINS code and this derivative are provided under the GNU
General Public License, version 3 or (at your option) any later version; see
the root `LICENSE` and the applicable source-file headers for the precise
terms. This repository is not an official OpenVINS release. The upstream
OpenVINS authors and contributors are not responsible for these modifications
and do not provide support or warranty for them.

## Continuous preintegration (MIT)

The continuous preintegration implementation under `ov_core/src/cpi/` retains
the following notice:

```text
MIT License
Copyright (c) 2018 Kevin Eckenhoff
Copyright (c) 2018 Patrick Geneva
Copyright (c) 2018 Guoquan Huang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## GTSAM-derived rotation logic (BSD 3-Clause)

The `log_so3` function in `ov_core/src/utils/quat_ops.h` is based on
[GTSAM's rotation implementation](https://github.com/borglab/gtsam/blob/26356db/gtsam/geometry/SO3.cpp).
The applicable BSD notice is:

```text
Copyright (c) 2010, Georgia Tech Research Corporation
Atlanta, Georgia 30332-0415
All Rights Reserved

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## HorizonStream

The GPL-covered `ff3d_ros` package in this repository is an integration
wrapper around [HorizonStream](https://github.com/3DAgentWorld/HorizonStream).
It imports HorizonStream at run time and contains no HorizonStream model
source, trained weights, checkpoint, or Python environment. HorizonStream
source and checkpoints are obtained separately from its upstream repository
and model distribution; they are not relicensed by this repository. The
upstream revision this repository was validated against did not include a root
license file, so this repository does not assert a license for those external
materials. Users must obtain permission under the terms published by the
HorizonStream authors before use or redistribution. The optional sky
segmentation model (`skyseg.onnx`) and helper used by the display stage are
likewise external HorizonStream materials.

## SALAD place-recognition model (GPL-3.0)

`ov_eval/scripts/vistream_place_recognition.py` rebuilds the inference part of
SALAD (Sergio Izquierdo and Javier Civera, "Optimal Transport Aggregation for
Visual Place Recognition", CVPR 2024): its optimal-transport aggregator and the
way it reads a DINOv2 backbone, following the reference implementation at
<https://github.com/serizba/salad>, which is distributed under GPL-3.0. The
SALAD checkpoint (`dino_salad.ckpt`) is not included and is obtained from that
repository's releases.

The DINOv2 model code is loaded at run time through `torch.hub` from
<https://github.com/facebookresearch/dinov2> (Apache License 2.0), and its
weights (`dinov2_vitb14_pretrain.pth`) are obtained separately; neither is
included in this repository.

## Optional offline-refinement components

The offline map refinement (`ov_eval/scripts/vistream_offline.py`) uses the
[GTSAM](https://github.com/borglab/gtsam) Python package (BSD 3-Clause) at run
time; GTSAM is not included in this repository. Its optional LightGlue matcher
imports the separately installed [LightGlue](https://github.com/cvg/LightGlue)
package with SuperPoint weights; SuperPoint's license permits research use
only, so check those terms before enabling that matcher.

## External build and runtime dependencies

ROS, catkin, Eigen, OpenCV, Boost, Ceres Solver, Python, PyTorch, ONNX Runtime,
and other build or runtime packages are external dependencies and are not
relicensed by this repository. They remain subject to the licenses supplied by
their respective authors and distributors.
