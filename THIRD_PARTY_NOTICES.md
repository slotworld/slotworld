# Third-party notices

## SAVi (Slot Attention for Video)

Parts of this repository are adapted from SAVi,
https://github.com/google-research/slot-attention-video,
Copyright 2022 Google LLC, licensed under the Apache License, Version 2.0
(a copy is in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).
The original is written in JAX/Flax; the code here is in PyTorch and modified.
Files that follow it:

- `slotworld/modules/attention.py`: Slot Attention
- `slotworld/modules/common.py`: GRU cell, position embedding, CNN
- `slotworld/modules/decoder.py`: spatial broadcast decoder
- `slotworld/modules/encoder.py`: frame encoder

T. Kipf, G. F. Elsayed, A. Mahendran, A. Stone, S. Sabour, G. Heigold,
R. Jonschkowski, A. Dosovitskiy, K. Greff. Conditional Object-Centric
Learning from Video. ICLR 2022.

## 3D World Simulator

The Gaussian image head and the image loss in `slotworld/voxel3d/render.py`
follow https://github.com/jwang771/3d-world-simulator, MIT License,
Copyright (c) 2026 Jimmy Wang, Yifan Chou, Kaifeng Zhang, Yixuan Wang,
Binghao Huang, Tao Yu, Saleh Nabi, Yunzhu Li. The permission notice and
disclaimer are those of the MIT License in [LICENSE](LICENSE).
