# SlotWorld on 3D scenes

Code for the paper's section "Extension to 3D world modeling": SlotWorld on the voxel grids of four tasks of the
3D World Simulator dataset (cloth, T-pushing, assembly, box packing), its comparison with the released 3D World
Simulator models, and the 3D throughput table.

Every frame is a voxel grid with 4 channels (occupancy and the colour of occupied voxels). The model is the 2D model
with 3D convolutions: a 3D CNN encoder, Slot Attention with 4 slots of 256 numbers, slots on the unit hypersphere,
the 2D model's dynamics Transformer (imported unchanged from `modules`), and a per-slot 3D broadcast decoder whose
slots are blended with a softmax over their alpha logits. An image head turns the decoded voxels into Gaussians (16
per occupied voxel) that are drawn with gsplat over the dataset's scanned room into the recorded cameras; its image
loss (weighted L1 + 0.5 DSSIM + LPIPS) and depth loss train the head, and from epoch 10 also the model.

## Layout

```
voxel3d/
  model.py                  encoder, decoder, the model (VoxelSA), build_model, load_run
  render.py                 the image head: Gaussian head, room, rasterization, image and depth losses
  loss.py                   voxel reconstruction loss and the total loss
  data.py                   voxel clips and the image-loss targets
  rollout.py                encode episodes, open-loop rollout, decode
  train.py, train_loop.py   training (single GPU or DDP via torchrun)
  eval_table1.py            the 3D table, our model
  eval_table1_authors.py    the 3D table, the released 3D World Simulator model
  bench_throughput.py       the 3D throughput table
  figure_slots.py           the figure of open-loop 3D predictions
  prepare_voxels.py         voxel grids from the processed dataset
  prepare_render_depth.py   depth targets of the depth loss
configs/voxel3d/            one recipe per model (first stage and continuation)
```

Run everything from `slotworld/` as a module (`python -m voxel3d.<script>`).

## Dependencies

Besides `requirements.txt`:

| Package | Version used | For |
|---|---|---|
| torch | 2.10 (the core environment; the paper's runs used 2.11, CUDA 12.8) | everything (training and evaluation used bfloat16 autocast); the cloth row of the 3D table reproduces to the third decimal with either |
| gsplat | 1.5.3 | rasterization in training (image loss) and evaluation; builds its CUDA kernels on first use |
| lpips | 0.1.4 | image loss and LPIPS metric (VGG) |
| opencv-python-headless | 5.1 | camera images and depth targets |
| av (PyAV) | 19.0.2 | FFV1 depth frames of the dataset (data preparation) |
| matplotlib | any recent | the figure |
| spconv (cu126) | 2.3.8 | only to run the released 3D World Simulator model (its own dependency) |

The evaluation, the depth targets and the comparison need the code of the 3D World Simulator: its packed-file reader
(`h5video`), point-cloud loader (`datasets.aloha_packed`) and, for its own row, its released model (`models.world_model`).
Clone it at the commit used for the paper and pass the checkout as `--authors_src`:

```bash
git clone https://github.com/jwang771/3d-world-simulator third_party/3d-world-simulator
git -C third_party/3d-world-simulator checkout e17a08a20ce91561cfac6052410301c48a7a5456
```

(Its code is the same at `fc80d4b`; `e17a08a` only adds the license.)

## Data

The data is the Hugging Face dataset `jwang771/3d-world-simulator` (public). Download, per task, its processed episodes
(`data/processed/<task>/`: `packed/episode_<id>.hdf5` and `splits.json`), its released model (`checkpoints/<task>/`, for
the comparison row) and the scanned room (`checkpoints/background/`) into `data/3dws/hub/`; the cloth task alone is
about 72 GB:

```bash
pip install -U "huggingface_hub[cli]"
hf download jwang771/3d-world-simulator --repo-type dataset --revision 86c6dde19734f77f9f538538f195d4327144cfe0 \
    --local-dir data/3dws/hub --include "data/processed/cloth/*" "checkpoints/cloth/*" "checkpoints/background/*"
```

(`pusht`, `assembly`, `box` the same way.) Then, per task (`cloth`, `pusht`, `assembly`, `box`):

```bash
python -m voxel3d.prepare_voxels --task cloth --src data/3dws/hub/data/processed/cloth --out data/3dws/cloth_vox128 --workers 32
python -m voxel3d.prepare_render_depth --src data/3dws/hub/data/processed/cloth --out data/3dws/cloth_render_depth \
    --authors_src third_party/3d-world-simulator --workers 32
```

The evaluation reads the validation episodes' packed files with depth images (`--packed`): a folder of links to the
validation episodes of `splits.json` (10 per task):

```bash
T=cloth; mkdir -p data/3dws/eval/${T}_val_packed
python -c "import json; print(*json.load(open('data/3dws/hub/data/processed/$T/splits.json'))['val'])" | tr ' ' '\n' | \
  while read i; do ln -sf "$PWD/data/3dws/hub/data/processed/$T/packed/episode_$i.hdf5" data/3dws/eval/${T}_val_packed/; done
```

The row of the released model also needs its task folder (`data/3dws/hub/checkpoints/<task>`: `vae.pth`,
`dynamics.pth`, `task.json`) and the latents of its own encoder for those episodes:

```bash
(cd third_party/3d-world-simulator && python scripts/export_latents.py --vae-ckpt ../../data/3dws/hub/checkpoints/cloth/vae.pth \
    --packed-dir ../../data/3dws/eval/cloth_val_packed --out-dir ../../data/3dws/eval/latents_cloth)
```

(run in the 3D World Simulator's own environment, see its README; it needs spconv).

## Training

Each reported model has two stages of 120 epochs, on 2 GPUs with 4 clips each. The first stage trains from scratch;
the image head joins at epoch 5 (head only) and trains jointly from epoch 10. The continuation starts from the first
stage's `last.pth` (model, image head and room) with 0.3x the peak learning rates. Box packing has the first stage only.

```bash
torchrun --nproc_per_node 2 -m voxel3d.train --recipe configs/voxel3d/cloth.yaml --out output/voxel3d/cloth --ddp
torchrun --nproc_per_node 2 -m voxel3d.train --recipe configs/voxel3d/cloth_continue.yaml --out output/voxel3d/cloth_continue --ddp
```

(`tpushing`, `assembly` the same way; `box.yaml` alone.) `--resume` continues an interrupted run from its `last.pth`;
`--wandb_project <name>` turns on W&B logging (off by default).

## Evaluation

The 3D table: one open-loop rollout of 200 steps per validation episode from frame 8, scored every 10 steps. A run
folder holds `last.pth` and `recipe.yaml`; for a downloaded checkpoint, `recipe.yaml` is a copy of its recipe in
`configs/voxel3d/`.

```bash
python -m voxel3d.eval_table1 --run output/voxel3d/cloth_continue --packed data/3dws/eval/cloth_val_packed \
    --authors_src third_party/3d-world-simulator --out output/voxel3d/table1_cloth.json
python -m voxel3d.eval_table1_authors --authors data/3dws/hub/checkpoints/cloth --latents data/3dws/eval/latents_cloth \
    --packed data/3dws/eval/cloth_val_packed --authors_src third_party/3d-world-simulator \
    --out output/voxel3d/table1_authors_cloth.json
```

Expected results (all validation episodes; PSNR / LPIPS / Abs Rel / d < 1.25 / CD in mm):

| Task | SlotWorld | 3D World Simulator |
|---|---|---|
| Cloth (`cloth_continue`) | 22.26 / 0.287 / 0.053 / 0.966 / 3.48 | 20.78 / 0.386 / 0.035 / 0.974 / 3.01 |
| T-Pushing (`tpushing_continue`) | 22.67 / 0.290 / 0.034 / 0.963 / 5.00 | 23.51 / 0.310 / 0.020 / 0.987 / 4.39 |
| Assembly (`assembly_continue`) | 22.79 / 0.297 / 0.063 / 0.942 / 3.12 | 21.63 / 0.440 / 0.072 / 0.941 / 2.98 |
| Box packing (`box`) | 21.59 / 0.298 / 0.040 / 0.961 / 6.27 | 20.32 / 0.350 / 0.022 / 0.982 / 4.05 |

The validation split has 10 episodes per task.

Throughput (environment steps per second at the best number of parallel environments, bfloat16, `torch.compile`
max-autotune with CUDA graphs, one RTX 5090; our model with random weights):

```bash
python -m voxel3d.bench_throughput --model ours --recipe configs/voxel3d/cloth.yaml --config bf16max --out output/voxel3d/throughput.jsonl
python -m voxel3d.bench_throughput --model theirs --theirs data/3dws/hub/checkpoints/cloth \
    --authors_src third_party/3d-world-simulator --config bf16max --out output/voxel3d/throughput.jsonl
```

| | Dynamics | Dynamics + voxel decoding |
|---|---|---|
| SlotWorld | 255,159 | 213 |
| 3D World Simulator | 366 | 111 |

The figure of open-loop predictions (steps 50 and 200 from a virtual camera 25 degrees above a recorded one):

```bash
python -m voxel3d.figure_slots --camera 1 1 3 --elevate 25 --out output/voxel3d/rollouts_3d.pdf \
    --runs pusht=output/voxel3d/tpushing_continue assembly=output/voxel3d/assembly_continue box=output/voxel3d/box
```
