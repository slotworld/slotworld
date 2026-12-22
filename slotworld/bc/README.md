# Behavior cloning with SlotWorld slots

Code for the behavior-cloning experiment of the paper (Sec. 4, "Slots as a backbone for behavior cloning", and the
appendix "Behavior cloning"). We take Patch Policy, a Transformer policy with a VQ-BeT action head that reads frozen
visual tokens of the last frames, and replace its DINOv2 patch tokens (256 x 384 per frame) with the slots of a frozen
SlotWorld model (N x 256 per frame). Policy head, demonstrations and simulators are Patch Policy's.

| Task | SlotWorld encoder | Tokens per frame | Score (paper) | Code |
|---|---|---|---|---|
| PushT | planning PushT model (`configs/paper/plan_pusht.yaml`, epoch 618) | 3 slots | 0.714 final coverage | `bc/pusht.py` (train + eval) |
| BlockPush | model trained on the BlockPush demonstrations (epoch 170) | 2 views x 5 slots | 1.73 blocks placed of 2 | `bc/blockpush.py` (eval) |
| Two-cube stacking | model trained on the two-cube demonstrations (epoch 170) | 5 slots | 0.77 cubes placed of 2 on the checkpoint-selection seeds; 0.63 on held-out seeds | `bc/two_cube.py` (cache + train + eval) |

The DINOv2, WebSSL and DynaMo rows of the paper's table are numbers reported by Patch Policy; no code for them is
included here.

## Setup

All commands run from `slotworld/`.

**Behavior cloning has its own environment.** Patch Policy's simulators pin versions (gym 0.23.1, pymunk 6.8.0, ...)
that conflict with the planning environment of `scripts/PLANNING.md`, so do not install them into that one. Create a
separate environment with the core requirements of the main README (Python 3.12, torch 2.10, `requirements.txt`)
and add Patch Policy's dependencies listed below:

```bash
python3.12 -m venv .venv-bc && source .venv-bc/bin/activate
pip install -r ../requirements.txt
pip install accelerate==0.26.1 gym==0.23.1 gymnasium==1.2.3 mujoco==3.3.7 dm_control==1.0.34 ogbench==1.2.0 \
    pymunk==6.8.0 pygame==2.6.1 shapely==2.1.2 scikit-image==0.25.2 scikit-learn==1.7.2 hydra-core==1.3.2 \
    absl-py==2.4.0 lxml==6.1.3 prettytable==3.16.0 wandb
pip install pybullet==3.2.7          # BlockPush only
```

Patch Policy (MIT license) is an external dependency and is not copied into this repository. Use the commit the
experiments ran with:

```bash
git clone https://github.com/gaoyuezhou/patch_policy third_party/patch_policy
git -C third_party/patch_policy checkout 674b09d9de0a7ea6226583c13078b4685b358485
export PATCH_POLICY_DIR=third_party/patch_policy   # the default; set it if the checkout lives elsewhere
```

wandb is only imported by Patch Policy's `utils`; it is never initialised here. Headless rendering:
`MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` (or `osmesa`), `SDL_VIDEODRIVER=dummy`. The simulators run in subprocesses
started with `spawn`.

```bash
python -m unittest bc.test_contracts     # window slicing checks, CPU only
```

## Data and checkpoints

Demonstrations: `gaoyuezhou/patch-policy-datasets` on Hugging Face, revision `1bf160e203b639f059c6533c4b1c30f1a018ec83`.

| Path | Content |
|---|---|
| `data/patch_policy/pusht_dataset/` | `pusht_dataset.zip`, unpacked (206 demonstrations, 25,650 frames) |
| `data/patch_policy/cube_dataset.zip` | `cube_dataset.zip` (550 demonstrations, 81,610 frames); read directly, or unpack it and point `data` there |
| `checkpoints/bc/pusht_encoder/` | `last.pth` of the PushT planning model, `recipe.yaml` = `configs/paper/plan_pusht.yaml` |
| `checkpoints/bc/two_cube_encoder/` | `last.pth` of the two-cube SlotWorld model, `recipe.yaml` = `configs/bc/two_cube_encoder.yaml` |
| `checkpoints/bc/blockpush_encoder/` | `last.pth` of the BlockPush SlotWorld model, `recipe.yaml` = `configs/bc/blockpush_encoder.yaml` |
| `checkpoints/bc/{pusht,two_cube,blockpush}_policy.pt` | the trained policies behind the paper's numbers |

The checkpoints above will be released at [huggingface.co/SlotWorld](https://huggingface.co/SlotWorld) (coming soon). The PushT encoder is the planning PushT model and can be
retrained with `configs/paper/plan_pusht.yaml` (copy `recipe.yaml` and the epoch-618 checkpoint, saved as `last.pth`,
from `output/slotworld_plan_pusht/` into `checkpoints/bc/pusht_encoder/`; see the planning README for keeping that
epoch).

The two-cube encoder can be retrained from the demonstrations, on the same episode split as the policy; copy
`recipe.yaml` and `epoch_0170.pth` (saved as `last.pth`) from `output/slotworld_bc_two_cube/` into
`checkpoints/bc/two_cube_encoder/`:

```bash
python scripts/prepare_patch_policy_cube.py      # cube_dataset.zip -> data/patch_policy/two_cube_wm (12 GB)
torchrun --standalone --nproc_per_node 2 main.py --ddp \
    --config configs/sa-episodic.py --recipe configs/bc/two_cube_encoder.yaml
```

BlockPush can be reproduced only from the downloaded encoder and policy: neither the script that prepared the two-view
demonstrations for the encoder nor the policy's training code is part of this repository.
`configs/bc/blockpush_encoder.yaml` describes the encoder and is needed to load it.

## Reproducing the paper's numbers

Every evaluation episode has its own simulator seed. VQ-BeT samples its action codes, so an evaluation also depends
on the torch random state; `--torch-seed` fixes it (by default the generator is not reseeded). With 100
episodes the standard error of a score is about 0.03 (coverage) or 0.08 (blocks placed), and repeated evaluations of
one checkpoint vary by about that much.

**PushT.** Patch Policy's released `train_pusht_1gpu` recipe: 185 training / 21 validation demonstrations (seed-42
permutation), batch 8, AdamW with learning rate 5.5e-5 and weight decay 2e-4, 400 epochs, 5-frame history, 5-command
chunks, action VQ-VAE (2 x 16 codes, scale 500) fitted after the first epoch. Every 10 epochs the policy runs 100
monitoring episodes (seeds 42-141, 302 commands each, uniform average of the last 5 chunks); the best one is kept as
`best.pth` and scored on seeds 20000-20099 when training ends. About 5 hours on one RTX 5090.

```bash
python -m bc.pusht train --out output/bc/pusht
python -m bc.pusht eval --policy output/bc/pusht/best.pth --seed 30000      # paper: 0.714 mean final coverage
```

The paper's run selected epoch 400 (monitoring coverage 0.764); it scored 0.714 on seeds 30000-30099 (the paper's
number; 23 % of episodes at coverage >= 0.95) and 0.707 on seeds 20000-20099.

**Two-cube stacking.** Patch Policy's `train_cube` recipe: batch 128 (gradient accumulation over 8 chunks of 16), AdamW
5.5e-5 / 2e-4, 200 epochs, 5-frame history, 5-command chunks, action VQ-VAE with scale 500 fitted on all training
chunks before training, policy under bf16 autocast with SDPA attention. Episodes have 300 commands; monitoring
seeds 10000-10099 every 10 epochs, final seeds 20000-20099. About 7 hours on one RTX 5090.

```bash
python -m bc.two_cube cache                                  # encode the demonstrations once (float16, ~200 MB)
python -m bc.two_cube train --out output/bc/two_cube
python -m bc.two_cube eval --policy output/bc/two_cube/best.pt --seed 10000      # paper: 0.77 (selection seeds)
python -m bc.two_cube eval --policy output/bc/two_cube/best.pt --seed 20000      # 0.63 (held-out seeds)
```

The paper's run selected epoch 60. Its two scores are 0.77 cubes placed on seeds 10000-10099, the episodes that selected
the checkpoint (the number in the paper's table), and 0.63 on the held-out seeds 20000-20099. It loaded an action
VQ-VAE fitted earlier with identical data, recipe and seed (`--action-vq`); a fresh fit gives a different random stream
from there on. With action scale 500 every training action chunk of this run falls into one code pair of the VQ-VAE, so
the policy's offset head alone sets the actions.

**BlockPush.** Only the evaluation of the trained policy is released. The policy was trained with Patch Policy's
BlockPush recipe (two views encoded separately and concatenated, 3-frame history, one action per step, action scale 1,
batch 32 on 2 GPUs, learning rate 1e-4, no weight decay, 150 epochs). The paper's number is its last checkpoint
(epoch 150) on seeds 20000-20099:

```bash
python -m bc.blockpush --policy checkpoints/bc/blockpush_policy.pt --seed 20000   # paper: 1.73 blocks placed
```

Patch Policy's BlockPush reset also flips the layout with numpy's global generator, which the paper's evaluation left
unseeded in the simulator processes, so its 1.73 cannot be replayed episode by episode. `bc/blockpush.py` seeds that
generator with the episode seed as well, which makes its evaluations repeatable; scores on 100 episodes have a
standard error of about 0.08.

## Files

- `common.py`: Patch Policy import path, slot extraction from a frozen SlotWorld model, VQ-BeT construction, SDPA attention.
- `pusht.py`, `two_cube.py`, `blockpush.py`: one script per task, recipes in `configs/bc/`.
- `../scripts/prepare_patch_policy_cube.py`: the two-cube demonstrations as training data of the encoder.
- `test_contracts.py`: checks that the training windows match Patch Policy's trajectory slicer.
