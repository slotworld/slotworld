# SlotWorld: A Fast Object-Centric World Model for Robot Learning

[Liangguang Zhou](https://stevenzhou04.github.io/)<sup>1,2,\*</sup>,
[Charles Cheng Ji](https://charlesji.com)<sup>1,\*</sup>,
[Tianxing Zhou](https://ztx2021.github.io/)<sup>1,2</sup>,
[Lerrel Pinto](https://www.lerrelpinto.com/)<sup>1</sup>,
[Nicklas Hansen](https://www.nicklashansen.com/)<sup>1,†</sup>,
[Irmak Guzey](https://irmakguzey.github.io/)<sup>1,†</sup>

<sup>1</sup>New York University, <sup>2</sup>Tsinghua University<br>
<sup>\*</sup>Equal contribution, <sup>†</sup>Equal advising

Code for SlotWorld, an action-conditioned world model that represents every
frame with a few object slots on the unit hypersphere and learns them jointly
with their dynamics.

[Project page](https://slotworld.github.io/) | [Paper](https://arxiv.org/abs/2612.32619) | [Hugging Face](https://huggingface.co/SlotWorld)

[![SlotWorld overview video](assets/overview.webp)](https://slotworld.github.io/static/video/overview.mp4)

*Click the preview to watch the [overview video](https://slotworld.github.io/static/video/overview.mp4) (3 min).*

## Install

```bash
conda create -n slotworld python=3.12 -y
conda activate slotworld
pip install -r requirements.txt
```

This environment (Python 3.12, PyTorch 2.10, CUDA 12.8) covers training,
evaluation, visualisation, the fast kernels and RL inside SlotWorld; the 3D
code and the MuJoCo simulator baseline add the packages listed in their
READMEs. The paper's timings were measured with PyTorch 2.11. The planning
evaluation and behavior cloning pin simulator and baseline packages that
conflict with each other, so each gets its own environment; see
[`slotworld/scripts/PLANNING.md`](slotworld/scripts/PLANNING.md) and
[`slotworld/bc/`](slotworld/bc/README.md).

All commands below are run from `slotworld/`.

## Layout

```
slotworld/
  main.py                    training (single GPU or DDP via torchrun --ddp)
  evaluate_image_metrics.py  open-loop rollout metrics (PSNR, SSIM, LPIPS)
  visualize_slots.py         slot masks and rollout videos
  plan.py                    plan one case with the paper's CEM planner (example)
  modules/  lib/             model, losses, datasets
  configs/paper/             one recipe per experiment in the paper
  scripts/                   data preparation, air hockey and planning evaluation
  fast/                      fast inference kernels and the throughput benchmark
  airhockey/                 air hockey inside SlotWorld: RL policies and the real-time planner
  bc/                        behavior cloning on frozen slots (Patch Policy)
  voxel3d/                   SlotWorld on 3D voxel scenes
  tools/                     config and recipe loading, logging, checkpoint helpers
```

The code contains the final method used by the paper's main models. Not
included are the ablation models, the appendix's analysis of the learned
action routing, the Interactive World Simulator (IWS) and LPWM baselines,
which were run with their own code, and the WebGPU browser demo, which is on
the project page.

The model is a CNN encoder with Slot Attention, slots L2-normalised onto the
unit hypersphere, a broadcast decoder with a softmax over per-slot alpha
masks, and a causal Transformer that predicts the residual step of every slot,
conditioned on the action by per-slot FiLM. Training uses the reconstruction
loss (`mse`, or `mse_lpips`) and the latent consistency loss, over all anchors
of a clip (`dynamics_pred_len` 1 or 2).

## Data

Recipes read data from `slotworld/data/` by default. To use a copy
elsewhere, pass `--data_dir` to `main.py` (it overrides the recipe) or edit
`data_dir` in the recipe.

| Recipe | Data | Expected location |
|---|---|---|
| `tpushing`, `rope`, `grasp`, `sweep` | [real bimanual datasets of IWS](https://huggingface.co/datasets/yixuan1999/interactive-world-sim-data) | `data/iws/{pusht,bimanual_rope,single_grasp,bimanual_sweep}` |
| `airhockey` | real air hockey rallies (500 train / 10 val, 1,200 frames each; download link coming soon) | `data/airhockey_real_h5_128` |
| `plan_pusht`, `plan_cube` | LeWM PushT and Cube datasets | `data/lewm_pusht`, `data/lewm_cube` |
| `plan_reacher`, `plan_granular` | Reacher and Granular planning tasks | `data/planning_tasks/{reacher,granular}` |

The air hockey data use the manifest-backed HDF5 format that the code calls
`languagetable` (a historical name); the bimanual datasets use the
one-file-per-episode format called `mujoco` (also historical: they are real
robot data).

Each bimanual task is one folder of that dataset, with `train/` and `val/`
episodes:

```bash
pip install huggingface_hub
for task in pusht bimanual_rope single_grasp bimanual_sweep; do
    hf download yixuan1999/interactive-world-sim-data --repo-type dataset \
        --include "$task/*" --local-dir data/iws
done
```

The bimanual actions are end-effector targets computed by forward kinematics
from the recorded joint states. Precomputing them needs extra packages
(SAPIEN also needs a working Vulkan driver); training and evaluation only read
the cache:

```bash
pip install sapien==3.0.3 pin==4.0.0 urchin==0.0.30 \
    "yixuan-utilities @ git+https://github.com/WangYixuan12/yixuan_utilities.git@805ea8bbb58eb2bf727d05970b7e287c99b82b42"
pip install --no-deps urdfpy==0.0.22
python scripts/precompute_fk_actions.py --data_dir data/iws/pusht --action_primitive bimanual_push
python scripts/precompute_fk_actions.py --data_dir data/iws/bimanual_rope --action_primitive bimanual_rope
python scripts/precompute_fk_actions.py --data_dir data/iws/single_grasp --action_primitive single_grasp
python scripts/precompute_fk_actions.py --data_dir data/iws/bimanual_sweep --action_primitive bimanual_sweep
```

The planning data (LeWM PushT, Cube and Reacher, and DINO-WM's Granular
data) are downloaded and prepared as described in
[`slotworld/scripts/PLANNING.md`](slotworld/scripts/PLANNING.md#data).

Pretrained checkpoints will be released at
[huggingface.co/SlotWorld](https://huggingface.co/SlotWorld) (coming soon). Keep
each one in its own run directory with its recipe from `configs/` as
`recipe.yaml`; the scripts build the model from that file and reject unknown
keys.

## Training

Video prediction on the real bimanual tasks (one GPU):

```bash
python main.py --config configs/sa-mujoco.py --recipe configs/paper/tpushing.yaml
python main.py --config configs/sa-mujoco.py --recipe configs/paper/rope.yaml
python main.py --config configs/sa-mujoco.py --recipe configs/paper/grasp.yaml
python main.py --config configs/sa-mujoco.py --recipe configs/paper/sweep.yaml
```

Air hockey (4 GPUs, batch 128 in total). This model is used for video
prediction, throughput, RL and planning on air hockey:

```bash
torchrun --standalone --nproc_per_node 4 main.py --ddp \
    --config configs/sa-episodic.py --recipe configs/paper/airhockey.yaml
```

Planning models (2 GPUs each):

```bash
torchrun --standalone --nproc_per_node 2 main.py --ddp \
    --config configs/sa-episodic.py --recipe configs/paper/plan_pusht.yaml
```

Each run writes to `output/<ckpt_dir_name>/`, named in its recipe (for
example `output/slotworld_rope/`), together with a copy of the recipe.
`last.pth` is written every epoch, `best_loss/` gets a file whenever the
validation loss improves (named by the 0-based epoch index), and
`--resume last` continues a run. Weights & Biases logging is off unless
`--wandb_project` is given.

### Gradient guard

`grad_guard` selects the gradient clip/skip rule. `legacy` clips every step at
norm 1 and skips a step whose norm exceeds ten times the running average (and
at least 10); this is the rule of the T-Pushing and Mug Grasping models.
`adaptive` (the default) clips at `min(1, 2 x average)`, skips above ten times the
average and forces a step after 20 skips. Each paper recipe sets the rule its
model was trained with: `legacy` for `tpushing` and `grasp`, `adaptive` for
`rope`, `sweep`, `airhockey` and the planning models. `legacy_rng_order`
draws the decoder initialisation and the data order in the order those two
models were trained with; their recipes set it.

## Evaluation

Open-loop rollout metrics on whole validation episodes, predicted from the
first frame (T-Pushing; the other bimanual tasks differ only in the run and
the checkpoint):

```bash
python evaluate_image_metrics.py --run_dir output/slotworld_tpushing \
    --checkpoint output/slotworld_tpushing/best_loss/1919.pth --num_episodes 10
```

Expected (paper, video-prediction table; 10 episodes, seed 42, one
conditioning frame, bfloat16 on a GPU):

| Recipe | Scored checkpoint | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| `tpushing` | `best_loss/1919.pth` | 29.71 | 0.931 | 0.098 |
| `rope` | 500-epoch run | 27.51 | 0.893 | 0.116 |
| `grasp` | end of the 1000-epoch run | 25.85 | 0.841 | 0.097 |
| `sweep` | 500-epoch run | 30.20 | 0.902 | 0.105 |
| `airhockey` | epoch index 3130 | 26.03 | 0.956 | 0.043 |

Rows were scored either on the model's float images (T-Pushing) or on images
rounded to 8 bits first (Mug Grasping; `--quantize_uint8`). Rounding changes
LPIPS by up to 0.003 and PSNR by up to 0.01 dB; the GPU model changes PSNR by
up to 0.04 dB (T-Pushing: 29.69 on an RTX A4000).

Air hockey is scored on the 72 x 128 table region with 10 conditioning
frames, to the end of each rally; `scripts/eval_airhockey.py` makes the
rollouts and computes the video metrics and the puck tracking of any set of
rollouts (see its docstring):

```bash
python scripts/eval_airhockey.py rollout --checkpoint output/slotworld_airhockey/last.pth \
    --data_dir data/airhockey_real_h5_128 --out output/airhockey_rollouts/slotworld
python scripts/eval_airhockey.py metrics --data_dir data/airhockey_real_h5_128 \
    --rollouts SlotWorld=output/airhockey_rollouts/slotworld
python scripts/eval_airhockey.py puck --data_dir data/airhockey_real_h5_128 \
    --rollouts SlotWorld=output/airhockey_rollouts/slotworld
```

Slot masks and rollout videos:

```bash
python visualize_slots.py --run_dir output/slotworld_rope \
    --config configs/sa-mujoco.py --checkpoint output/slotworld_rope/last.pth
```

## Planning

`plan.py` plans one held-out case with the paper's CEM planner and writes the
planned actions and a video of the model's prediction under the plan against
the recorded episode:

```bash
python plan.py --task pusht --checkpoint output/slotworld_plan_pusht
```

The planning evaluation of the paper (150 cases per task, the
same CEM planner for SlotWorld, LeWM and DINO-WM), the Granular table and the
planning-time table are in `scripts/`; commands, external dependencies with
their pinned versions, and the expected numbers are in
[`slotworld/scripts/PLANNING.md`](slotworld/scripts/PLANNING.md).

## Throughput, RL, behavior cloning and 3D

Each of these has its own README with commands and the paper numbers it
reproduces:

- [`slotworld/fast/`](slotworld/fast/README.md): fp16 and fused-kernel
  inference of the air hockey model, and `scripts/benchmark_throughput.py`
  for the throughput tables. The fused kernels need a Hopper or Blackwell GPU
  (compute capability 9.0 or newer); the other settings run on older GPUs.
- [`slotworld/airhockey/`](slotworld/airhockey/README.md): PPO inside the
  frozen air hockey model, the real-time planner (`airhockey/planner.py`), the
  SlotWorld judge, the MuJoCo simulator baseline, and the camera-to-mallet
  deployment path. Read its safety section before running a policy on real
  arms.
- [`slotworld/bc/`](slotworld/bc/README.md): Patch Policy's VQ-BeT on frozen
  slots for PushT, BlockPush and two-cube stacking.
- [`slotworld/voxel3d/`](slotworld/voxel3d/README.md): the 3D model, its
  image head, training, the comparison with 3D World Simulator, and the 3D
  throughput table.

## Citation

```bibtex
@misc{zhou2026slotworld,
      title={SlotWorld: A Fast Object-Centric World Model for Robot Learning},
      author={Liangguang Zhou and Charles Cheng Ji and Tianxing Zhou and Lerrel Pinto and Nicklas Hansen and Irmak Guzey},
      year={2026},
      eprint={2612.32619},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.32619},
}
```

## Acknowledgements

The encoder, Slot Attention and decoder follow
[SAVi](https://github.com/google-research/slot-attention-video) (Kipf et al.,
ICLR 2022; Apache License 2.0). The project started from the PyTorch
reimplementation [SAVi-PyTorch](https://github.com/Genera1Z/SAVi-PyTorch). See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT, except the third-party parts listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which keep their own terms.
See [LICENSE](LICENSE).
