## Goal-conditioned planning

These scripts reproduce the planning results of the paper: the planning table
(PushT, Cube, Reacher), its spread over the three groups of 50 cases, the
any-step scoring and the zero/random-action controls, the planning-time table,
and Granular manipulation. Commands run from `slotworld/`.

| Script | Purpose |
|---|---|
| `scripts/planning_common.py` | simulators, the three world models (SlotWorld, LeWM, DINO-WM) and the CEM planner |
| `scripts/planning_cases.py` | builds the 150 frozen cases of a task |
| `scripts/eval_planning.py` | plans and executes one case per JSON row; also the `random` and `zero` controls |
| `scripts/eval_planning_summary.py` | success rates, groups of 50, Wilson intervals, any-step and Cube "needs a move" rates |
| `scripts/benchmark_planning_speed.py` | time of one planning search (planning-time table) |
| `scripts/planning_dinowm.py` | RGB-only DINO-WM baseline: model, recipe, training |
| `scripts/eval_planning_granular.py` | Granular square goals with closed-loop CEM; cases, evaluation and summary |
| `scripts/prepare_lewm_pusht.py`, `download_lewm_pusht.py`, `prepare_planning_task_data.py` | data download, split and action statistics |

### Protocol

All models plan with the same CEM: 300 candidates, 30 elites, 30 iterations,
5 model steps of 5 raw actions (25 raw actions, the distance to the goal),
starting from N(0, I) in normalized action units, candidates clipped to the
action bounds of the environment. The cost is the mean squared error between
the latent predicted after the last action and the latent of the goal image;
SlotWorld slots are compared slot by slot without matching. Each model sees the
frames 10 and 5 raw actions before the start and the start, and the two past
action blocks. The mean of the final elites is executed in full without
replanning, and a case counts as solved if the success test holds after the
last action: PushT agent and block within 20 px and block angle within 20
degrees of the goal state (stable-worldmodel `eval_state`), Cube within 4 cm
(OGBench `_compute_successes`), Reacher fingertip within 2.5 cm of the target.
The CEM random generator of a case is seeded with the case's `planner_seed`,
so a case gives the same plan for a given model, GPU and software stack.

Cases (`planning_cases.py`): PushT and Cube use 150 held-out episodes of the
LeWM datasets, a start uniform in [10, length-100) and the recorded frame 25
raw actions later as goal; Reacher uses 150 fixed held-out start states and an
independent random fingertip target per case (dm_control's target
distribution), whose goal image shows the arm at one of the two poses that
reach it, with the target marker hidden as in training. Cases are split into
3 groups of 50 and no case is filtered by any outcome.

### Setup

Planning uses its own Python environment, separate from the main one (Python
3.12, PyTorch 2.10) and from the behavior-cloning one: its simulators pin
`pymunk==7.2.0` and `gym==0.26.2`, while behavior cloning needs `pymunk==6.8.0`
and `gym==0.23.1`. The planning runs used Python 3.12, PyTorch 2.11 (CUDA 12.8),
NumPy 2.4, SciPy 1.18, h5py 3.16 and hdf5plugin 7.1. Start from the main
requirements (`pip install -r ../requirements.txt`, then
`pip install torch==2.11.0 torchvision==0.26.0` and the versions above), then add:

- simulators: `mujoco==3.3.7 dm-control==1.0.34 dm-env==1.6 ogbench==1.2.0 gymnasium==1.2.3 pymunk==7.2.0
  pygame==2.6.1 shapely==2.1.2 opencv-python-headless==4.13.0.92 PyOpenGL==3.1.10 glfw==2.9.0`;
- LeWM: `transformers==4.57.3 huggingface_hub==0.36.2 safetensors==0.8.0`;
- Granular: `pybullet==3.2.7 gym==0.26.2 einops==0.8.2 pybind11==2.13.6 cmake==3.27.9`, a CUDA toolkit
  with `nvcc`, and the EGL/OSMesa/GLEW development libraries;
- the `zstd` command-line tool (the PushT download and the Cube and Reacher archives are zstd-compressed).

All commands below run from `slotworld/` and stay there. External code and
weights go to `slotworld/external/`; to put them elsewhere, set
`PLANNING_DEPS` before running these commands and every planning script:

```bash
export PLANNING_DEPS=${PLANNING_DEPS:-$PWD/external}
mkdir -p $PLANNING_DEPS
git clone https://github.com/galilai-group/stable-worldmodel $PLANNING_DEPS/stable-worldmodel
git -C $PLANNING_DEPS/stable-worldmodel checkout 4821c8e6a3f0f83b7e6a80da3a757e026ea9026b
git clone https://github.com/lucas-maes/le-wm $PLANNING_DEPS/le-wm
git -C $PLANNING_DEPS/le-wm checkout 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
git clone https://github.com/gaoyuezhou/dino_wm $PLANNING_DEPS/dino_wm
git -C $PLANNING_DEPS/dino_wm checkout 0a9492fa12044b852ae9e001cc74604b79c8bb0c
git clone https://github.com/facebookresearch/dinov2 $PLANNING_DEPS/dinov2
git -C $PLANNING_DEPS/dinov2 checkout b48308a394a04ccb9c4dd3a1f0a4daa1ce0579b8
curl -L -o $PLANNING_DEPS/dinov2_vits14_pretrain.pth \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth   # sha256 b938bf1b...f60cd9
for t in pusht:22b330c28c27ead4bfd1888615af1340e3fe9052 cube:b0747c5002e86d2ce8f3cd8178004b97524c587d \
         reacher:62adae4b71dc474ddf8f794c476ebfe737a743ca; do
  hf download quentinll/lewm-${t%:*} config.json weights.pt --revision ${t#*:} --local-dir $PLANNING_DEPS/lewm/${t%:*}
done
```

stable-worldmodel and le-wm are put on the Python path by `planning_common.py`
(no install needed).

Granular only: build PyFleX from AdaptiGraph into `$PLANNING_DEPS/flex_build`.
It links against the CUDA 9.0 runtime (`libcudart.so.9.0`); `CUDA9` is the
prefix that holds it, here a conda environment with `cudatoolkit=9.0`. The
CMake include adds the link shim of this directory:

```bash
git clone https://github.com/Boey-li/AdaptiGraph $PLANNING_DEPS/AdaptiGraph
git -C $PLANNING_DEPS/AdaptiGraph checkout a7c75357793422e9108c36f58c6928f3f8a123ad
conda create -y -p $PLANNING_DEPS/cuda9 cudatoolkit=9.0      # or any prefix with lib/libcudart.so.9.0
export CUDA9=$PLANNING_DEPS/cuda9
export PYFLEXROOT=$PLANNING_DEPS/AdaptiGraph/PyFleX
export LD_LIBRARY_PATH=$CUDA9/lib:$PYFLEXROOT/external/SDL2-2.0.4/lib/x64:$LD_LIBRARY_PATH
cmake -S $PYFLEXROOT/bindings -B $PLANNING_DEPS/flex_build -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PROJECT_PyFleX_INCLUDE=$PWD/scripts/planning_pyflex_compat.cmake \
  -DCUDA_CUDART_LIBRARY=$CUDA9/lib/libcudart.so -DCUDA_USE_STATIC_CUDA_RUNTIME=OFF
cmake --build $PLANNING_DEPS/flex_build --parallel 8
```

Keep `$CUDA9/lib` on `LD_LIBRARY_PATH` when running the Granular evaluation.
Set `MUJOCO_GL=egl` for rendering on a GPU machine. Weights & Biases is used
only by `planning_dinowm.py train --wandb`.

### Data

The data go to `slotworld/data/` (the paths below); to put them elsewhere, set
`PLANNING_DATA` to the folder that replaces `data/` and adjust the paths below
accordingly. The archives come from their sources' pages (the Hugging Face
datasets named below and osf.io).

| Task | Source | Location | Preparation |
|---|---|---|---|
| PushT | `quentinll/lewm-pusht` @ 655cd446 | `data/lewm_pusht` | `download_lewm_pusht.py`, then `prepare_lewm_pusht.py` |
| Cube | `quentinll/lewm-cube` @ 02a19a67, `cube_single_expert.tar.zst` | `data/lewm_cube` | `hf download quentinll/lewm-cube cube_single_expert.tar.zst --repo-type dataset --revision 02a19a67a0dc8c9d6215f89c19e0a597691e152a --local-dir data/lewm_cube`, `tar --zstd -xf data/lewm_cube/cube_single_expert.tar.zst -C data/lewm_cube` (gives `data/lewm_cube/cube_single_expert.h5`), then `prepare_lewm_pusht.py --dataset cube --root data/lewm_cube` |
| Reacher | `quentinll/lewm-reacher` @ e70a080d, `reacher.tar.zst` (sha256 4ff2385e...) | `data/planning_tasks/reacher/raw` | `hf download quentinll/lewm-reacher reacher.tar.zst --repo-type dataset --revision e70a080d0d04c6072123c9ebd343acf7fff28dbf --local-dir data/downloads`, `mkdir -p data/planning_tasks/reacher/raw`, `tar --zstd -xf data/downloads/reacher.tar.zst -C data/planning_tasks/reacher/raw` (one `.h5` file anywhere below `raw/`), then `prepare_planning_task_data.py reacher` |
| Granular | DINO-WM deformable dataset (osf.io/bmw48), `granular/` | `data/planning_tasks/granular/raw/deformable/granular` | extract so that `data/planning_tasks/granular/raw/deformable/granular/` holds `actions.pth`, `states.pth` and one folder per episode (`000000/obses.pth`, ...), then `prepare_planning_task_data.py granular` |

### Models

- SlotWorld: the planning models of `configs/paper/plan_{pusht,cube,reacher,granular}.yaml`; the paper
  evaluates PushT epoch 618, Cube 491, Reacher 300 and Granular 300 (the last epoch for Reacher and
  Granular). Training writes `output/slotworld_plan_<task>/` with `recipe.yaml`, `last.pth` and every
  tenth epoch as `epoch_XXXX.pth`. `--checkpoint` takes the directory (it loads `last.pth`) or one
  checkpoint file in it. To keep the exact PushT and Cube epochs of the paper when retraining, set
  `ckpt_every_k: 1` in a copy of the recipe. The paper checkpoints will be
  released at [huggingface.co/SlotWorld](https://huggingface.co/SlotWorld) (coming soon).
- LeWM: the released weights above.
- DINO-WM: trained by us from RGB only, on the same training episodes:

```bash
python scripts/planning_dinowm.py check --task pusht      # same predictions as the official ViTPredictor
python scripts/planning_dinowm.py train --task pusht --out output/dinowm_pusht   # also cube, reacher, granular
```

  The paper evaluates the final checkpoint (`epoch_0010.pth`; `epoch_0100.pth` on Granular). A rigid task takes
  about 10-12 hours on one RTX 5090 (about 54k-59k updates per epoch); `--h5` reads a local copy of the dataset.

### One case without the simulator

`plan.py` (in `slotworld/`) runs the same planner for one held-out episode of
the prepared data and writes the planned raw actions, the CEM costs and a video
of the recorded episode above the model's prediction under the plan. It needs
only the main dependencies and the data, not the simulators:

```bash
python plan.py --task pusht --checkpoint output/slotworld_plan_pusht --episode 0 --start 10 --out output/plan
```

The plan is not executed; the success rates come from `eval_planning.py` below.

### Planning table, spread and controls

```bash
for t in pusht cube reacher; do
  python scripts/planning_cases.py --task $t --out data/planning_cases/$t/cases.json
  python scripts/eval_planning.py --task $t --model slotworld --checkpoint output/slotworld_plan_$t --cases data/planning_cases/$t/cases.json --out output/planning
  python scripts/eval_planning.py --task $t --model lewm --cases data/planning_cases/$t/cases.json --out output/planning
  python scripts/eval_planning.py --task $t --model dinowm --checkpoint output/dinowm_$t/epoch_0010.pth --cases data/planning_cases/$t/cases.json --out output/planning
done
python scripts/eval_planning.py --task cube --model zero --cases data/planning_cases/cube/cases.json --out output/planning
python scripts/eval_planning.py --task cube --model random --cases data/planning_cases/cube/cases.json --out output/planning
python scripts/eval_planning.py --task reacher --model random --cases data/planning_cases/reacher/cases.json --out output/planning
python scripts/eval_planning_summary.py output/planning
```

For the paper's cases, `planning_cases.py` writes files with these SHA-256 sums:

```
33b9edf1b2862e2b3463ae0a48b904103d952fb9a4a58758880f5801a214d155  data/planning_cases/pusht/cases.json
ef180e2432ede0e7f0b47328605f6aec0679c3ae32ef3a675b4fddc3112264f2  data/planning_cases/reacher/goals.npz
```

`goals.npz` holds the rendered Reacher goals; another OpenGL driver can give
other pixels and so other goals. `cases.json` also stores simulator states,
whose last digits can depend on the machine (they do on Cube, so its sum is not
listed); this does not change the cases.

PushT and Cube train past the evaluated epochs, so for a run you trained
yourself pass `output/slotworld_plan_pusht/epoch_0618.pth`
and `output/slotworld_plan_cube/epoch_0491.pth` instead of the directory.

`--shards` and `--indices` select a subset of cases, so that the 150 cases can
be split over several GPUs. One search takes about 0.5 s for SlotWorld and
LeWM and 40 s for DINO-WM on an RTX 5090. The summary of the paper's runs:

| Task | Model | Success (%) | Groups of 50 | Wilson 95% | Any step (%) |
|---|---|---:|---|---|---:|
| PushT | LeWM | 67.3 | 39 / 26 / 36 | 59.5-74.3 | 72.7 |
| PushT | DINO-WM | 65.3 | 36 / 33 / 29 | 57.4-72.5 | 66.0 |
| PushT | SlotWorld | 82.0 | 43 / 40 / 40 | 75.1-87.3 | 82.7 |
| Cube | LeWM | 49.3 | 24 / 25 / 25 | 41.4-57.3 | 51.3 |
| Cube | DINO-WM | 59.3 | 29 / 30 / 30 | 51.3-66.9 | 65.3 |
| Cube | SlotWorld | 69.3 | 33 / 35 / 36 | 61.5-76.2 | 72.7 |
| Reacher | LeWM | 23.3 | 11 / 7 / 17 | 17.3-30.7 | 24.0 |
| Reacher | DINO-WM | 44.7 | 25 / 19 / 23 | 36.9-52.7 | 50.7 |
| Reacher | SlotWorld | 61.3 | 31 / 27 / 34 | 53.3-68.8 | 63.3 |

On Cube, 54 of the 150 goals hold at the start; on the other 96, SlotWorld
solves 54.2%, DINO-WM 38.5% and LeWM 21.9%. Zero actions solve 58 Cube cases
(38.7%) and random actions 40 (26.7%); random actions solve 1 Reacher case and
zero actions no PushT case. The controls are simulator-only and give exactly
these counts. CEM amplifies floating-point differences, so planning on another
GPU or PyTorch build can change single cases (the plan of a case is the same
between runs on one setup). The Cube simulator itself is not bitwise
deterministic: replaying the same actions can move the final state by up to
about 1e-4, which did not change any success in our checks.

The earlier-checkpoint table uses the same command, with `--checkpoint` set to
an `epoch_XXXX.pth` file of the run and its own `--out` (for example
`output/planning_epoch0300`); the script refuses to mix results of two
checkpoints in one folder.

### Planning time

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_planning_speed.py --task pusht --cases data/planning_cases/pusht/cases.json \
  --slotworld output/slotworld_plan_pusht --dinowm output/dinowm_pusht/epoch_0010.pth --out output/planning_speed
```

The script stops if another process uses the GPU. Paper (median seconds, fp32,
RTX 5090): PushT 0.44 / 0.48 / 41.9, Cube 0.52 / 0.52 / 40.1, Reacher 0.53 /
0.48 / 39.8 for SlotWorld / LeWM / DINO-WM.

### Granular

```bash
python scripts/eval_planning_granular.py prepare --out data/planning_cases/granular
python scripts/eval_planning_granular.py evaluate --cases data/planning_cases/granular/cases.json \
  --model slotworld --checkpoint output/slotworld_plan_granular --out output/planning_granular
python scripts/eval_planning_granular.py evaluate --cases data/planning_cases/granular/cases.json \
  --model dinowm --checkpoint output/dinowm_granular/epoch_0100.pth --out output/planning_granular
python scripts/eval_planning_granular.py evaluate --cases data/planning_cases/granular/cases.json \
  --model random --out output/planning_granular
python scripts/eval_planning_granular.py summary output/planning_granular
```

For the paper's cases, `cat data/planning_cases/granular/cases/case_*.npz | sha256sum`
gives `b36779a54f4778792b4df30819b34aabaebe8c35cfd6584d18f86ee6e467f33a`.
`--checkpoint` is the SlotWorld run directory or the DINO-WM `epoch_0100.pth`
(none for `random`). Every 5 pushes the planner replans from the newly observed
frames; 50 pushes take about 30 minutes of simulation per case. Paper: initial
Chamfer distance 1.169; after 50 pushes SlotWorld 0.219 +- 0.042, DINO-WM
0.262 +- 0.038, random pushes 1.199 +- 0.175 (mean +- standard error over the
10 cases); SlotWorld ends closer to the goal in 6 of 10 cases.
