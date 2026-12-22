# Air hockey: policies trained inside SlotWorld, and planning in real time

Code for the reinforcement-learning experiments on the real air hockey table (paper, Sec. "RL" and appendix
"Air-hockey policies: every save") and for the real-time planner (appendix "Real-time planner"). The paper also trains
and judges policies inside IWS; that side (the IWS policies and their training times, the matches played in IWS and the
IWS probes) needs the IWS world model and is not part of this release. Everything runs from `slotworld/`:

```bash
cd slotworld
python -m airhockey.<module> --help
```

## What is here

| Module | Role |
|---|---|
| `world.py` | loads the frozen SlotWorld air hockey model, the puck and mallet probes, the cached slot histories of the recordings and the mallet action mapping |
| `heads.py` | the puck probe and the mallet probe (ten-frame GRU heads on frozen latents) |
| `rules.py` | the referee: goals, vanished puck, centre stall, possession and stuck-puck faults, shaping potential |
| `env.py` | two-player air hockey inside SlotWorld, thousands of rallies in one CUDA graph |
| `ppo.py`, `train_ppo.py` | PPO self-play trainer |
| `planner.py` | the real-time planner: CEM in the latents toward recorded goal latents, no policy |
| `judge.py` | head-to-head match of two policies, or the planner and a policy, inside SlotWorld, with the unshaped reward |
| `test_rules.py` | CPU tests of the referee (`python -m unittest airhockey.test_rules -v`) |
| `configs/airhockey/ppo_slotworld.yaml` | the paper's PPO recipe |
| `deploy.py` | real-table inference without the robot: camera frame to mallet target |
| `sim/` | MuJoCo Warp model of the table, its PPO twin (the paper's "simulator" policy) and the simulator judge |
| `puck_detector.py`, `prepare_slots.py`, `train_probe.py` | puck labels from the images, the slot cache, probe training and evaluation |

## Setup

The base requirements of the repository, plus a CUDA GPU with Triton (`fast/fast_dynamics.py`, the fp16 dynamics
used by the trainer and the planner). The paper's timings and the expected results below are from one RTX 5090 with
torch 2.11 (CUDA 12.8) and Triton 3.6; another GPU type or torch version gives close but not identical results.

Artifacts (paths relative to `slotworld/`, each can be changed on the command line):

| Path | What | Made by |
|---|---|---|
| `checkpoints/airhockey/world/` | SlotWorld air hockey model: `last.pth`, `recipe.yaml` | `main.py --recipe configs/paper/airhockey.yaml`, which writes them to `output/slotworld_airhockey/`; copy both here or pass `--world-dir output/slotworld_airhockey` |
| `checkpoints/airhockey/probes/puck.pth`, `mallet.pth` | probes on its frozen latents | `airhockey.train_probe` (see [Probes](#probes-puck-and-mallets)) |
| `data/airhockey_slots/` | latents, actions and puck labels of every recorded rally (`metadata.json` and one `.npz` per rally) | `airhockey.prepare_slots` |

The slot cache's `metadata.json` records the SHA-256 of the world-model checkpoint that encoded it; `train_ppo` and
`judge` check it against `--world-dir` and stop if the cache was encoded by another model (rebuild it into a new
`--slot-cache`). RL uses its `train` split (400 rallies) for the starts of training rallies and its `val` split
(50 rallies) for evaluation and judging.

## Training a policy (PPO in imagination)

```bash
python -m airhockey.train_ppo --recipe configs/airhockey/ppo_slotworld.yaml --seed 0 --max-steps 32e6 \
    --save-steps 491520 983040 1966080 4030464 7962624 16023552 32047104 --out output/airhockey/ppo_s0
```

One iteration plays 6 decisions of 4 frames in each of 4,096 rallies (98,304 environment steps) and then runs PPO
(5 epochs of 4 minibatches). The saves fall on the iteration boundaries nearest 0.5, 1, 2, 4, 8, 16 and 32M steps
(0.49, 0.98, 1.97, 4.03, 7.96, 16.02 and 32.05M). The run writes `metrics.jsonl` (losses, returns, event counts per
iteration), `eval.jsonl` (100 validation rallies against a still and a random opponent, before and after training)
and `policies/policy_<steps>M.pt`.

The trainer is deterministic for a given seed, GPU type and software stack. On one RTX 5090 it runs at about
145k environment steps per second: 4M steps in 29 s, 32M in 3.7 min of training time (the time column of
`metrics.jsonl`; loading, compilation and evaluation are not counted).

Expected at 32M steps (seed 0): against a still opponent 13 wins, 1 loss in 100 validation rallies; against a random
opponent 42 wins, 1 loss.

## Judging two policies inside SlotWorld

```bash
python -m airhockey.judge --a output/airhockey/ppo_s0/policies/policy_0032.05M.pt \
    --b <other policy .pt> --games 200 --out output/airhockey/judge
```

Each match plays the first rally of 200 fixed validation starts; A plays the left mallet in even games. The
reported margin is A's reward minus B's per game with the unshaped reward (a goal is +-1 to each player, a fault
-1/3, a vanished puck -1 to the player on whose half it was last seen), with a 95% interval from the per-game
outcomes, the share of decided games won by A and the share of undecided games. A policy trained in the simulator
(`airhockey/sim`) plays by reading the probes' estimates of the puck and mallets. The paper's SlotWorld-judge
column "SlotWorld vs. simulator" is this command at the seven matched saves, e.g. at 32M steps:
margin -0.11 +- 0.07 (A 1 goal, B 10 goals, 157 timeouts of 200).

## Planning in real time

`airhockey/planner.py` replaces the policy with a search at every decision: CEM over 64 action sequences of 10
decisions (40 frames), 2 rounds, 8 elites, initial standard deviation 0.3, 4 knots per sequence. The goal is given by the
latents of the recorded goals in the slot cache's `train` split (512 per goal, read when the planner starts), and the
cost is the mean distance to it over the imagined frames, on the 256 most informative latent dimensions. These are the
settings of the real-table games. Play it against a policy inside SlotWorld:

```bash
python -m airhockey.judge --a planner --b output/airhockey/ppo_s0/policies/policy_0032.05M.pt \
    --games 50 --out output/airhockey/judge
```

Expected: margin -0.28 (planner 4 goals, policy 11; the last row of the paper's planner table). 50 games leave a 95%
interval of about +-0.27: with torch 2.10 the same command gave -0.16 (4 goals to 8). `--avoid 1.5` adds the term that
keeps the puck away from the planner's own goal: +0.16 over 200 games (33 goals to 18, 100 games each with `--seed 2027`
and `--seed 2028`). All games are searched in one batch, so 50 games need about 8 to 12 minutes on an RTX 5090.
With `--games 1` the reported search time is that of one table: 57.6 ms in the paper, within the 67 ms of a decision. A
plan starts from the state predicted for the next decision and its first action is played then; on the real table, where
the search ran on a remote GPU, it was played two decisions later.

## Deployment (perception and policy, no robot code)

`airhockey/deploy.py` computes what a policy does on the real table from the overhead camera: rectify the table to
128 x 72, encode it with SlotWorld (ten-frame window), read the puck and mallets with the probes, run the referee's
timers, build the training observation and map the policy's mean action to the next mallet target in table metres.
Replay a recorded rally:

```bash
python -m airhockey.deploy --left output/airhockey/ppo_s0/policies/policy_0032.05M.pt \
    --right <simulator policy .pt> --h5 data/airhockey_real_h5_128 \
    --episode real_g0001_episode_000003 --out targets.npz
```

or a camera video with `--video table.mp4 --quad x0 y0 x1 y1 x2 y2 x3 y3` (the table's top-left, top-right,
bottom-right and bottom-left corners in the video, in pixels; needs `opencv-python-headless`). The video must be
60 fps, the rate the world model, probes and policies were trained on; the script stops otherwise.
The arm controller, its 3.5 m/s^2 acceleration limit and 5 cm back-wall margin are robot-side and not included.

### Safety on real arms

`deploy.py` only computes mallet targets; any robot that follows them must enforce its own limits. If you connect
it to arms:

- keep an emergency stop within reach of the operator for the whole session;
- enforce workspace limits on the robot side (table bounds, back-wall margin, height) and a velocity and
  acceleration limit, independent of the policy's output;
- check the camera calibration (`--quad`) and the targets on a recorded video first, then run the policy in the
  simulator (`airhockey/sim`) before the real table;
- start at a reduced speed with nobody's hands on the table, and raise it only once the behaviour is as expected.

## Simulator twin and simulator judge (`airhockey/sim/`)

A MuJoCo Warp model of the real playing area (0.746 x 0.417 m; `sim/scene.py`) with constants fitted to the
recordings (`python -m airhockey.sim.fit_table --out output/airhockey/sim/table_fit.json`): viscous drag 0.119/s from
free slides, restitution 0.69 at the walls and 0.70 at the mallets, puck speed capped at 0.95 m/s. Extra requirements:
`pip install -r airhockey/sim/requirements.txt` (mujoco 3.17.0, mujoco-warp 3.17.0, warp-lang 1.18.0). The simulator
policy reads the true state (puck and mallet histories and the possession timer); it is trained with the same recipe,
schedule and saves:

```bash
python -m airhockey.sim.train_ppo --recipe configs/airhockey/ppo_sim.yaml --seed 0 --max-steps 32e6 \
    --save-steps 491520 983040 1966080 4030464 7962624 16023552 32047104 --out output/airhockey/ppo_sim
```

32M steps take about 39 s on one RTX 5090. MuJoCo Warp is not bit-reproducible, so a rerun is a new sample of the
same recipe. The simulator judge renders the simulated table with the look of the real camera, so that a SlotWorld
policy reads latents encoded from those frames. Build the look file once (about 140 KB), then judge:

```bash
python -m airhockey.sim.build_look --out checkpoints/airhockey/sim/look.pt
python -m airhockey.sim.judge --a <slotworld policy .pt> --b <simulator policy .pt> --games 200 \
    --look checkpoints/airhockey/sim/look.pt --out output/airhockey/judge
```

## Probes (puck and mallets)

The referee reads the puck and both mallets out of the frozen latents with two small probes (`heads.py`).

1. Encode the rallies and label the puck with the image detector (`puck_detector.py`); split 400/50/50 (seed 42):
   `python -m airhockey.prepare_slots --data-dir data/airhockey_real_h5_128` (`--rank/--world-size` to shard over GPUs).
2. Train: `python -m airhockey.train_probe --probe puck --out output/airhockey/probes/puck` (same with
   `--probe mallet`); 20,000 steps, a few minutes on one GPU. Each run keeps its validation-best probe as `best.pth`;
   copy it under the name the other commands read:
   `cp output/airhockey/probes/puck/best.pth checkpoints/airhockey/probes/puck.pth` and
   `cp output/airhockey/probes/mallet/best.pth checkpoints/airhockey/probes/mallet.pth`
   (or pass `--puck-head` / `--mallet-head`).
3. Evaluate on the test rallies: `python -m airhockey.train_probe --probe puck --eval checkpoints/airhockey/probes/puck.pth`.

Expected: puck 0.24 px mean / 0.49 px p95 from the detector labels (agreement with the detector, not physical
accuracy), presence 100% precision and recall; mallets 0.96 mm mean / 2.2 mm p95 from the measured telemetry.
Requires `h5py` and `scipy`.
