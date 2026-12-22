#!/usr/bin/env python3
"""Plan from one recorded start frame to a recorded goal frame with a SlotWorld planning model.

A single-case, simulator-free version of the paper's planner (the same code as
scripts/eval_planning.py, from scripts/planning_common.py): the model sees the
frames 10 and 5 raw actions before the start and the start, the two past action
blocks and the goal frame `--horizon` raw actions later; CEM (300 candidates, 30
elites, 30 iterations) searches horizon/5 action blocks so that the predicted
slots after the last block match the slots of the goal frame.

The plan is not executed: the script writes the planned raw actions, the latent
cost of every CEM iteration, and a video whose top row is the recorded episode
and whose bottom row is the model's decoded prediction under the plan. Executing
plans in the simulators, and the success rates of the paper, are in
scripts/eval_planning.py (see scripts/PLANNING.md).

    python plan.py --task pusht --checkpoint output/slotworld_plan_pusht \\
        --episode 0 --start 10 --horizon 25 --out output/plan

`--checkpoint` is a run directory with recipe.yaml and last.pth, or one checkpoint file in it (epoch_XXXX.pth). The data are
the prepared planning datasets of scripts/PLANNING.md (data/lewm_pusht,
data/lewm_cube, data/planning_tasks/reacher; $PLANNING_DATA moves them);
`--episode` indexes the held-out episodes of metadata.json.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent/'scripts'))
from planning_common import (ACTION_BLOCK, HISTORY, SlotWorld, cem, dataset, encode_inputs,  # noqa: E402
                             h5py, np, to_raw, torch)


def recorded_case(task, data, meta, episode, start, horizon):
    """Frames at start-10, start-5 and start, the 10 past raw actions and the goal frame of one held-out episode."""
    ep = meta['splits']['valid'][episode]
    if not 10 <= start <= ep['length']-1-horizon:
        raise ValueError(f"--start must lie in [10, {ep['length']-1-horizon}] for episode {episode} "
                         f"(length {ep['length']}, horizon {horizon})")
    offset = ep['offset']+start
    images = {t: data['pixels'][offset+t] for t in HISTORY}
    actions = {t: data['action'][offset+t] for t in range(-10, 0)}
    recorded = data['pixels'][offset:offset+horizon+1:ACTION_BLOCK]
    return images, actions, data['pixels'][offset+horizon], recorded, ep


def to_uint8(frames):
    """(T, 3, H, W) floats in [0, 1] -> (T, H, W, 3) uint8."""
    return (frames.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()*255+.5).astype(np.uint8)


def write_video(top, bottom, path, fps):
    import cv2
    frames = [np.concatenate([a, b], 0) for a, b in zip(top, bottom)]
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in frames:
        out.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    out.release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['pusht', 'cube', 'reacher'])
    p.add_argument('--checkpoint', type=Path, required=True, help='run directory with recipe.yaml and last.pth, or one checkpoint file in it')
    p.add_argument('--episode', type=int, default=0, help='index into the held-out episodes')
    p.add_argument('--start', type=int, default=10, help='start frame within the episode (at least 10)')
    p.add_argument('--horizon', type=int, default=25, help='raw actions to the goal (a multiple of 5)')
    p.add_argument('--seed', type=int, default=0, help='CEM random seed')
    p.add_argument('--out', type=Path, default=Path('output/plan'))
    p.add_argument('--fps', type=int, default=2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if args.horizon <= 0 or args.horizon % ACTION_BLOCK:
        raise ValueError(f'--horizon must be a positive multiple of {ACTION_BLOCK}')

    model = SlotWorld(args.task, args.checkpoint, args.device)
    meta, source = dataset(args.task)
    with h5py.File(source) as data:
        images, actions, goal, recorded, ep = recorded_case(args.task, data, meta, args.episode, args.start, args.horizon)
    bounds = dict(low=[-1.]*meta['raw_action_dim'], high=[1.]*meta['raw_action_dim'])   # of all three environments

    history, past, encoded_goal = encode_inputs(model, images, actions, goal)
    generator = torch.Generator(args.device).manual_seed(args.seed)
    plan, costs = cem(model, history, past, encoded_goal, generator, args.horizon//ACTION_BLOCK, bounds)
    raw = to_raw(plan, model, args.horizon)

    with torch.inference_mode():
        predicted = model.rollout(history, past, plan[None])                 # (1, steps, N, D)
        slots = torch.cat([history[:, -1:], predicted], 1)                  # start, then every block
        decoded, _, _ = model.model._decode(slots)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out/'actions.npy', raw)
    (args.out/'plan.json').write_text(json.dumps(dict(
        task=args.task, checkpoint=str(args.checkpoint), episode_id=ep['episode_id'], start=args.start,
        horizon=args.horizon, seed=args.seed, cem_costs=costs, final_cost=costs[-1]), indent=2))
    import torch.nn.functional as F
    size = recorded.shape[1:3]
    pred = to_uint8(F.interpolate(decoded[0].float(), size=size, mode='bilinear', align_corners=False))
    write_video(recorded, pred, args.out/'plan.mp4', args.fps)
    print(f'CEM cost {costs[0]:.3e} -> {costs[-1]:.3e}; wrote {args.out}/actions.npy, plan.json, plan.mp4 '
          f'(top: recorded episode {ep["episode_id"]} every {ACTION_BLOCK} actions, bottom: prediction)')


if __name__ == '__main__':
    main()
