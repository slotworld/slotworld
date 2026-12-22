"""Goal-conditioned planning on PushT, Cube and Reacher: one search, executed open loop.

For each frozen case, the model observes three frames (10 and 5 raw actions
before the start, and the start) and the goal image; CEM (300 samples, 30
elites, 30 iterations) searches horizon/5 action blocks jointly, and the mean of
the final elites is executed in full without replanning. A case is solved if the
success test holds after the last action. One JSON row is written per case.

Controls: --model random draws uniform actions within the action bounds,
--model zero executes zero actions.

    python scripts/eval_planning.py --task pusht --model slotworld --checkpoint CKPT_DIR \
        --cases data/planning_cases/pusht/cases.json --out output/planning
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

from planning_common import (cem, encode_inputs, h5py, load_model, np, reacher_score, save, start, state,
                             success, to_raw, torch, dataset)


def goal_image(task, data, case, horizon, goals):
    return goals[case['shard']*50+case['local_index']] if task == 'reacher' else data['pixels'][case['offset']+horizon]


def control_actions(task, kind, case, horizon, bounds):
    low, high = np.asarray(bounds['low']), np.asarray(bounds['high'])
    if kind == 'zero':
        return np.zeros((horizon, len(low)))
    if task == 'reacher':
        rng = np.random.default_rng(case['planner_seed']+1000000007)
        return rng.uniform(low, high, (50, len(low)))[:horizon]
    rng = np.random.default_rng(case['planner_seed']+424242)
    return np.stack([rng.uniform(low, high) for _ in range(horizon)])


def execute(task, data, case, horizon, goal, raw):
    """Reset again (rendering the history frames, as for planning), execute all raw actions, score after each."""
    env, _, _ = start(task, data, case, horizon)
    try:
        assert raw.shape[0] == horizon and np.isfinite(raw).all()
        assert (raw >= env.action_space.low-1e-5).all() and (raw <= env.action_space.high+1e-5).all()
        successes = [success(task, env, data, case, horizon)]
        for action in raw:
            env.step(action)
            successes.append(success(task, env, data, case, horizon))
        row = dict(episode_id=case['episode_id'], offset=case['offset'], shard=case['shard'],
                   index=case['local_index'], reset_seed=case['reset_seed'], planner_seed=case['planner_seed'],
                   raw_budget=horizon, goal_offset=None if task == 'reacher' else case['offset']+horizon,
                   goal_image_sha256=hashlib.sha256(goal.tobytes()).hexdigest(), actions=raw.tolist(),
                   successes=successes, initial_success=successes[0], terminal_success=successes[-1],
                   anytime_success=any(successes), final_state=state(task, env).tolist())
        if task == 'reacher':
            row.update(target_xy=case['target_xy'], terminal_distance=reacher_score(env, case)['distance'])
        return row
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['pusht', 'cube', 'reacher'])
    p.add_argument('--model', required=True, choices=['slotworld', 'lewm', 'dinowm', 'random', 'zero'])
    p.add_argument('--checkpoint', type=Path,
                   help='SlotWorld: run directory with recipe.yaml and last.pth, or one checkpoint file in it; DINO-WM: checkpoint file')
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--horizon', type=int, default=25, help='Raw actions to the goal (a multiple of 5)')
    p.add_argument('--shards', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--indices', type=int, nargs='+', help='Only these cases within each shard')
    args = p.parse_args()
    assert args.horizon % 5 == 0
    manifest = json.loads(args.cases.read_text())
    task = manifest['task']
    assert task == args.task
    goals = None
    if task == 'reacher':
        goals = np.load(args.cases.parent/manifest['goal_images'])['pixels']
    planner = args.model not in ('random', 'zero')
    model = load_model(task, args.model, args.checkpoint) if planner else None
    out = args.out/task/args.model/f'h{args.horizon:03d}'
    if planner:
        previous = out/'model.json'
        if previous.exists() and json.loads(previous.read_text()).get('sha256') != model.provenance['sha256']:
            raise SystemExit(f'{out} holds results of another checkpoint; pass a different --out')
        save(out/'model.json', model.provenance)
    cases = [c for c in manifest['cases'] if c['shard'] in args.shards
             and (args.indices is None or c['local_index'] in args.indices)]
    _, source = dataset(task)
    with h5py.File(source) as data:
        for case in cases:
            target = out/f"s{case['shard']}_i{case['local_index']:02d}.json"
            if target.exists():
                continue
            goal = goal_image(task, data, case, args.horizon, goals)
            costs, seconds = [], 0.
            if planner:
                torch.cuda.synchronize()
                began = time.perf_counter()
                env, images, actions = start(task, data, case, args.horizon)
                env.close()
                history, past, encoded_goal = encode_inputs(model, images, actions, goal)
                generator = torch.Generator('cuda').manual_seed(case['planner_seed'])
                plan, costs = cem(model, history, past, encoded_goal, generator, args.horizon//5, manifest['bounds'])
                raw = to_raw(plan, model, args.horizon)
                torch.cuda.synchronize()
                seconds = time.perf_counter()-began
            else:
                raw = control_actions(task, args.model, case, args.horizon, manifest['bounds'])
            row = execute(task, data, case, args.horizon, goal, raw)
            row.update(model=args.model, planner='cem' if planner else args.model, costs=costs, planning_seconds=seconds)
            save(target, row)
            print(json.dumps(dict(task=task, model=args.model, shard=case['shard'], index=case['local_index'],
                                  success=row['terminal_success'])), flush=True)


if __name__ == '__main__':
    main()
