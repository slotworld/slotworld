"""Build the 150 frozen planning cases of a task (3 groups of 50; the same cases for every model).

PushT and Cube: 150 held-out episodes longer than 110 steps, a uniform start in
[10, length-100), and the recorded frame `horizon` raw actions later as goal.
Reacher: 150 fixed held-out start states and, per case, an independent random
fingertip target (dm_control's target distribution) with the goal image
rendered at one of the two arm poses that reach it.

No case is selected or replaced based on a model or control outcome. Each case
is checked by resetting the simulator; for PushT and Cube, replaying the
recorded actions must reach the goal.

    python scripts/planning_cases.py --task pusht --out data/planning_cases/pusht/cases.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from planning_common import (dataset, h5py, np, reacher_goal_image, reacher_score, reacher_target, save,
                             start_env, state, recorded_goal_success)

# (episode id, start step) of the Reacher cases, in case order.
REACHER_STARTS = [
    (3402, 73), (108, 132), (8139, 111), (888, 32), (1850, 149), (3358, 148), (8231, 129), (208, 128), (5241, 104),
    (16, 149), (8932, 51), (1736, 112), (8529, 61), (6667, 80), (1441, 107), (5481, 127), (6722, 10), (9728, 73),
    (896, 143), (1910, 114), (3772, 127), (7767, 119), (6270, 137), (1401, 125), (4567, 49), (869, 47), (9143, 11),
    (5197, 132), (9365, 52), (819, 77), (8719, 118), (1739, 113), (6483, 121), (4552, 21), (6041, 127), (2278, 106),
    (4191, 32), (4569, 21), (719, 82), (715, 28), (2422, 101), (286, 84), (5772, 95), (8086, 107), (4141, 30),
    (3548, 22), (1838, 19), (541, 102), (2547, 54), (1436, 25), (9034, 117), (2949, 47), (9350, 138), (8246, 107),
    (2048, 61), (290, 83), (2482, 44), (1260, 139), (3934, 20), (1670, 140), (1918, 26), (74, 10), (7731, 79),
    (3812, 32), (2481, 52), (8560, 12), (8971, 31), (6302, 21), (740, 40), (6326, 37), (3695, 115), (6805, 71),
    (3607, 65), (1136, 134), (7042, 74), (2161, 28), (3297, 95), (7632, 116), (34, 132), (3317, 50), (3765, 142),
    (4692, 81), (7872, 89), (4521, 128), (3960, 80), (1538, 67), (8502, 134), (2008, 14), (4213, 31), (9649, 22),
    (7637, 13), (1808, 108), (591, 113), (5715, 125), (8300, 76), (3586, 16), (2358, 40), (2654, 48), (4218, 91),
    (7988, 21), (2959, 140), (8616, 37), (9950, 34), (7526, 65), (3399, 87), (9488, 60), (9292, 99), (3963, 52),
    (4815, 54), (9929, 67), (6359, 132), (1947, 33), (3579, 32), (434, 10), (3809, 51), (243, 110), (6515, 41),
    (1397, 97), (8568, 61), (6748, 93), (7515, 27), (7973, 33), (8935, 79), (3004, 99), (5037, 145), (3355, 51),
    (5339, 39), (4384, 79), (7397, 46), (8350, 47), (441, 117), (5369, 140), (2954, 50), (6650, 127), (8223, 23),
    (348, 34), (6191, 77), (5071, 80), (3701, 87), (7248, 23), (3359, 25), (5480, 96), (4577, 18), (354, 148),
    (6522, 37), (5299, 54), (3362, 80), (8355, 44), (7233, 94), (5746, 115)]


def set_goal(task, env, data, goal_offset):
    """Move the Cube target to the recorded goal (does not change the physical state)."""
    if task == 'cube':
        before = state(task, env).copy()
        env.set_target_pos(0, data['privileged_block_0_pos'][goal_offset], data['privileged_block_0_quat'][goal_offset])
        np.testing.assert_array_equal(state(task, env), before)


def recorded_goal_cases(task, horizons):
    meta, source = dataset(task)
    eligible = [e for e in meta['splits']['valid'] if e['length'] > 110]
    random.Random(10102601).shuffle(eligible)
    assert len(eligible) >= 150
    rows = []
    for i, ep in enumerate(eligible[:150]):
        shard, index = divmod(i, 50)
        seed = 10102701+shard
        begin = random.Random(seed+index*10007).randrange(10, ep['length']-100)
        rows.append(dict(episode_id=ep['episode_id'], raw_start=begin, offset=ep['offset']+begin,
                         episode_end=ep['offset']+ep['length'], shard=shard, local_index=index,
                         reset_seed=seed+index, planner_seed=seed+index*10007))
    bounds = None
    with h5py.File(source) as data:
        for i, case in enumerate(rows):
            assert case['offset']+100 < case['episode_end']
            env, _, _ = start_env(task, data, case, 100, case['reset_seed'], render=False)
            try:
                current = dict(low=env.action_space.low.tolist(), high=env.action_space.high.tolist())
                assert bounds is None or bounds == current
                bounds = current
                case['initial_state'] = state(task, env).tolist()
                case['controls'] = {}
                for h in horizons:
                    goal = case['offset']+h
                    set_goal(task, env, data, goal)
                    case['controls'][str(h)] = dict(
                        goal_offset=goal, goal_image_sha256=hashlib.sha256(data['pixels'][goal].tobytes()).hexdigest(),
                        initial_success=recorded_goal_success(task, env, data, goal))
                # Replaying the recorded actions must reach every goal.
                for step, action in enumerate(data['action'][case['offset']:case['offset']+max(horizons)], 1):
                    env.step(action)
                    if step in horizons:
                        goal = case['offset']+step
                        set_goal(task, env, data, goal)
                        assert recorded_goal_success(task, env, data, goal), f'Recorded replay misses goal: {task} {i} {step}'
                        case['controls'][str(step)]['oracle_terminal_success'] = True
            finally:
                env.close()
            if (i+1) % 25 == 0:
                print(json.dumps(dict(task=task, checked=i+1)), flush=True)
    assert len({c['episode_id'] for c in rows}) == 150
    return rows, bounds, None


def reacher_cases():
    meta, source = dataset('reacher')
    valid = {e['episode_id']: e for e in meta['splits']['valid']}
    rows, images, bounds = [], [], None
    with h5py.File(source) as data:
        for i, (episode, begin) in enumerate(REACHER_STARTS):
            shard, index = divmod(i, 50)
            seed = 9287100+i
            xy, qpos = reacher_target(random.Random(seed))
            case = dict(episode_id=episode, raw_start=begin, offset=valid[episode]['offset']+begin,
                        reset_seed=9286101+shard+index,
                        target_xy=xy, goal_qpos=qpos, success_radius=.025,
                        shard=shard, local_index=index, planner_seed=seed)
            image = reacher_goal_image(case)
            case['goal_image_sha256'] = hashlib.sha256(image.tobytes()).hexdigest()
            env, _, _ = start_env('reacher', data, case, 50, case['reset_seed'], render=False)
            try:
                current = dict(low=env.action_space.low.tolist(), high=env.action_space.high.tolist())
                assert bounds is None or bounds == current
                bounds = current
                case['initial_state'] = state('reacher', env).tolist()
                case['initial_score'] = reacher_score(env, case)
            finally:
                env.close()
            rows.append(case)
            images.append(image)
    assert len({r['episode_id'] for r in rows}) == 150
    return rows, bounds, np.stack(images)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['pusht', 'cube', 'reacher'])
    p.add_argument('--out', type=Path, required=True, help='cases.json (Reacher also writes goals.npz next to it)')
    p.add_argument('--horizons', type=int, nargs='+', default=[25], help='Goal distances in raw actions')
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; cases are frozen once')
    if args.task == 'reacher':
        rows, bounds, goals = reacher_cases()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out.parent/'goals.npz', pixels=goals)
    else:
        rows, bounds, _ = recorded_goal_cases(args.task, sorted(args.horizons))
    save(args.out, dict(task=args.task, cases=rows, bounds=bounds,
                        **({'goal_images': 'goals.npz'} if args.task == 'reacher' else {})))


if __name__ == '__main__':
    main()
