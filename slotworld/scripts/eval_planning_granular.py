"""Granular manipulation: push particles into a square goal with closed-loop CEM (Granular table).

Uses the Granular task, simulator (PyFleX) and CEM planner of DINO-WM
(github.com/gaoyuezhou/dino_wm). Ten start states are sampled with the episode
sampler of DINO-WM from the episodes held out by both our 900/100 split and the
split of DINO-WM; each goal is a square from the task's goal generator. A model
plans 5 pushes (300 samples, 30 elites, 30 iterations; cost: latent MSE between
the last prediction and the goal image), the pushes are executed, the new
frames are observed, and the search repeats, for 50 pushes. Reported: the
symmetric Chamfer distance between the particles and the goal after every 5
pushes. --model random executes pushes drawn from the action statistics.

    python scripts/eval_planning_granular.py prepare --out data/planning_cases/granular
    python scripts/eval_planning_granular.py evaluate --cases data/planning_cases/granular/cases.json \
        --model slotworld --checkpoint CKPT_DIR --out output/planning_granular
    python scripts/eval_planning_granular.py summary output/planning_granular
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import types

from planning_common import DEPS, data_root, digest, load_model, save, h5py, np, torch

UPSTREAM = DEPS/'dino_wm'
PUSHES, BLOCK = 50, 5


class Simulator:
    """DINO-WM's Granular FleX environment, reset to released dataset states."""

    def __init__(self):
        for path in (DEPS/'flex_build', UPSTREAM):
            sys.path.append(str(path))
        os.environ['PYFLEXROOT'] = str(DEPS/'AdaptiGraph/PyFleX')
        import pyflex
        import importlib
        # Import only the deformable environment package of DINO-WM.
        package = types.ModuleType('dino_wm_deformable')
        package.__path__ = [str(UPSTREAM/'env/deformable_env')]
        sys.modules.setdefault(package.__name__, package)
        factory = importlib.import_module('dino_wm_deformable.FlexEnvWrapper').FlexEnvWrapper
        self.flex = pyflex
        self.root = data_root('granular')
        np.random.seed(0)
        self.env = factory('granular')
        self.env.reset(save_data=False)
        self.states = torch.load(self.root/'raw/deformable/granular/states.pth',
                                 weights_only=True, map_location='cpu', mmap=True)
        self.meta = json.loads((self.root/'metadata.json').read_text())
        self.data = h5py.File(self.root/self.meta['hdf5_path'])

    @staticmethod
    def cd(x, y):
        from scipy.spatial import cKDTree
        assert np.isfinite(x).all() and np.isfinite(y).all(), 'Nonfinite particles'
        return float(cKDTree(y[:, :3]).query(x[:, :3])[0].mean()+cKDTree(x[:, :3]).query(y[:, :3])[0].mean())

    def rebuild_scene(self):
        # Restoring particle positions alone would keep rigid-cluster transforms
        # and other solver buffers of the previous rollout; rebuild the scene.
        env = self.env
        env.scene.set_scene(env.obj, env.obj_params)
        env.add_table()
        env.add_robot()
        env.imgs_list, env.particle_pos_list, env.eef_states_list, env.count = [], [], [], 0
        env.reset(save_data=False)

    def reset(self, case, seed):
        self.rebuild_scene()
        self.env.seed(seed)
        self.env.reset_robot()
        particles = self.states[case['episode_id'], case['raw_start']].numpy().reshape(-1, 4)
        assert self.env.get_states().shape == particles.shape
        self.env.set_states(particles)
        self.flex.set_velocities(np.zeros((len(particles), 3), dtype=np.float32))
        frame = self.env.get_one_view_img()[..., :3][..., ::-1].copy().astype(np.uint8)
        return frame, self.env.get_states().copy()

    def reset_goal(self, goal, seed):
        self.rebuild_scene()
        obs, _ = self.env.prepare(seed, goal)
        return obs['visual'].astype(np.uint8), self.env.get_states().copy()

    def execute(self, pushes):
        obs, _, _, info = self.env.step_multiple(np.asarray(pushes, dtype=np.float32))
        return obs['visual'].astype(np.uint8), info['state'][-1]

    def close(self):
        # Only the dataset is closed: the FleX destructor can hang after long
        # runs, and the native resources are released when the process exits.
        self.data.close()


def upstream_cem():
    """DINO-WM's CEMPlanner, loaded with its one helper import redirected (avoids clashes with other `utils`)."""
    name = 'dino_wm_planning'
    if name+'.cem' in sys.modules:
        return sys.modules[name+'.cem'].CEMPlanner
    package = types.ModuleType(name)
    package.__path__ = [str(UPSTREAM/'planning')]
    sys.modules[name] = package
    helper = types.ModuleType(name+'.upstream_utils')
    helper.torch = torch
    tree = ast.parse((UPSTREAM/'utils.py').read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'move_to_device']
    exec(compile(tree, str(UPSTREAM/'utils.py'), 'exec'), helper.__dict__)
    sys.modules[helper.__name__] = helper
    tree = ast.parse((UPSTREAM/'planning/cem.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == 'utils':
            node.module, node.level = 'upstream_utils', 1
    module = types.ModuleType(name+'.cem')
    module.__package__ = name
    sys.modules[module.__name__] = module
    exec(compile(tree, str(UPSTREAM/'planning/cem.py'), 'exec'), module.__dict__)
    return module.CEMPlanner


def make_planner(model, stats):
    """DINO-WM's CEM (horizon 5) around a world model; actions are normalized with the task's action statistics."""

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # The planner takes its device from the parameters of this module.
            self.net = model.dynamics if model.kind == 'dinowm' else model.model

        def encode_obs(self, obs):
            return {'visual': obs['visual']}

        def rollout(self, obs_0, act):
            physical = act*act.new_tensor(stats['std'])+act.new_tensor(stats['mean'])
            normalized = (physical-act.new_tensor(model.mean))/act.new_tensor(model.std)
            return {'visual': model.rollout(obs_0['visual'], obs_0['past'], normalized)}, None

    class Identity:
        def transform_obs(self, obs):
            return dict(obs)

    class Losses:
        def __init__(self):
            self.losses = []

        def log(self, row):
            self.losses.extend(float(v) for k, v in row.items() if k.endswith('/loss'))

    def objective(predicted, target):
        cost = (predicted['visual'][:, -1:]-target['visual']).square().flatten(1).mean(1)
        assert torch.isfinite(cost).all(), 'Nonfinite CEM costs'
        return cost

    trace = Losses()
    planner = upstream_cem()(horizon=5, topk=30, num_samples=300, var_scale=1., opt_steps=30, eval_every=1,
                             wm=Adapter(), action_dim=4, objective_fn=objective, preprocessor=Identity(),
                             evaluator=None, wandb_run=trace, log_filename=None)
    return planner, trace


def context(model, images, pushes):
    """Latents of the last (up to) three frames and the pushes between them."""
    frames = images[-3:]
    count = len(frames)-1
    past = np.asarray(pushes[-count:] if count else [], dtype=np.float32).reshape(count, 4)
    past = torch.from_numpy(((past-model.mean)/model.std).astype(np.float32))[None].to(model.device)
    return {'visual': model.encode(frames), 'past': past}


def start_history(sim, case, image):
    # At the start of an episode fewer than three frames exist; use what is there.
    n = min(2, case['raw_start'])
    images = list(sim.data['pixels'][case['offset']-n:case['offset']])+[image]
    pushes = list(sim.data['action'][case['offset']-n:case['offset']])
    return images, pushes


def prepare(args):
    out = args.out
    if (out/'cases.json').exists():
        raise SystemExit('Cases exist; they are frozen once')
    sim = Simulator()
    try:
        meta = sim.meta
        n = sum(len(v) for v in meta['splits'].values())
        upstream_valid = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()[int(.9*n):]
        valid = {ep['episode_id']: ep for ep in meta['splits']['valid']}
        shared = [ep for ep in upstream_valid if ep in valid]
        rng = random.Random(args.seed)
        cases = []
        for i in range(args.count):
            ep = valid[shared[rng.randint(0, len(shared)-1)]]
            begin = rng.randint(0, ep['length']-2)
            cases.append(dict(index=i, episode_id=ep['episode_id'], raw_start=begin, offset=ep['offset']+begin,
                              seed=args.seed*i+1))
        # Action statistics of the released dataset (with the sample correction of torch.std).
        actions = torch.load(sim.root/'raw/deformable/granular/actions.pth', weights_only=True,
                             map_location='cpu').float().reshape(-1, 4)
        stats = dict(mean=actions.mean(0).tolist(), std=(actions.std(0)+1e-6).tolist())
        for case in cases:
            sim.rebuild_scene()
            _, goal = sim.env.sample_random_init_goal_states(case['seed'])
            goal = goal.numpy().copy()
            goal_image, _ = sim.reset_goal(goal, case['seed'])
            initial_image, initial = sim.reset(case, case['seed'])
            mse = float(np.mean((initial_image.astype(float)/255-sim.data['pixels'][case['offset']].astype(float)/255)**2))
            assert np.isfinite(goal).all() and mse <= .01 and np.ptp(goal[:, 0]) > 0 and np.ptp(goal[:, 2]) > 0
            artifact = out/'cases'/f"case_{case['index']:03d}.npz"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(artifact, goal=goal, goal_image=goal_image, initial=initial, initial_image=initial_image)
            case.update(initial_chamfer=sim.cd(initial, goal), artifact=str(artifact.relative_to(out)),
                        sha256=digest(artifact))
            print('case', case['index'], case['episode_id'], case['initial_chamfer'], flush=True)
        save(out/'cases.json', dict(seed=args.seed, execution_budget=PUSHES, horizon=BLOCK,
                                    common_validation_episodes=shared, cases=cases, action_stats=stats))
    finally:
        sim.close()


def evaluate(args):
    manifest = json.loads(args.cases.read_text())
    folder = args.cases.parent
    target = args.out/args.model
    stats = manifest['action_stats']
    mean, std = [np.asarray(stats[k], np.float32) for k in ('mean', 'std')]
    sim = Simulator()
    try:
        model = load_model('granular', args.model, args.checkpoint) if args.model != 'random' else None
        planner, trace = make_planner(model, stats) if model else (None, None)
        for case in manifest['cases']:
            if args.indices is not None and case['index'] not in args.indices:
                continue
            path = target/f"case_{case['index']:03d}.json"
            if path.exists():
                continue
            with np.load(folder/case['artifact']) as frozen:
                goal, goal_image = frozen['goal'], frozen['goal_image']
                image, initial = sim.reset(case, case['seed'])
                np.testing.assert_allclose(initial, frozen['initial'], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(image, frozen['initial_image'])
            history, past = start_history(sim, case, image)
            row = dict(case_index=case['index'], episode_id=case['episode_id'], raw_start=case['raw_start'],
                       initial_chamfer=sim.cd(initial, goal), blocks=[])
            torch.manual_seed(case['seed'])
            random_pushes = torch.Generator('cpu').manual_seed(case['seed']+1000000007)
            for pushed in range(0, args.pushes, BLOCK):
                began = time.perf_counter()
                if model:
                    with torch.inference_mode():
                        normalized, _ = planner.plan(context(model, history, past), {'visual': model.encode([goal_image])})
                    torch.cuda.synchronize()
                    pushes = normalized[0].cpu().numpy()*std+mean
                    costs = trace.losses[-30:]
                else:
                    pushes = torch.randn(BLOCK, 4, generator=random_pushes).numpy()*std+mean
                    costs = []
                seconds = time.perf_counter()-began
                assert np.isfinite(pushes).all()
                images, final = sim.execute(pushes)
                history.extend(images)
                past.extend(pushes)
                row['blocks'].append(dict(pushes=pushed+BLOCK, chamfer=sim.cd(final, goal),
                                          planning_seconds=seconds if model else 0., actions=pushes.tolist(),
                                          latent_cost_last=costs[-1] if costs else None))
                print(args.model, case['index'], pushed+BLOCK, row['blocks'][-1]['chamfer'], flush=True)
            save(path, row)
    finally:
        sim.close()


def summary(args):
    results = {}
    for folder in sorted(p for p in args.results.iterdir() if p.is_dir()):
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob('case_*.json'))]
        rows = [r for r in rows if isinstance(r, dict) and 'blocks' in r]
        if not rows:
            continue
        final = [r['blocks'][-1]['chamfer'] for r in rows]
        initial = [r['initial_chamfer'] for r in rows]
        results[folder.name] = dict(cases=len(rows), pushes=rows[0]['blocks'][-1]['pushes'],
                                    final_chamfer=statistics.mean(final),
                                    standard_error=statistics.stdev(final)/math.sqrt(len(final)),
                                    initial_chamfer=statistics.mean(initial),
                                    by_case={r['case_index']: r['blocks'][-1]['chamfer'] for r in rows})
        r = results[folder.name]
        print(f"{folder.name:10s} {r['final_chamfer']:.3f} +- {r['standard_error']:.3f} after {r['pushes']} pushes "
              f"({r['cases']} cases; initial {r['initial_chamfer']:.3f})")
    if {'slotworld', 'dinowm'} <= results.keys():
        a, b = results['slotworld']['by_case'], results['dinowm']['by_case']
        diff = [b[k]-a[k] for k in a if k in b]
        print(f'DINO-WM minus SlotWorld: {statistics.mean(diff):.3f} +- {statistics.stdev(diff)/math.sqrt(len(diff)):.3f}; '
              f'SlotWorld closer in {sum(d > 0 for d in diff)} of {len(diff)} cases')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='phase', required=True)
    q = sub.add_parser('prepare')
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--seed', type=int, default=99)
    q.add_argument('--count', type=int, default=10)
    q = sub.add_parser('evaluate')
    q.add_argument('--cases', type=Path, required=True)
    q.add_argument('--model', required=True, choices=['slotworld', 'dinowm', 'random'])
    q.add_argument('--checkpoint', type=Path)
    q.add_argument('--out', type=Path, required=True)
    q.add_argument('--pushes', type=int, default=PUSHES)
    q.add_argument('--indices', type=int, nargs='+', help='Only these cases')
    q = sub.add_parser('summary')
    q.add_argument('results', type=Path)
    args = p.parse_args()
    globals()[args.phase](args)


if __name__ == '__main__':
    main()
