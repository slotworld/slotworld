"""Shared parts of the goal-conditioned planning evaluation (PushT, Cube, Reacher).

Paths, simulator resets and success tests, the three world models behind one
interface (encode images, roll out latents from actions), and the CEM planner.
Only images and past actions enter a model; simulator state is used for resets
and scoring only.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path(os.environ.get('PLANNING_DEPS', ROOT/'external')).resolve()
DATA = Path(os.environ.get('PLANNING_DATA', ROOT/'data')).resolve()
DATA_DIRS = dict(pusht='lewm_pusht', cube='lewm_cube',
                 reacher='planning_tasks/reacher', granular='planning_tasks/granular')

for _path in (ROOT, DEPS/'stable-worldmodel', DEPS/'le-wm'):
    if str(_path) in sys.path:
        sys.path.remove(str(_path))
    sys.path.insert(0, str(_path))
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('MUJOCO_GL', 'egl')

import h5py  # noqa: E402
import hdf5plugin  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ACTION_BLOCK = 5            # raw actions per model step
HISTORY = (-10, -5, 0)      # observed frames, in raw actions relative to the start
CEM = dict(samples=300, elites=30, iterations=30)


def data_root(task):
    return (DATA/DATA_DIRS[task]).resolve()


def dataset(task):
    root = data_root(task)
    meta = json.loads((root/'metadata.json').read_text())
    return meta, root/meta['hdf5_path']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


# ---------------------------------------------------------------------------
# Simulators (stable-worldmodel environments)
# ---------------------------------------------------------------------------

def make_env(task, data, offset, goal_offset, seed):
    if task == 'pusht':
        from stable_worldmodel.envs.pusht.env import PushT
        env = PushT(resolution=224, with_target=True, relative=True)
        env.reset(seed=seed, options={'state': data['state'][offset], 'goal_state': data['state'][goal_offset]})
        # The upstream reset steps the physics once at the goal and once at the
        # start. Rebuild the space so that neither step changes the start state.
        env._setup()
        recorded = data['state'][offset]
        env.agent.position = recorded[:2].tolist()
        env.agent.velocity = recorded[-2:].tolist()
        env.block.angle = float(recorded[4])
        env.block.position = recorded[2:4].tolist()
    elif task == 'cube':
        from stable_worldmodel.envs.ogbench.cube_env import CubeEnv
        env = CubeEnv(env_type='single', ob_type='states', multiview=False, width=224, height=224,
                      visualize_info=False, terminate_at_goal=False)
        env.reset(seed=seed)
        env.set_state(data['qpos'][offset], data['qvel'][offset])
        env.set_target_pos(0, data['privileged_block_0_pos'][goal_offset], data['privileged_block_0_quat'][goal_offset])
        env.post_step()
    elif task == 'reacher':
        from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
        env = ReacherDMControlWrapper(task='qpos_match', seed=seed)
        env.reset(seed=seed)
        env.set_state(data['qpos'][offset], data['qvel'][offset])
        # No target is given to dm_control's termination hook, so replaying the
        # recorded prefix can never reset the episode.
        assert env.env.task.target_qpos is None
    else:
        raise ValueError(task)
    return env


def state(task, env):
    if task == 'pusht':
        return env._get_obs().copy()
    if task == 'cube':
        return np.concatenate([env._data.qpos, env._data.qvel])
    return np.concatenate([env.env.physics.data.qpos, env.env.physics.data.qvel])


def recorded_goal_success(task, env, data, goal_offset):
    """Upstream success test against the recorded goal frame (PushT, Cube)."""
    if task == 'pusht':
        return bool(env.eval_state(data['state'][goal_offset], env._get_obs())[0])
    return bool(all(env._compute_successes()))


def reacher_score(env, case):
    """Fingertip within the native target radius plus finger radius of the target point."""
    physics = env.env.physics
    distance = float(np.linalg.norm(physics.named.data.geom_xpos['finger', :2]-case['target_xy']))
    return dict(distance=distance, success=distance <= case['success_radius'])


def success(task, env, data, case, horizon):
    if task == 'reacher':
        return reacher_score(env, case)['success']
    return recorded_goal_success(task, env, data, case['offset']+horizon)


def start_env(task, data, case, horizon, seed, render=True):
    """Reset to the start of a case; return the env, the frames at -10..0 and the past actions.

    PushT restarts its episode and replays the full recorded prefix (the saved
    state omits block velocity); Cube and Reacher restore the state 10 actions
    before the start and replay those 10 actions. render=False skips the frames.
    """
    offset = case['offset']
    goal_offset = offset+horizon
    begin = offset-case['raw_start'] if task == 'pusht' else offset-10
    if task == 'pusht':
        assert int(data['step_idx'][begin]) == 0
        assert int(data['episode_idx'][begin]) == int(data['episode_idx'][offset])
    env = make_env(task, data, begin, goal_offset, seed)
    for action in data['action'][begin:offset-10]:
        env.step(action)
    images = {-10: env.render()} if render else {}
    actions = {}
    for t in range(-10, 0):
        action = data['action'][offset+t]
        env.step(action)
        actions[t] = action
        if render:
            images[t+1] = env.render()
    return env, images, actions


def initial_success(task, case, horizon):
    if task == 'reacher':
        return case['initial_score']['success']
    return case['controls'][str(horizon)]['initial_success']


def start(task, data, case, horizon, render=True):
    """start_env plus checks that the reset reproduces the frozen case."""
    env, images, actions = start_env(task, data, case, horizon, case['reset_seed'], render)
    np.testing.assert_allclose(state(task, env), case['initial_state'], atol=1e-6, rtol=0)
    assert success(task, env, data, case, horizon) == initial_success(task, case, horizon)
    return env, images, actions


# Reacher goals: an independent random fingertip position per case.

def reacher_target(rng):
    """dm_control's target distribution and one of the two arm poses that reach it."""
    angle, radius = rng.uniform(0, 2*math.pi), rng.uniform(.05, .20)
    x, y = radius*math.sin(angle), radius*math.cos(angle)
    wrist = math.acos((radius**2-2*.12**2)/(2*.12**2))
    wrist *= -1 if rng.random() < .5 else 1
    shoulder = math.atan2(y, x)-math.atan2(.12*math.sin(wrist), .12+.12*math.cos(wrist))
    shoulder = (shoulder+math.pi) % (2*math.pi)-math.pi
    return [x, y], [shoulder, wrist]


def reacher_goal_image(case):
    """Render the arm at the goal pose. The target marker stays hidden, as in training."""
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper
    env = ReacherDMControlWrapper(task='qpos_match', seed=case['reset_seed'])
    try:
        env.reset(seed=case['reset_seed'])
        env.set_state(np.asarray(case['goal_qpos']), np.zeros(2))
        physics = env.env.physics
        np.testing.assert_allclose(physics.named.data.geom_xpos['finger', :2], case['target_xy'], atol=1e-10, rtol=0)
        assert abs(case['goal_qpos'][1]) <= float(physics.model.jnt_range[1, 1])
        radius = float(physics.named.model.geom_size[['target', 'finger'], 0].sum())
        assert abs(radius-case['success_radius']) < 1e-10
        before = env.render()
        physics.named.model.geom_pos['target', :2] = case['target_xy']
        physics.forward()
        image = env.render()
        np.testing.assert_array_equal(image, before)
        assert reacher_score(env, case)['success']
        return image
    finally:
        env.close()


# ---------------------------------------------------------------------------
# World models
# ---------------------------------------------------------------------------

class WorldModel:
    """encode(frames) -> latents of shape (1, T, ...); rollout(history, past, future) -> predicted latents.

    Actions are blocks of ACTION_BLOCK raw actions, normalized with (mean, std).
    """
    kind = None
    context = 3

    def rollout(self, history, past, future):
        past = past.to(device=history.device, dtype=history.dtype)
        future = future.to(device=history.device, dtype=history.dtype)
        return self._rollout(history, past, future)

    def _autoregressive(self, history, past, future):
        actions = torch.cat([past, future], 1)
        z = history
        for i in range(future.shape[1]):
            # The last observed latent pairs with the first candidate action block.
            end = history.shape[1]+i
            lo = max(0, end-self.context)
            z = torch.cat([z, self.predict(z[:, lo:end], actions[:, lo:end])[:, -1:]], 1)
        return z[:, history.shape[1]:]


def slotworld_files(run):
    """(run directory, weights file) for a run directory or for one checkpoint file inside it."""
    run = Path(run)
    return (run.parent, run) if run.is_file() else (run, run/'last.pth')


def build_slotworld(run, device='cuda'):
    """SlotWorld from a run directory holding recipe.yaml and last.pth, or from one checkpoint file of that
    directory (e.g. epoch_0620.pth), which is loaded with the directory's recipe.yaml."""
    from main import build_model
    run, weights_file = slotworld_files(run)
    recipe = yaml.safe_load((run/'recipe.yaml').read_text())
    checkpoint = torch.load(weights_file, map_location='cpu', weights_only=False)
    weights = {k.removeprefix('module.').removeprefix('model.'): v for k, v in checkpoint['model_state'].items()}
    model = build_model(types.SimpleNamespace(**recipe['args']))
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval().requires_grad_(False), recipe, int(checkpoint['epoch'])


class SlotWorld(WorldModel):
    kind = 'slotworld'

    def __init__(self, task, run, device='cuda'):
        self.model, recipe, epoch = build_slotworld(run, device)
        meta, _ = dataset(task)
        block = 1 if task == 'granular' else ACTION_BLOCK     # one Granular step is one push
        assert recipe['args']['action_dim'] == meta['raw_action_dim']*block
        assert recipe['args']['dynamics_history_len'] == 3
        self.mean = np.array(meta['action_mean'], dtype=np.float32)   # training-split statistics
        self.std = np.array(meta['action_std'], dtype=np.float32)
        self.action_dim = len(self.mean)*block
        self.device = device
        _, weights_file = slotworld_files(run)
        self.provenance = dict(kind=self.kind, checkpoint=str(weights_file),
                               sha256=digest(weights_file), completed_epochs=epoch+1)

    @torch.inference_mode()
    def encode(self, frames):
        video = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float()/255
        slots, _ = self.model._perceive(self.model._encode(video[None]))
        return self.model._apply_slot_norm(slots)

    @torch.inference_mode()
    def _rollout(self, history, past, future):
        n = future.shape[1]
        predicted = self.model.dynamics(history, pred_len=n, actions=torch.cat([past, future], 1))
        return predicted[:, None] if n == 1 else predicted


def lewm_action_stats(task):
    """Mean and std over all finite actions of the released dataset, as in LeWM's evaluation."""
    path = DEPS/'lewm'/task/'action_stats.json'
    if path.exists():
        return json.loads(path.read_text())
    meta, source = dataset(task)
    count, total = 0, np.zeros(meta['raw_action_dim'])
    square = total.copy()
    with h5py.File(source) as f:
        for begin in range(0, len(f['action']), 200000):
            a = f['action'][begin:begin+200000].astype(np.float64)
            a = a[np.isfinite(a).all(-1)]
            count += len(a)
            total += a.sum(0)
            square += (a*a).sum(0)
    mean = total/count
    std = np.sqrt(np.maximum(square/count-mean*mean, 0))
    assert (std > 0).all()
    stats = dict(mean=mean.tolist(), std=std.tolist(), count=count)
    save(path, stats)
    return stats


class LeWM(WorldModel):
    """Released LeWM weights (quentinll/lewm-{task} on the Hugging Face Hub), built with the le-wm code."""
    kind = 'lewm'

    def __init__(self, task, device='cuda'):
        from transformers import ViTConfig, ViTModel
        from jepa import JEPA
        from module import ARPredictor, Embedder, MLP
        src = DEPS/'lewm'/task
        cfg = json.loads((src/'config.json').read_text())
        weights = torch.load(src/'weights.pt', map_location='cpu', weights_only=True)
        clean = lambda name: {k: v for k, v in cfg[name].items() if not k.startswith('_') and k != 'norm_fn'}
        assert cfg['encoder']['size'] == 'tiny'
        encoder = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3,
                                     intermediate_size=768, patch_size=14, image_size=224),
                           add_pooling_layer=any(k.startswith('encoder.pooler.') for k in weights),
                           use_mask_token=False)
        self.model = JEPA(encoder, ARPredictor(**clean('predictor')), Embedder(**clean('action_encoder')),
                          MLP(**clean('projector'), norm_fn=torch.nn.BatchNorm1d),
                          MLP(**clean('pred_proj'), norm_fn=torch.nn.BatchNorm1d))
        self.model.load_state_dict(weights, strict=True)
        self.model = self.model.to(device).eval().requires_grad_(False)
        stats = lewm_action_stats(task)
        self.mean = np.array(stats['mean'], dtype=np.float32)
        self.std = np.array(stats['std'], dtype=np.float32)
        self.action_dim = len(self.mean)*ACTION_BLOCK
        self.device = device
        self.provenance = dict(kind=self.kind, checkpoint=str(src/'weights.pt'), sha256=digest(src/'weights.pt'))

    @torch.inference_mode()
    def encode(self, frames):
        video = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float()/255
        mean = video.new_tensor([.485, .456, .406])[None, :, None, None]
        std = video.new_tensor([.229, .224, .225])[None, :, None, None]
        return self.model.encode({'pixels': ((video-mean)/std)[None]})['emb']

    def predict(self, z, actions):
        return self.model.predict(z, self.model.action_encoder(actions))

    @torch.inference_mode()
    def _rollout(self, history, past, future):
        return self._autoregressive(history, past, future)


class DinoWM(WorldModel):
    """RGB-only DINO-WM trained with planning_dinowm.py (frozen DINOv2 ViT-S/14 patches)."""
    kind = 'dinowm'

    def __init__(self, task, checkpoint, device='cuda'):
        import planning_dinowm as dino
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        cfg = dino.RECIPES[task]
        if 'training_identity' in saved:
            assert saved['training_identity']['recipe'] == cfg
        assert saved['completed_epochs'] == cfg['epochs']
        self.dynamics = dino.Dynamics(cfg).to(device).eval().requires_grad_(False)
        self.dynamics.load_state_dict(saved['model_state'], strict=True)
        self.encoder = dino.Encoder().to(device).eval()
        self.context = cfg['history']
        meta, _ = dataset(task)
        self.mean = np.array(meta['action_mean'], np.float32)
        self.std = np.array(meta['action_std'], np.float32)
        self.action_dim = cfg['action_dim']
        self.device = device
        self.provenance = dict(kind=self.kind, checkpoint=str(checkpoint), sha256=digest(checkpoint),
                               completed_epochs=saved['completed_epochs'])

    @torch.inference_mode()
    def encode(self, frames):
        return self.encoder(torch.from_numpy(np.stack(frames))[None].to(self.device))

    def predict(self, z, actions):
        return self.dynamics(z, actions)

    @torch.inference_mode()
    def _rollout(self, history, past, future):
        return self._autoregressive(history, past, future)


def load_model(task, kind, checkpoint=None, device='cuda'):
    if kind == 'slotworld':
        return SlotWorld(task, checkpoint, device)
    if kind == 'lewm':
        return LeWM(task, device)
    if kind == 'dinowm':
        return DinoWM(task, checkpoint, device)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def encode_inputs(model, images, actions, goal_image):
    """Latents of the three observed frames and the goal, and the two past action blocks."""
    history = model.encode([images[t] for t in HISTORY])
    goal = model.encode([goal_image])
    raw = np.stack([actions[t] for t in range(-10, 0)])
    past = torch.from_numpy(((raw-model.mean)/model.std).reshape(1, 2, -1)).to(history)
    return history, past, goal


def action_limits(history, model, bounds):
    lower = (history.new_tensor(bounds['low'])-history.new_tensor(model.mean))/history.new_tensor(model.std)
    upper = (history.new_tensor(bounds['high'])-history.new_tensor(model.mean))/history.new_tensor(model.std)
    return lower.repeat(ACTION_BLOCK), upper.repeat(ACTION_BLOCK)


@torch.inference_mode()
def cem(model, history, past, goal, generator, steps, bounds,
        samples=CEM['samples'], elites=CEM['elites'], iterations=CEM['iterations']):
    """Cross-entropy method over `steps` action blocks, scored by the latent MSE to the goal after the last block.

    Starts from N(0, I) in normalized action units; candidate 0 is the current
    mean; candidates are clipped to the environment's action bounds. Returns the
    mean of the final elites and the mean elite cost of every iteration.
    """
    lower, upper = action_limits(history, model, bounds)
    mean = history.new_zeros(steps, model.action_dim)
    std = history.new_ones(steps, model.action_dim)
    histories = history.expand(samples, *([-1]*(history.ndim-1)))
    pasts = past.expand(samples, -1, -1)
    trace = []
    for _ in range(iterations):
        candidates = torch.randn(samples, steps, model.action_dim, device=history.device, generator=generator)*std+mean
        candidates[0] = mean
        candidates = torch.maximum(lower, torch.minimum(upper, candidates))
        predicted = model.rollout(histories, pasts, candidates)
        costs = (predicted[:, -1]-goal[0, -1]).square().flatten(1).mean(1)
        if not torch.isfinite(costs).all():
            raise ValueError('Nonfinite CEM costs')
        ix = costs.topk(elites, largest=False).indices
        elite = candidates[ix]
        mean, std = elite.mean(0), elite.std(0, correction=0)
        trace.append(float(costs[ix].mean()))
    return mean, trace


def to_raw(plan, model, horizon):
    return plan.cpu().numpy().reshape(horizon, -1)*model.std+model.mean
