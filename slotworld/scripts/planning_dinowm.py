"""RGB-only DINO-WM baseline for the planning experiments: model, data and training.

A frozen, pretrained DINOv2 ViT-S/14 encodes each frame into 196 patch tokens
(384-D) after resizing to 196x196; a frame-causal ViT predictor (6 layers,
16 heads) predicts the next frame's patches from the last `history` frames and
their action blocks (embedded to 10-D and tiled over the patches). This is
DINO-WM (Zhou et al., github.com/gaoyuezhou/dino_wm) without proprioception and
without its visualization decoder, whose gradients do not reach the predictor.

The predictor classes are loaded from stable-worldmodel (commit 4821c8e), a
re-implementation of DINO-WM's ViTPredictor that uses PyTorch SDPA; `check`
verifies that it matches the official predictor (dino_wm commit 0a9492f) on the
same weights. Training follows the released DINO-WM code: AdamW, learning rate
5e-4 for predictor and action encoder, weight decay 0.01, batch 32, bf16, no
scheduler; 10 epochs on PushT/Cube/Reacher and 100 on Granular.

    python scripts/planning_dinowm.py check --task pusht
    python scripts/planning_dinowm.py train --task pusht --out output/dinowm_pusht
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time
import types

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from planning_common import DEPS, data_root, digest, save

PREDICTOR_SOURCE = DEPS/'stable-worldmodel/stable_worldmodel/wm/prejepa/module.py'
OFFICIAL_PREDICTOR = DEPS/'dino_wm/models/vit.py'
DINOV2_HUB = DEPS/'dinov2'                              # facebookresearch/dinov2 at b48308a
DINOV2_WEIGHTS = DEPS/'dinov2_vits14_pretrain.pth'

_COMMON = dict(version=1, seed=0, observations='RGB only', encoder='frozen pretrained DINOv2 ViT-S/14',
               encoder_image_size=196, patches=196, feature_dim=384, action_embedding_dim=10,
               predictor_depth=6, predictor_heads=16, predictor_head_dim=64, predictor_mlp_dim=2048,
               dropout=0.1, batch_size=32, predictor_lr=0.0005, action_lr=0.0005, weight_decay=0.01,
               precision='bf16', workers=12,
               epoch_definition='one pass through all valid sliding windows, no replacement sampling',
               recipe_source='DINO-WM released train.yaml; remove proprioception and detached visualization decoder',
               normalization='released RGB [-1,1]; local training-only action statistics',
               split='existing episode-disjoint SlotWorld split')
_RIGID = dict(history=3, frameskip=5, epochs=10, save_every=1, budget_source='LeWM Appendix E: 10 full epochs')
RECIPES = dict(
    pusht=dict(_COMMON, task='pusht', action_dim=10, **_RIGID),
    cube=dict(_COMMON, task='cube', action_dim=25, **_RIGID),
    reacher=dict(_COMMON, task='reacher', action_dim=10, **_RIGID),
    granular=dict(_COMMON, task='granular', history=1, frameskip=1, action_dim=4, epochs=100, save_every=10,
                  budget_source='original DINO-WM 100 epochs'),
)


def predictor_module():
    spec = importlib.util.spec_from_file_location('dinowm_predictor', PREDICTOR_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encoder_attention(self, x, attn_bias=None):
    assert attn_bias is None
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c//self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    y = F.scaled_dot_product_attention(q, k, v, dropout_p=0., scale=self.scale)
    return self.proj_drop(self.proj(y.transpose(1, 2).reshape(b, n, c)))


class Encoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 patch tokens of 196x196 frames in [-1, 1]."""

    def __init__(self):
        super().__init__()
        os.environ['XFORMERS_DISABLED'] = '1'
        self.backbone = torch.hub.load(str(DINOV2_HUB), 'dinov2_vits14', source='local', pretrained=False)
        self.backbone.load_state_dict(torch.load(DINOV2_WEIGHTS, map_location='cpu', weights_only=True), strict=True)
        self.backbone.eval().requires_grad_(False)
        for block in self.backbone.blocks:
            block.attn.forward = types.MethodType(encoder_attention, block.attn)

    @torch.no_grad()
    def forward(self, rgb):
        # uint8 (B, T, H, W, 3), or float (B, T, 3, H, W) in [0, 1].
        if rgb.dtype == torch.uint8:
            rgb = rgb.permute(0, 1, 4, 2, 3).float().div(255)
        b, t = rgb.shape[:2]
        pixels = rgb.flatten(0, 1).sub(.5).div(.5)
        pixels = F.interpolate(pixels, size=(196, 196), mode='bilinear', align_corners=False, antialias=True)
        z = self.backbone.forward_features(pixels)['x_norm_patchtokens']
        return z.reshape(b, t, 196, 384)


class Dynamics(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        module = predictor_module()
        self.context = cfg['history']
        self.action_encoder = module.Embedder(in_chans=cfg['action_dim'], emb_dim=10)
        self.predictor = module.CausalPredictor(num_patches=196, num_frames=self.context, dim=394,
                                                depth=6, heads=16, mlp_dim=2048, dim_head=64,
                                                dropout=cfg['dropout'], emb_dropout=0.)

    def predict(self, history, embedded_actions):
        b, t, p, _ = history.shape
        x = torch.cat([history, embedded_actions.to(history)[:, :, None].expand(-1, -1, p, -1)], -1)
        return self.predictor(x.flatten(1, 2)).reshape(b, t, p, 394)[..., :384]

    def forward(self, visual, actions):
        return self.predict(visual, self.action_encoder(actions.float()))


class Windows(torch.utils.data.Dataset):
    """Every window of history+1 frames (frameskip apart) and their action blocks in one split."""

    def __init__(self, cfg, split, h5_path=None):
        root = data_root(cfg['task'])
        meta = json.loads((root/'metadata.json').read_text())
        self.path = Path(h5_path) if h5_path else root/meta['hdf5_path']
        self.episodes = meta['splits'][split]
        self.skip = cfg['frameskip']
        self.frames = cfg['history']+1
        self.span = self.skip*self.frames
        self.counts = np.array([max(0, e['length']-self.span+1) for e in self.episodes], np.int64)
        self.cumulative = self.counts.cumsum()
        self.file = None
        self.mean = np.array(meta['action_mean'], np.float32)
        self.std = np.array(meta['action_std'], np.float32)
        assert cfg['action_dim'] == self.skip*meta['raw_action_dim']
        assert len(self) > 0

    def __len__(self):
        return int(self.cumulative[-1])

    def location(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = int(np.searchsorted(self.cumulative, index, side='right'))
        start = index-(int(self.cumulative[ep-1]) if ep else 0)
        return self.episodes[ep], start

    def __getitem__(self, index):
        if self.file is None:
            import h5py
            import hdf5plugin  # noqa: F401
            self.file = h5py.File(self.path, 'r')
        ep, start = self.location(index)
        offset = ep['offset']+start
        # One contiguous read, then subsample (much faster than a strided HDF5 selection).
        pixels = self.file['pixels'][offset:offset+self.span][::self.skip]
        actions = np.asarray(self.file['action'][offset:offset+self.span], np.float32)
        assert pixels.shape == (self.frames, 224, 224, 3) and pixels.dtype == np.uint8
        assert np.isfinite(actions).all()
        actions = ((actions-self.mean)/self.std).reshape(self.frames, -1)
        return torch.from_numpy(pixels), torch.from_numpy(actions)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['file'] = None
        return state

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def optimizer(model, cfg):
    return torch.optim.AdamW([
        dict(params=model.predictor.parameters(), lr=cfg['predictor_lr']),
        dict(params=model.action_encoder.parameters(), lr=cfg['action_lr'])], weight_decay=cfg['weight_decay'])


def encode(encoder, pixels, cfg):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision'] == 'bf16'):
        return encoder(pixels.to('cuda', non_blocking=True)).detach()


def objective(model, visual, actions, cfg):
    """Teacher-forced one-step patch MSE at every history position."""
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['precision'] == 'bf16'):
        predicted = model(visual[:, :cfg['history']], actions[:, :cfg['history']].to('cuda', non_blocking=True))
        return F.mse_loss(predicted.float(), visual[:, 1:].float())


def check(cfg):
    """Same weights in the official DINO-WM ViTPredictor give the same prediction; attention is frame-causal."""
    seed_all(cfg['seed'])
    model = Dynamics(cfg).cuda().eval()
    spec = importlib.util.spec_from_file_location('dinowm_official_vit', OFFICIAL_PREDICTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    official = module.ViTPredictor(num_patches=196, num_frames=cfg['history'], dim=394, depth=6, heads=16,
                                   mlp_dim=2048, dim_head=64, dropout=cfg['dropout'], emb_dropout=0.).cuda().eval()
    state = model.predictor.state_dict()
    official.load_state_dict({k: state[k] for k in official.state_dict()}, strict=True)
    data = Windows(cfg, 'train')
    pixels, actions = data[0]
    data.close()
    with torch.no_grad():
        z = Encoder().cuda()(pixels[None].cuda())[:, :cfg['history']]
        a = actions[None, :cfg['history']].cuda()
        x = torch.cat([z, model.action_encoder(a)[:, :, None].expand(-1, -1, 196, -1)], -1)
        expected = official(x.flatten(1, 2)).reshape(1, cfg['history'], 196, 394)[..., :384]
        actual = model(z, a)
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
        if cfg['history'] > 1:
            changed = z.clone()
            changed[:, -1] += 10
            torch.testing.assert_close(model(changed, a)[:, :-1], actual[:, :-1], rtol=0, atol=0)
    print(json.dumps(dict(max_abs_difference=float((actual-expected).abs().max()),
                          trainable_parameters=sum(p.numel() for p in model.parameters()))))


def train(cfg, out, h5_path=None, use_wandb=False):
    """Train (or resume) one DINO-WM; last.pth is refreshed every 2,000 updates and after every epoch."""
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(recipe=cfg)
    seed_all(cfg['seed'])
    model = Dynamics(cfg).cuda()
    encoder = Encoder().cuda().eval()
    opt = optimizer(model, cfg)
    trainset, validset = Windows(cfg, 'train', h5_path), Windows(cfg, 'valid', h5_path)
    epoch, next_batch, step, best = 0, 0, 0, float('inf')
    restore_rng = None
    if (out/'last.pth').exists():
        ck = torch.load(out/'last.pth', map_location='cpu', weights_only=True)
        assert ck['training_identity']['recipe'] == cfg
        model.load_state_dict(ck['model_state'], strict=True)
        opt.load_state_dict(ck['optimizer'])
        epoch, next_batch, step, best = ck['completed_epochs'], ck['next_batch'], ck['optimizer_steps'], ck['best_val']
        restore_rng = (ck['torch_rng'], ck['cuda_rng'])
    run = None
    if use_wandb:
        import wandb
        run = wandb.init(project=os.environ.get('WANDB_PROJECT', 'slotworld-planning'),
                         name=f'dinowm-{cfg["task"]}', config=cfg, resume='allow')
    val_loader = torch.utils.data.DataLoader(validset, batch_size=cfg['batch_size'], shuffle=False,
                                             num_workers=cfg['workers'], pin_memory=True,
                                             persistent_workers=True, prefetch_factor=2)

    def checkpoint(completed, following, best_loss):
        payload = dict(model_state=model.state_dict(), optimizer=opt.state_dict(), completed_epochs=completed,
                       next_batch=following, optimizer_steps=step, best_val=best_loss, training_identity=identity,
                       torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
        temporary = out/'last.tmp.pth'
        torch.save(payload, temporary)
        temporary.replace(out/'last.pth')
        return payload

    for e in range(epoch, cfg['epochs']):
        order = torch.randperm(len(trainset), generator=torch.Generator().manual_seed(cfg['seed']+e)).tolist()
        first = next_batch if e == epoch else 0
        loader = torch.utils.data.DataLoader(trainset, batch_size=cfg['batch_size'],
                                             sampler=order[first*cfg['batch_size']:], num_workers=cfg['workers'],
                                             pin_memory=True, persistent_workers=False, prefetch_factor=2)
        model.train()
        total, count, began = 0., 0, time.perf_counter()
        iterator = iter(loader)
        if restore_rng:
            torch.set_rng_state(restore_rng[0])
            torch.cuda.set_rng_state(restore_rng[1])
            restore_rng = None
        for batch, (pixels, actions) in enumerate(iterator, first):
            visual = encode(encoder, pixels, cfg)
            opt.zero_grad(set_to_none=True)
            loss = objective(model, visual, actions, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            assert torch.isfinite(loss)
            opt.step()
            step += 1
            total += float(loss)*len(pixels)
            count += len(pixels)
            if step % 100 == 0:
                progress = dict(epoch=e+1, batch=batch+1, optimizer_steps=step, train_loss=total/count,
                                updates_per_epoch=math.ceil(len(trainset)/cfg['batch_size']))
                save(out/'progress.json', progress)
                if run:
                    run.log({'train/patch_mse': float(loss), 'epoch': e+1, 'optimizer_steps': step})
            if step % 2000 == 0:
                checkpoint(e, batch+1, best)
        model.eval()
        vtotal, vcount = 0., 0
        with torch.no_grad():
            for pixels, actions in val_loader:
                loss = objective(model, encode(encoder, pixels, cfg), actions, cfg)
                vtotal += float(loss)*len(pixels)
                vcount += len(pixels)
        value = vtotal/vcount
        improved = value < best
        best = min(best, value)
        payload = checkpoint(e+1, 0, best)
        if improved:
            temporary = out/'best.tmp.pth'
            torch.save(payload, temporary)
            temporary.replace(out/'best.pth')
        if (e+1) % cfg['save_every'] == 0 or e+1 == cfg['epochs']:
            light = {k: v for k, v in payload.items() if k not in ('optimizer', 'torch_rng', 'cuda_rng')}
            torch.save(light, out/f'epoch_{e+1:04d}.pth')
        row = dict(completed_epochs=e+1, optimizer_steps=step, train_loss=total/max(count, 1),
                   val_loss=value, epoch_seconds=time.perf_counter()-began)
        with (out/'epochs.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        if run:
            run.log({**row, 'validation/patch_mse': value})
        print(json.dumps(row), flush=True)
    if run:
        run.finish()
    save(out/'complete.json', dict(completed_epochs=cfg['epochs'], optimizer_steps=step,
                                  checkpoint_sha256=digest(out/'last.pth'), best_validation_loss=best))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('phase', choices=['check', 'train'])
    p.add_argument('--task', required=True, choices=sorted(RECIPES))
    p.add_argument('--out', type=Path)
    p.add_argument('--h5', type=Path, help='Read the dataset from a local copy of its HDF5 file')
    p.add_argument('--wandb', action='store_true', help='Log to Weights & Biases (off by default)')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = RECIPES[args.task]
    if args.phase == 'check':
        check(cfg)
    else:
        if args.out is None:
            p.error('train needs --out')
        train(cfg, args.out.resolve(), args.h5, args.wandb)


if __name__ == '__main__':
    main()
