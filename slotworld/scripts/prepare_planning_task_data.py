"""Prepare the Reacher or Granular planning data (CPU only).

Writes metadata.json (episode-disjoint train/valid split, training-only action
statistics) for the flat-HDF5 reader of lib/lewm_pusht_dataset.py. Granular is
first converted from the DINO-WM release into one HDF5 file. Granular action t
follows image t, as in DINO-WM's loader; one stored step is one push, so its
frame skip is one.

    python scripts/prepare_planning_task_data.py reacher   # $PLANNING_DATA/planning_tasks/reacher/raw: extracted reacher.tar.zst
    python scripts/prepare_planning_task_data.py granular  # $PLANNING_DATA/planning_tasks/granular/raw: DINO-WM deformable release

$PLANNING_DATA defaults to slotworld/data. Granular is read from
raw/deformable/granular (actions.pth and one folder per episode: 000000/obses.pth, ...).
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import hdf5plugin  # noqa: F401

# Same data root as scripts/planning_common.py: $PLANNING_DATA, default slotworld/data.
DATA = Path(os.environ.get('PLANNING_DATA', Path(__file__).resolve().parents[1] / 'data')).resolve()


def load_tensor(path):
    value = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.is_tensor(value):
        raise ValueError(f'Expected a tensor in {path}')
    return value.numpy()


def rgb_uint8(path):
    # The release stores RGB byte values in float32 tensors. Cast only after
    # proving that no range, fractional value, or NaN would be lost.
    image = load_tensor(path)
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError(f'Invalid RGB range in {path}')
    result = image.astype(np.uint8)
    if not np.array_equal(image, result):
        raise ValueError(f'Non-integer RGB values in {path}; require a lossless loader')
    return result


def granular_hdf5(root):
    source = root / 'raw/deformable/granular'
    action = load_tensor(source / 'actions.pth').astype(np.float32)
    if action.ndim != 3 or action.shape[-1] != 4 or not np.isfinite(action).all():
        raise ValueError(f'Invalid Granular actions: {action.shape}')
    n, steps, dim = action.shape
    image0 = rgb_uint8(source / '000000/obses.pth')
    if image0.shape != (steps, 224, 224, 3) or image0.dtype != np.uint8:
        raise ValueError(f'Unexpected Granular images: {image0.shape}, {image0.dtype}')
    out = root / 'derived/granular.h5'
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        temp = out.with_suffix('.h5.partial')
        with h5py.File(temp, 'w') as f:
            pixels = f.create_dataset('pixels', (n * steps, 224, 224, 3), dtype='uint8',
                                      chunks=(1, 224, 224, 3), compression='lzf')
            f.create_dataset('action', data=action.reshape(-1, dim))
            f.create_dataset('ep_len', data=np.full(n, steps, dtype=np.int64))
            f.create_dataset('ep_offset', data=np.arange(n, dtype=np.int64) * steps)
            for ep in range(n):
                images = rgb_uint8(source / f'{ep:06d}/obses.pth')
                if images.shape != image0.shape or images.dtype != np.uint8:
                    raise ValueError(f'Invalid images in episode {ep}')
                pixels[ep*steps:(ep+1)*steps] = images
                if ep % 100 == 0:
                    print(f'Converted Granular episode {ep}/{n}', flush=True)
        temp.replace(out)
    return out


def prepare(task):
    root = DATA / 'planning_tasks' / task
    if task == 'reacher':
        matches = list((root / 'raw').rglob('*.h5'))
        if len(matches) != 1:
            raise ValueError(f'Expected one Reacher HDF5: {matches}')
        path, dim, skip, fraction = matches[0], 2, 5, .05
        source = 'quentinll/lewm-reacher'
        revision = 'e70a080d0d04c6072123c9ebd343acf7fff28dbf'
    else:
        path, dim, skip, fraction = granular_hdf5(root), 4, 1, .10
        source = 'https://osf.io/bmw48/ (official DINO-WM deformable/granular release)'
        revision = 'dino_wm:0a9492fa12044b852ae9e001cc74604b79c8bb0c'
    totals = np.zeros(dim, np.float64)
    squares, count, trimmed = totals.copy(), 0, []
    with h5py.File(path, 'r') as f:
        print('HDF5 schema:', {k: (v.shape, str(v.dtype)) for k, v in f.items()}, flush=True)
        lengths, offsets = [np.asarray(f[k][:], np.int64).reshape(-1)
                            for k in ('ep_len', 'ep_offset')]
        assert len(lengths) == len(offsets) and len(lengths) >= 2
        assert (lengths >= 1).all() and (offsets >= 0).all()
        assert (offsets[1:] >= offsets[:-1] + lengths[:-1]).all()
        assert f['action'].shape[1:] == (dim,) and f['pixels'].dtype == np.uint8
        nval = max(1, round(len(lengths) * fraction))
        valid = set(np.random.default_rng(42).permutation(len(lengths))[:nval].tolist())
        splits = {'train': [], 'valid': []}
        for ep, (offset, length) in enumerate(zip(offsets, lengths)):
            assert offset+length <= len(f['pixels']) and offset+length <= len(f['action'])
            actions = np.asarray(f['action'][offset:offset+length], np.float64)
            if np.isnan(actions[-1]).all():
                actions, length = actions[:-1], length-1
                trimmed.append(ep)
            assert length >= 6*skip and np.isfinite(actions).all(), (ep, length)
            split = 'valid' if ep in valid else 'train'
            splits[split].append(dict(episode_id=ep, offset=int(offset), length=int(length)))
            if split == 'train':
                totals += actions.sum(0)
                squares += (actions**2).sum(0)
                count += len(actions)
            if (ep+1) % 1000 == 0 or ep+1 == len(lengths):
                print(f'Read {task} actions {ep+1}/{len(lengths)}', flush=True)
        mean = totals/count
        std = np.sqrt(np.maximum(squares/count - mean**2, 1e-12))
    ids = [{e['episode_id'] for e in splits[s]} for s in ('train', 'valid')]
    assert ids[0].isdisjoint(ids[1]) and ids[0] | ids[1] == set(range(len(lengths)))
    metadata = dict(task=task, source=source, revision=revision,
                    hdf5_path=str(path.relative_to(root)), raw_action_dim=dim,
                    action_mean=mean.tolist(), action_std=std.tolist(),
                    action_scaling='population mean/std from training episodes only',
                    split_seed=42, validation_fraction=fraction, splits=splits,
                    terminal_action_padding={'policy':'exclude final all-NaN row only; reject all other nonfinite actions',
                                             'trimmed_episodes':trimmed},
                    frameskip=skip, action_alignment='action[t] is outgoing from image[t]; concatenate skip consecutive commands')
    meta_path = root / 'metadata.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise RuntimeError('Existing metadata differs; use a new dataset directory')
    if not meta_path.exists():
        temporary = meta_path.with_suffix('.json.partial')
        temporary.write_text(json.dumps(metadata, indent=2) + '\n')
        temporary.replace(meta_path)
    print(f"Prepared {len(splits['train'])} train / {len(splits['valid'])} valid episodes", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['reacher','granular'])
    prepare(parser.parse_args().task)
