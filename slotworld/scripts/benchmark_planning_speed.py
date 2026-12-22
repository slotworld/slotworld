"""Time one complete planning search per model on an otherwise idle GPU (planning-time table).

A search encodes the three observed frames and the goal, runs the CEM of
eval_planning.py (300 samples, 30 elites, 30 iterations) and returns the raw
actions to the CPU; checkpoint loading and simulator resets are not timed.
The models run one after another on the first 3 cases of the task, with one
warm-up and 3 timed repeats per case, in fp32; the median of the 9 times is
reported. The run stops if another process uses the GPU.

    python scripts/benchmark_planning_speed.py --task pusht --cases data/planning_cases/pusht/cases.json \
        --slotworld CKPT_DIR --dinowm DINO_CKPT --out output/planning_speed
"""
import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from planning_common import cem, dataset, encode_inputs, h5py, load_model, np, save, start, to_raw, torch
from eval_planning import goal_image


def check_idle_gpu():
    """Fail if a process other than this one computes on the visible GPU."""
    index = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    assert ',' not in index, 'Use exactly one GPU'
    uuid = subprocess.check_output(['nvidia-smi', '-i', index, '--query-gpu=uuid', '--format=csv,noheader'],
                                   text=True).strip()
    listing = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader,nounits'], text=True)
    others = [line for line in listing.splitlines()
              if line.split(',')[0].strip() == uuid and int(line.split(',')[1]) != os.getpid()]
    if others:
        raise RuntimeError(f'GPU is not idle: {others}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True, choices=['pusht', 'cube', 'reacher'])
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--slotworld', type=Path, required=True, help='SlotWorld run directory')
    p.add_argument('--dinowm', type=Path, required=True, help='DINO-WM checkpoint file')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--horizons', type=int, nargs='+', default=[25])
    p.add_argument('--cases-count', type=int, default=3)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    manifest = json.loads(args.cases.read_text())
    task = manifest['task']
    assert task == args.task
    goals = None
    if task == 'reacher':
        goals = np.load(args.cases.parent/manifest['goal_images'])['pixels']
    check_idle_gpu()
    rows = []
    _, source = dataset(task)
    with h5py.File(source) as data:
        for kind, checkpoint in (('slotworld', args.slotworld), ('lewm', None), ('dinowm', args.dinowm)):
            model = load_model(task, kind, checkpoint)
            for h in args.horizons:
                for case in manifest['cases'][:args.cases_count]:
                    env, images, actions = start(task, data, case, h)
                    env.close()
                    goal = goal_image(task, data, case, h, goals)
                    for repeat in range(-1, args.repeats):
                        check_idle_gpu()
                        torch.cuda.synchronize()
                        began = time.perf_counter()
                        history, past, encoded_goal = encode_inputs(model, images, actions, goal)
                        generator = torch.Generator('cuda').manual_seed(case['planner_seed']+repeat+1)
                        plan, trace = cem(model, history, past, encoded_goal, generator, h//5, manifest['bounds'])
                        raw = to_raw(plan, model, h)
                        torch.cuda.synchronize()
                        seconds = time.perf_counter()-began
                        assert np.isfinite(raw).all() and len(trace) == 30
                        if repeat >= 0:
                            rows.append(dict(model=kind, task=task, horizon=h, episode_id=case['episode_id'],
                                             repeat=repeat, seconds=seconds))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    summary = [dict(task=task, model=kind, horizon=h,
                    median_seconds=statistics.median(r['seconds'] for r in rows if r['model'] == kind and r['horizon'] == h))
               for kind in ('slotworld', 'lewm', 'dinowm') for h in args.horizons]
    for row in summary:
        print(f"{task:8s} {row['model']:10s} {row['horizon']:3d} actions: {row['median_seconds']:.3f} s")
    save(args.out/f'{task}.json', dict(rows=rows, summary=summary, gpu=torch.cuda.get_device_name()))


if __name__ == '__main__':
    main()
