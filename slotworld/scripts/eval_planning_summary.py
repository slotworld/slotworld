"""Aggregate per-case planning rows into the numbers of the planning tables.

Reads every row written by eval_planning.py under RESULTS/{task}/{model}/ (any
JSON file with shard, index, raw_budget and terminal_success is a row) and
prints, per task and model: success rate (terminal), successes per group of
50, the Wilson 95% interval, the success rate counting success at any step,
and on Cube the success rate on the cases not solved at the start.

    python scripts/eval_planning_summary.py output/planning
"""
import argparse
import json
import math
from pathlib import Path

TASKS = ('pusht', 'cube', 'reacher')
MODELS = ('lewm', 'dinowm', 'slotworld', 'random', 'zero')


def wilson(successes, n, z=1.959963984540054):
    p = successes/n
    centre = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return centre-half, centre+half


def load_rows(folder, horizon, planner):
    rows = {}
    for path in sorted(folder.rglob('*.json')):
        row = json.loads(path.read_text())
        if not isinstance(row, dict) or not {'shard', 'index', 'raw_budget', 'terminal_success'} <= row.keys():
            continue
        if row['raw_budget'] != horizon or row.get('planner', planner) != planner:
            continue
        key = (row['shard'], row['index'])
        assert key not in rows, f'Duplicate case {key} in {folder}'
        rows[key] = row
    return rows


def summarize(rows):
    n = len(rows)
    terminal = sum(r['terminal_success'] for r in rows.values())
    low, high = wilson(terminal, n)
    unsolved = [r for r in rows.values() if not r['initial_success']]
    return dict(cases=n, successes=terminal, success_rate=100*terminal/n,
                groups=[sum(r['terminal_success'] for k, r in rows.items() if k[0] == g) for g in range(3)],
                wilson95=[100*low, 100*high],
                anytime_rate=100*sum(r['anytime_success'] for r in rows.values())/n,
                initially_solved=n-len(unsolved),
                rate_not_initially_solved=100*sum(r['terminal_success'] for r in unsolved)/max(len(unsolved), 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('results', type=Path)
    p.add_argument('--horizon', type=int, default=25)
    p.add_argument('--out', type=Path, help='Also write the summary as JSON')
    args = p.parse_args()
    summary = {}
    for task in TASKS:
        for model in MODELS:
            folder = args.results/task/model
            if not folder.is_dir():
                continue
            rows = load_rows(folder, args.horizon, model if model in ('random', 'zero') else 'cem')
            if not rows:
                continue
            result = summarize(rows)
            summary.setdefault(task, {})[model] = result
            groups = ' / '.join(map(str, result['groups']))
            print(f"{task:8s} {model:10s} {result['success_rate']:5.1f}%  ({result['successes']}/{result['cases']}; "
                  f"groups {groups}; Wilson {result['wilson95'][0]:.1f}-{result['wilson95'][1]:.1f}; "
                  f"any step {result['anytime_rate']:.1f}%; solved at start {result['initially_solved']}, "
                  f"others {result['rate_not_initially_solved']:.1f}%)")
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
