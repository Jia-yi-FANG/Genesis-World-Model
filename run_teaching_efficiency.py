#!/usr/bin/env python3
"""Teaching efficiency experiment: how many teaches until confidence > 0.9?

Measures:
  - Convergence curve: confidence vs N teaches (per object, aggregated)
  - TTC (teaches-to-converge): N needed to reach confidence > 0.9
  - Baseline: query accuracy without any teaching (should be ~0)
  - Failure rate: objects that never converge within max teaches

Protocol:
  1. Create engine with preload_names=False (blank memory)
  2. For each of 36 objects: show → teach correct name → query → repeat
  3. Record confidence after each teach
  4. Stop when confidence ≥ 0.9 or after 10 teaches
"""

import os, sys, time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in [SCRIPT_DIR,
          os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src'),
          os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间', 'scripts'),
          os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间')]:
    if os.path.isdir(p):
        sys.path.insert(0, p)

from genesis_objects import GENESIS_OBJECTS, N_OBJECTS
from genesis_wm_loader import GenesisWMLoader
from genesis_demo_app import GenesisDemoEngine


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def run_experiment(max_teaches=10, device='mps'):
    """Run teaching efficiency experiment on all 36 objects.

    Returns:
        results: dict with per-object curves and aggregate stats
    """
    print('Loading Genesis WM (preload_names=False — blank memory)...')
    loader = GenesisWMLoader(device=device)
    engine = GenesisDemoEngine(loader, device=device, use_realtime_3d=False,
                               preload_names=False)

    # Ensure DP-Means is off (use pos_head 1:1 mapping for clean symbol per object)
    engine._use_dpmeans = False

    per_object = {}
    t0 = time.time()

    for obj_id in range(N_OBJECTS):
        obj_info = GENESIS_OBJECTS.get(obj_id, {})
        true_name = obj_info.get('name', f'obj_{obj_id}')
        category = obj_info.get('category', '?')

        # Show object — get baseline confidence before any teaching
        record = engine.show_object(obj_id, view=0)
        baseline_conf = record['confidence'] if record else 0.0
        baseline_label = record['best_label'] if record else None

        confidence_curve = [baseline_conf]
        converged_at = None
        final_conf = baseline_conf

        for teach_n in range(1, max_teaches + 1):
            engine.teach(true_name)

            # Query again
            record2 = engine.show_object(obj_id, view=0)
            conf = record2['confidence'] if record2 else 0.0
            pred_label = record2['best_label'] if record2 else None
            confidence_curve.append(conf)
            final_conf = conf

            if conf >= 0.9 and converged_at is None:
                converged_at = teach_n

            if converged_at is not None and teach_n >= converged_at + 2:
                # Already converged for 2 more steps, stop early
                break

        per_object[obj_id] = {
            'name': true_name,
            'category': category,
            'baseline_conf': baseline_conf,
            'baseline_label': baseline_label,
            'confidence_curve': confidence_curve,
            'converged_at': converged_at,
            'final_conf': final_conf,
            'correct': pred_label == true_name if pred_label else False,
        }

    elapsed = time.time() - t0

    # ── Aggregate stats ──
    converged = [v for v in per_object.values() if v['converged_at'] is not None]
    ttc_values = [v['converged_at'] for v in converged]
    final_correct = sum(1 for v in per_object.values() if v['correct'])

    # Average convergence curve
    max_len = max(len(v['confidence_curve']) for v in per_object.values())
    curves_padded = []
    for v in per_object.values():
        c = v['confidence_curve']
        curves_padded.append(c + [c[-1]] * (max_len - len(c)))
    avg_curve = np.mean(curves_padded, axis=0)
    std_curve = np.std(curves_padded, axis=0)

    stats = {
        'n_objects': N_OBJECTS,
        'n_converged': len(converged),
        'convergence_rate': len(converged) / N_OBJECTS,
        'mean_ttc': float(np.mean(ttc_values)) if ttc_values else float('inf'),
        'median_ttc': float(np.median(ttc_values)) if ttc_values else float('inf'),
        'min_ttc': int(np.min(ttc_values)) if ttc_values else -1,
        'max_ttc': int(np.max(ttc_values)) if ttc_values else -1,
        'final_accuracy': final_correct / N_OBJECTS,
        'baseline_accuracy': sum(1 for v in per_object.values()
                                if v['baseline_label'] is not None) / N_OBJECTS,
        'avg_confidence_curve': avg_curve.tolist(),
        'std_confidence_curve': std_curve.tolist(),
        'elapsed_seconds': elapsed,
    }

    return per_object, stats


def print_results(per_object, stats):
    """Pretty-print experiment results."""
    print(f'\n{"="*65}')
    print('TEACHING EFFICIENCY EXPERIMENT RESULTS')
    print(f'{"="*65}')
    print(f'  Objects:            {stats["n_objects"]}')
    print(f'  Converged (>0.9):   {stats["n_converged"]}/{stats["n_objects"]} '
          f'({stats["convergence_rate"]:.1%})')
    print(f'  Final accuracy:     {stats["final_accuracy"]:.1%}')
    print(f'  Baseline accuracy:  {stats["baseline_accuracy"]:.1%} (without teaching)')
    print()
    print(f'  TTC (teaches to converge):')
    print(f'    Mean:   {stats["mean_ttc"]:.1f}')
    print(f'    Median: {stats["median_ttc"]:.1f}')
    print(f'    Min:    {stats["min_ttc"]}')
    print(f'    Max:    {stats["max_ttc"]}')
    print(f'  Time: {stats["elapsed_seconds"]:.1f}s')
    print()

    # Confidence curve
    avg = stats['avg_confidence_curve']
    std = stats['std_confidence_curve']
    print(f'  Average confidence curve (teach 0 = before any teaching):')
    for i, (a, s) in enumerate(zip(avg, std)):
        marker = ' ✓' if a >= 0.9 else ''
        print(f'    teach {i:2d}:  {a:.4f} ± {s:.4f}{marker}')

    # Per-object detail
    print(f'\n  Per-object detail:')
    print(f'  {"Object":<10} {"Cat":<10} {"Base":>6} {"TTC":>5} {"Final":>6} {"Correct":>7}')
    print(f'  {"-"*10} {"-"*10} {"-"*6} {"-"*5} {"-"*6} {"-"*7}')
    for obj_id in sorted(per_object.keys()):
        v = per_object[obj_id]
        ttc_str = str(v['converged_at']) if v['converged_at'] is not None else '✗'
        print(f'  {v["name"]:<10} {v["category"]:<10} {v["baseline_conf"]:>6.4f} '
              f'{ttc_str:>5} {v["final_conf"]:>6.4f} {"✓" if v["correct"] else "✗":>7}')

    # Not converged
    not_conv = [v for v in per_object.values() if v['converged_at'] is None]
    if not_conv:
        print(f'\n  ⚠ Failed to converge ({len(not_conv)}):')
        for v in not_conv:
            print(f'    {v["name"]}: final conf={v["final_conf"]:.4f}, correct={v["correct"]}')


def main():
    device = get_device()
    print(f'Device: {device}')

    per_object, stats = run_experiment(max_teaches=10, device=device)
    print_results(per_object, stats)

    # Save
    import json
    out_path = os.path.join(SCRIPT_DIR, 'teaching_efficiency_results.json')
    save_data = {
        'stats': {k: (float(v) if isinstance(v, (np.floating,)) else v)
                  for k, v in stats.items()},
    }
    with open(out_path, 'w') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f'\nResults saved to {out_path}')

    return per_object, stats


if __name__ == '__main__':
    main()
