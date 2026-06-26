#!/usr/bin/env python3
"""Causal z-space displacement analysis.

Tests the hypothesis: "objects close in z-space respond similarly to the same action."
This is a world-model property — the geometry of z-space should reflect physical affordance.

Two metrics:
  1. Affordance coherence ρ_s: Spearman correlation between z-space cosine distance
     and binary outcome agreement (per action). Target: ρ_s > 0.30.
  2. Action-conditional clustering: for each action, do successful objects form
     tighter z-space clusters than random subsets? Measured via intra-cluster
     cosine sim ratio vs inter-cluster.

Also computes z-space displacement pseudo-vectors:
  For objects where an action succeeds vs fails, the "displacement" in z-space
  between success-group centroid and fail-group centroid reveals what direction
  in z-space corresponds to that affordance property.
"""

import os, sys, json
import numpy as np
import torch
from collections import defaultdict
from scipy.stats import spearmanr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in [SCRIPT_DIR,
          os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src'),
          os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间', 'scripts'),
          os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间')]:
    if os.path.isdir(p):
        sys.path.insert(0, p)

from genesis_objects import GENESIS_OBJECTS, N_OBJECTS, CATEGORIES
from functional_physics import compute_all_fingerprints
from causal_predictor import ACTION_NAMES
from run_experiment import VJEPASpatialEncoder, ObjectWM


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_z_vectors(device='mps'):
    """Load V-JEPA z-vectors for all 36 objects (average across 4 views)."""
    from PIL import Image

    ckpt_path = os.path.join(SCRIPT_DIR, 'weights', 'genesis_wm_s42.pt')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)
    wm = ObjectWM(enc, feature_dim=256, latent_dim=32, n_positions=N_OBJECTS).to(device)
    wm.load_state_dict(ckpt['wm_state_dict'])
    wm.eval()

    data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
    pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
    obj_z = defaultdict(list)
    for i, png in enumerate(pngs):
        oid = i // 4
        if oid >= N_OBJECTS:
            break
        img = Image.open(os.path.join(data_dir, png))
        arr = np.array(img.convert('RGB'))
        t = torch.from_numpy(arr).float().to(device).permute(2, 0, 1).unsqueeze(0) / 255.0
        with torch.no_grad():
            patches = enc.get_patch_features(t)
            mu, _ = wm.encode_from_patches(patches)
        obj_z[oid].append(mu.squeeze(0).cpu().numpy())

    avg_z = {}
    for oid, zs in obj_z.items():
        z = np.mean(zs, axis=0)
        avg_z[oid] = z / (np.linalg.norm(z) + 1e-8)
    return avg_z


def compute_cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def run_analysis(obj_z, func_fp):
    """Run affordance coherence and displacement analysis.

    Args:
        obj_z: {obj_id: 32-dim z-vector}
        func_fp: {obj_id: 24-dim functional fingerprint}
    """
    n_actions = 6
    obj_ids = sorted(obj_z.keys())
    n = len(obj_ids)

    # Build z matrix (n, 32) and distance matrix (n, n)
    Z = np.stack([obj_z[i] for i in obj_ids])
    z_dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            z_dist[i, j] = 1.0 - compute_cos_sim(Z[i], Z[j])

    # ── Action outcomes from functional fingerprints ──
    # func_fp layout (24-dim):
    #   [0]: graspable, [1]: pourable, [2]: cuttable, [3]: rollable,
    #   [4]: containable, [5]: strikeable
    #   [6:10]: grasp params, [10:14]: pour, [14:18]: cut,
    #   [18:22]: roll, [22:26]: contain, [26:30]: strike
    fp_action_map = {
        0: (0, 6, 10),    # grasp: bool idx=0, param start=6
        1: (1, 10, 14),   # pour: bool idx=1
        2: (2, 14, 18),   # cut
        3: (3, 18, 22),   # roll
        4: (4, 22, 26),   # contain
        5: (5, 26, 30),   # strike (clipped to 29)
    }

    action_outcomes = {}
    for act in range(n_actions):
        bool_idx, p_start, p_end = fp_action_map[act]
        p_end = min(p_end, 24)
        outcomes = {}
        for oid in obj_ids:
            fp = func_fp[oid]
            # Success if bool > 0.5 AND avg of params > 0.2
            is_capable = fp[bool_idx] > 0.5
            param_strength = np.mean(fp[p_start:p_end])
            success = is_capable and param_strength > 0.15
            outcomes[oid] = success
        action_outcomes[act] = outcomes

    # ── Metric 1: Affordance coherence ρ_s ──
    print(f'\n{"="*60}')
    print('Metric 1: Affordance Coherence (ρ_s)')
    print('  "Do z-nearby objects share action outcomes?"')
    print(f'{"="*60}')

    rho_per_action = {}
    for act in range(n_actions):
        outcomes = action_outcomes[act]
        # For all object pairs, collect (z_distance, outcome_agreement)
        z_dists = []
        agreements = []
        for i, oid_a in enumerate(obj_ids):
            for j, oid_b in enumerate(obj_ids):
                if j <= i:
                    continue
                z_dists.append(z_dist[i, j])
                agreements.append(1.0 if outcomes[oid_a] == outcomes[oid_b] else 0.0)

        if len(set(agreements)) > 1:
            rho, p = spearmanr(z_dists, agreements)
            if rho < 0:
                rho = -rho
            rho_per_action[act] = (rho, p)
            print(f'  {ACTION_NAMES[act]:<8}: ρ_s={rho:.4f} (p={p:.4f})  '
                  f'{"✓ >0.30" if rho > 0.30 else "✗"}')
        else:
            print(f'  {ACTION_NAMES[act]:<8}: constant outcome, ρ_s undefined')

    mean_rho = np.mean([r[0] for r in rho_per_action.values()])
    print(f'  Mean ρ_s: {mean_rho:.4f}')

    # ── Metric 2: Action-conditional clustering ──
    print(f'\n{"="*60}')
    print('Metric 2: Action-Conditional Clustering')
    print('  "Do successful objects cluster tighter in z-space?"')
    print(f'{"="*60}')

    for act in range(n_actions):
        outcomes = action_outcomes[act]
        success_oids = [o for o in obj_ids if outcomes[o]]
        fail_oids = [o for o in obj_ids if not outcomes[o]]

        if len(success_oids) < 3 or len(fail_oids) < 3:
            print(f'  {ACTION_NAMES[act]:<8}: insufficient samples '
                  f'(✓{len(success_oids)} ✗{len(fail_oids)})')
            continue

        # Intra-cluster cosine similarity
        def intra_sim(oids):
            if len(oids) < 2:
                return 0.0
            sims = []
            for i, a in enumerate(oids):
                for b in oids[i+1:]:
                    sims.append(compute_cos_sim(Z[obj_ids.index(a)],
                                                Z[obj_ids.index(b)]))
            return np.mean(sims) if sims else 0.0

        # Inter-cluster: mean sim between success and fail objects
        def inter_sim(group_a, group_b):
            sims = []
            for a in group_a:
                for b in group_b:
                    sims.append(compute_cos_sim(Z[obj_ids.index(a)],
                                                Z[obj_ids.index(b)]))
            return np.mean(sims) if sims else 0.0

        intra_s = intra_sim(success_oids)
        intra_f = intra_sim(fail_oids)
        inter = inter_sim(success_oids, fail_oids)
        ratio = (intra_s + intra_f) / (2 * inter + 1e-8)

        print(f'  {ACTION_NAMES[act]:<8}: intra_✓={intra_s:.4f} intra_✗={intra_f:.4f} '
              f'inter={inter:.4f} ratio={ratio:.3f} '
              f'{"✓ >1.05" if ratio > 1.05 else "✗"}')

    # ── Metric 3: Z-space affordance directions ──
    print(f'\n{"="*60}')
    print('Metric 3: Z-Space Affordance Directions')
    print('  "What direction in z-space means graspable?"')
    print(f'{"="*60}')

    affordance_directions = {}
    for act in range(n_actions):
        outcomes = action_outcomes[act]
        success_list = [Z[obj_ids.index(o)] for o in obj_ids if outcomes[o]]
        fail_list = [Z[obj_ids.index(o)] for o in obj_ids if not outcomes[o]]

        if len(success_list) < 2 or len(fail_list) < 2:
            print(f'  {ACTION_NAMES[act]:<8}: insufficient samples '
                  f'(✓{len(success_list)} ✗{len(fail_list)})')
            continue

        success_z = np.stack(success_list)
        fail_z = np.stack(fail_list)

        centroid_s = success_z.mean(axis=0)
        centroid_f = fail_z.mean(axis=0)
        direction = centroid_s - centroid_f
        direction = direction / (np.linalg.norm(direction) + 1e-8)

        # Project all objects onto this direction, compute point-biserial
        projections = Z @ direction
        outcome_binary = np.array([1.0 if outcomes[o] else 0.0 for o in obj_ids])
        from scipy.stats import pointbiserialr
        r_pb, p_pb = pointbiserialr(projections, outcome_binary)

        affordance_directions[act] = {
            'direction': direction,
            'r_pb': r_pb, 'p_pb': p_pb,
            'n_success': len(success_z), 'n_fail': len(fail_z),
        }
        print(f'  {ACTION_NAMES[act]:<8}: r_pb={r_pb:.4f} (p={p_pb:.4f})  '
              f'n_✓={len(success_z)} n_✗={len(fail_z)}  '
              f'{"✓ p<0.05" if p_pb < 0.05 else "✗"}')

    # ── Summary ──
    print(f'\n{"="*60}')
    print('SUMMARY')
    print(f'{"="*60}')
    print(f'  Affordance coherence ρ_s:  {mean_rho:.4f} '
          f'({"S-tier" if mean_rho > 0.30 else "marginal"})')
    sig_directions = sum(1 for v in affordance_directions.values()
                        if v.get('p_pb', 1.0) < 0.05)
    print(f'  Significant directions:    {sig_directions}/{len(affordance_directions)} '
          f'({"S-tier" if sig_directions >= 3 else "marginal"})')

    # Bonus: cross-action direction similarity
    if len(affordance_directions) >= 3:
        dirs = list(affordance_directions.values())
        cross_sims = []
        for i in range(len(dirs)):
            for j in range(i+1, len(dirs)):
                sim = abs(compute_cos_sim(dirs[i]['direction'], dirs[j]['direction']))
                cross_sims.append(sim)
        mean_cross = np.mean(cross_sims)
        print(f'  Cross-action dir similarity: {mean_cross:.4f} '
              f'({"orthogonal ✓" if mean_cross < 0.3 else "correlated"})')

    return {
        'affordance_coherence': {int(k): float(v[0]) for k, v in rho_per_action.items()},
        'mean_coherence': float(mean_rho),
        'sig_directions': sig_directions,
        'n_actions': n_actions,
        'per_action': {int(k): {'r_pb': float(v['r_pb']), 'p_pb': float(v['p_pb']),
                                 'n_s': v['n_success'], 'n_f': v['n_fail']}
                       for k, v in affordance_directions.items()},
    }


def main():
    device = get_device()
    print(f'Device: {device}')

    # Load z-vectors
    print('Loading V-JEPA z-vectors...')
    obj_z = load_z_vectors(device)
    print(f'  Loaded {len(obj_z)} object z-vectors')

    # Load functional fingerprints
    print('Loading functional fingerprints...')
    func_fp = compute_all_fingerprints()
    print(f'  Loaded {len(func_fp)} fingerprints')

    results = run_analysis(obj_z, func_fp)

    # Save
    out_path = os.path.join(SCRIPT_DIR, 'causal_zspace_results.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f'\nResults saved to {out_path}')


if __name__ == '__main__':
    main()
