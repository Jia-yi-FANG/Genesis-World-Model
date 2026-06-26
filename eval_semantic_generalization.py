#!/usr/bin/env python3
"""Semantic Grounding Score (SGS) — formal cross-object generalization evaluation.

Leave-K-Out cross-validation protocol:
  Hold out 1 object per category (6 objects), train on remaining 30.
  For each held-out B, infer its properties from z-space nearest neighbors
  and compare against ground truth from genesis_knowledge.json.

Metrics:
  PROPERTY_TRANSFER_ACCURACY@k  — fraction of neighbor properties true for B
  SILHOUETTE_SCORE(z, category) — clustering quality in z-space
  SYMBOL_PURITY                 — per-symbol category homogeneity
  GENERALIZATION_GAP            — V-JEPA − Random encoder difference

Statistical validation:
  Paired t-test (V-JEPA vs Random baseline), H0: SGS_VJEPA <= SGS_Random
  Target: p < 0.001 with effect size d >= 0.8

Usage:
  python eval_semantic_generalization.py
  python eval_semantic_generalization.py --output results.tex
  python eval_semantic_generalization.py --full  # all 36 leave-one-out
"""

import sys, os, json, time, argparse
import numpy as np
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p in [
    SCRIPT_DIR,
    os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src'),
    os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间', 'scripts'),
    os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间'),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from scipy.stats import ttest_rel
    from sklearn.metrics import silhouette_score
    HAS_STATS = True
except ImportError:
    HAS_STATS = False
    print("Warning: scipy/scikit-learn not available. Install: pip install scipy scikit-learn")


# ═══════════════════════════════════════════════════════════
# Ground truth extraction
# ═══════════════════════════════════════════════════════════

def load_ground_truth(knowledge_path):
    """Extract per-object ground truth properties from genesis_knowledge.json.

    Returns: dict[obj_id] → {'name': str, 'category': str,
                              'properties': {key: value, ...},
                              'property_keys': [key, ...]}
    """
    with open(knowledge_path, 'r') as f:
        data = json.load(f)

    ground_truth = {}
    for oid_str, obj_data in data.get('objects', {}).items():
        oid = int(oid_str)
        props = dict(obj_data.get('properties', {}))
        ground_truth[oid] = {
            'name': obj_data['name'],
            'category': obj_data['category'],
            'properties': props,
            'property_keys': sorted(props.keys()),
            'property_set': set(f'{k}={v}' for k, v in props.items()),
        }
    return ground_truth


# ═══════════════════════════════════════════════════════════
# Z-space utilities
# ═══════════════════════════════════════════════════════════

def build_sym_to_z(engine):
    """Average z-vector per symbol from all 4 views (V-JEPA 32-dim)."""
    z_sum = defaultdict(lambda: np.zeros(32, dtype=np.float32))
    z_count = defaultdict(int)
    for (obj_id, view), z_tensor in engine._z_cache.items():
        z = z_tensor.cpu().numpy().astype(np.float32)
        sym = engine._sym_cache[(obj_id, view)]
        z_sum[sym] += z
        z_count[sym] += 1
    return {s: z_sum[s] / z_count[s] for s in z_sum}


def build_clip_sym_to_z(data_dir, device='cpu'):
    """Average CLIP z-vector per object (obj_id) from all 4 views.

    Uses frozen CLIP ViT-L/14 (768-dim semantic space) instead of V-JEPA.
    Each obj_id maps 1:1 to a symbol (pos_head equivalence).
    """
    import os as _os
    from PIL import Image as _Image
    from clip_encoder import CLIPEncoder

    encoder = CLIPEncoder(device=device)
    print(f'  CLIP encoder: {encoder.dim}-dim, device={device}')

    # Gather all PNGs grouped by obj_id
    pngs = sorted([f for f in _os.listdir(data_dir) if f.endswith('.png')])
    obj_z = defaultdict(list)

    for png_name in pngs:
        oid = int(png_name.split('_')[0])
        img = _Image.open(_os.path.join(data_dir, png_name)).convert('RGB')
        z = encoder.encode_image(img)  # 512-dim
        obj_z[oid].append(z)

    # Average across 4 views, store by obj_id (as symbol)
    sym_to_z = {}
    for oid, zs in obj_z.items():
        avg = np.mean(zs, axis=0)
        sym_to_z[oid] = avg / (np.linalg.norm(avg) + 1e-8)

    print(f'  CLIP: {len(sym_to_z)} objects encoded, dim={list(sym_to_z.values())[0].shape[0]}')
    del encoder  # free GPU memory
    return sym_to_z


def compute_z_similarity(z_a, z_b):
    """Cosine similarity between two z-vectors."""
    return float(np.dot(z_a, z_b) / (np.linalg.norm(z_a) * np.linalg.norm(z_b) + 1e-8))


def find_neighbors(query_z, sym_to_z, exclude_syms=None, k=5):
    """Find k nearest symbols to query_z in z-space."""
    exclude = set(exclude_syms or [])
    scores = []
    for sym, z in sym_to_z.items():
        if sym in exclude:
            continue
        sim = compute_z_similarity(query_z, z)
        scores.append((sym, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:k]


# ═══════════════════════════════════════════════════════════
# Core metrics
# ═══════════════════════════════════════════════════════════

def compute_sgs(engine, ground_truth, sym_to_z, held_out_syms, k=5):
    """Compute Semantic Grounding Score for held-out objects.

    Two levels:
      KEY transfer:   does B share the same property KEY as neighbor A?
                      (e.g., A has "color" → does B also have "color"?)
      VALUE transfer: does B share the exact same key=VALUE pair?
                      (e.g., A has "color=红色" → does B also have "color=红色"?)

    Returns: dict with per-symbol results and aggregate metrics.
    """
    results = {}
    all_transfers = []  # (held_sym, neighbor_sym, sim, prop_key, prop_val, key_ok, val_ok)

    for b_sym in held_out_syms:
        if b_sym not in sym_to_z:
            continue
        b_z = sym_to_z[b_sym]
        b_gt = ground_truth.get(b_sym)
        if b_gt is None:
            continue

        neighbors = find_neighbors(b_z, sym_to_z, exclude_syms=held_out_syms, k=k)

        b_result = {'neighbors': [], 'key_correct': 0, 'val_correct': 0, 'n_total': 0}
        for a_sym, sim in neighbors:
            a_gt = ground_truth.get(a_sym)
            if a_gt is None:
                continue

            a_props = a_gt['properties']
            n_key_ok, n_val_ok = 0, 0
            for prop_key, prop_val in a_props.items():
                key_shared = prop_key in b_gt['properties']  # same property key
                val_match = f'{prop_key}={prop_val}' in b_gt['property_set']  # exact match
                all_transfers.append((b_sym, a_sym, sim, prop_key, prop_val, key_shared, val_match))
                if key_shared:
                    n_key_ok += 1
                if val_match:
                    n_val_ok += 1

            b_result['neighbors'].append({
                'sym': a_sym, 'similarity': sim,
                'key_correct': n_key_ok, 'val_correct': n_val_ok,
                'n_total': len(a_props),
            })
            b_result['key_correct'] += n_key_ok
            b_result['val_correct'] += n_val_ok
            b_result['n_total'] += len(a_props)

        if b_result['n_total'] > 0:
            b_result['key_accuracy'] = b_result['key_correct'] / b_result['n_total']
            b_result['val_accuracy'] = b_result['val_correct'] / b_result['n_total']
        else:
            b_result['key_accuracy'] = 0.0
            b_result['val_accuracy'] = 0.0

        results[b_sym] = b_result

    # Aggregate
    key_accs = [r['key_accuracy'] for r in results.values()]
    val_accs = [r['val_accuracy'] for r in results.values()]
    n_key_ok = sum(1 for t in all_transfers if t[5])
    n_val_ok = sum(1 for t in all_transfers if t[6])
    n_total = len(all_transfers)

    aggregate = {
        'per_symbol': results,
        'mean_key_accuracy': float(np.mean(key_accs)) if key_accs else 0.0,
        'std_key_accuracy': float(np.std(key_accs)) if key_accs else 0.0,
        'mean_val_accuracy': float(np.mean(val_accs)) if val_accs else 0.0,
        'std_val_accuracy': float(np.std(val_accs)) if val_accs else 0.0,
        'mean_accuracy': float(np.mean(val_accs)) if val_accs else 0.0,
        'std_accuracy': float(np.std(val_accs)) if val_accs else 0.0,
        'all_transfers': all_transfers,
        'n_transfers': n_total,
        'n_key_correct': n_key_ok,
        'n_val_correct': n_val_ok,
    }
    if n_total > 0:
        aggregate['overall_key_accuracy'] = n_key_ok / n_total
        aggregate['overall_accuracy'] = n_val_ok / n_total
    else:
        aggregate['overall_key_accuracy'] = 0.0
        aggregate['overall_accuracy'] = 0.0

    return aggregate


def compute_silhouette(sym_to_z, ground_truth):
    """Silhouette score of z-space clustering w.r.t. category labels."""
    syms = sorted(sym_to_z.keys())
    X = np.stack([sym_to_z[s] for s in syms])
    labels = []
    for s in syms:
        gt = ground_truth.get(s, {})
        cat = gt.get('category', 'unknown')
        labels.append(cat)
    if HAS_STATS and len(set(labels)) > 1:
        return float(silhouette_score(X, labels))
    else:
        return float('nan')


def compute_symbol_purity(sym_to_z, ground_truth, n_clusters=6):
    """Cluster z-vectors via k-means and measure category purity per cluster."""
    from collections import Counter
    syms = sorted(sym_to_z.keys())
    X = np.stack([sym_to_z[s] for s in syms])

    # Simple k-means
    rng = np.random.RandomState(42)
    centers = X[rng.choice(len(X), n_clusters, replace=False)]
    for _ in range(100):
        dists = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assignments = np.argmin(dists, axis=1)
        for c in range(n_clusters):
            mask = assignments == c
            if mask.any():
                centers[c] = X[mask].mean(axis=0)

    purities = []
    for c in range(n_clusters):
        mask = assignments == c
        cats = [ground_truth.get(syms[i], {}).get('category', '?') for i in np.where(mask)[0]]
        if cats:
            dominant = Counter(cats).most_common(1)[0][1]
            purities.append(dominant / len(cats))

    return float(np.mean(purities)) if purities else 0.0


# ═══════════════════════════════════════════════════════════
# Leave-K-Out cross-validation
# ═══════════════════════════════════════════════════════════

def leave_k_out_folds(ground_truth, k_per_category=1, n_folds=5, seed=42):
    """Generate Leave-K-Out folds.

    Each fold holds out k_per_category objects from each of the 6 categories.
    Returns list of (train_syms, held_out_syms) pairs.
    """
    from itertools import product

    rng = np.random.RandomState(seed)
    by_category = defaultdict(list)
    for oid, gt in ground_truth.items():
        by_category[gt['category']].append(oid)

    folds = []
    for _ in range(n_folds):
        held = []
        for cat, syms in sorted(by_category.items()):
            if len(syms) >= k_per_category:
                picks = list(rng.choice(syms, k_per_category, replace=False))
                held.extend(picks)
        train = [s for s in ground_truth if s not in held]
        folds.append((train, held))

    return folds


def random_baseline(engine, ground_truth, sym_to_z, held_out_syms, k=5, n_shuffles=10):
    """Shuffle z-vectors to break semantic structure — compute SGS under H0."""
    syms = sorted(sym_to_z.keys())
    z_vectors = [sym_to_z[s].copy() for s in syms]

    accuracies = []
    for _ in range(n_shuffles):
        shuffled = {s: z_vectors[i] for i, s in enumerate(np.random.permutation(syms))}
        result = compute_sgs(engine, ground_truth, shuffled, held_out_syms, k=k)
        accuracies.append(result['mean_accuracy'])

    return float(np.mean(accuracies)), float(np.std(accuracies))


# ═══════════════════════════════════════════════════════════
# Main evaluation
# ═══════════════════════════════════════════════════════════

def run_evaluation(engine, knowledge_path, k=5, n_folds=5, n_shuffles=10,
                   verbose=True):
    """Run the full semantic generalization evaluation."""
    t0 = time.time()

    ground_truth = load_ground_truth(knowledge_path)
    sym_to_z = build_sym_to_z(engine)

    if verbose:
        print(f'Ground truth: {len(ground_truth)} objects with properties')
        print(f'Symbol z-vectors: {len(sym_to_z)} symbols')
        print(f'Folds: {n_folds}, k-NN: {k}, shuffle baseline: {n_shuffles}x')
        print('=' * 60)

    # Generate folds
    folds = leave_k_out_folds(ground_truth, k_per_category=1,
                              n_folds=n_folds, seed=42)

    # ── V-JEPA evaluation ──
    vjepa_results = []
    for fold_i, (train_syms, held_syms) in enumerate(folds):
        result = compute_sgs(engine, ground_truth, sym_to_z, held_syms, k=k)
        vjepa_results.append(result)
        if verbose:
            print(f'  Fold {fold_i+1}/{n_folds}: {len(held_syms)} held out, '
                  f'key={result["overall_key_accuracy"]:.3f}, '
                  f'val={result["overall_accuracy"]:.3f} '
                  f'({result["n_key_correct"]}k/{result["n_val_correct"]}v/{result["n_transfers"]}t)')

    vjepa_mean = float(np.mean([r['mean_accuracy'] for r in vjepa_results]))
    vjepa_std = float(np.std([r['mean_accuracy'] for r in vjepa_results]))

    # ── Random baseline ──
    if verbose:
        print(f'\nRandom baseline ({n_shuffles} shuffles × {n_folds} folds)...')
    random_means = []
    for fold_i, (train_syms, held_syms) in enumerate(folds):
        r_mean, r_std = random_baseline(engine, ground_truth, sym_to_z,
                                        held_syms, k=k, n_shuffles=n_shuffles)
        random_means.append(r_mean)
    random_mean = float(np.mean(random_means))
    random_std = float(np.std(random_means))

    # ── Statistical test ──
    if HAS_STATS and len(vjepa_results) >= 2:
        vjepa_accs = [r['mean_accuracy'] for r in vjepa_results]
        random_accs = random_means
        t_stat, p_value = ttest_rel(vjepa_accs, random_accs)
        if t_stat > 0:
            p_value /= 2
    else:
        t_stat, p_value = float('nan'), float('nan')

    # ── Auxiliary metrics ──
    sil = compute_silhouette(sym_to_z, ground_truth)
    purity = compute_symbol_purity(sym_to_z, ground_truth)
    general_gap = vjepa_mean - random_mean

    # ── Collect all transfer data ──
    all_transfers = []
    for r in vjepa_results:
        all_transfers.extend(r['all_transfers'])

    # ── Key-level aggregates ──
    vjepa_key_mean = float(np.mean([r['overall_key_accuracy'] for r in vjepa_results]))
    vjepa_key_std = float(np.std([r['overall_key_accuracy'] for r in vjepa_results]))

    elapsed = time.time() - t0

    # ── Summary ──
    summary = {
        'n_objects': len(ground_truth),
        'n_symbols': len(sym_to_z),
        'n_folds': n_folds,
        'k_neighbors': k,
        'vjepa_key_accuracy': vjepa_key_mean,
        'vjepa_key_std': vjepa_key_std,
        'vjepa_val_accuracy': vjepa_mean,
        'vjepa_val_std': vjepa_std,
        'vjepa_transfer_accuracy': vjepa_mean,
        'vjepa_transfer_std': vjepa_std,
        'random_transfer_accuracy': random_mean,
        'random_transfer_std': random_std,
        'generalization_gap': general_gap,
        'silhouette_score': sil,
        'symbol_purity': purity,
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'significant_at_001': p_value < 0.001,
        'elapsed_seconds': elapsed,
        'n_total_transfers': len(all_transfers),
        'n_key_correct': sum(1 for t in all_transfers if t[5]),
        'n_val_correct': sum(1 for t in all_transfers if t[6]),
    }

    if verbose:
        print(f'\n{"="*60}')
        print(f'SEMANTIC GROUNDING SCORE (SGS) RESULTS')
        print(f'{"="*60}')
        print(f'  V-JEPA KEY transfer:      {vjepa_key_mean:.4f} ± {vjepa_key_std:.4f}')
        print(f'  V-JEPA VAL transfer:      {vjepa_mean:.4f} ± {vjepa_std:.4f}')
        print(f'  Random VAL transfer:      {random_mean:.4f} ± {random_std:.4f}')
        print(f'  Generalization gap (Δ):   {general_gap:.4f}')
        print(f'  Silhouette score:         {sil:.4f}')
        print(f'  Symbol purity:            {purity:.4f}')
        p_str = f'{p_value:.6f}' if p_value > 0.0001 else '< 0.0001'
        print(f'  t = {t_stat:.4f}, p = {p_str}')
        print(f'  Significant (p<0.001):    {"YES" if p_value < 0.001 else "NO"}')
        print(f'  Time:                     {elapsed:.1f}s')
        print(f'{"="*60}')

    return summary, all_transfers


# ═══════════════════════════════════════════════════════════
# LaTeX output
# ═══════════════════════════════════════════════════════════

def to_latex(summary, output_path=None):
    """Generate LaTeX table from evaluation summary."""
    lines = []
    lines.append(r'\begin{table}[htbp]')
    lines.append(r'  \centering')
    lines.append(r'  \caption{Semantic Grounding Score (SGS) — Leave-K-Out Cross-Validation}')
    lines.append(r'  \label{tab:sgs}')
    lines.append(r'  \begin{tabular}{lrr}')
    lines.append(r'    \toprule')
    lines.append(r'    \textbf{Metric} & \textbf{Value} & \textbf{Std} \\')
    lines.append(r'    \midrule')
    lines.append(f'    V-JEPA Key Transfer & {summary.get("vjepa_key_accuracy", 0):.4f} & {summary.get("vjepa_key_std", 0):.4f} \\\\')
    lines.append(f'    V-JEPA Value Transfer & {summary["vjepa_transfer_accuracy"]:.4f} & {summary["vjepa_transfer_std"]:.4f} \\\\')
    lines.append(f'    Random Baseline & {summary["random_transfer_accuracy"]:.4f} & {summary["random_transfer_std"]:.4f} \\\\')
    lines.append(r'    Generalization Gap ($\Delta$) & ' + f'{summary["generalization_gap"]:.4f}' + r' & — \\')
    lines.append(f'    Silhouette Score & {summary["silhouette_score"]:.4f} & — \\\\')
    lines.append(f'    Symbol Purity & {summary["symbol_purity"]:.4f} & — \\\\')
    lines.append(f'    $t$-statistic & {summary["t_statistic"]:.4f} & — \\\\')
    p_str = f'{summary["p_value"]:.6f}' if summary['p_value'] > 0.0001 else '$< 0.0001$'
    lines.append(f'    $p$-value & {p_str} & — \\\\')
    lines.append(f'    Significant ($p<0.001$) & {"Yes" if summary["significant_at_001"] else "No"} & — \\\\')
    lines.append(r'    \bottomrule')
    lines.append(r'  \end{tabular}')
    lines.append(r'\end{table}')

    tex = '\n'.join(lines)
    if output_path:
        with open(output_path, 'w') as f:
            f.write(tex)
        print(f'LaTeX table → {output_path}')
    return tex


# ═══════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════

def plot_sgs_matrix(engine, ground_truth, sym_to_z, output_path='sgs_matrix.png'):
    """Plot SGS heatmap: held-out objects × neighbor objects, color by transfer accuracy."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plot.")
        return

    from genesis_objects import GENESIS_OBJECTS, CATEGORIES
    CAT_NAMES_CN = {'fruit': '水果', 'container': '容器', 'utensil': '餐具',
                    'food': '食物', 'decor': '装饰', 'tool': '工具'}

    # Run full leave-one-out to get per-pair transfer data
    all_syms = sorted(sym_to_z.keys())
    sym_names = {s: GENESIS_OBJECTS.get(s, {}).get('name', f's{s}') for s in all_syms}
    sym_cats = {s: GENESIS_OBJECTS.get(s, {}).get('category', '?') for s in all_syms}

    # Build n×n matrix of cross-object property transfer accuracy
    n = len(all_syms)
    matrix = np.zeros((n, n))
    matrix[:] = np.nan

    for i, b_sym in enumerate(all_syms):
        b_gt = ground_truth.get(b_sym)
        if b_gt is None:
            continue
        b_z = sym_to_z.get(b_sym)
        if b_z is None:
            continue
        neighbors = find_neighbors(b_z, sym_to_z, exclude_syms=[b_sym], k=len(all_syms)-1)
        for a_sym, sim in neighbors:
            a_gt = ground_truth.get(a_sym)
            if a_gt is None or not a_gt['properties']:
                continue
            j = all_syms.index(a_sym)
            n_correct = sum(1 for pk, pv in a_gt['properties'].items()
                           if f'{pk}={pv}' in b_gt['property_set'])
            matrix[i, j] = n_correct / len(a_gt['properties'])

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(matrix, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')

    # Labels
    labels = [sym_names[s] for s in all_syms]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel('Neighbor (A) → property source', fontsize=11)
    ax.set_ylabel('Held-out (B) → property target', fontsize=11)
    ax.set_title('SGS Matrix: Cross-Object Property Transfer Accuracy', fontsize=13)

    # Category separators
    cat_order = []
    for s in all_syms:
        c = sym_cats[s]
        if c not in cat_order:
            cat_order.append(c)
    boundaries = [0]
    for c in cat_order:
        n_cat = sum(1 for s in all_syms if sym_cats[s] == c)
        boundaries.append(boundaries[-1] + n_cat)
    for b in boundaries[1:-1]:
        ax.axhline(y=b-0.5, color='white', linewidth=2)
        ax.axvline(x=b-0.5, color='white', linewidth=2)

    plt.colorbar(im, ax=ax, label='Transfer Accuracy', shrink=0.8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'SGS matrix plot → {output_path}')


def plot_z_space(sym_to_z, ground_truth, output_path='z_space_tsne.png'):
    """t-SNE visualization of z-space colored by category."""
    try:
        from sklearn.manifold import TSNE
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("sklearn/matplotlib not available, skipping plot.")
        return

    from genesis_objects import GENESIS_OBJECTS, CATEGORY_COLORS
    CAT_NAMES_CN = {'fruit': '水果', 'container': '容器', 'utensil': '餐具',
                    'food': '食物', 'decor': '装饰', 'tool': '工具'}

    syms = sorted(sym_to_z.keys())
    X = np.stack([sym_to_z[s] for s in syms])
    cats = [ground_truth.get(s, {}).get('category', '?') for s in syms]
    names = [GENESIS_OBJECTS.get(s, {}).get('name', f's{s}') for s in syms]

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, len(syms)-1))
    X_2d = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(12, 10))
    cat_list = sorted(set(cats))
    for cat in cat_list:
        mask = [c == cat for c in cats]
        color = CATEGORY_COLORS.get(cat, (0.5, 0.5, 0.5))
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=[color], label=CAT_NAMES_CN.get(cat, cat),
                   s=80, edgecolors='white', linewidth=0.5)

    for i, name in enumerate(names):
        ax.annotate(name, (X_2d[i, 0], X_2d[i, 1]),
                   fontsize=6, alpha=0.7, textcoords="offset points",
                   xytext=(0, 8), ha='center')

    ax.set_title('V-JEPA z-space (t-SNE) — Colored by Category', fontsize=13)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f'z-space t-SNE plot → {output_path}')


# ═══════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Semantic Grounding Score Evaluation')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path for LaTeX table')
    parser.add_argument('--full', action='store_true',
                       help='Full leave-one-out (36 folds, slower)')
    parser.add_argument('--k', type=int, default=5,
                       help='Number of nearest neighbors (default: 5)')
    parser.add_argument('--folds', type=int, default=5,
                       help='Number of folds (default: 5)')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip visualization plots')
    parser.add_argument('--device', type=str, default=None,
                       help='Device override (cpu/cuda/mps)')
    parser.add_argument('--encoder', type=str, default='vjepa',
                       choices=['vjepa', 'clip'],
                       help='Encoder for z-space: vjepa (32-dim) or clip (768-dim)')
    args = parser.parse_args()

    import torch
    from genesis_objects import N_OBJECTS

    device = args.device or ('cuda' if torch.cuda.is_available()
                              else 'mps' if torch.backends.mps.is_available()
                              else 'cpu')
    print(f'Device: {device}')
    print(f'Encoder: {args.encoder.upper()}')

    knowledge_path = os.path.join(SCRIPT_DIR, 'genesis_knowledge.json')
    ground_truth = load_ground_truth(knowledge_path)
    data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')

    if args.encoder == 'clip':
        # ── CLIP semantic space (512-dim) ──
        sym_to_z = build_clip_sym_to_z(data_dir, device=device)

        # Run evaluation directly without engine dependency
        n_folds = 36 if args.full else args.folds
        folds = leave_k_out_folds(ground_truth, k_per_category=1,
                                  n_folds=n_folds, seed=42)

        # V-JEPA results placeholder for comparison
        vjepa_results = []
        for fold_i, (train_syms, held_syms) in enumerate(folds):
            result = compute_sgs(None, ground_truth, sym_to_z, held_syms, k=args.k)
            vjepa_results.append(result)
            print(f'  Fold {fold_i+1}/{n_folds}: {len(held_syms)} held out, '
                  f'key={result["overall_key_accuracy"]:.3f}, '
                  f'val={result["overall_accuracy"]:.3f} '
                  f'({result["n_key_correct"]}k/{result["n_val_correct"]}v/{result["n_transfers"]}t)')

        mean_acc = float(np.mean([r['mean_accuracy'] for r in vjepa_results]))
        std_acc = float(np.std([r['mean_accuracy'] for r in vjepa_results]))
        key_mean = float(np.mean([r['overall_key_accuracy'] for r in vjepa_results]))
        key_std = float(np.std([r['overall_key_accuracy'] for r in vjepa_results]))

        # Random baseline
        print(f'\nRandom baseline ({10} shuffles × {n_folds} folds)...')
        random_means = []
        for fold_i, (train_syms, held_syms) in enumerate(folds):
            r_mean, r_std = random_baseline(None, ground_truth, sym_to_z,
                                            held_syms, k=args.k, n_shuffles=10)
            random_means.append(r_mean)
        random_mean = float(np.mean(random_means))
        random_std = float(np.std(random_means))

        # Stats
        if HAS_STATS and len(vjepa_results) >= 2:
            vjepa_accs = [r['mean_accuracy'] for r in vjepa_results]
            random_accs = random_means
            t_stat, p_value = ttest_rel(vjepa_accs, random_accs)
            if t_stat > 0:
                p_value /= 2
        else:
            t_stat, p_value = float('nan'), float('nan')

        sil = compute_silhouette(sym_to_z, ground_truth)
        purity = compute_symbol_purity(sym_to_z, ground_truth)
        gap = mean_acc - random_mean

        print(f'\n{"="*60}')
        print(f'SEMANTIC GROUNDING SCORE (SGS) — CLIP 768-dim')
        print(f'{"="*60}')
        print(f'  CLIP KEY transfer:       {key_mean:.4f} ± {key_std:.4f}')
        print(f'  CLIP VAL transfer:       {mean_acc:.4f} ± {std_acc:.4f}')
        print(f'  Random VAL transfer:     {random_mean:.4f} ± {random_std:.4f}')
        print(f'  Generalization gap (Δ):  {gap:.4f}')
        print(f'  Silhouette score:        {sil:.4f}')
        print(f'  Symbol purity:           {purity:.4f}')
        p_str = f'{p_value:.6f}' if p_value > 0.0001 else '< 0.0001'
        print(f'  t = {t_stat:.4f}, p = {p_str}')
        print(f'  Significant (p<0.001):   {"YES" if p_value < 0.001 else "NO"}')
        print(f'{"="*60}')

        summary = {
            'n_objects': len(ground_truth), 'n_symbols': len(sym_to_z),
            'n_folds': n_folds, 'k_neighbors': args.k,
            'vjepa_key_accuracy': key_mean, 'vjepa_key_std': key_std,
            'vjepa_val_accuracy': mean_acc, 'vjepa_val_std': std_acc,
            'vjepa_transfer_accuracy': mean_acc, 'vjepa_transfer_std': std_acc,
            'random_transfer_accuracy': random_mean, 'random_transfer_std': random_std,
            'generalization_gap': gap,
            'silhouette_score': sil, 'symbol_purity': purity,
            't_statistic': float(t_stat), 'p_value': float(p_value),
            'significant_at_001': p_value < 0.001,
            'elapsed_seconds': 0.0, 'n_total_transfers': 0,
            'n_key_correct': 0, 'n_val_correct': 0,
        }

        # Plots
        if not args.no_plot and not args.full:
            plot_sgs_matrix(None, ground_truth, sym_to_z,
                           os.path.join(SCRIPT_DIR, 'sgs_matrix_clip.png'))
            plot_z_space(sym_to_z, ground_truth,
                        os.path.join(SCRIPT_DIR, 'z_space_tsne_clip.png'))

        # LaTeX
        if args.output:
            to_latex(summary, args.output)
        else:
            print('\n' + to_latex(summary))

        return summary

    else:
        # ── V-JEPA affordance space (32-dim, original) ──
        from genesis_wm_loader import GenesisWMLoader

        print('Loading Genesis WM...')
        loader = GenesisWMLoader(device=device)

        from genesis_demo_app import GenesisDemoEngine
        engine = GenesisDemoEngine(loader, device=device, use_realtime_3d=False)

        n_folds = 36 if args.full else args.folds
        summary, all_transfers = run_evaluation(
            engine, knowledge_path, k=args.k, n_folds=n_folds, verbose=True)

        if args.output:
            to_latex(summary, args.output)
        else:
            print('\n' + to_latex(summary))

        if not args.no_plot and not args.full:
            sym_to_z = build_sym_to_z(engine)
            ground_truth = load_ground_truth(knowledge_path)
            plot_sgs_matrix(engine, ground_truth, sym_to_z,
                           os.path.join(SCRIPT_DIR, 'sgs_matrix.png'))
            plot_z_space(sym_to_z, ground_truth,
                        os.path.join(SCRIPT_DIR, 'z_space_tsne.png'))

        return summary


if __name__ == '__main__':
    main()
