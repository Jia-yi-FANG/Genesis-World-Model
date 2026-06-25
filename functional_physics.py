#!/usr/bin/env python3
"""Analytic physics interaction oracle — computes functional fingerprints without simulation.

Instead of running MuJoCo dynamics, we derive interaction outcomes analytically from
object shape, size, and inferred material properties. This is:
  - Fast: 216 outcomes computed in <1ms
  - Deterministic: same object → same functional signature every time
  - Grounded: rules based on real physics intuition (not learned, not labeled)

Six canonical actions probe different functional affordances:
  GRASP   — can you pick it up?
  POUR    — can you pour liquid from it?
  CUT     — can you cut/slice through it?
  ROLL    — does it roll on a flat surface?
  CONTAIN — can it hold/contain another object?
  STRIKE  — can you use it to strike/hit something?

Each action returns [success, force_feedback, stability, precision] → 4-dim.
36 objects × 6 actions × 4 dims = 864 raw values.
Averaged per action → 36 objects × 6 action summaries → then flattened to 24-dim vector.

The functional fingerprint reveals what an object IS by what it AFFORDS.
"""

import numpy as np
from typing import Dict, List, Tuple
from genesis_objects import GENESIS_OBJECTS, N_OBJECTS


# ═══════════════════════════════════════════════════════════
# Material inference
# ═══════════════════════════════════════════════════════════

def infer_material(obj_info: dict) -> dict:
    """Infer material properties from object category, shape, and name.

    Returns {hardness, density, fragility, is_hollow, is_soft, is_edible}
    each in [0, 1].
    """
    cat = obj_info['category']
    name = obj_info['name']
    shape = obj_info['shape']

    # Defaults by category
    if cat == 'fruit':
        hardness, density, fragility, hollow, soft, edible = 0.3, 0.4, 0.2, False, 0.7, True
    elif cat == 'container':
        if shape == 'goblet' or '玻璃' in name:
            hardness, density, fragility, hollow, soft, edible = 0.7, 0.5, 0.9, True, 0.0, False
        elif '瓷' in name or '陶' in name:
            hardness, density, fragility, hollow, soft, edible = 0.8, 0.6, 0.8, True, 0.0, False
        elif '木' in name:
            hardness, density, fragility, hollow, soft, edible = 0.5, 0.4, 0.3, True, 0.1, False
        else:
            hardness, density, fragility, hollow, soft, edible = 0.6, 0.5, 0.5, True, 0.0, False
    elif cat == 'utensil':
        if '银' in name or '叉' in name or '刀' in name:
            hardness, density, fragility, hollow, soft, edible = 0.9, 0.8, 0.1, False, 0.0, False
        elif '木' in name or '竹' in name or '筷' in name:
            hardness, density, fragility, hollow, soft, edible = 0.5, 0.4, 0.2, False, 0.1, False
        else:
            hardness, density, fragility, hollow, soft, edible = 0.7, 0.6, 0.3, False, 0.0, False
    elif cat == 'food':
        hardness, density, fragility, hollow, soft, edible = 0.2, 0.3, 0.5, False, 0.9, True
    elif cat == 'decor':
        if '蜡' in name:
            hardness, density, fragility, hollow, soft, edible = 0.1, 0.2, 0.6, False, 0.8, False
        elif '花' in name:
            hardness, density, fragility, hollow, soft, edible = 0.7, 0.5, 0.9, True, 0.0, False
        elif '书' in name:
            hardness, density, fragility, hollow, soft, edible = 0.2, 0.3, 0.4, False, 0.6, False
        elif '钟' in name:
            hardness, density, fragility, hollow, soft, edible = 0.6, 0.5, 0.7, False, 0.0, False
        else:
            hardness, density, fragility, hollow, soft, edible = 0.5, 0.4, 0.5, False, 0.2, False
    elif cat == 'tool':
        if '锤' in name:
            hardness, density, fragility, hollow, soft, edible = 0.9, 0.9, 0.1, False, 0.0, False
        elif '剪' in name or '刀' in name:
            hardness, density, fragility, hollow, soft, edible = 0.9, 0.7, 0.2, False, 0.0, False
        elif '铅' in name:
            hardness, density, fragility, hollow, soft, edible = 0.3, 0.3, 0.8, False, 0.2, False
        elif '尺' in name:
            hardness, density, fragility, hollow, soft, edible = 0.4, 0.4, 0.5, False, 0.1, False
        else:
            hardness, density, fragility, hollow, soft, edible = 0.8, 0.7, 0.2, False, 0.0, False
    else:
        hardness, density, fragility, hollow, soft, edible = 0.5, 0.5, 0.3, False, 0.3, False

    return {'hardness': hardness, 'density': density, 'fragility': fragility,
            'is_hollow': hollow, 'is_soft': soft, 'is_edible': edible}


# ═══════════════════════════════════════════════════════════
# Action outcome functions
# ═══════════════════════════════════════════════════════════

def _norm(x, lo=0.0, hi=1.0):
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def action_grasp(obj: dict, mat: dict) -> np.ndarray:
    """Can a human hand pick this up easily?

    Success depends on: size (smaller=easier), shape (spherical=harder if large,
    cylindrical=grippable if thin), presence of handle/edge.
    """
    shape = obj['shape']
    size = obj['size']

    if shape == 'sphere':
        r = size[0]
        success = 1.0 if r < 0.04 else max(0.2, 1.0 - (r - 0.04) * 15)
        force = r * 5  # need more force for bigger spheres
        stability = 0.7 if r < 0.03 else 0.4  # small spheres are secure in hand
        precision = 0.5

    elif shape == 'capsule':
        r, h = size[0], size[1]
        success = 1.0 if r < 0.03 else 0.7
        force = r * 5
        stability = 0.8  # elongated = easy to hold
        precision = 0.6

    elif shape == 'cylinder':
        r = size[0]
        if len(size) > 1:
            h = size[1]
            aspect = h / (2 * r + 1e-8)
            if aspect > 2:  # long and thin = good handle
                success = 0.95
                force = r * 3
                stability = 0.9
                precision = 0.9
            else:  # stubby cylinder = harder
                success = 0.7 if r < 0.04 else 0.4
                force = r * 6
                stability = 0.5
                precision = 0.5
        else:
            success = 0.7
            force = 0.3
            stability = 0.5
            precision = 0.5

    elif shape in ('bowl', 'goblet'):
        success = 0.8  # can grip rim or stem
        force = 0.4
        stability = 0.6
        precision = 0.7

    elif shape == 'box':
        if len(size) >= 3:
            w, d, h = size[0], size[1] if len(size) > 1 else size[0], size[2] if len(size) > 2 else size[0]
            thinnest = min(w, d, h)
            largest = max(w, d, h)
            if thinnest < 0.02 and largest > 0.08:  # flat and wide = hard to pick up
                success = 0.3
                force = 0.5
                stability = 0.3
                precision = 0.8  # but precise for sliding
            else:
                success = 0.7 if largest < 0.1 else 0.5
                force = min(largest * 3, 1.0)
                stability = 0.6
                precision = 0.5
        else:
            success = 0.6
            force = 0.5
            stability = 0.5
            precision = 0.5

    elif shape in ('stick', 'spoon', 'fork', 'knife'):
        success = 0.9  # long thin objects have natural handles
        force = 0.2
        stability = 0.9
        precision = 0.95

    elif shape in ('hammer', 'scissors'):
        success = 0.85  # designed to be held
        force = 0.6
        stability = 0.85
        precision = 0.8

    elif shape in ('key', 'lamp'):
        success = 0.9
        force = 0.2
        stability = 0.7
        precision = 0.6

    else:
        success = 0.5
        force = 0.5
        stability = 0.5
        precision = 0.5

    # Fragility penalty: fragile objects require more care
    precision += mat['fragility'] * 0.3
    success -= mat['fragility'] * 0.2

    return np.array([_norm(success), _norm(force), _norm(stability), _norm(precision)])


def action_pour(obj: dict, mat: dict) -> np.ndarray:
    """Can you pour liquid from this object?

    Needs: a cavity (hollow), an opening at top, rigid walls.
    """
    shape = obj['shape']

    if shape == 'cylinder':
        r = obj['size'][0]
        h = obj['size'][1] if len(obj['size']) > 1 else r * 2
        if mat['is_hollow'] and h > r * 1.5:
            success = 0.95  # classic cup shape
            force = 0.3
            stability = 0.9
            precision = 0.9
        elif mat['is_hollow']:
            success = 0.6  # short cylinder, can pour but messy
            force = 0.4
            stability = 0.6
            precision = 0.5
        else:
            success = 0.0  # solid cylinder can't hold liquid
            force = 0.0
            stability = 0.0
            precision = 0.0

    elif shape == 'bowl':
        success = 0.8 if mat['is_hollow'] else 0.0
        force = 0.4
        stability = 0.7  # wide opening = less stable pour
        precision = 0.6

    elif shape == 'goblet':
        success = 0.9 if mat['is_hollow'] else 0.0
        force = 0.2  # stem makes it easy to tip
        stability = 0.8
        precision = 0.85

    elif shape == 'box':
        if mat['is_hollow']:
            w = obj['size'][0]
            d = obj['size'][1] if len(obj['size']) > 1 else w
            h = obj['size'][2] if len(obj['size']) > 2 else w
            if h > min(w, d):  # tall box
                success = 0.5
                force = 0.6
                stability = 0.5
                precision = 0.4
            else:
                success = 0.3
                force = 0.5
                stability = 0.3
                precision = 0.3
        else:
            success = 0.0
            force = 0.0
            stability = 0.0
            precision = 0.0

    else:
        # Spheres, capsules, sticks, etc. can't hold liquid
        success = 0.0
        force = 0.0
        stability = 0.0
        precision = 0.0

    return np.array([_norm(success), _norm(force), _norm(stability), _norm(precision)])


def action_cut(obj: dict, mat: dict) -> np.ndarray:
    """Can a knife cut through this object?

    Success depends on softness. Hard/metal objects resist cutting.
    """
    soft = mat['is_soft']
    hard = mat['hardness']
    edible = mat['is_edible']

    if soft > 0.6:
        success = 0.95  # bread, cheese, cake — very cuttable
        force = 0.2
        stability = 0.8
        precision = 0.9
    elif soft > 0.4:
        success = 0.7  # fruits
        force = 0.4
        stability = 0.7
        precision = 0.7
    elif hard < 0.4:
        success = 0.5  # soft-ish non-food (candle, pencil)
        force = 0.5
        stability = 0.6
        precision = 0.6
    elif hard < 0.7:
        success = 0.2  # wood — cuttable with effort
        force = 0.8
        stability = 0.5
        precision = 0.4
    else:
        success = 0.0  # metal, ceramic, glass — not cuttable by knife
        force = 0.0
        stability = 0.0
        precision = 0.0

    # Edible things are cut for preparation → higher precision demand
    if edible:
        precision += 0.1

    return np.array([_norm(success), _norm(force), _norm(stability), _norm(precision)])


def action_roll(obj: dict, mat: dict) -> np.ndarray:
    """If placed on a flat surface and pushed, does it roll?

    Spheres roll perfectly, capsules roll along long axis, cylinders roll,
    boxes slide.
    """
    shape = obj['shape']

    if shape == 'sphere':
        success = 1.0
        force = 0.1  # very little force needed
        stability = 0.0  # rolls away! unstable
        precision = 0.0  # can't control where it goes

    elif shape == 'capsule':
        success = 0.8
        force = 0.2
        stability = 0.3
        precision = 0.2  # rolls along long axis only

    elif shape == 'cylinder':
        r = obj['size'][0]
        h = obj['size'][1] if len(obj['size']) > 1 else r * 2
        if h > r * 3:  # long cylinder = good roller
            success = 0.9
            force = 0.2
            stability = 0.2  # might roll off
            precision = 0.3
        else:
            success = 0.6  # short cylinder = rolls but falls over
            force = 0.3
            stability = 0.3
            precision = 0.2

    elif shape in ('bowl', 'goblet'):
        success = 0.1  # might spin, doesn't truly roll
        force = 0.5
        stability = 0.8  # stays put
        precision = 0.5

    elif shape == 'box':
        success = 0.0  # slides, doesn't roll
        force = 0.8  # lots of friction
        stability = 1.0  # very stable
        precision = 0.0

    elif shape in ('stick', 'spoon', 'fork', 'knife', 'hammer', 'scissors', 'key', 'lamp'):
        success = 0.1  # might have some cylindrical parts
        force = 0.4
        stability = 0.9
        precision = 0.1

    else:
        success = 0.2
        force = 0.5
        stability = 0.7
        precision = 0.2

    # Heavy objects roll with more force
    force += mat['density'] * 0.3

    return np.array([_norm(success), _norm(force), _norm(stability), _norm(precision)])


def action_contain(obj: dict, mat: dict) -> np.ndarray:
    """Can this object hold/contain another object (or liquid)?

    Needs a cavity, rigid walls, and an opening.
    """
    shape = obj['shape']

    if shape == 'cylinder':
        r = obj['size'][0]
        h = obj['size'][1] if len(obj['size']) > 1 else r * 2
        if mat['is_hollow']:
            volume = r * r * h  # approximate
            success = _norm(volume, 0.001, 0.01)
            force = 0.2  # easy to place things in
            stability = 0.9 if h > r else 0.6  # tall = items stay in
            precision = 0.8
        else:
            success = 0.0
            force = 0.0
            stability = 0.0
            precision = 0.0

    elif shape == 'bowl':
        if mat['is_hollow']:
            r = obj['size'][0]
            success = 0.9
            force = 0.2
            stability = 0.7  # wide opening = items can fall out
            precision = 0.7
        else:
            success = 0.0
            force = 0.0
            stability = 0.0
            precision = 0.0

    elif shape == 'goblet':
        if mat['is_hollow']:
            success = 0.7  # narrower than bowl
            force = 0.2
            stability = 0.9  # deep bowl = items stay
            precision = 0.8
        else:
            success = 0.0
            force = 0.0
            stability = 0.0
            precision = 0.0

    elif shape == 'box':
        if mat['is_hollow']:
            if len(obj['size']) >= 3:
                w, d, h = obj['size'][0], obj['size'][1], obj['size'][2]
                if h > 0.03:  # has depth
                    success = 0.8
                    force = 0.3
                    stability = 0.9
                    precision = 0.8
                else:  # flat box = tray, can hold flat things
                    success = 0.5
                    force = 0.3
                    stability = 0.6
                    precision = 0.6
            else:
                success = 0.5
                force = 0.3
                stability = 0.7
                precision = 0.6
        else:
            # Solid box — can hold things ON TOP of it (like a table)
            success = 0.4  # can be used as surface
            force = 0.3
            stability = 0.8  # flat surface is stable
            precision = 0.5

    else:
        # Spheres, sticks, etc. — can't contain
        success = 0.0
        force = 0.0
        stability = 0.0
        precision = 0.0

    # Fragile containers require more precision
    precision += mat['fragility'] * 0.2

    return np.array([_norm(success), _norm(force), _norm(stability), _norm(precision)])


def action_strike(obj: dict, mat: dict) -> np.ndarray:
    """Can you use this object to strike/hit something effectively?

    Need: high density, rigidity, not fragile, suitable shape.
    """
    shape = obj['shape']
    hard = mat['hardness']
    dense = mat['density']
    fragile = mat['fragility']

    # Base score from material properties
    if hard > 0.7 and dense > 0.6 and fragile < 0.3:
        suitability = 0.9  # hammer, wrench — perfect tools
    elif hard > 0.6 and dense > 0.4 and fragile < 0.5:
        suitability = 0.6  # rolling pin, heavy bottle — improvised tools
    elif hard > 0.4 and not mat['is_soft']:
        suitability = 0.3  # book, cutting board — blunt impact
    else:
        suitability = 0.0  # bread, flower — useless as weapons

    # Shape bonus/penalty
    if shape in ('hammer',):
        suitability = min(1.0, suitability + 0.2)  # designed for striking
    elif shape in ('cylinder', 'stick'):
        if obj['size'][0] < 0.03 and len(obj['size']) > 1 and obj['size'][1] > 0.1:
            suitability = min(1.0, suitability + 0.1)  # long thin = whip-like

    success = suitability
    force = dense * hard  # impact force
    stability = 0.7 if shape not in ('sphere', 'capsule') else 0.4  # grip matters
    precision = 0.6 if shape not in ('sphere',) else 0.3

    # Fragile objects break on impact → terrible for striking
    if fragile > 0.7:
        success *= 0.3

    return np.array([_norm(success), _norm(force), _norm(stability), _norm(precision)])


# ═══════════════════════════════════════════════════════════
# Main oracle
# ═══════════════════════════════════════════════════════════

ACTION_FUNCTIONS = {
    'grasp': action_grasp,
    'pour': action_pour,
    'cut': action_cut,
    'roll': action_roll,
    'contain': action_contain,
    'strike': action_strike,
}

ACTION_NAMES_CN = {
    'grasp': '抓取', 'pour': '倾倒', 'cut': '切割',
    'roll': '滚动', 'contain': '盛放', 'strike': '敲击',
}


def compute_functional_fingerprint(obj_id: int) -> np.ndarray:
    """Compute the 24-dim functional fingerprint for an object.

    Returns vector of shape (24,) — 6 actions × 4 outcome dims per action.
    """
    obj = GENESIS_OBJECTS[obj_id]
    mat = infer_material(obj)

    outcomes = []
    for action_name in ['grasp', 'pour', 'cut', 'roll', 'contain', 'strike']:
        fn = ACTION_FUNCTIONS[action_name]
        result = fn(obj, mat)  # shape (4,)
        outcomes.append(result)

    return np.concatenate(outcomes)  # (24,)


def compute_all_fingerprints() -> Dict[int, np.ndarray]:
    """Compute functional fingerprints for all 36 objects.

    Returns {obj_id: functional_vector (24-dim)}.
    """
    return {oid: compute_functional_fingerprint(oid) for oid in range(N_OBJECTS)}


def compute_functional_similarity_matrix() -> np.ndarray:
    """Compute pairwise cosine similarity of functional fingerprints.

    Returns (36, 36) matrix.
    """
    fps = compute_all_fingerprints()
    X = np.stack([fps[i] for i in range(N_OBJECTS)])
    X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    return X_norm @ X_norm.T


def cluster_by_function(lambda_threshold: float = 0.15) -> dict:
    """Cluster objects by functional fingerprint using DP-Means.

    Returns {sym_id: [obj_ids]} grouping and per-object assignments.
    """
    from streaming_cluster import StreamingDPMeans
    fps = compute_all_fingerprints()

    dpm = StreamingDPMeans(lambda_threshold=lambda_threshold, dim=24, metric='cosine')
    dpm.batch_fit(fps)
    return {
        'groups': dpm.get_sym_to_objs(),
        'assignments': dpm.get_obj_to_sym(),
        'n_clusters': dpm.n_clusters,
        'stats': dpm.get_stats(),
    }


def get_functional_category_accuracy() -> dict:
    """How well do functional clusters match ground-truth categories?

    Returns per-category accuracy and confusion matrix.
    """
    fps = compute_all_fingerprints()
    result = cluster_by_function(lambda_threshold=0.12)

    # Map each functional cluster to its dominant category
    from collections import Counter
    cluster_to_cat = {}
    for sym, objs in result['groups'].items():
        cats = [GENESIS_OBJECTS[o]['category'] for o in objs]
        cluster_to_cat[sym] = Counter(cats).most_common(1)[0][0]

    # Accuracy: fraction of objects whose functional cluster matches ground truth
    correct = 0
    confusion = {}
    for oid in range(N_OBJECTS):
        func_sym = result['assignments'].get(oid)
        true_cat = GENESIS_OBJECTS[oid]['category']
        pred_cat = cluster_to_cat.get(func_sym, '?')
        if true_cat == pred_cat:
            correct += 1
        confusion[(true_cat, pred_cat)] = confusion.get((true_cat, pred_cat), 0) + 1

    return {
        'accuracy': correct / N_OBJECTS,
        'n_clusters': result['n_clusters'],
        'confusion': confusion,
        'cluster_to_cat': cluster_to_cat,
    }


# ═══════════════════════════════════════════════════════════
# Display
# ═══════════════════════════════════════════════════════════

def describe_object(obj_id: int) -> str:
    """Human-readable functional description of an object."""
    fp = compute_functional_fingerprint(obj_id)
    obj = GENESIS_OBJECTS[obj_id]

    best_actions = []
    for i, action in enumerate(['grasp', 'pour', 'cut', 'roll', 'contain', 'strike']):
        success = fp[i * 4]  # first dim is success
        if success > 0.7:
            best_actions.append(ACTION_NAMES_CN[action])

    name = obj['name']
    if best_actions:
        return f'{name}: 擅长 {"、".join(best_actions)}'
    return f'{name}: 无突出功能特征'


if __name__ == '__main__':
    # Quick demo
    print('Functional fingerprints (24-dim):')
    print('=' * 60)

    for oid in [0, 6, 12, 18, 24, 30, 32]:
        print(f'  {describe_object(oid)}')

    print(f'\nClustering by function:')
    acc = get_functional_category_accuracy()
    print(f'  Accuracy vs ground truth: {acc["accuracy"]:.1%}')
    print(f'  Clusters: {acc["n_clusters"]}')
    for sym, cat in sorted(acc['cluster_to_cat'].items()):
        print(f'    sym_{sym} → {cat}')
