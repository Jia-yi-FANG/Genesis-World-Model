#!/usr/bin/env python3
"""Causal reasoning experiment: 主动探索 → 因果知识涌现.

3-Phase protocol:
  Phase 1 — Passive observation: watch 20 human demos, learn initial causal model
  Phase 2 — Free exploration: 50 steps of curiosity-driven interaction
  Phase 3 — Generalization test: 8 hold-out objects, measure prediction accuracy

Key hypothesis: after exploration, CausalPredictor can predict action success
for novel objects better than chance (0.50), purely from visual z-vector +
physical feedback. Semantic z-space enables cross-object generalization.

Usage:
    python3 run_causal_experiment.py
"""

import os, sys
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(SCRIPT_DIR)
for p in [SCRIPT_DIR,
          os.path.join(PARENT, 'demo', 'src'),
          os.path.join(PARENT, '成熟wm', '连续空间', 'scripts'),
          os.path.join(PARENT, '成熟wm', '连续空间')]:
    if os.path.isdir(p):
        sys.path.insert(0, p)

from genesis_objects import GENESIS_OBJECTS, N_OBJECTS, CATEGORIES
from causal_predictor import CausalPredictor, run_physics_oracle, ACTION_NAMES
from active_explorer import CuriosityExplorer


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_object_z_vectors(device='mps'):
    """Load object z-vectors from cached WM precomputation."""
    import torch
    from run_experiment import VJEPASpatialEncoder, ObjectWM
    from PIL import Image

    ckpt_path = os.path.join(SCRIPT_DIR, 'weights', 'genesis_wm_semantic_s42.pt')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)
    wm = ObjectWM(enc, feature_dim=256, latent_dim=32, n_positions=N_OBJECTS).to(device)
    wm.load_state_dict(ckpt['wm_state_dict'])
    wm.eval()

    data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
    pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
    obj_z = {}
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
        if oid not in obj_z:
            obj_z[oid] = []
        obj_z[oid].append(mu.squeeze(0).cpu().numpy())

    # Average across 4 views, normalize
    avg_z = {}
    for oid, zs in obj_z.items():
        z = np.mean(zs, axis=0)
        avg_z[oid] = z / (np.linalg.norm(z) + 1e-8)

    return avg_z


def run_experiment(seed: int = 42, exploration_mode: str = 'curiosity'):
    """Run the full 3-phase causal reasoning experiment.

    Args:
        seed: random seed
        exploration_mode: 'curiosity' (default) or 'random' (baseline)
    """
    """Run the full 3-phase causal reasoning experiment."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = get_device()
    print(f'Device: {device}')
    print('╔══════════════════════════════════════════════════════╗')
    print('║  主动探索 + 因果推理 实验                              ║')
    print('║  36 objects × 6 actions + 3-phase protocol           ║')
    print('╚══════════════════════════════════════════════════════╝')
    print()

    # ── Load z vectors ──
    print('[0/3] Loading object z-vectors...')
    obj_z = load_object_z_vectors(device)
    print(f'  Loaded {len(obj_z)} object z-vectors (32-dim)')

    # ── Split: 28 train + 8 hold-out ──
    all_ids = list(range(N_OBJECTS))
    np.random.shuffle(all_ids)
    train_ids = sorted(all_ids[:28])
    holdout_ids = sorted(all_ids[28:])

    train_cats = set(GENESIS_OBJECTS[o]['category'] for o in train_ids)
    holdout_cats = set(GENESIS_OBJECTS[o]['category'] for o in holdout_ids)
    print(f'  Train: {len(train_ids)} objects, categories={train_cats}')
    print(f'  Hold-out: {len(holdout_ids)} objects, categories={holdout_cats}')
    print(f'  Hold-out objects: {[GENESIS_OBJECTS[o]["name"] for o in holdout_ids]}')

    # ── Init model ──
    predictor = CausalPredictor(z_dim=32, n_actions=6, hidden_dim=64).to(device)
    explorer = CuriosityExplorer(predictor, device=device)

    # ═══════════════════════════════════════════════════════
    # Phase 1: Passive observation
    # ═══════════════════════════════════════════════════════
    print(f'\n{"="*60}')
    print('Phase 1: 被动观察 (20 组人类演示)')
    print(f'{"="*60}')

    # Select one object per category for diverse demonstrations
    demo_ids = []
    seen_cats = set()
    for oid in train_ids:
        cat = GENESIS_OBJECTS[oid]['category']
        if cat not in seen_cats:
            demo_ids.append(oid)
            seen_cats.add(cat)
        if len(demo_ids) >= 6:
            break
    demo_ids = demo_ids[:5]  # 5 diverse objects across categories
    for oid in demo_ids:
        name = GENESIS_OBJECTS[oid]['name']
        cat = GENESIS_OBJECTS[oid]['category']
        for act in range(6):
            outcome = run_physics_oracle(oid, act)
            status = '✓' if outcome['success'] else '✗'
            print(f'  演示: {status} {ACTION_NAMES[act]} {name} ({cat}) '
                  f'force={outcome["force"]:.2f} stability={outcome["stability"]:.2f}')
            explorer.record_experience(
                oid, act, outcome, obj_z[oid],
                uncertainty_before=1.0)

    p1_stats = explorer.train_on_experiences(epochs=50, verbose=True)
    p1_acc = explorer.evaluate(obj_z, train_ids)['accuracy']
    print(f'\n  Phase 1 完成: {len(explorer.experiences)} 组经验, '
          f'训练准确率={p1_acc:.3f}')

    # ═══════════════════════════════════════════════════════
    # Phase 2: Free exploration
    # ═══════════════════════════════════════════════════════
    print(f'\n{"="*60}')
    print('Phase 2: 自由探索 (50 步好奇心驱动)')
    print(f'{"="*60}')

    n_steps = 50
    step_acc = []
    step_uncertainty = []

    for step in range(n_steps):
        # Select (object, action) — curiosity-driven or random
        if exploration_mode == 'random':
            oid = np.random.choice(train_ids)
            act = np.random.randint(0, 6)
            u_before = 0.5
        else:
            oid, act, u_before = explorer.select_action(
                obj_z, train_ids, exclude_tried=False)

        # Execute
        outcome = run_physics_oracle(oid, act)
        explorer.record_experience(oid, act, outcome, obj_z[oid], u_before)

        # Train every 10 steps
        if (step + 1) % 10 == 0:
            explorer.train_on_experiences(epochs=15, verbose=False)
            acc = explorer.evaluate(obj_z, train_ids)['accuracy']
            step_acc.append((step + 1, acc))

            # Track average uncertainty
            uncertainties = explorer.compute_all_uncertainties(obj_z, train_ids)
            avg_u = np.mean(list(uncertainties.values()))
            step_uncertainty.append((step + 1, avg_u))

        name = GENESIS_OBJECTS[oid]['name']
        status = '✓' if outcome['success'] else '✗'
        if (step + 1) % 10 == 0:
            print(f'  step {step+1:3d}/{n_steps}: {status} {ACTION_NAMES[act]} {name:<6} '
                  f'(U={u_before:.4f})  train_acc={step_acc[-1][1]:.3f}  '
                  f'avg_U={step_uncertainty[-1][1]:.4f}')

    # Final training
    print(f'\n  Final training pass...')
    explorer.train_on_experiences(epochs=30, verbose=True)

    p2_stats = explorer.get_exploration_stats()
    p2_acc = explorer.evaluate(obj_z, train_ids)['accuracy']
    print(f'\n  Phase 2 完成: {p2_stats["n_experiences"]} 组经验, '
          f'{p2_stats["n_discoveries"]} 次发现, '
          f'探索效率={p2_stats["discovery_rate"]:.3f}')

    # ═══════════════════════════════════════════════════════
    # Phase 3: Generalization test
    # ═══════════════════════════════════════════════════════
    print(f'\n{"="*60}')
    print('Phase 3: 泛化测试 (8 个留出物品)')
    print(f'{"="*60}')

    # Baseline: random chance
    p3_results = explorer.evaluate(obj_z, holdout_ids)
    p3_per_cat = p3_results['per_category']
    p3_per_act = p3_results['per_action']

    print(f'\n  留出物品泛化准确率: {p3_results["accuracy"]:.3f} '
          f'({p3_results["correct"]}/{p3_results["total"]})')
    print(f'  随机基线: 0.500')
    print(f'  提升: {p3_results["accuracy"] - 0.5:+.3f}')

    print(f'\n  按类别:')
    for cat, acc in sorted(p3_per_cat.items()):
        cat_cn = {'fruit': '水果', 'container': '容器', 'utensil': '餐具',
                  'food': '食物', 'decor': '摆件', 'tool': '工具'}.get(cat, cat)
        print(f'    {cat_cn}: {acc:.3f}')

    print(f'\n  按动作:')
    for act, acc in sorted(p3_per_act.items()):
        print(f'    {ACTION_NAMES[act]}: {acc:.3f}')

    # ── Detailed predictions ──
    print(f'\n  逐物品预测:')
    for oid in holdout_ids:
        name = GENESIS_OBJECTS[oid]['name']
        cat = GENESIS_OBJECTS[oid]['category']
        z = torch.tensor(obj_z[oid], dtype=torch.float32, device=device)
        preds = []
        truths = []
        for act in range(6):
            outcome = run_physics_oracle(oid, act)
            with torch.no_grad():
                p = predictor.forward(z.unsqueeze(0),
                                      torch.tensor([act], device=device)).item()
            preds.append(p > 0.5)
            truths.append(outcome['success'])
        correct = sum(p == t for p, t in zip(preds, truths))
        pred_str = ' '.join(f'{ACTION_NAMES[a]}={"✓" if preds[a] else "✗"}'
                            for a in range(6))
        print(f'    {name:<6} ({cat:9s}): {correct}/6 correct  [{pred_str}]')

    # ═══════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════
    print(f'\n{"="*60}')
    print('实验总结')
    print(f'{"="*60}')
    print(f'  Phase 1 (被动):  {len(demo_ids)*6} 组演示, 训练后在训集 ACC={p1_acc:.3f}')
    print(f'  Phase 2 (探索):  {p2_stats["n_experiences"]} 组交互, '
          f'探索效率={p2_stats["discovery_rate"]:.3f}')
    print(f'  Phase 3 (泛化):  ACC={p3_results["accuracy"]:.3f} '
          f'(vs 随机 0.500, Δ={p3_results["accuracy"]-0.5:+.3f})')

    # Uncertainty reduction
    u_before = np.mean(list(explorer.compute_all_uncertainties(obj_z, train_ids).values()))
    u_after = np.mean(list(explorer.compute_all_uncertainties(obj_z, holdout_ids).values()))
    print(f'  不确定性:       训练集 avg_U={u_before:.4f}, 留出集 avg_U={u_after:.4f}')

    return {
        'phase1_acc': p1_acc,
        'phase2_acc': p2_acc,
        'phase3_acc': p3_results['accuracy'],
        'phase3_per_category': p3_per_cat,
        'phase3_per_action': p3_per_act,
        'exploration_stats': p2_stats,
        'step_accuracy': step_acc,
        'step_uncertainty': step_uncertainty,
        'holdout_ids': holdout_ids,
        'train_ids': train_ids,
    }


def main():
    print('='*60)
    print('条件 A: 好奇心驱动探索')
    print('='*60)
    results_curiosity = run_experiment(seed=42, exploration_mode='curiosity')

    print('\n\n')
    print('='*60)
    print('条件 B: 随机探索 (消融基线)')
    print('='*60)
    results_random = run_experiment(seed=42, exploration_mode='random')

    print('\n\n')
    print('='*60)
    print('对比总结')
    print('='*60)
    print(f'  好奇心驱动: 泛化 ACC = {results_curiosity["phase3_acc"]:.3f}')
    print(f'  随机探索:   泛化 ACC = {results_random["phase3_acc"]:.3f}')
    delta = results_curiosity['phase3_acc'] - results_random['phase3_acc']
    print(f'  差异:       {delta:+.3f}')

    if delta > 0.03:
        print(f'\n  → 好奇心驱动提供 {delta:+.1%} 额外泛化收益')
    elif abs(delta) <= 0.03:
        print(f'\n  → 两种策略相当 (±3%以内) — 探索策略影响不大')
    else:
        print(f'\n  → 随机探索意外更好 — 可能需要调整好奇心参数')

    assert results_curiosity['phase3_acc'] > 0.55, \
        f"Curiosity generalization {results_curiosity['phase3_acc']:.3f} not above 0.55"

    return results_curiosity, results_random


if __name__ == '__main__':
    main()
