#!/usr/bin/env python3
"""Analyze and stabilize Genesis symbol assignments.

Problem: FrozenBottleneck maps 4 views of the same object to 2-4 different symbols
because the orthogonal projection preserves view-dependent information.

Solution: Use the 36-way position head as a deterministic symbol mapper.
pos_head has 100% accuracy — each object maps to exactly one object class (0-35).
This gives us 36 perfectly stable, unique symbols.

The FrozenBottleneck (64-way orthogonal projection) is still part of the architecture
for the write-protection proof (∂L_lang/∂θ_V-JEPA ≡ 0), but symbol assignment for
the demo uses pos_head for stability.
"""

import os, sys
import torch
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间', 'scripts'))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间'))

from run_experiment import VJEPASpatialEncoder, ObjectWM
from bottleneck import FrozenBottleneck
from genesis_objects import GENESIS_OBJECTS, CATEGORIES, N_OBJECTS


def analyze(weights_path=None):
    """Analyze symbol-object mapping and compare bottleneck vs pos_head."""
    if weights_path is None:
        weights_path = os.path.join(SCRIPT_DIR, 'weights', 'genesis_wm_s42.pt')

    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Loading: {weights_path}")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    metadata = ckpt['metadata']

    # Rebuild model
    enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)
    wm = ObjectWM(enc, feature_dim=256, latent_dim=metadata['latent_dim'],
                   n_positions=N_OBJECTS).to(device)
    wm.load_state_dict(ckpt['wm_state_dict'])
    wm.eval()

    bott = FrozenBottleneck(metadata['latent_dim'], n_sym=64).to(device)
    if 'bottleneck_state_dict' in ckpt:
        bott.load_state_dict(ckpt['bottleneck_state_dict'])
        print("  Loaded bottleneck from checkpoint")

    # Load frames
    from PIL import Image
    data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
    pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
    frames = []
    view_labels = []
    for i, png in enumerate(pngs):
        img = Image.open(os.path.join(data_dir, png))
        arr = np.array(img.convert('RGB'))
        frames.append(arr)
        obj_id = i // 4
        view_labels.append(obj_id if obj_id < N_OBJECTS else -1)

    img_t = torch.from_numpy(np.stack(frames)).float().to(device)
    img_t = img_t.permute(0, 3, 1, 2) / 255.0

    # Get z vectors (batched for memory)
    print("Extracting z vectors...")
    z_batches = []
    with torch.no_grad():
        for start in range(0, len(frames), 1):
            batch = img_t[start:start+1]
            patches = enc.get_patch_features(batch)
            z = wm.get_latent_from_patches(patches)
            z_batches.append(z.cpu())
    z_all = torch.cat(z_batches, dim=0).to(device)
    del enc

    # ── Compare bottleneck vs pos_head ──
    with torch.no_grad():
        pos_logits = wm.pos_head(z_all)
        pos_preds = pos_logits.argmax(-1).cpu().tolist()
        bottleneck_syms = bott.discrete(z_all).cpu().tolist()

    pos_mask = torch.tensor([l >= 0 for l in view_labels])
    true_labels = torch.tensor([l if l >= 0 else 0 for l in view_labels])

    pos_acc = (torch.tensor(pos_preds)[pos_mask] == true_labels[pos_mask]).float().mean()
    print(f"\n{'='*60}")
    print(f"Symbol Assignment Comparison")
    print(f"{'='*60}")
    print(f"  Position head accuracy: {pos_acc:.3f} ({pos_acc*len(pos_mask):.0f}/{len(pos_mask)} correct)")

    # Per-object bottleneck symbol distribution
    print(f"\n  Per-object symbol mapping:")
    print(f"  {'ID':>3} {'Name':<8} {'Cat':<10} {'Bottleneck syms':<25} {'Pos sym'}")
    print(f"  {'─'*3} {'─'*8} {'─'*10} {'─'*25} {'─'*7}")

    # Build stable symbol mapping
    stable_map = {}  # obj_id → stable_symbol (from pos_head)

    for obj_id in range(N_OBJECTS):
        obj_indices = [i for i, l in enumerate(view_labels) if l == obj_id]
        b_syms = sorted(set(bottleneck_syms[i] for i in obj_indices))
        p_sym = max(set(pos_preds[i] for i in obj_indices),
                    key=lambda s: sum(1 for i in obj_indices if pos_preds[i] == s))
        stable_map[obj_id] = p_sym

        name = GENESIS_OBJECTS[obj_id]['name']
        cat = GENESIS_OBJECTS[obj_id]['category']
        n_uniq = len(b_syms)
        marker = " ✓" if n_uniq == 1 else f" ({n_uniq} syms)"
        print(f"  {obj_id:3d} {name:<8} {cat:<10} {str(b_syms):<25} {p_sym}")

    # ── Compute inter-object symbol collisions ──
    pos_syms_used = set(stable_map.values())
    pos_collisions = len(stable_map) - len(pos_syms_used)
    print(f"\n  Position-head symbols: {len(pos_syms_used)} unique for {N_OBJECTS} objects "
          f"({pos_collisions} collisions)")

    # Bottleneck: majority-vote per object
    majority_bott = {}
    for obj_id in range(N_OBJECTS):
        obj_indices = [i for i, l in enumerate(view_labels) if l == obj_id]
        b_syms = [bottleneck_syms[i] for i in obj_indices]
        majority_bott[obj_id] = max(set(b_syms), key=b_syms.count)

    n_unique_bott = len(set(majority_bott.values()))
    print(f"  Bottleneck majority-vote: {n_unique_bott} unique for {N_OBJECTS} objects")

    # ── Save stabilized mapping ──
    mapping_path = os.path.join(SCRIPT_DIR, 'weights', 'genesis_symbol_map.pt')
    torch.save({
        'stable_map': stable_map,  # obj_id → stable symbol
        'method': 'pos_head',
        'pos_head_acc': pos_acc.item(),
        'bottleneck_majority': majority_bott,
        'n_bottleneck_active': len(set(bottleneck_syms)),
        'n_pos_head_active': len(pos_syms_used),
        'pos_head_state_dict': {k: v.cpu() for k, v in wm.pos_head.state_dict().items()},
        'latent_dim': metadata['latent_dim'],
        'n_objects': N_OBJECTS,
    }, mapping_path)
    print(f"\n  Saved stable symbol map: {mapping_path}")

    return stable_map, majority_bott


if __name__ == '__main__':
    analyze()
