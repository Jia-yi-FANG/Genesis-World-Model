#!/usr/bin/env python3
"""Genesis → V-JEPA full pre-training pipeline.

Loads 148 rendered frames from Genesis kitchen (36 objects × 4 angles + 4 overviews),
encodes via V-JEPA ViT-L (frozen) → VAE → FrozenBottleneck, produces pretrained weights
with 36-way object classifier head.

Usage:
    /opt/homebrew/bin/python3.12 genesis_pretrain_full.py

Output:
    weights/genesis_wm_s42.pt  (~1.2GB, V-JEPA included)
"""

import os, sys
import time
import numpy as np
import torch
import torch.nn.functional as F

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GENESIS_DATA = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
GENESIS_WEIGHTS = os.path.join(SCRIPT_DIR, 'weights')

# V5 pipeline paths (for ObjectWM, VJEPASpatialEncoder)
V5_SCRIPTS = os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间', 'scripts')
V5_ROOT = os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间')
DEMO_SRC = os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src')
for p in [V5_SCRIPTS, V5_ROOT, DEMO_SRC]:
    if p not in sys.path:
        sys.path.insert(0, p)

from genesis_objects import GENESIS_OBJECTS, CATEGORIES, N_OBJECTS


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def load_frames(data_dir, n_objects=36, n_angles=4):
    """Load rendered PNG frames and reconstruct view labels.

    Frame naming: {idx:04d}_{name}.png
    First n_objects * n_angles frames are object views (obj_id = idx // n_angles).
    Remaining frames are overviews (label = -1).
    """
    from PIL import Image

    pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
    if not pngs:
        raise FileNotFoundError(f"No PNG frames in {data_dir}")

    frames = []
    view_labels = []

    for i, png in enumerate(pngs):
        img = Image.open(os.path.join(data_dir, png))
        arr = np.array(img.convert('RGB'))  # ensure RGB (drop alpha)
        frames.append(arr)

        obj_id = i // n_angles
        if obj_id < n_objects:
            view_labels.append(obj_id)
        else:
            view_labels.append(-1)  # overview

    n_obj_frames = sum(1 for l in view_labels if l >= 0)
    n_overview = sum(1 for l in view_labels if l < 0)
    print(f"  Loaded {len(frames)} frames: {n_obj_frames} object views + {n_overview} overviews")
    return frames, view_labels


def pretrain_genesis(pretrain_epochs=800, latent_dim=32, lr=1e-3, seed=42):
    """Full Genesis → V-JEPA → VAE → Bottleneck pre-training."""
    from run_experiment import VJEPASpatialEncoder, ObjectWM
    from bottleneck import FrozenBottleneck

    device = get_device()
    print(f"Device: {device}")
    os.makedirs(GENESIS_WEIGHTS, exist_ok=True)

    # ═══════════════════════════════════════════════════════════
    # 1. Load frames
    # ═══════════════════════════════════════════════════════════
    print(f"\n[1/5] Loading Genesis frames from {GENESIS_DATA}...")
    frames, view_labels = load_frames(GENESIS_DATA)

    img_t = torch.from_numpy(np.stack(frames)).float().to(device)
    img_t = img_t.permute(0, 3, 1, 2)  # (N, H, W, C) → (N, C, H, W)
    img_t = img_t / 255.0  # normalize to [0, 1]
    print(f"  Frame tensor: {img_t.shape}, range [{img_t.min():.3f}, {img_t.max():.3f}]")

    n_total = len(frames)
    pos_mask = torch.tensor([l >= 0 for l in view_labels], device=device)  # True for object frames
    n_object_frames = pos_mask.sum().item()

    # ═══════════════════════════════════════════════════════════
    # 2. V-JEPA patch features (frozen encoder, batched)
    # ═══════════════════════════════════════════════════════════
    print(f"\n[2/5] Precomputing V-JEPA patch features (batched, {n_total} frames)...")
    tmp_enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)

    # V-JEPA repeats each frame 16× for video input — too large for 148 frames.
    # Process in small batches to stay within GPU memory.
    batch_size = 1  # V-JEPA repeats frame 16× → 16×256 patches per frame, O(n²) attention
    patch_batches = []
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            batch = img_t[start:end]
            patches = tmp_enc.get_patch_features(batch)
            patch_batches.append(patches.cpu())
            print(f"  batch {start:3d}-{end:3d}/{n_total}  patches: {patches.shape}")

    patch_features = torch.cat(patch_batches, dim=0).to(device)
    print(f"  Total patches: {patch_features.shape}")

    # ═══════════════════════════════════════════════════════════
    # 3. Pretrain VAE + 36-way object classifier
    # ═══════════════════════════════════════════════════════════
    print(f"\n[3/5] Pretraining VAE + {N_OBJECTS}-way object head ({pretrain_epochs} epochs)...")
    torch.manual_seed(seed)

    enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)
    wm = ObjectWM(enc, feature_dim=256, latent_dim=latent_dim,
                   n_positions=N_OBJECTS).to(device)

    pos_labels = torch.tensor([l if l >= 0 else 0 for l in view_labels], device=device)

    opt = torch.optim.Adam(wm.parameters(), lr=lr)

    for ep in range(1, pretrain_epochs + 1):
        mu, logvar = wm.encode_from_patches(patch_features)
        z = wm.reparameterize(mu, logvar)
        recon_feat = wm.decode(z)

        with torch.no_grad():
            target = wm.get_features_from_patches(patch_features)

        recon_loss = F.mse_loss(recon_feat, target)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()

        # Position loss: only on object frames (mask out overviews)
        pos_logits = wm.pos_head(mu)  # (N, 36)
        pos_loss = (F.cross_entropy(pos_logits[pos_mask], pos_labels[pos_mask],
                                     reduction='none')).mean()

        loss = recon_loss + wm.beta * kl + 0.5 * pos_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 100 == 0 or ep == pretrain_epochs:
            with torch.no_grad():
                obj_logits = pos_logits[pos_mask]
                obj_labels_masked = pos_labels[pos_mask]
                pos_acc = (obj_logits.argmax(-1) == obj_labels_masked).float().mean()
            print(f"  epoch {ep:4d}/{pretrain_epochs}  "
                  f"recon={recon_loss.item():.4f}  kl={kl.item():.4f}  "
                  f"pos_acc={pos_acc.item():.3f}  "
                  f"loss={loss.item():.4f}")

    wm.eval()
    del tmp_enc

    # ═══════════════════════════════════════════════════════════
    # 4. FrozenBottleneck — verify symbol diversity
    # ═══════════════════════════════════════════════════════════
    print(f"\n[4/5] FrozenBottleneck — symbol diversity check...")
    bott = FrozenBottleneck(latent_dim, n_sym=64).to(device)
    with torch.no_grad():
        z_all = wm.get_latent_from_patches(patch_features)
        symbols = bott.discrete(z_all).cpu().tolist()
        # Per-object symbol usage (only object frames)
        z_obj = z_all[pos_mask]
        labels_obj = pos_labels[pos_mask].cpu()
        sym_obj = bott.discrete(z_obj).cpu()

    n_active = len(set(symbols))
    print(f"  Active symbols: {n_active}/64 (total {n_total} views)")
    print(f"  Object-view symbols: {len(set(sym_obj.tolist()))}/64")

    # Per-object symbol report
    print(f"\n  Per-object symbol assignment:")
    obj_to_syms = {}
    for i in range(len(sym_obj)):
        oid = labels_obj[i].item()
        s = sym_obj[i].item()
        obj_to_syms.setdefault(oid, set()).add(s)

    collisions = 0
    all_used = set()
    for oid in sorted(obj_to_syms.keys()):
        syms = obj_to_syms[oid]
        all_used |= syms
        name = GENESIS_OBJECTS[oid]['name']
        cat = GENESIS_OBJECTS[oid]['category']
        marker = ""
        if len(syms) > 1:
            marker = f" (multi-sym: {len(syms)})"
            collisions += 1
        print(f"    [{oid:2d}] {name:6s} ({cat:9s}): syms={sorted(syms)}{marker}")

    n_separated = N_OBJECTS - collisions
    print(f"\n  {n_separated}/{N_OBJECTS} objects have unique symbols")

    if n_active < N_OBJECTS:
        print(f"  ⚠  Only {n_active} active symbols for {N_OBJECTS} objects — "
              f"may need more epochs or higher latent_dim")

    # ═══════════════════════════════════════════════════════════
    # 5. Save weights
    # ═══════════════════════════════════════════════════════════
    print(f"\n[5/5] Saving weights to {GENESIS_WEIGHTS}...")
    save_path = os.path.join(GENESIS_WEIGHTS, 'genesis_wm_s42.pt')

    metadata = {
        'n_entities': N_OBJECTS,
        'n_positions': N_OBJECTS,
        'n_total_views': n_total,
        'n_object_views': n_object_frames,
        'latent_dim': latent_dim,
        'encoder_type': 'vjepa',
        'seed': seed,
        'feature_dim': 256,
        'scenario': 'genesis_kitchen',
        'n_symbols': 64,
        'n_categories': len(CATEGORIES),
        'view_labels': view_labels,
        'object_names': {i: GENESIS_OBJECTS[i]['name'] for i in range(N_OBJECTS)},
        'categories': {i: GENESIS_OBJECTS[i]['category'] for i in range(N_OBJECTS)},
    }

    torch.save({
        'wm_state_dict': {k: v.cpu() for k, v in wm.state_dict().items()},
        'bottleneck_state_dict': {k: v.cpu() for k, v in bott.state_dict().items()},
        'metadata': metadata,
    }, save_path)

    file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print(f"  Saved: {save_path} ({file_size_mb:.1f} MB)")
    return save_path, wm, bott, n_active


def main():
    print("╔══════════════════════════════════════════════════════╗")
    print("║  Genesis → V-JEPA Full Pre-training Pipeline         ║")
    print("║  36 objects × 6 categories → 64 discrete symbols     ║")
    print("╚══════════════════════════════════════════════════════╝")

    t0 = time.time()
    save_path, wm, bott, n_active = pretrain_genesis(
        pretrain_epochs=800, latent_dim=32, lr=1e-3, seed=42)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Genesis pre-training complete in {elapsed/60:.1f} min")
    print(f"Output: {save_path}")
    print(f"Symbol diversity: {n_active}/64 active")
    print(f"Ready for NeuralMemory + ConceptMemory teaching demo")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
