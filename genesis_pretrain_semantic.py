#!/usr/bin/env python3
"""Genesis → V-JEPA semantic pre-training pipeline.

Same WM architecture (V-JEPA → VAE → FrozenBottleneck) as genesis_pretrain_full.py,
but adds category-level contrastive loss to create semantic topology in z-space.

Key change: same-category objects are pulled together in latent space via InfoNCE,
so teaching on one object transfers to others in the same category.

Architecture (unchanged):
  V-JEPA ViT-L (frozen) → VAE (32-dim) → FrozenBottleneck → 36-way pos_head
                                                              ↑
                                              + category contrastive loss (NEW)

Usage:
    /opt/homebrew/bin/python3.12 genesis_pretrain_semantic.py

Output:
    weights/genesis_wm_semantic_s42.pt
"""

import os, sys
import time, json
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GENESIS_DATA = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
GENESIS_WEIGHTS = os.path.join(SCRIPT_DIR, 'weights')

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
    from PIL import Image
    pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
    if not pngs:
        raise FileNotFoundError(f"No PNG frames in {data_dir}")
    frames, view_labels = [], []
    for i, png in enumerate(pngs):
        img = Image.open(os.path.join(data_dir, png))
        arr = np.array(img.convert('RGB'))
        frames.append(arr)
        obj_id = i // n_angles
        view_labels.append(obj_id if obj_id < n_objects else -1)
    n_obj_frames = sum(1 for l in view_labels if l >= 0)
    print(f"  Loaded {len(frames)} frames: {n_obj_frames} object views + {len(frames)-n_obj_frames} overviews")
    return frames, view_labels


def category_contrastive_loss(z, cat_labels, temperature=0.07):
    """InfoNCE loss where positive pairs = same category, negative = different.

    Args:
        z: (N, dim) latent vectors, will be L2-normalized
        cat_labels: (N,) category IDs (0..5 for 6 categories)
        temperature: softmax temperature (lower = sharper separation)

    Returns scalar loss. Zeros out when all samples are same category (no negatives).
    """
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temperature  # (N, N) cosine similarity matrix
    N = z.shape[0]

    # Positive mask: same category, exclude self
    pos_mask = (cat_labels.unsqueeze(0) == cat_labels.unsqueeze(1)).float()
    pos_mask.fill_diagonal_(0.0)

    # For numerical stability, subtract max per row
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()

    # exp of similarities
    exp_sim = torch.exp(sim)

    # Denominator: sum over all except self
    denom = exp_sim.sum(dim=1) - exp_sim.diag()

    # Numerator: sum over positives
    num = (exp_sim * pos_mask).sum(dim=1)

    # Per-sample loss: -log(num / denom), only for samples with positives
    valid = pos_mask.sum(dim=1) > 0
    if valid.sum() == 0:
        return torch.tensor(0.0, device=z.device)

    loss = -torch.log((num[valid] + 1e-8) / (denom[valid] + 1e-8))
    return loss.mean()


def pretrain_semantic(pretrain_epochs=800, latent_dim=32, lr=1e-3, seed=42,
                       contrastive_weight=0.5, pos_weight=0.0, temperature=0.07,
                       use_sigreg=True, sigreg_weight=0.5):
    """Pre-train VAE with category contrastive loss for semantic topology.

    Args:
        use_sigreg: if True, use SIGReg (LeWorldModel) instead of KL divergence.
                    Removes dependence on logvar for regularization.
        sigreg_weight: weight of SIGReg term (replaces KL beta)
    """
    from run_experiment import VJEPASpatialEncoder, ObjectWM, sigreg
    from bottleneck import FrozenBottleneck

    device = get_device()
    print(f"Device: {device}")
    os.makedirs(GENESIS_WEIGHTS, exist_ok=True)

    # ── Category mapping ──
    cat_list = sorted(set(GENESIS_OBJECTS[o]['category'] for o in range(N_OBJECTS)))
    cat_to_id = {c: i for i, c in enumerate(cat_list)}
    print(f"Categories: {cat_to_id}")
    obj_to_cat_id = {o: cat_to_id[GENESIS_OBJECTS[o]['category']] for o in range(N_OBJECTS)}

    # ── 1. Load frames ──
    print(f"\n[1/5] Loading Genesis frames from {GENESIS_DATA}...")
    frames, view_labels = load_frames(GENESIS_DATA)

    img_t = torch.from_numpy(np.stack(frames)).float().to(device)
    img_t = img_t.permute(0, 3, 1, 2) / 255.0
    print(f"  Frame tensor: {img_t.shape}, range [{img_t.min():.3f}, {img_t.max():.3f}]")

    n_total = len(frames)
    pos_mask = torch.tensor([l >= 0 for l in view_labels], device=device)
    n_object_frames = pos_mask.sum().item()

    # Category labels for object frames
    all_cat_labels = torch.tensor(
        [obj_to_cat_id.get(l, -1) for l in view_labels], device=device)

    # ── 2. V-JEPA features ──
    print(f"\n[2/5] Precomputing V-JEPA patch features ({n_total} frames)...")
    tmp_enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)

    batch_size = 1
    patch_batches = []
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            patches = tmp_enc.get_patch_features(img_t[start:end])
            patch_batches.append(patches.cpu())
            if start % 20 == 0:
                print(f"  batch {start:3d}-{end:3d}/{n_total}")

    patch_features = torch.cat(patch_batches, dim=0).to(device)
    print(f"  Total patches: {patch_features.shape}")

    # ── 3. Train VAE + contrastive ──
    print(f"\n[3/5] Training VAE + contrastive loss ({pretrain_epochs} epochs)...")
    print(f"  contrastive_weight={contrastive_weight}, pos_weight={pos_weight}, T={temperature}")
    print(f"  NOTE: pos_head DISABLED — contrastive loss drives all semantic structure")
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

        # Standard VAE losses
        recon_loss = F.mse_loss(recon_feat, target)

        if use_sigreg:
            reg_loss = sigreg(z)
            reg_name = 'sigreg'
        else:
            reg_loss = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
            reg_name = 'kl'

        # Instance classifier
        pos_logits = wm.pos_head(mu)
        pos_loss = (F.cross_entropy(pos_logits[pos_mask], pos_labels[pos_mask],
                                     reduction='none')).mean()

        # Category contrastive loss (the semantic topology creator)
        mu_obj = mu[pos_mask]
        cat_obj = all_cat_labels[pos_mask]
        contrast_loss = category_contrastive_loss(mu_obj, cat_obj, temperature)

        loss = recon_loss + sigreg_weight * reg_loss + pos_weight * pos_loss + contrastive_weight * contrast_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 100 == 0 or ep == pretrain_epochs:
            with torch.no_grad():
                obj_logits = pos_logits[pos_mask]
                obj_labels_masked = pos_labels[pos_mask]
                pos_acc = (obj_logits.argmax(-1) == obj_labels_masked).float().mean()

                # Within-category vs cross-category cosine distance
                mu_n = F.normalize(mu_obj, dim=1)
                sim_matrix = (mu_n @ mu_n.T).cpu().numpy()
                same_mask = (cat_obj.unsqueeze(0) == cat_obj.unsqueeze(1)).cpu().numpy()
                np.fill_diagonal(same_mask, 0)
                diff_mask = ~same_mask
                np.fill_diagonal(diff_mask, 0)

                within_sim = sim_matrix[same_mask].mean() if same_mask.any() else 0
                cross_sim = sim_matrix[diff_mask].mean() if diff_mask.any() else 0
                sep = within_sim - cross_sim  # positive = same-cat closer

            print(f"  epoch {ep:4d}/{pretrain_epochs}  "
                  f"recon={recon_loss.item():.4f}  "
                  f"{reg_name}={reg_loss.item():.4f}  "
                  f"pos_acc={pos_acc.item():.3f}  "
                  f"contrast={contrast_loss.item():.4f}  "
                  f"within_sim={within_sim:.3f}  cross_sim={cross_sim:.3f}  "
                  f"Δ={sep:+.3f}  loss={loss.item():.4f}")

    wm.eval()
    del tmp_enc

    # ── Final z-space analysis ──
    print(f"\n[3b] Final z-space semantic topology:")
    with torch.no_grad():
        z_all = wm.get_latent_from_patches(patch_features)
        z_obj = z_all[pos_mask]
        z_n = F.normalize(z_obj, dim=1)
        sim = (z_n @ z_n.T).cpu().numpy()
        same_mask_np = (cat_obj.unsqueeze(0) == cat_obj.unsqueeze(1)).cpu().numpy()
        np.fill_diagonal(same_mask_np, 0)
        diff_mask_np = ~same_mask_np
        np.fill_diagonal(diff_mask_np, 0)

        within = sim[same_mask_np].mean() if same_mask_np.any() else 0
        cross = sim[diff_mask_np].mean() if diff_mask_np.any() else 0
        within_d = 1.0 - within
        cross_d = 1.0 - cross
        ratio = within_d / (cross_d + 1e-8)

    print(f"  Within-category: cos_sim={within:.4f}  cos_dist={within_d:.4f}")
    print(f"  Cross-category:  cos_sim={cross:.4f}  cos_dist={cross_d:.4f}")
    print(f"  Distance ratio:  {ratio:.3f}  (was ~0.966 with pos_head only)")
    print(f"  Semantic SNR:    {within/cross:.2f}x  (want >>1.0)")

    # ── 4. FrozenBottleneck ──
    print(f"\n[4/5] FrozenBottleneck — symbol diversity check...")
    bott = FrozenBottleneck(latent_dim, n_sym=64).to(device)
    with torch.no_grad():
        symbols = bott.discrete(z_all).cpu().tolist()
        sym_obj = bott.discrete(z_obj).cpu()

    n_active = len(set(symbols))
    print(f"  Active symbols: {n_active}/64 (total {n_total} views)")

    labels_obj = pos_labels[pos_mask].cpu()
    obj_to_syms = {}
    for i in range(len(sym_obj)):
        oid = labels_obj[i].item()
        s = sym_obj[i].item()
        obj_to_syms.setdefault(oid, set()).add(s)

    collisions = 0
    for oid in sorted(obj_to_syms.keys()):
        syms = obj_to_syms[oid]
        name = GENESIS_OBJECTS[oid]['name']
        cat = GENESIS_OBJECTS[oid]['category']
        marker = f" (multi: {len(syms)})" if len(syms) > 1 else ""
        if len(syms) > 1:
            collisions += 1
        if len(syms) > 1 or oid < 5:
            print(f"    [{oid:2d}] {name:6s} ({cat:9s}): syms={sorted(syms)}{marker}")

    n_separated = N_OBJECTS - collisions
    print(f"  {n_separated}/{N_OBJECTS} objects have unique symbols")

    # ── 5. Save ──
    print(f"\n[5/5] Saving weights...")
    save_path = os.path.join(GENESIS_WEIGHTS, 'genesis_wm_semantic_s42.pt')

    metadata = {
        'n_entities': N_OBJECTS,
        'n_positions': N_OBJECTS,
        'n_total_views': n_total,
        'n_object_views': n_object_frames,
        'latent_dim': latent_dim,
        'encoder_type': 'vjepa',
        'seed': seed,
        'feature_dim': 256,
        'scenario': 'genesis_kitchen_semantic',
        'n_symbols': 64,
        'n_categories': len(CATEGORIES),
        'training': {
            'contrastive_weight': contrastive_weight,
            'pos_weight': pos_weight,
            'temperature': temperature,
        },
        'view_labels': view_labels,
        'object_names': {i: GENESIS_OBJECTS[i]['name'] for i in range(N_OBJECTS)},
        'categories': {i: GENESIS_OBJECTS[i]['category'] for i in range(N_OBJECTS)},
        'final_topology': {
            'within_cat_cos_sim': float(within),
            'cross_cat_cos_sim': float(cross),
            'within_cat_cos_dist': float(within_d),
            'cross_cat_cos_dist': float(cross_d),
            'distance_ratio': float(ratio),
        },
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
    print("║  Genesis → V-JEPA Semantic Pre-training              ║")
    print("║  36 objects × 6 categories + contrastive loss        ║")
    print("║  Goal: semantic topology in z-space                  ║")
    print("╚══════════════════════════════════════════════════════╝")

    t0 = time.time()
    save_path, wm, bott, n_active = pretrain_semantic(
        pretrain_epochs=800, latent_dim=32, lr=1e-3, seed=42,
        contrastive_weight=0.5, pos_weight=0.0, temperature=0.07)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Semantic pre-training complete in {elapsed/60:.1f} min")
    print(f"Output: {save_path}")
    print(f"Symbol diversity: {n_active}/64 active")
    print(f"Next: run eval_semantic_generalization.py with new weights")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
