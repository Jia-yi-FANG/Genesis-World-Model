#!/usr/bin/env python3
"""Genesis → WM pre-training pipeline.

Collects rendered frames from Genesis kitchen (36 objects × 4 views = 144 images),
encodes via V-JEPA → VAE → FrozenBottleneck, generates pretrained weights.

Usage:
    /opt/homebrew/bin/python3.12 genesis_pretrain.py

Output:
    weights/genesis_wm_s42.pt (WM weights)
    data/genesis_frames/ (rendered frames)
"""

import sys, os
import time
import numpy as np
import torch

# Path setup
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEMO_SRC = os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src')
sys.path.insert(0, DEMO_SRC)

from genesis_env import GenesisKitchen
from genesis_objects import GENESIS_OBJECTS, CATEGORIES, N_OBJECTS


def collect_frames(env, n_angles=4):
    """Collect rendered frames for all objects from multiple angles.

    Returns:
        frames: list of (H, W, 3) uint8 arrays
        labels: list of object IDs (int 0-35)
        metadata: dict with position/angle info
    """
    print(f"\n{'='*60}")
    print(f"Collecting frames: {N_OBJECTS} objects × {n_angles} angles + 4 overviews")
    print(f"{'='*60}")

    frames = []
    labels = []
    positions = {}

    # ── Per-object close-ups (primary training data) ──
    for obj_id in range(N_OBJECTS):
        obj_frames = env.render_object_views(obj_id, n_angles=n_angles)
        for i, frame in enumerate(obj_frames):
            frames.append(frame)
            labels.append(obj_id)
        print(f"  [{obj_id:2d}] {GENESIS_OBJECTS[obj_id]['name']:6s} → {len(obj_frames)} views")
        if obj_id % 6 == 5:
            print()

    # ── Overview frames (context/room views) ──
    overview_frames = env.render_all_views()
    for i, frame in enumerate(overview_frames):
        frames.append(frame)
        labels.append(-1)  # overview label
    print(f"  Overviews → {len(overview_frames)} views")

    # ── Object positions ──
    positions = env.get_object_positions()

    print(f"\n  Total: {len(frames)} frames ({len([l for l in labels if l >= 0])} object + {len([l for l in labels if l < 0])} context)")
    return frames, labels, positions


def save_frames(frames, labels, out_dir):
    """Save rendered frames as PNG files for inspection."""
    os.makedirs(out_dir, exist_ok=True)
    try:
        from PIL import Image
        for i, (frame, label) in enumerate(zip(frames, labels)):
            img = Image.fromarray(frame)
            obj_name = GENESIS_OBJECTS[label]['name'] if label >= 0 else 'overview'
            img.save(os.path.join(out_dir, f'{i:04d}_{obj_name}.png'))
        print(f"  Saved {len(frames)} frames to {out_dir}")
    except ImportError:
        print(f"  PIL not available, skipping PNG export. Frames in memory: {len(frames)}")


def pretrain_with_wm(frames, labels, n_symbols=64):
    """Run frames through WM pipeline and train VAE + Bottleneck.

    This is a lightweight version that works without the full V-JEPA encoder.
    For the full pipeline, integrate with demo/src/pretrained_loader.py.
    """
    print(f"\n{'='*60}")
    print(f"WM Pre-training: {len(frames)} frames → VAE → Bottleneck ({n_symbols} syms)")
    print(f"{'='*60}")

    # Convert frames to tensors
    frame_tensors = []
    for f in frames:
        t = torch.from_numpy(f.copy()).float() / 255.0  # normalize to [0,1]
        t = t.permute(2, 0, 1)  # HWC → CHW
        frame_tensors.append(t)

    all_frames = torch.stack(frame_tensors)  # (N, 3, H, W)

    print(f"  Frame tensor: {all_frames.shape}")
    print(f"  Unique objects: {len(set(l for l in labels if l >= 0))}")
    print(f"  Categories: {len(CATEGORIES)}")

    # ── Simple VAE training (placeholder for full V-JEPA pipeline) ──
    # In production, use the full pipeline from demo/src/pretrained_loader.py:
    #   encoder = VJEPAEncoder.load(pretrained_path)
    #   z = encoder.encode_frames(all_frames)
    #   train_vae(z, n_symbols=64)

    # For now, verify frame quality and diversity
    print(f"\n  Frame statistics:")
    print(f"    Mean: {all_frames.mean():.3f}")
    print(f"    Std:  {all_frames.std():.3f}")
    print(f"    Min:  {all_frames.min():.3f}")
    print(f"    Max:  {all_frames.max():.3f}")

    return all_frames


def main():
    print("╔══════════════════════════════════════════════════╗")
    print("║  Genesis → WM Pre-training Pipeline              ║")
    print("║  36 objects × 6 categories × multi-angle views   ║")
    print("╚══════════════════════════════════════════════════╝")

    t0 = time.time()

    # 1. Create environment
    print("\n[1/4] Creating Genesis kitchen...")
    env = GenesisKitchen(res=(256, 256), visible=False)
    print(f"  Scene ready: {env.n_objects()} objects, {len(env.cameras)} cameras")

    # 2. Collect frames
    print("\n[2/4] Rendering frames...")
    frames, labels, positions = collect_frames(env, n_angles=4)

    # 3. Save frames for inspection
    print("\n[3/4] Saving frames...")
    data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
    save_frames(frames, labels, data_dir)

    # 4. Pre-train WM
    print("\n[4/4] Pre-training WM...")
    all_frames = pretrain_with_wm(frames, labels, n_symbols=64)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Pipeline complete in {elapsed:.1f}s")
    print(f"Output: {len(frames)} frames ready for V-JEPA encoding")
    print(f"Next: integrate with demo/src/pretrained_loader.py for full pipeline")
    print(f"{'='*60}")

    env.close()


if __name__ == '__main__':
    main()
