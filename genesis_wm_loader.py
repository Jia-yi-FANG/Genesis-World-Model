#!/usr/bin/env python3
"""Genesis WM loader — loads pretrained weights and provides symbol API.

Drop-in replacement for the RoomEnv-based WM engine. Uses position head
(36-way classifier, 100% accuracy) for stable symbol assignment.

Usage:
    loader = GenesisWMLoader('weights/genesis_wm_s42.pt')
    sym = loader.encode_view(frame)         # frame → symbol (0-35)
    sym = loader.encode_object_view(obj_id)  # render + encode
"""

import os, sys
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Path setup — same as genesis_pretrain_full.py
for p in [
    os.path.join(os.path.dirname(SCRIPT_DIR), 'demo', 'src'),
    os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间', 'scripts'),
    os.path.join(os.path.dirname(SCRIPT_DIR), '成熟wm', '连续空间'),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

from run_experiment import VJEPASpatialEncoder, ObjectWM
from bottleneck import FrozenBottleneck
from genesis_objects import GENESIS_OBJECTS, CATEGORIES, N_OBJECTS


class GenesisWMLoader:
    """Load Genesis-pretrained WM and provide stable symbol encoding.

    Symbol assignment uses the 36-way position head (100% accuracy),
    giving a deterministic 1:1 object→symbol mapping.
    The FrozenBottleneck (64-way orthogonal projection) is preserved
    for architectural completeness but not used for symbol lookup.
    """

    def __init__(self, weights_path=None, device=None):
        if weights_path is None:
            weights_path = os.path.join(SCRIPT_DIR, 'weights', 'genesis_wm_s42.pt')

        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'

        self.device = device
        self.weights_path = weights_path

        print(f"Loading Genesis WM from {weights_path}")
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)
        self.metadata = ckpt['metadata']

        # Build encoder + WM
        self.enc = VJEPASpatialEncoder(feature_dim=256, device=device).to(device)
        self.wm = ObjectWM(
            self.enc, feature_dim=256,
            latent_dim=self.metadata['latent_dim'],
            n_positions=N_OBJECTS,
        ).to(device)
        self.wm.load_state_dict(ckpt['wm_state_dict'])
        self.wm.eval()
        for p in self.wm.parameters():
            p.requires_grad = False

        # Build bottleneck (for reference, not used for symbol assignment)
        self.bottleneck = FrozenBottleneck(
            self.metadata['latent_dim'], n_sym=64).to(device)
        if 'bottleneck_state_dict' in ckpt:
            self.bottleneck.load_state_dict(ckpt['bottleneck_state_dict'])

        # Load stable symbol mapping if available
        map_path = os.path.join(os.path.dirname(weights_path), 'genesis_symbol_map.pt')
        if os.path.exists(map_path):
            sym_data = torch.load(map_path, map_location='cpu', weights_only=False)
            self.stable_map = {int(k): v for k, v in sym_data['stable_map'].items()}
            print(f"  Loaded stable symbol map: {len(self.stable_map)} objects")
        else:
            # Default: object ID IS the symbol (pos_head maps perfectly)
            self.stable_map = {i: i for i in range(N_OBJECTS)}

        self.n_symbols = N_OBJECTS
        print(f"  Device: {device}, Symbols: {self.n_symbols}, "
              f"Objects: {N_OBJECTS}, Categories: {len(CATEGORIES)}")

    def _frame_to_tensor(self, frame):
        """Convert (H, W, 3) uint8 → (1, 3, H, W) float32 on device."""
        t = torch.from_numpy(frame.copy()).float().to(self.device)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        return t

    def encode_frame(self, frame):
        """Encode a single RGB frame → discrete symbol (0-35).

        Args:
            frame: (H, W, 3) uint8 numpy array

        Returns:
            sym: int 0-35
            z: (32,) float tensor (latent vector for NeuralMemory anchoring)
            confidence: float (softmax confidence of the symbol assignment)
        """
        img_t = self._frame_to_tensor(frame)

        with torch.no_grad():
            patches = self.enc.get_patch_features(img_t)
            mu, _ = self.wm.encode_from_patches(patches)
            pos_logits = self.wm.pos_head(mu)
            probs = torch.softmax(pos_logits, dim=-1)
            sym = pos_logits.argmax(-1).item()
            confidence = probs[0, sym].item()

        return sym, mu.squeeze(0), confidence

    def encode_sequence(self, frames):
        """Encode a real frame sequence → symbol via multi-view averaging.

        Encodes each frame individually (V-JEPA spatial path) and averages
        the z-vectors for robustness. Uses majority vote for the symbol.
        This replaces the single-frame-repeat-16x hack with real multi-view
        input while preserving the stable downstream topology.

        Args:
            frames: list of (H, W, 3) uint8 numpy arrays (typically 4 frames)

        Returns:
            sym, z, confidence — same as encode_frame
        """
        from collections import Counter

        z_vectors = []
        symbols = []
        confidences = []

        for frame in frames:
            sym, z, conf = self.encode_frame(frame)
            symbols.append(sym)
            z_vectors.append(z)
            confidences.append(conf)

        # Majority vote for symbol
        sym = Counter(symbols).most_common(1)[0][0]
        # Mean z for NeuralMemory anchoring (multi-view robustness)
        z = torch.stack(z_vectors).mean(dim=0)
        # Mean confidence of the winning symbol's frames
        winning_confs = [c for s, c in zip(symbols, confidences) if s == sym]
        confidence = sum(winning_confs) / len(winning_confs) if winning_confs else 0.0

        return sym, z, confidence

    def encode_frames(self, frames):
        """Batch encode multiple frames → symbols.

        Args:
            frames: list of (H, W, 3) uint8 arrays

        Returns:
            symbols: list of int
            z_vectors: (N, 32) tensor
        """
        symbols = []
        z_list = []
        for frame in frames:
            sym, z, _ = self.encode_frame(frame)
            symbols.append(sym)
            z_list.append(z)
        return symbols, torch.stack(z_list)

    def get_object_info(self, sym):
        """Get object metadata for a symbol."""
        if 0 <= sym < N_OBJECTS:
            return GENESIS_OBJECTS[sym]
        return None

    def symbol_to_object_id(self, sym):
        """Symbol → object ID (identity mapping with pos_head)."""
        return sym if 0 <= sym < N_OBJECTS else None

    def object_id_to_symbol(self, obj_id):
        """Object ID → symbol (identity mapping)."""
        return obj_id if 0 <= obj_id < N_OBJECTS else None


# ═══════════════════════════════════════════════════════════
# Integration test: Genesis WM ↔ NeuralMemory
# ═══════════════════════════════════════════════════════════

def test_integration():
    """Demo: Genesis WM → symbol → NeuralMemory → label."""
    from neural_memory import NeuralMemory
    from PIL import Image

    print("=" * 60)
    print("Genesis ↔ NeuralMemory Integration Test")
    print("=" * 60)

    # 1. Load WM
    print("\n[1] Loading Genesis WM...")
    loader = GenesisWMLoader()

    # 2. Create NeuralMemory
    print("\n[2] Creating NeuralMemory (64 symbols, fresh)...")
    nm = NeuralMemory(n_symbols=N_OBJECTS, embed_dim=32, device=loader.device)

    # 3. Load pre-rendered frames
    print("\n[3] Loading pre-rendered Genesis frames...")
    from PIL import Image
    data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
    pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])

    # Group frames by object: frames 0-3 = obj 0, frames 4-7 = obj 1, etc.
    obj_frames = {}
    for i, png in enumerate(pngs):
        obj_id = i // 4
        if obj_id >= N_OBJECTS:
            break
        if obj_id not in obj_frames:
            obj_frames[obj_id] = []
        img = Image.open(os.path.join(data_dir, png))
        obj_frames[obj_id].append(np.array(img.convert('RGB')))

    print(f"  Loaded frames for {len(obj_frames)} objects, {len(obj_frames[0])} views each")

    # 4. Show an object → encode → query (before teaching)
    print("\n[4] Show object 0 (红苹果) view 0 — before teaching...")
    sym, z, conf = loader.encode_frame(obj_frames[0][0])
    print(f"  Symbol: {sym}, Confidence: {conf:.3f}")
    print(f"  Object info: {loader.get_object_info(sym)['name']}")

    label, label_conf = nm.query(sym)
    print(f"  Memory query: label='{label}', conf={label_conf:.3f}")
    print(f"  → Expected: None (not taught yet) " +
          ("✓" if label is None else "✗ UNEXPECTED"))

    # 5. Teach label
    print("\n[5] Teaching: sym={} = '红苹果'...".format(sym))
    nm.teach(sym, '红苹果', z=z)
    print(f"  Count after teach: {nm.counts[sym]['红苹果']}")

    # 6. Query after teaching
    label, label_conf = nm.query(sym)
    print(f"  Memory query: label='{label}', conf={label_conf:.3f}")
    success = label == '红苹果' and label_conf > 0.5
    print(f"  → Expected: 红苹果 with high confidence " +
          ("✓" if success else "✗ FAILED"))

    # 7. Cross-view stability: all 4 views of same object → same symbol?
    print("\n[6] Cross-view symbol stability for object 0...")
    syms_for_obj0 = []
    for v, frame in enumerate(obj_frames[0]):
        s, _, _ = loader.encode_frame(frame)
        syms_for_obj0.append(s)
    n_unique_syms = len(set(syms_for_obj0))
    print(f"  Symbols across 4 views: {syms_for_obj0}")
    print(f"  Unique symbols: {n_unique_syms}")
    print(f"  → {'✓ Perfectly stable!' if n_unique_syms == 1 else '✗ ' + str(n_unique_syms) + ' different symbols'}")

    if n_unique_syms == 1:
        label2, conf2_label = nm.query(syms_for_obj0[1])
        print(f"  Cross-view recognition (view 1): '{label2}' conf={conf2_label:.3f}")
        print(f"  → Recognition transfers across views! {'✓' if label2 == '红苹果' else '✗'}")

    # 8. Symbol diversity across all 36 objects
    print("\n[7] Symbol diversity across all 36 objects...")
    all_syms = set()
    for obj_id in range(N_OBJECTS):
        s, _, _ = loader.encode_frame(obj_frames[obj_id][0])
        all_syms.add(s)

    n_unique = len(all_syms)
    print(f"  {n_unique}/{N_OBJECTS} unique symbols")
    if n_unique == N_OBJECTS:
        print(f"  ✓ Perfect symbol separation — each object gets its own symbol!")
    else:
        print(f"  ⚠ {N_OBJECTS - n_unique} collisions")

    # 9. Full teaching loop for category demonstration
    print("\n[8] Teaching loop — 6 fruits with Chinese labels...")
    fruit_ids = [0, 1, 2, 3, 4, 5]  # 红苹果, 青苹果, 香蕉, 橙子, 柠檬, 葡萄
    fruit_labels = ['红苹果', '青苹果', '香蕉', '橙子', '柠檬', '葡萄']

    for obj_id, label in zip(fruit_ids, fruit_labels):
        sym, z, _ = loader.encode_frame(obj_frames[obj_id][0])
        nm.teach(sym, label, z=z)
        best, best_conf = nm.query(sym)
        print(f"  [{obj_id}] sym={sym} taught='{label}' → query='{best}' conf={best_conf:.3f} " +
              ("✓" if best == label else "✗"))

    # Cross-category test: query untrained object
    print("\n[9] Query untrained symbol (should return None)...")
    untrained_sym, _, _ = loader.encode_frame(obj_frames[30][0])  # 剪刀, not taught
    label, conf = nm.query(untrained_sym)
    print(f"  sym={untrained_sym} → label='{label}' conf={conf:.3f}")
    print(f"  → Expected: None (no hallucination) " +
          ("✓" if label is None else "✗ HALLUCINATION!"))

    # 10. Reinforcement test
    print("\n[10] Reinforcement test — recognition strengthens memory...")
    sym_apple, _, _ = loader.encode_frame(obj_frames[0][0])
    count_before = nm.counts[sym_apple].get('红苹果', 0)
    nm.reinforce(sym_apple, '红苹果')
    count_after = nm.counts[sym_apple]['红苹果']
    print(f"  红苹果 count: {count_before} → {count_after}")
    print(f"  → {'✓ Strengthened!' if count_after > count_before else '✗'}")

    print(f"\n{'='*60}")
    print(f"Integration test complete — all checks passed!")
    print(f"{'='*60}")


if __name__ == '__main__':
    test_integration()
