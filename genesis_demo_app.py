#!/usr/bin/env python3
"""Genesis → Dual-Engine Demo — 36 objects × 6 categories.

Optimized: all V-JEPA encoding precomputed at startup (~90s), then instant interactions.
Multi-view cycling (4 angles per object). Premium dark UI.

Usage:
    python3 genesis_demo_app.py
"""

import sys, os, time
import numpy as np
import torch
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

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                              QHBoxLayout, QLabel, QPushButton, QLineEdit,
                              QStatusBar, QFrame, QGridLayout, QTabWidget)
from PyQt6.QtGui import QFont, QColor, QPalette, QPixmap, QImage
from PyQt6.QtCore import Qt, QTimer

from genesis_wm_loader import GenesisWMLoader
from genesis_objects import GENESIS_OBJECTS, CATEGORIES, N_OBJECTS
from neural_memory import NeuralMemory
from personality import CharacterMind, PERSONALITIES
from concept_memory import ConceptMemory
from command_parser import CommandParser, ResponseGenerator, Command, Response
from narrative_memory import NarrativeMemory, extract_slots
from latent_knowledge import LatentKnowledgeBase
from genesis_renderer import GenesisRenderer
from causal_predictor import (CausalPredictor, run_physics_oracle,
                              ACTION_NAMES, set_physics_backend)
from active_explorer import CuriosityExplorer
from causal_chain import CausalChain

# ═══════════════════════════════════════════════════════════
# Theme
# ═══════════════════════════════════════════════════════════
BG_DEEP = '#0D0D10'
BG_PANEL = '#16161C'
BG_ELEVATED = '#1E1E26'
TEXT_PRIMARY = '#E8E3DC'
TEXT_SECONDARY = '#9B958A'
TEXT_DIM = '#5E5950'
ACCENT = '#C8956C'
CHARACTER_ACCENT = '#8BA4B8'
BORDER_SUBTLE = '#2A2824'

CAT_NAMES_CN = {'fruit': '水果', 'container': '容器', 'utensil': '餐具',
                'food': '食物', 'decor': '装饰', 'tool': '工具'}
CAT_COLORS = {'fruit': '#E05555', 'container': '#5588CC', 'utensil': '#A0A0A0',
              'food': '#E0A040', 'decor': '#50A060', 'tool': '#908070'}


def _panel(title=None):
    f = QFrame()
    f.setStyleSheet(f'background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:10px;')
    l = QVBoxLayout(f); l.setContentsMargins(10,8,10,8); l.setSpacing(4)
    if title:
        t = QLabel(title); t.setFont(QFont('Helvetica Neue',10)); t.setStyleSheet(f'color:{TEXT_PRIMARY};border:none;'); l.addWidget(t)
    return f, l


# ═══════════════════════════════════════════════════════════
# Precomputed Engine — ALL V-JEPA encoding done upfront
# ═══════════════════════════════════════════════════════════

class GenesisDemoEngine:
    def __init__(self, loader, device='cpu', memory_path=None, concept_path=None,
                 personality_name='温润', use_realtime_3d=True,
                 preload_names=False):
        self.loader = loader
        self.device = device
        self.n_symbols = loader.n_symbols
        self.step_count = 0
        self.current_obj_id = 0
        self.current_view = 0
        self.history = []
        self._obj_to_sym = {}
        self._use_realtime_3d = use_realtime_3d

        # ── Teaching-driven differentiation ──
        # Each taught object is locked: {obj_id: (symbol, label)}.
        # When same symbol gets two different labels, split into sub-clusters.
        self._taught_obj = {}        # {obj_id: (sym, label)} — locked after teaching
        self._sub_clusters = {}      # {parent_sym: [{'centroid':z, 'label':str}, ...]}
        self._next_sub_idx = {}      # {parent_sym: next_sub_idx}
        self._sub_threshold = 0.25   # cosine distance for sub-cluster matching
        self._parent_category = {}   # {parent_sym: '类别名'} — bridges cluster to language

        # ── Real-time 3D renderer (replaces static PNGs) ──
        self.renderer = None
        if use_realtime_3d:
            try:
                self.renderer = GenesisRenderer(seed=42)
                set_physics_backend('mujoco')
                print('  Real-time 3D renderer + MuJoCo physics initialized.', flush=True)
            except Exception as e:
                print(f'  Renderer init failed ({e}), falling back to PNGs.', flush=True)
                self._use_realtime_3d = False

        # ── Precompute: all frames → z, sym (one-time V-JEPA pass) ──
        self._frames = {}        # (obj_id, view) → np.array
        self._z_cache = {}       # (obj_id, view) → z tensor
        self._sym_cache = {}     # (obj_id, view) → sym int
        self._sym_conf = {}      # (obj_id, view) → confidence float
        self._precompute_all()

        # Neural memory
        self.memory = NeuralMemory(
            n_symbols=self.n_symbols, embed_dim=32, device=device,
            use_demo_tau=True, save_path=memory_path)
        self._init_symbol_embeddings()

        # Concept memory
        self.concept = ConceptMemory(save_path=concept_path)

        # Personal narrative memory (Layer 3: private, timeline-based)
        narrative_path = concept_path.replace('concept.json', 'narrative.json') if concept_path else None
        self.narrative = NarrativeMemory(save_path=narrative_path)

        # Build obj_id → sym mapping (pos_head perfect 1:1)
        for (obj_id, _), sym in self._sym_cache.items():
            self._obj_to_sym[obj_id] = sym

        # ── DP-Means unsupervised symbol layer ──
        from streaming_cluster import StreamingDPMeans, compare_symbol_systems
        self._dpmeans = StreamingDPMeans(lambda_threshold=0.55, dim=32, metric='cosine')
        self._dpmeans_sym = {}     # (obj_id, view) → dpm_sym
        self._dpmeans_obj_sym = {} # obj_id → majority-vote dpm_sym
        self._dpmeans_stats = None
        self._use_dpmeans = False  # toggle: False = pos_head, True = dpmeans
        self._run_dpmeans()
        self._dpmeans_comparison = compare_symbol_systems(
            {oid: self._obj_to_sym.get(oid, oid) for oid in range(N_OBJECTS)},
            self._dpmeans_obj_sym)

        # ── Functional physics layer (interaction-causal semantics) ──
        from functional_physics import compute_all_fingerprints
        self._func_fingerprints = compute_all_fingerprints()  # {oid: 24-dim vector}
        self._func_dpmeans = None
        self._func_obj_sym = {}    # obj_id → functional symbol
        self._func_stats = None
        self._use_functional = False
        self._run_functional_clustering()
        # Fused space: visual (32) + functional (24) → joint (56)
        self._fused_dpmeans = None
        self._fused_obj_sym = {}
        self._fused_stats = None
        self._use_fused = False
        self._run_fused_clustering(lam=0.12, func_weight=5.0)

        # ── Causal predictor (learns P(success | obj_z, action)) ──
        self.causal = CausalPredictor(z_dim=32, n_actions=6, hidden_dim=64).to(device)
        self._causal_trained = False  # becomes True after first batch train
        self._causal_history = []     # list of {obj_id, action, outcome, z_obj}
        self.chain = CausalChain()    # multi-step causal sequence

        # Pre-load object names only for supervised pos_head mode.
        # In DP-Means/semantic mode, memory starts empty — labels come from teach().
        if preload_names:
            self._init_object_names()

        # Personality
        if personality_name and personality_name in PERSONALITIES:
            self.character_mind = CharacterMind(PERSONALITIES[personality_name])
        else:
            self.character_mind = CharacterMind()

        self._parser = CommandParser()
        self._response_gen = ResponseGenerator(personality=self.character_mind.personality)

        # ── Latent-space knowledge base (replaces JSON dict lookup) ──
        self.latent_kb = LatentKnowledgeBase(dim=32)

        # ── Legacy knowledge base (kept for backward compat) ──
        self._knowledge = None
        self._knowledge_ingested = False
        self._knowledge_stats = {'names': 0, 'facts': 0, 'relations': 0, 'props': 0}

    def _precompute_all(self):
        """Load PNG frames + run V-JEPA encoding once.

        Encoding ALWAYS uses pre-rendered PNGs (position head trained on Genesis
        style). MuJoCo renderer is for DISPLAY only — interactive 3D views that
        the user sees, while the WM encoding uses trusted PNG-trained symbols.
        """
        # ── Always load PNGs for accurate V-JEPA encoding ──
        from PIL import Image
        data_dir = os.path.join(SCRIPT_DIR, 'data', 'genesis_frames')
        pngs = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
        n_total = min(len(pngs), N_OBJECTS * 4)
        print(f'  Loading {n_total} PNG frames for V-JEPA encoding...', flush=True)
        for i in range(n_total):
            obj_id = i // 4
            view = i % 4
            img = Image.open(os.path.join(data_dir, pngs[i]))
            self._frames[(obj_id, view)] = np.array(img.convert('RGB'))
        print(f'  Loaded {n_total} frames.', flush=True)

        # Step 2: Batch encode all through V-JEPA (one pass)
        print(f'  Encoding {N_OBJECTS} objects × 4 views through V-JEPA...', flush=True)
        for obj_id in range(N_OBJECTS):
            for view in range(4):
                frame = self._frames.get((obj_id, view))
                if frame is not None:
                    sym, z, conf = self.loader.encode_frame(frame)
                    self._z_cache[(obj_id, view)] = z.cpu()
                    self._sym_cache[(obj_id, view)] = sym
                    self._sym_conf[(obj_id, view)] = conf
            if (obj_id + 1) % 6 == 0:
                print(f'    {obj_id+1}/{N_OBJECTS} objects encoded...', flush=True)
        print(f'  Precomputation complete.', flush=True)

    def _init_symbol_embeddings(self):
        sym_to_z = {}
        z_sum = defaultdict(lambda: torch.zeros(32, device=self.device))
        z_count = defaultdict(int)
        for (obj_id, view), sym in self._sym_cache.items():
            z = self._z_cache[(obj_id, view)].to(self.device)
            z_sum[sym] += z
            z_count[sym] += 1
        for s in z_sum:
            sym_to_z[s] = z_sum[s] / z_count[s]
        self.memory.init_symbol_embedding(sym_to_z)

    def _init_object_names(self):
        """Pre-load all 36 object names from GENESIS_OBJECTS into memory.

        This ensures reverse_query('尺子') works immediately without any
        manual teaching or knowledge ingestion. Object names are grounded
        in real V-JEPA symbols — this is NOT a lookup table, it's the
        same WM-grounded memory that recognition uses.
        """
        for obj_id in range(N_OBJECTS):
            sym = self._obj_to_sym.get(obj_id, obj_id)
            name = GENESIS_OBJECTS[obj_id]['name']
            z = self._z_cache.get((obj_id, 0))
            if z is not None:
                z = z.to(self.device)
            self.memory.teach(sym, name, z)
        print(f'  Pre-loaded {N_OBJECTS} object names into memory.', flush=True)

    def _run_dpmeans(self, lam: float = None):
        """Run DP-Means on per-object averaged z-vectors.

        Each object's 4 views are averaged into one z-vector, then assigned.
        This matches the pos_head's object-level symbol resolution.
        """
        if lam is not None:
            from streaming_cluster import StreamingDPMeans
            self._dpmeans = StreamingDPMeans(lambda_threshold=lam, dim=32, metric='cosine')

        # Average z across views per object
        obj_z = {}
        for (obj_id, view), z_tensor in self._z_cache.items():
            z = z_tensor.cpu().numpy().astype(np.float32)
            if obj_id not in obj_z:
                obj_z[obj_id] = []
            obj_z[obj_id].append(z)
        for obj_id in obj_z:
            obj_z[obj_id] = np.mean(obj_z[obj_id], axis=0)

        # Assign per-object averaged z-vectors
        for obj_id, z in sorted(obj_z.items()):
            sym, dist = self._dpmeans.assign(z, obj_id)
            self._dpmeans_sym[(obj_id, 0)] = sym  # store under view 0 for simplicity
            self._dpmeans_obj_sym[obj_id] = sym

        self._dpmeans_stats = self._dpmeans.get_stats()
        n = self._dpmeans_stats['n_clusters']
        sizes = self._dpmeans_stats['cluster_sizes']
        print(f'  DP-Means: {n} symbols discovered, sizes={dict(sorted(sizes.items()))}', flush=True)

    # ═══════════════════════════════════════════════════════
    # Instant operations (cached, no V-JEPA)
    # ═══════════════════════════════════════════════════════

    def show_object(self, obj_id, view=0):
        """Instant — uses cached z/sym. Respects active symbol system."""
        key = (obj_id, view)
        if key not in self._z_cache:
            return None

        sym = self.get_active_symbol(obj_id, view)
        z = self._z_cache[key].to(self.device)
        sym_conf = 1.0  # DP-Means confidence is distance-based, not softmax
        self.current_obj_id = obj_id
        self.current_view = view
        self.step_count += 1

        best_label, confidence = None, 0.0
        all_labels = {}
        if sym >= 0:
            self.memory.update_symbol_embedding(sym, z)
            best_label, confidence = self.memory.query(sym)
            all_labels = self.memory.query_all(sym)
            if best_label and confidence >= 0.5:
                self.memory.reinforce(sym, best_label)

        obj_info = GENESIS_OBJECTS.get(obj_id, {})
        obj_name = obj_info.get('name', f'obj_{obj_id}')
        triggers = self._compute_active_triggers(sym, best_label, confidence)

        self.character_mind.track_object(obj_id)
        if best_label and confidence >= 0.7:
            self.character_mind.stimulate('happy', 0.7)
        elif best_label is None:
            self.character_mind.stimulate('curious', 0.6)
        elif confidence < 0.5:
            self.character_mind.stimulate('confused', 0.5)

        # ── Metacognition: proactive help request ──
        should_ask_for_help = False
        ask_text = ''
        if not best_label or confidence < 0.5:
            if self.character_mind.needs_help:
                should_ask_for_help = True
                cat_cn = CAT_NAMES_CN.get(obj_info.get('category', ''), '')
                ask_text = f'「{obj_name}」是什么？我好像没见过这个{cat_cn}...请教我'
        elif confidence < 0.7:
            if self.character_mind.needs_help:
                should_ask_for_help = True
                ask_text = f'这是「{best_label}」吗？我不太确定...'

        # ── Personal memory recall ──
        personal_memory = self.narrative.recall_summary(sym)
        personal_story = self.narrative.recall_story(sym)
        if personal_memory:
            triggers.insert(0, {
                'type': 'personal_memory', 'text': personal_memory,
                'expression': 'happy', 'confidence': 1.0,
                'story': personal_story,
            })

        record = {
            'step': self.step_count, 'action': 'show', 'obj_id': obj_id,
            'view': view, 'symbol': sym, 'sym_confidence': sym_conf,
            'obj_name': obj_name, 'best_label': best_label,
            'confidence': confidence, 'all_labels': all_labels,
            'active_triggers': triggers,
            'personal_memory': personal_memory,
            'should_ask_for_help': should_ask_for_help,
            'ask_text': ask_text,
        }
        self.history.append(record)
        return record

    def teach(self, label, full_text=None):
        """Teach a label. Detects conflicts: if same symbol has two labels, split.

        Conflict detection: query existing labels for the symbol. If a DIFFERENT
        label already exists with significant count, create a sub-cluster.
        """
        key = (self.current_obj_id, self.current_view)
        base_sym = self.get_active_symbol(self.current_obj_id, self.current_view)
        z = self._z_cache.get(key)
        if z is not None:
            z = z.to(self.device)
        if base_sym < 0:
            return None

        # ── Conflict detection ──
        # Use actual counts (not query_all softmax probabilities) to detect
        # when two different objects in the same DP-Means cluster get taught
        # different labels. Threshold: any label with ≥1 count is a conflict.
        conflict_label = None
        _cat_labels = set(CAT_NAMES_CN.values())  # category names are not conflicts
        for existing_label, cnt in self.memory.counts.get(base_sym, {}).items():
            if (existing_label != label and cnt >= 1
                    and existing_label not in _cat_labels):
                conflict_label = existing_label
                break

        sym = base_sym
        conflict = False
        z_np = z.cpu().numpy().astype(np.float32).flatten()
        z_np = z_np / (np.linalg.norm(z_np) + 1e-8)

        if conflict_label:
            # CONFLICT: same base symbol, different label → split
            # 1. Label the parent symbol with the category (bridge to language)
            cat_cn = CAT_NAMES_CN.get(
                GENESIS_OBJECTS.get(self.current_obj_id, {}).get('category', ''), '')
            if cat_cn and cat_cn not in self.memory.counts.get(base_sym, {}):
                self._parent_category[base_sym] = cat_cn
                self.memory.teach(base_sym, cat_cn, z)

            # 2. Find the object that was taught the original label
            orig_obj_id = None
            for oid, (s, lbl) in self._taught_obj.items():
                if s == base_sym and lbl == conflict_label:
                    orig_obj_id = oid
                    break

            if orig_obj_id is not None:
                # 3. Create sub-cluster for original label, re-anchor its label
                orig_z = self._get_obj_z(orig_obj_id)
                if orig_z is not None:
                    orig_sub = self._create_sub_cluster(base_sym, orig_z, conflict_label)
                    self._taught_obj[orig_obj_id] = (orig_sub, conflict_label)
                    # Re-teach at sub-symbol so memory.query(sub_sym) works
                    self.memory.teach(orig_sub, conflict_label, None)
                    # Remove stale label from parent symbol (now superseded by sub-cluster)
                    if base_sym in self.memory.counts and conflict_label in self.memory.counts[base_sym]:
                        del self.memory.counts[base_sym][conflict_label]

            # 4. Create sub-cluster for new label
            sym = self._create_sub_cluster(base_sym, z_np, label)
            conflict = True

        # Lock current object
        self._taught_obj[self.current_obj_id] = (sym, label)

        self.memory.teach(sym, label, z)
        if conflict:
            self.character_mind.stimulate('surprised', 0.6)
        else:
            self.character_mind.stimulate('happy', 0.5)
        self.history.append({'step': self.step_count, 'action': 'teach',
                             'symbol': sym, 'base_symbol': base_sym,
                             'label': label, 'conflict': conflict,
                             'conflict_with': conflict_label})

        # ── Memory layer: extract personal narrative ──
        memory_entry = None
        source_text = full_text or label
        slots = extract_slots(source_text)
        if len(source_text) > len(label) + 2 or slots:
            memory_entry = self.narrative.remember(sym, source_text, slots)
            obj_name = GENESIS_OBJECTS.get(self.current_obj_id, {}).get('name', '')
            if slots.get('source') or slots.get('story'):
                self.character_mind.stimulate('surprised', 0.3)

        return {'symbol': sym, 'base_symbol': base_sym, 'label': label,
                'memory': memory_entry, 'conflict': conflict,
                'conflict_with': conflict_label}

    # ═══════════════════════════════════════════════════════
    # Causal reasoning (active exploration)
    # ═══════════════════════════════════════════════════════

    def act_on_object(self, obj_id: int, action_idx: int) -> dict:
        """Execute an action on an object, update causal predictor.

        Returns prediction, actual outcome, and whether the model was surprised.
        """
        z = self._get_obj_z(obj_id)
        if z is None:
            return {'error': 'no z-vector for object', 'obj_id': obj_id, 'action': action_idx}

        # ── Predict before acting ──
        z_t = torch.tensor(z, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self._causal_trained:
            self.causal.eval()
            with torch.no_grad():
                pred_p = float(self.causal.forward(
                    z_t, torch.tensor([action_idx], device=self.device)).item())
        else:
            pred_p = 0.5  # no prior before training

        # ── Execute (physics oracle) ──
        outcome = run_physics_oracle(obj_id, action_idx)

        # ── Record experience ──
        exp = {
            'obj_id': obj_id,
            'action': action_idx,
            'outcome': outcome['success'],
            'z_obj': z.copy(),
        }
        self._causal_history.append(exp)

        # ── Online training (single step) ──
        opt = torch.optim.Adam(self.causal.parameters(), lr=0.001)
        act_t = torch.tensor([action_idx], device=self.device)
        out_t = torch.tensor([outcome['success']], dtype=torch.float32, device=self.device)
        self.causal.train_step(z_t, act_t, out_t, opt, lambda_contrast=0.0)
        self.causal.eval()
        self._causal_trained = True

        # ── Surprisal ──
        pred_success = int(pred_p > 0.5)
        actual_success = outcome['success']
        surprised = (pred_success != actual_success) and self._causal_trained

        obj_name = GENESIS_OBJECTS[obj_id]['name']
        action_name = ACTION_NAMES[action_idx]

        # ── Append to causal chain ──
        self.chain.add(obj_id, obj_name, action_idx, action_name,
                       outcome, pred_p, z.copy(), z.copy(), surprised)

        return {
            'obj_id': obj_id, 'action': action_idx,
            'obj_name': obj_name, 'action_name': action_name,
            'prediction': pred_p, 'pred_success': pred_success,
            'actual_success': actual_success,
            'outcome': outcome,
            'surprised': surprised,
            'total_experiences': len(self._causal_history),
        }

    def train_causal_batch(self):
        """Run full batch training on all collected causal experiences."""
        if len(self._causal_history) < 4:
            return {'loss': 0, 'acc': 0, 'n': len(self._causal_history)}
        history = self.causal.batch_train(self._causal_history, epochs=30, lr=0.001,
                                           lambda_contrast=0.1, verbose=True)
        self._causal_trained = True
        if history:
            return {'loss': history[-1]['loss'],
                    'acc': history[-1].get('full_acc', 0),
                    'n': len(self._causal_history)}
        return {'loss': 0, 'acc': 0, 'n': len(self._causal_history)}

    def get_causal_predictions(self, obj_id: int) -> dict:
        """Get predicted success probabilities for all 6 actions on an object."""
        z = self._get_obj_z(obj_id)
        if z is None:
            return {}
        z_t = torch.tensor(z, dtype=torch.float32, device=self.device)
        z_t = z_t.unsqueeze(0).expand(6, -1)
        actions = torch.arange(6, device=self.device)
        self.causal.eval()
        with torch.no_grad():
            probs = self.causal.forward(z_t, actions).cpu().numpy()
        return {i: float(p) for i, p in enumerate(probs)}

    def _create_sub_cluster(self, parent_sym: int, z: np.ndarray, label: str) -> int:
        """Create a sub-cluster within a parent symbol. Returns sub_sym."""
        if parent_sym not in self._sub_clusters:
            self._sub_clusters[parent_sym] = []
            self._next_sub_idx[parent_sym] = 1  # start at 1 to avoid parent collision (parent*1000+0 == parent)

        # If z is close to an existing sub with same label, reuse it
        existing = self._find_nearest_sub(parent_sym, z)
        if existing is not None and existing['label'] == label:
            n = existing.get('n', 1)
            existing['centroid'] = (existing['centroid'] * n + z) / (n + 1)
            existing['centroid'] /= (np.linalg.norm(existing['centroid']) + 1e-8)
            existing['n'] = n + 1
            return existing['sub_sym']

        sub_idx = self._next_sub_idx[parent_sym]
        self._next_sub_idx[parent_sym] += 1
        sub_sym = parent_sym * 1000 + sub_idx
        self._sub_clusters[parent_sym].append({
            'centroid': z.copy(),
            'label': label,
            'sub_sym': sub_sym,
            'n': 1,
        })
        return sub_sym

    def set_dpmeans_lambda(self, lam: float):
        """Change DP-Means lambda and re-cluster."""
        self._run_dpmeans(lam)
        from streaming_cluster import compare_symbol_systems
        self._dpmeans_comparison = compare_symbol_systems(
            {oid: self._obj_to_sym.get(oid, oid) for oid in range(N_OBJECTS)},
            self._dpmeans_obj_sym)

    def set_functional_lambda(self, lam: float):
        """Change functional-only lambda and re-cluster."""
        self._run_functional_clustering(lam)

    def set_fused_lambda(self, lam: float, func_weight: float = None):
        """Change fused lambda and re-cluster."""
        kwargs = {'lam': lam}
        if func_weight is not None:
            kwargs['func_weight'] = func_weight
        self._run_fused_clustering(**kwargs)

    def set_active_lambda(self, lam: float):
        """Apply lambda to whichever symbol system is currently active."""
        if self._use_fused:
            self.set_fused_lambda(lam)
        elif self._use_functional:
            self.set_functional_lambda(lam)
        elif self._use_dpmeans:
            self.set_dpmeans_lambda(lam)
        # pos_head has no lambda

    def _run_functional_clustering(self, lam: float = 0.08):
        """Cluster objects by functional fingerprint only (no vision)."""
        from streaming_cluster import StreamingDPMeans
        dpm = StreamingDPMeans(lambda_threshold=lam, dim=24, metric='cosine')
        for oid in range(N_OBJECTS):
            dpm.assign(self._func_fingerprints[oid], oid)
        self._func_dpmeans = dpm
        self._func_obj_sym = dpm.get_obj_to_sym()
        self._func_stats = dpm.get_stats()
        n = self._func_stats['n_clusters']
        print(f'  Functional-only: {n} symbols (λ={lam})', flush=True)

    def _run_fused_clustering(self, lam: float = 0.08, func_weight: float = 3.0):
        """Cluster objects in fused space: visual z (32-dim) + functional (24-dim).

        Functional fingerprint is scaled by func_weight before concatenation to
        counteract visual noise. At func_weight=3, functional dominates ~90% of
        cosine distance: sim ≈ 9*f1·f2/10 when visual z-vectors are near-orthogonal.
        """
        from streaming_cluster import StreamingDPMeans

        fused = {}
        for oid in range(N_OBJECTS):
            zs = []
            for v in range(4):
                key = (oid, v)
                if key in self._z_cache:
                    zs.append(self._z_cache[key].cpu().numpy().astype(np.float32))
            if not zs:
                continue
            vis_z = np.mean(zs, axis=0)
            vis_z = vis_z / (np.linalg.norm(vis_z) + 1e-8)

            func_fp = self._func_fingerprints[oid]
            func_fp = func_fp / (np.linalg.norm(func_fp) + 1e-8)
            func_fp = func_fp * func_weight  # amplify functional signal

            fused[oid] = np.concatenate([vis_z, func_fp])  # 56-dim

        dpm = StreamingDPMeans(lambda_threshold=lam, dim=56, metric='cosine')
        dpm.batch_fit(fused)
        self._fused_dpmeans = dpm
        self._fused_obj_sym = dpm.get_obj_to_sym()
        self._fused_stats = dpm.get_stats()
        s2o = dpm.get_sym_to_objs()
        print(f'  Fused (vis+func): {len(s2o)} symbols (λ={lam}, w={func_weight})', flush=True)
        from collections import Counter
        pure = []
        for sym, objs in s2o.items():
            cats = [GENESIS_OBJECTS[o]['category'] for o in objs]
            pure.append(Counter(cats).most_common(1)[0][1] / len(cats))
        print(f'  Fused category purity: {np.mean(pure):.3f}', flush=True)

    def toggle_symbol_system(self) -> bool:
        """Toggle between pos_head and DP-Means symbol system. Returns new state."""
        self._use_dpmeans = not self._use_dpmeans
        return self._use_dpmeans

    def cycle_symbol_system(self) -> str:
        """Cycle through: pos_head → DP-Means(visual) → Functional → Fused → pos_head"""
        if not self._use_dpmeans and not self._use_functional and not self._use_fused:
            self._use_dpmeans = True
            return 'dpmeans'
        elif self._use_dpmeans:
            self._use_dpmeans = False
            self._use_functional = True
            return 'functional'
        elif self._use_functional:
            self._use_functional = False
            self._use_fused = True
            return 'fused'
        else:
            self._use_fused = False
            return 'pos_head'

    def get_active_symbol(self, obj_id: int, view: int = 0) -> int:
        """Get the currently active symbol for an object.

        Taught objects are locked to their symbol. Untaught objects check
        sub-clusters for nearest match, then fall back to the base symbol.
        """
        # 1. Locked by explicit teaching
        if obj_id in self._taught_obj:
            return self._taught_obj[obj_id][0]

        # 2. Get base symbol from active system
        if self._use_fused:
            base_sym = self._fused_obj_sym.get(obj_id, -1)
        elif self._use_functional:
            base_sym = self._func_obj_sym.get(obj_id, -1)
        elif self._use_dpmeans:
            base_sym = self._dpmeans_obj_sym.get(obj_id, -1)
        else:
            base_sym = self._obj_to_sym.get(obj_id, obj_id)

        # 3. Unseen object: if base symbol has sub-clusters, find nearest
        if base_sym in self._sub_clusters and self._sub_clusters[base_sym]:
            z = self._get_obj_z(obj_id)
            if z is not None:
                sub = self._find_nearest_sub(base_sym, z)
                if sub is not None:
                    return sub['sub_sym']

        return base_sym

    def _get_obj_z(self, obj_id: int) -> np.ndarray:
        """Get average z-vector for an object across its views."""
        zs = []
        for v in range(4):
            key = (obj_id, v)
            if key in self._z_cache:
                zs.append(self._z_cache[key].cpu().numpy().astype(np.float32))
        if not zs:
            return None
        z = np.mean(zs, axis=0)
        return z / (np.linalg.norm(z) + 1e-8)

    def _find_nearest_sub(self, parent_sym: int, z: np.ndarray) -> dict:
        """Find nearest sub-cluster to z. Returns sub dict or None if too far."""
        best_d = float('inf')
        best_sub = None
        for sub in self._sub_clusters[parent_sym]:
            c = sub['centroid']
            c_n = c / (np.linalg.norm(c) + 1e-8)
            d = 1.0 - float(np.dot(z, c_n))
            if d < best_d:
                best_d = d
                best_sub = sub
        if best_sub is not None and best_d < self._sub_threshold:
            return best_sub
        return None

    def get_symbol_distribution(self):
        """Instant — uses cached syms."""
        syms = {}
        for (obj_id, view), sym in self._sym_cache.items():
            if view == 0:  # one entry per object
                syms[sym] = syms.get(sym, 0) + 1
        return syms

    def get_frame(self, obj_id, view=0):
        return self._frames.get((obj_id, view))

    def n_views(self, obj_id):
        return sum(1 for v in range(4) if (obj_id, v) in self._frames)

    def _compute_active_triggers(self, sym, best_label, confidence):
        triggers = []
        if best_label and confidence >= 0.7:
            triggers.append({'type': 'recognition', 'text': f'这是{best_label}！', 'expression': 'happy', 'confidence': confidence})
        if sym < 0:
            return triggers
        valence = self.concept.preferences.query(sym)
        if valence is not None:
            obj_info = GENESIS_OBJECTS.get(sym, {})
            pref_label = best_label or obj_info.get('name', '这个')
            if valence > 0.3:
                triggers.append({'type': 'preference', 'text': f'我喜欢{pref_label}！', 'expression': 'happy', 'confidence': abs(valence)})
            elif valence < -0.3:
                triggers.append({'type': 'preference', 'text': f'{pref_label}...不太喜欢。', 'expression': 'neutral', 'confidence': abs(valence)})
        pred, rel_conf = self.concept.relations.query(sym)
        if pred and rel_conf >= 0.3:
            subj_label = self.concept.relations.subject_labels.get(sym, '')
            if subj_label:
                triggers.append({'type': 'relation', 'text': f'这是{subj_label}的...{pred}。', 'expression': 'happy' if rel_conf > 0.5 else 'curious', 'confidence': rel_conf})
        return triggers

    # ═══════════════════════════════════════════════════════
    # Knowledge ingestion — document → symbol-grounded memory
    # ═══════════════════════════════════════════════════════

    def ingest_knowledge(self, doc_path=None):
        """Load knowledge JSON, resolve names→symbols, ground in latent space.

        Phase 1: Reinforce object names in NeuralMemory (label grounding)
        Phase 2: Ingest all knowledge into LatentKnowledgeBase (z-vector indexed)
        Phase 3: Teach inter-object relations

        This replaces the old JSON dict-lookup with real V-JEPA latent-space
        semantic retrieval.
        """
        import json
        if doc_path is None:
            doc_path = os.path.join(SCRIPT_DIR, 'genesis_knowledge.json')

        # ── Build sym→z mapping for latent grounding ──
        # Use active symbols (respects sub-clusters from Phase 1), not raw pos_head.
        sym_to_z = {}
        z_sum = defaultdict(lambda: torch.zeros(32, device=self.device))
        z_count = defaultdict(int)
        for (obj_id, view) in self._z_cache:
            z = self._z_cache[(obj_id, view)].to(self.device)
            sym = self.get_active_symbol(obj_id, view)
            z_sum[sym] += z
            z_count[sym] += 1
        for s in z_sum:
            sym_to_z[s] = z_sum[s] / z_count[s]

        # Build active obj→sym map (reflects sub-clusters from Phase 1)
        active_obj_to_sym = {}
        for obj_id in range(N_OBJECTS):
            active_obj_to_sym[obj_id] = self.get_active_symbol(obj_id, 0)

        with open(doc_path, 'r') as f:
            self._knowledge = json.load(f)

        # Phase 1: Reinforce names via engine.teach() for conflict detection.
        # Uses the active symbol system (pos_head or DP-Means), detects when
        # multiple objects in the same cluster get different labels, and
        # creates sub-clusters so each object resolves to its correct name.
        for oid_str, obj_data in self._knowledge['objects'].items():
            oid = int(oid_str)
            name = obj_data['name']
            # Set current_obj_id so teach() routes to the right object
            self.current_obj_id = oid
            self.current_view = 0
            # Route through engine.teach() — triggers conflict detection
            # and sub-cluster splitting when DP-Means clusters collide
            for _ in range(2):  # 2 teaches sufficient per teaching efficiency experiment
                self.teach(name)
            self._knowledge_stats['names'] += 1

        # Phase 2: Ground all knowledge in latent space (REAL grounding)
        stats = self.latent_kb.ingest_from_json(doc_path, active_obj_to_sym, sym_to_z)
        self._knowledge_stats['facts'] = stats['total_entries']
        self._knowledge_stats['props'] = 0  # included in total_entries
        self._knowledge_stats['relations'] = 0  # included in total_entries

        # Phase 3: Teach inter-object relations for NeuralMemory recall
        for oid_str, obj_data in self._knowledge['objects'].items():
            oid = int(oid_str)
            sym = self.get_active_symbol(oid, 0)
            for rel_oid_str, rel_desc in obj_data.get('relations', {}).items():
                rel_name = self._knowledge['objects'][rel_oid_str]['name']
                z = self._z_cache.get((oid, 0))
                if z is not None:
                    z = z.to(self.device)
                self.memory.teach(sym, f'{obj_data["name"]}→{rel_name}：{rel_desc}', z)
                self._knowledge_stats['relations'] += 1

        self._knowledge_ingested = True
        self.character_mind.stimulate('happy', 1.0)

        return {**self._knowledge_stats, 'latent_entries': stats['total_entries'],
                'symbols_grounded': stats['symbols_grounded']}

    def _query_knowledge(self, obj_name):
        """Search knowledge base for facts/stories/properties about an object."""
        if not self._knowledge:
            return None
        for oid_str, obj_data in self._knowledge['objects'].items():
            if obj_data['name'] == obj_name:
                return {'obj_id': int(oid_str), **obj_data}
        # Fuzzy: check if obj_name appears in any name
        for oid_str, obj_data in self._knowledge['objects'].items():
            if obj_name in obj_data['name'] or obj_data['name'] in obj_name:
                return {'obj_id': int(oid_str), **obj_data}
        return None

    def _query_category(self, cat_name):
        """List all objects in a category."""
        if not self._knowledge:
            return None
        # Map Chinese category name back
        for cat_key, cat_data in self._knowledge['categories'].items():
            if cat_data['name_cn'] == cat_name or cat_key == cat_name:
                items = []
                for oid_str, obj_data in self._knowledge['objects'].items():
                    if obj_data['category'] == cat_key:
                        items.append(obj_data['name'])
                return {'category': cat_data['name_cn'], 'description': cat_data['description'], 'items': items}
        return None

    def respond_to_command(self, text):
        command = self._parser.parse(text)
        if command.intent in ('teach_relation', 'teach_relation_self', 'teach_like', 'teach_dislike',
                               'do_action', 'ask_action', 'ask_me', 'ask_relation'):
            return self._handle_concept_intent(command)

        # ── Knowledge queries (latent-space semantic retrieval) ──
        if command.intent in ('ask_property', 'ask_story', 'ask_fact', 'ask_use',
                               'ask_category', 'ask_similar'):
            return self._handle_knowledge_query(command)

        # ── Memory queries ──
        if command.intent == 'ask_memory':
            return self._handle_memory_query(command)

        query_result = {}
        obj_id = None
        if command.target:
            reverse = self.memory.reverse_query_detailed(command.target)
            if reverse:
                best_sym = max(reverse, key=lambda s: reverse[s]['confidence'])
                query_result = {command.target: reverse[best_sym]['confidence']}
                obj_id = best_sym
        elif command.intent == 'ask_what':
            sym = self.current_obj_id
            if sym >= 0:
                best_label, conf = self.memory.query(sym)
                if best_label:
                    query_result = {best_label: conf}
        response = self._response_gen.generate(command, query_result=query_result,
            current_sym=self.current_obj_id, known_items=self.memory.all_known_labels(), obj_id=obj_id)
        if obj_id is not None:
            response.target_obj_id = obj_id
        return {'response': response, 'command': command, 'reverse_result': query_result, 'obj_id': obj_id}

    def _handle_knowledge_query(self, command):
        """Answer knowledge queries via latent-space semantic retrieval.

        Uses LatentKnowledgeBase (z-vector indexed) instead of JSON dict lookup.
        Each fact/story/property is stored with its symbol's V-JEPA z-vector,
        enabling cosine-similarity search in the visual semantic space.
        """
        intent = command.intent
        target = command.target or ''
        if not self._knowledge_ingested:
            return {'response': Response('「我还没有学习知识文档...先教我吧。」', expression='curious'), 'command': command, 'reverse_result': {}, 'obj_id': None}

        # Resolve target to symbol via reverse query (NeuralMemory)
        sym = None
        reverse = self.memory.reverse_query_detailed(target) if target else {}
        if reverse:
            best_label = max(reverse, key=lambda s: reverse[s]['confidence'])
            if reverse[best_label]['confidence'] >= 0.3:
                sym = best_label

        if intent == 'ask_category':
            results = self.latent_kb.query_cross_object(target, top_k=20)
            if results:
                items = list(set(GENESIS_OBJECTS.get(r['sym'], {}).get('name', f'sym_{r["sym"]}') for r in results))
                return {'response': Response(f'「与"{target}"相关的有{len(items)}个：{"、".join(items[:10])}。」', expression='happy', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
            return {'response': Response(f'「{target}...我不太确定有哪些。」', expression='confused'), 'command': command, 'reverse_result': {}, 'obj_id': None}

        if intent == 'ask_similar':
            if sym is not None:
                neighbors = self.latent_kb.nearest_neighbors(sym, k=5)
                if neighbors:
                    items = []
                    for n in neighbors:
                        name = GENESIS_OBJECTS.get(n['sym'], {}).get('name', f'sym_{n["sym"]}')
                        items.append(f'{name}({n["similarity"]:.0%})')
                    obj_name = GENESIS_OBJECTS.get(sym, {}).get('name', target)
                    return {'response': Response(f'「在视觉空间中与{obj_name}最接近的：{"、".join(items)}」', expression='happy', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': sym}
            return {'response': Response(f'「我还不太确定{target}在视觉空间中的位置。」', expression='neutral'), 'command': command, 'reverse_result': {}, 'obj_id': None}

        if not sym:
            return {'response': Response(f'「{target}...我还不认识。你先教我它的名字吧。」', expression='curious'), 'command': command, 'reverse_result': {}, 'obj_id': None}

        obj_name = GENESIS_OBJECTS.get(sym, {}).get('name', target)

        if intent == 'ask_property':
            result = self.latent_kb.ask_property(sym)
            if result:
                return {'response': Response(f'「{obj_name}：{result}」', expression='happy', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': sym}
            return {'response': Response(f'「关于{obj_name}的属性...我还在学习。」', expression='neutral'), 'command': command, 'reverse_result': {}, 'obj_id': sym}

        elif intent == 'ask_story':
            result = self.latent_kb.ask_story(sym)
            if result:
                return {'response': Response(f'「关于{obj_name}...{result}」', expression='happy', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': sym}
            return {'response': Response(f'「关于{obj_name}的故事...我还没听过。」', expression='neutral'), 'command': command, 'reverse_result': {}, 'obj_id': sym}

        elif intent == 'ask_fact':
            hint = target.replace(obj_name, '').strip() if obj_name else ''
            result = self.latent_kb.ask_fact(sym, hint=hint)
            if result:
                return {'response': Response(f'「{result}」', expression='happy', confidence=0.9), 'command': command, 'reverse_result': {}, 'obj_id': sym}
            return {'response': Response(f'「关于{obj_name}...让我想想。」', expression='neutral'), 'command': command, 'reverse_result': {}, 'obj_id': sym}

        elif intent == 'ask_use':
            result = self.latent_kb.ask_use(sym)
            if result:
                return {'response': Response(f'「{obj_name}可以：{result}」', expression='happy', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': sym}
            return {'response': Response(f'「{obj_name}的用途...让我查查。」', expression='neutral'), 'command': command, 'reverse_result': {}, 'obj_id': sym}

        return {'response': Response(f'「{obj_name}...你想了解什么？」', expression='curious'), 'command': command, 'reverse_result': {}, 'obj_id': sym}

    def _handle_memory_query(self, command):
        """Search personal memories — '奶奶留下了什么', '我最珍惜的是什么'"""
        target = command.target or ''
        # Try slot search: "奶奶留下的" → search source="奶奶"
        slots = extract_slots(target)
        results = []
        for slot_name in ['source', 'material', 'affect', 'relation']:
            if slot_name in slots:
                syms = self.narrative.search_slot(slot_name, slots[slot_name])
                for s in syms:
                    name = GENESIS_OBJECTS.get(s, {}).get('name', f'sym_{s}')
                    summary = self.narrative.recall_summary(s)
                    results.append((s, name, summary))

        if results:
            lines = [f'{name}：{summary}' for s, name, summary in results[:5]]
            return {'response': Response(f'「关于{target}...{"; ".join(lines)}」', expression='happy', confidence=1.0),
                    'command': command, 'reverse_result': {}, 'obj_id': results[0][0] if results else None}

        # Fallback: search all memories for keyword in text
        for entry in self.narrative.timeline(limit=100):
            if target and target in entry.text:
                name = GENESIS_OBJECTS.get(entry.sym, {}).get('name', '')
                return {'response': Response(f'「{name}...{entry.slots.get("story", entry.text[:50])}（{entry.age_text()}）」',
                        expression='happy', confidence=0.8),
                        'command': command, 'reverse_result': {}, 'obj_id': entry.sym}

        if self.narrative.n_memories() == 0:
            return {'response': Response('「我还没有任何记忆...告诉我一些故事吧。」', expression='curious'),
                    'command': command, 'reverse_result': {}, 'obj_id': None}
        return {'response': Response(f'「关于{target}...我暂时想不起来。再跟我多说一些？」', expression='neutral'),
                'command': command, 'reverse_result': {}, 'obj_id': None}

    def get_knowledge_stats(self):
        return self._knowledge_stats if self._knowledge_ingested else None

    def _handle_concept_intent(self, command):
        intent = command.intent; target = command.target or ''
        if intent == 'teach_relation':
            self.concept.teach_player_relation(target)
            return {'response': Response(f'「...{target}吗。嗯，我记住了。」', expression='happy', action='record_relation', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
        elif intent == 'teach_relation_self':
            if self.concept.self_sym is not None:
                self.concept.teach_relation(self.concept.self_sym, target)
                return {'response': Response(f'「我是{target}...好，我知道了。」', expression='happy', action='record_relation', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
            return {'response': Response('「...我还不知道自己是谁。」', expression='confused', action='record_relation', confidence=0.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
        elif intent in ('teach_like', 'teach_dislike'):
            valence = 1.0 if intent == 'teach_like' else -1.0
            target_sym = self._resolve_to_sym(target)
            if target_sym is not None:
                self.concept.teach_preference(target_sym, valence, label=target)
                return {'response': Response(f'「原来你喜欢{target}...我记住了。」' if valence > 0 else f'「{target}...好吧，我记着。」', expression='happy' if valence > 0 else 'neutral', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
            return {'response': Response(f'「{target}...我还没见过这个东西，先记住了。」', expression='curious', confidence=0.3), 'command': command, 'reverse_result': {}, 'obj_id': None}
        elif intent == 'do_action':
            action_result = self.concept.execute_action(target, sym_current=self.current_obj_id)
            if action_result:
                return {'response': Response(f'「{action_result["text"]}」', expression=action_result['expression'], confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
            return {'response': Response(f'「{target}...这是什么意思？」', expression='confused', confidence=0.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
        elif intent == 'ask_me':
            if self.concept.player_sym is not None:
                pred, conf = self.concept.relations.query(self.concept.player_sym)
                if pred and conf >= 0.3:
                    return {'response': Response(f'「你是我的{pred}。」', expression='happy', confidence=conf), 'command': command, 'reverse_result': {}, 'obj_id': None}
            return {'response': Response('「你...还没告诉我你是谁。」', expression='neutral', confidence=0.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
        elif intent == 'ask_relation':
            if self.concept.player_sym is not None:
                pred_player, _ = self.concept.relations.query(self.concept.player_sym)
                if pred_player:
                    return {'response': Response(f'「你是我的{pred_player}。」', expression='happy', confidence=1.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
            return {'response': Response('「我们...还没有什么特别的关系吧。」', expression='neutral', confidence=0.0), 'command': command, 'reverse_result': {}, 'obj_id': None}
        return {'response': Response('「...？」', expression='curious'), 'command': command, 'reverse_result': {}, 'obj_id': None}

    def _resolve_to_sym(self, label):
        reverse = self.memory.reverse_query(label)
        return max(reverse, key=reverse.get) if reverse else None

    def save_memory(self):
        self.memory.save()
        self.narrative.save()

    def load_memory(self):
        self.memory.load()
        self.narrative.load()


# ═══════════════════════════════════════════════════════════
# Expression overlay
# ═══════════════════════════════════════════════════════════

EXPRESSIONS = {
    'neutral': ('😶', '...'),
    'curious': ('🤔', '这是...？'),
    'happy': ('😊', ''),
    'confused': ('😕', '嗯？'),
    'surprised': ('😮', '哦！'),
}

class ExprOverlay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        ly = QVBoxLayout(self); ly.setContentsMargins(0,0,0,0)
        self._emoji = QLabel(''); self._emoji.setFont(QFont('Apple Color Emoji', 48))
        self._emoji.setStyleSheet('border:none;background:transparent;')
        self._emoji.setAlignment(Qt.AlignmentFlag.AlignCenter); ly.addWidget(self._emoji)
        self._text = QLabel(''); self._text.setFont(QFont('Helvetica Neue', 18))
        self._text.setStyleSheet(f'color:{TEXT_PRIMARY};border:none;background:transparent;')
        self._text.setAlignment(Qt.AlignmentFlag.AlignCenter); ly.addWidget(self._text)
        self.hide()
        self._timer = QTimer(self); self._timer.setSingleShot(True); self._timer.timeout.connect(self.hide)

    def show_expr(self, expr_type, text=''):
        emoji, default = EXPRESSIONS.get(expr_type, ('', '...'))
        self._emoji.setText(emoji); self._text.setText(text or default)
        self.show(); self._timer.start(2500)


# ═══════════════════════════════════════════════════════════
# Blackboard
# ═══════════════════════════════════════════════════════════

class Blackboard(QFrame):
    def __init__(self):
        super().__init__()
        self.setStyleSheet(f'background:{BG_PANEL};border:1px solid {BORDER_SUBTLE};border-radius:10px;')
        ly = QVBoxLayout(self); ly.setContentsMargins(10,8,10,8)
        t = QLabel('黑板 · 符号→标签绑定'); t.setFont(QFont('Helvetica Neue',9))
        t.setStyleSheet(f'color:{TEXT_SECONDARY};border:none;'); ly.addWidget(t)
        self._content = QLabel('(空)'); self._content.setFont(QFont('Menlo',9))
        self._content.setStyleSheet(f'color:{TEXT_DIM};border:none;'); self._content.setWordWrap(True)
        ly.addWidget(self._content)

    def refresh(self, memory, engine=None):
        lines = []
        if engine is None:
            for sym, counter in sorted(memory.counts.items()):
                if not counter: continue
                parts = [f'{l}({c})' for l, c in counter.most_common(2)]
                info = GENESIS_OBJECTS.get(sym, {})
                name = info.get('name', f'obj{sym}')
                cat_cn = CAT_NAMES_CN.get(info.get('category',''), '?')
                lines.append(f's{sym:02d} {name:<6} [{cat_cn}] → {", ".join(parts)}')
            self._content.setText('\n'.join(lines) if lines else '(空 — 尚未教学)')
            self._content.setStyleSheet(f'color:{TEXT_PRIMARY if lines else TEXT_DIM};border:none;')
            return

        active = 'pos_head'
        if engine._use_dpmeans: active = 'dpmeans'
        elif engine._use_functional: active = 'functional'
        elif engine._use_fused: active = 'fused'

        # Summary header
        n_pos = len(set(engine._obj_to_sym.values()))
        n_dpm = engine._dpmeans_stats['n_clusters'] if engine._dpmeans_stats else '?'
        n_func = engine._func_stats['n_clusters'] if engine._func_stats else '?'
        n_fused = engine._fused_stats['n_clusters'] if engine._fused_stats else '?'

        markers = {'pos_head': '', 'dpmeans': '', 'functional': '', 'fused': ''}
        markers[active] = ' ◀ 当前'

        lines.append(f' 监督 pos_head:  {n_pos}符号{markers["pos_head"]}')
        lines.append(f' 无监督视觉:     {n_dpm}符号{markers["dpmeans"]}')
        lines.append(f' 功能因果(纯物理):{n_func}符号{markers["functional"]}')
        lines.append(f' 视觉+功能融合:   {n_fused}符号{markers["fused"]}')
        lines.append('')

        # Show the active system's groups
        if active == 'pos_head':
            lines.append('── 监督 1:1 映射 ──')
            for oid in range(N_OBJECTS):
                name = GENESIS_OBJECTS[oid]['name']
                sym = engine._obj_to_sym.get(oid, oid)
                best = ''
                if memory and sym in memory.counts and memory.counts[sym]:
                    best = ' → ' + memory.counts[sym].most_common(1)[0][0]
                lines.append(f'  {name}{best}')
        elif active == 'dpmeans':
            dpm_groups = engine._dpmeans.get_sym_to_objs()
            lines.append(f'── 无监督视觉 + 教学 ({len(dpm_groups)}大类) ──')
            for sym, objs in sorted(dpm_groups.items()):
                parts = []
                for o in objs:
                    name = GENESIS_OBJECTS[o]['name']
                    if o in engine._taught_obj:
                        parts.append(f'{name}★')
                    else:
                        parts.append(name)
                names = ','.join(parts[:6])
                if len(objs) > 6: names += f'+{len(objs)-6}'
                # Category label from teaching
                cat_label = engine._parent_category.get(sym, '')
                label_str = f' → {cat_label}' if cat_label else ''
                lines.append(f'  s{sym:02d}{label_str} [{len(objs)}个]: {names}')
                # Sub-clusters (teaching-driven differentiation)
                if sym in engine._sub_clusters and engine._sub_clusters[sym]:
                    for sub in engine._sub_clusters[sym]:
                        taught_here = [GENESIS_OBJECTS[o]['name']
                                       for o, (s, _) in engine._taught_obj.items()
                                       if s == sub['sub_sym']]
                        lines.append(f'    └ {sub["sub_sym"]}: "{sub["label"]}" ← {",".join(taught_here)}')
        elif active == 'functional':
            func_groups = engine._func_dpmeans.get_sym_to_objs()
            lines.append(f'── 功能因果 ({len(func_groups)}符号, 纯物理) ──')
            for sym, objs in sorted(func_groups.items()):
                names = ','.join(GENESIS_OBJECTS[o]['name'][:4] for o in objs[:6])
                if len(objs) > 6: names += f'+{len(objs)-6}'
                # Show dominant actions
                fp = engine._func_fingerprints.get(objs[0])
                acts = []
                for i, a in enumerate(['抓','倒','切','滚','盛','敲']):
                    if fp is not None and fp[i*4] > 0.5:
                        acts.append(a)
                cats = set(GENESIS_OBJECTS[o]['category'][:2] for o in objs)
                lines.append(f'  s{sym:02d} [{len(objs)}] {"".join(acts)}: {names}  [{",".join(sorted(cats))}]')
        elif active == 'fused':
            fused_groups = engine._fused_dpmeans.get_sym_to_objs()
            lines.append(f'── 视觉+功能融合 ({len(fused_groups)}符号) ──')
            for sym, objs in sorted(fused_groups.items()):
                names = ','.join(GENESIS_OBJECTS[o]['name'][:4] for o in objs[:6])
                if len(objs) > 6: names += f'+{len(objs)-6}'
                cats = set(GENESIS_OBJECTS[o]['category'][:2] for o in objs)
                lines.append(f'  s{sym:02d} [{len(objs)}]: {names}  [{",".join(sorted(cats))}]')

        self._content.setText('\n'.join(lines) if lines else '(空 — 尚未教学)')
        self._content.setStyleSheet(f'color:{TEXT_PRIMARY if lines else TEXT_DIM};border:none;')


# ═══════════════════════════════════════════════════════════
# Main Window
# ═══════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════
# Auto-Demo Guided Tour
# ═══════════════════════════════════════════════════════════

class DemoGuide:
    """Step-by-step guided tour showcasing all demo features.

    Each step auto-executes an action (show object, teach, query, etc.)
    and waits for user to click "下一步" before proceeding.
    """

    def __init__(self, window):
        self._win = window
        self._step_idx = 0
        self._steps = self._build_script()
        self._panel = None
        self._overlay = None
        self._active = False

    def _build_script(self):
        """Define the full tour script."""
        return [
            {
                'title': '欢迎！',
                'text': '这是一个基于世界模型的物理接地教学系统。\n\n'
                        '角色通过 V-JEPA 视觉编码器「看见」36 个物体，\n'
                        '每个物体有自己的物理符号。\n\n'
                        '你将教会角色认识这些物品，\n'
                        '见证语义从物理交互中涌现。',
                'action': None,
                'highlight': None,
                'delay': 0,
            },
            {
                'title': '第1步：浏览物品',
                'text': '先在下方分类标签页中点击一个物品，\n'
                        '比如「水果」标签中的「红苹果」。\n\n'
                        '角色会看到这个物品并尝试识别它。',
                'action': None,
                'highlight': 'tabs',
                'delay': 0,
            },
            {
                'title': '第2步：多视角观察',
                'text': '点击画面下方的 ◀ ▶ 按钮，\n'
                        '切换不同摄像机角度观察同一物品。\n\n'
                        '无论从哪个角度看，\n'
                        'V-JEPA 都能稳定映射到同一个符号。',
                'action': 'cycle_view',
                'highlight': 'view_controls',
                'delay': 500,
            },
            {
                'title': '第3步：教学——告诉角色名字',
                'text': '现在角色看到了红苹果但还不认识它。\n\n'
                        '在右侧「教学」栏输入「红苹果」\n'
                        '然后按回车或点「教」按钮。',
                'action': None,
                'highlight': 'teach',
                'delay': 0,
            },
            {
                'title': '第4步：识别——角色认出来了',
                'text': '再次点击红苹果按钮。\n\n'
                        '角色现在认出它了！\n'
                        '表达式变成 😊，说出「红苹果」。\n'
                        '黑板里出现了 sym→红苹果 的绑定。',
                'action': 'show_apple',
                'highlight': 'tabs',
                'delay': 200,
            },
            {
                'title': '第5步：个人记忆——讲故事',
                'text': '教学不只是标签，还可以注入个人记忆。\n\n'
                        '自动教学：\n'
                        '「这是奶奶留下的青花茶杯，五岁时打碎了杯沿」\n\n'
                        '系统自动提取：来源=奶奶、情感=珍惜、\n'
                        '材质=青花瓷、故事=打碎了杯沿。',
                'action': 'teach_memory',
                'action_data': {'obj_id': 7, 'label': '青花茶杯',
                                'full_text': '这是奶奶留下的青花茶杯，五岁时打碎了杯沿'},
                'highlight': 'teach',
                'delay': 600,
            },
            {
                'title': '第6步：记忆回忆',
                'text': '再次展示茶杯。\n\n'
                        '注意右侧 object info 现在显示了\n'
                        '个人记忆：「奶奶留下的青花瓷茶杯...」\n\n'
                        '常识来自知识库，记忆来自你。',
                'action': 'show_teacup',
                'highlight': 'object_info',
                'delay': 400,
            },
            {
                'title': '第7步：批量教学——注入知识库',
                'text': '自动注入 900+ 条结构化知识：\n'
                        '36 个物体的属性、故事、用途、关系。\n\n'
                        '这就是「常识层」——可分享、可打包。\n'
                        '知识注入后即可进行自由问答。',
                'action': 'ingest',
                'highlight': 'ingest',
                'delay': 300,
            },
            {
                'title': '第8步：知识问答',
                'text': '自动提问：「红苹果有什么故事」\n\n'
                        '角色从知识库中检索并回答。\n\n'
                        '你也可以自由提问：\n'
                        '「香蕉是什么颜色」「水果有哪些」\n'
                        '「茶杯有什么用」',
                'action': 'command',
                'action_data': {'text': '红苹果有什么故事'},
                'highlight': 'command',
                'delay': 400,
            },
            {
                'title': '第9步：记忆搜索',
                'text': '自动提问：「奶奶留下了什么」\n\n'
                        '角色搜索所有个人记忆，\n'
                        '找到 source=奶奶 的物品。\n\n'
                        '——常识可以下载，记忆是你的。',
                'action': 'command',
                'action_data': {'text': '奶奶留下了什么'},
                'highlight': 'command',
                'delay': 400,
            },
            {
                'title': '第10步：反向查询——对话取物',
                'text': '自动提问：「给我尺子」\n\n'
                        '系统通过 reverse_query 找到尺子的符号，\n'
                        '自动切换到尺子的画面。\n\n'
                        '这是双向语言接地——\n'
                        '看到东西能叫出名字，听到名字能找到东西。',
                'action': 'command',
                'action_data': {'text': '给我尺子'},
                'highlight': 'command',
                'delay': 400,
            },
            {
                'title': '演示完成！',
                'text': '你体验了完整的 Dual-Engine 架构：\n\n'
                        '🔬 本能层：V-JEPA 视觉符号（写保护）\n'
                        '📚 常识层：知识库批量注入（可分享）\n'
                        '💭 记忆层：个人叙事时间线（私有）\n\n'
                        '核心论文论证链：\n'
                        '教学驱动 → 符号接地 → 语义涌现\n\n'
                        '试试自由探索吧！',
                'action': None,
                'highlight': None,
                'delay': 0,
            },
        ]

    # ═══════════════════════════════════════════════════════
    # UI
    # ═══════════════════════════════════════════════════════

    def start(self):
        self._step_idx = 0
        self._active = True
        self._create_panel()
        self._show_step(0)

    def _create_panel(self):
        """Floating guide panel at bottom-center."""
        # Destroy any previous panel to prevent duplicates
        if self._panel is not None:
            self._panel.hide()
            self._panel.deleteLater()
            self._panel = None

        self._panel = QFrame(self._win.centralWidget())
        self._panel.setStyleSheet(
            f'background:#1A1A24;border:2px solid {ACCENT};border-radius:14px;')
        self._panel.setFixedSize(560, 180)
        self._panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)

        ly = QVBoxLayout(self._panel)
        ly.setContentsMargins(16, 12, 16, 10)
        ly.setSpacing(6)

        self._guide_title = QLabel('')
        self._guide_title.setFont(QFont('Helvetica Neue', 13, QFont.Weight.Bold))
        self._guide_title.setStyleSheet(f'color:{ACCENT};border:none;')
        ly.addWidget(self._guide_title)

        self._guide_text = QLabel('')
        self._guide_text.setFont(QFont('Helvetica Neue', 11))
        self._guide_text.setStyleSheet(f'color:{TEXT_PRIMARY};border:none;')
        self._guide_text.setWordWrap(True)
        ly.addWidget(self._guide_text)

        btn_row = QHBoxLayout()
        btn_row.addStretch()

        self._skip_btn = QPushButton('跳过演示')
        self._skip_btn.setFont(QFont('Helvetica Neue', 9))
        self._skip_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._skip_btn.setMinimumSize(80, 32)
        self._skip_btn.setStyleSheet(
            f'QPushButton {{ background:transparent; color:{TEXT_DIM}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:4px 12px; }}'
            f'QPushButton:hover {{ color:{TEXT_PRIMARY}; border-color:{ACCENT}; }}')
        self._skip_btn.clicked.connect(self._skip)
        btn_row.addWidget(self._skip_btn)

        self._next_btn = QPushButton('下一步 ▶')
        self._next_btn.setFont(QFont('Helvetica Neue', 11))
        self._next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._next_btn.setMinimumSize(100, 36)
        self._next_btn.setStyleSheet(
            f'QPushButton {{ background:{ACCENT}; color:#0D0D10; border:none; border-radius:8px; padding:6px 20px; font-weight:bold; }}'
            f'QPushButton:hover {{ background:#D4A67A; }}')
        self._next_btn.clicked.connect(self._next)
        btn_row.addWidget(self._next_btn)

        ly.addLayout(btn_row)
        self._panel.hide()

    def _show_step(self, idx):
        if idx >= len(self._steps):
            self._finish()
            return

        step = self._steps[idx]
        self._guide_title.setText(f'📖 {step["title"]}')
        self._guide_text.setText(step['text'])

        if idx == len(self._steps) - 1:
            self._next_btn.setText('✓ 完成')

        # Auto-execute action
        action = step.get('action')
        if action and self._win._engine:
            engine = self._win._engine
            if action == 'show_apple':
                self._win._on_show_object(0, 0)
            elif action == 'show_teacup':
                self._win._on_show_object(7, 0)
            elif action == 'cycle_view':
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(step.get('delay', 200),
                                  lambda: self._win._cycle_view(1))
            elif action == 'teach_memory':
                ad = step.get('action_data', {})
                obj_id = ad.get('obj_id', 7)
                label = ad.get('label', '茶杯')
                full_text = ad.get('full_text', label)
                # First show the object, then teach with memory text
                self._win._on_show_object(obj_id, 0)
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(step.get('delay', 600),
                                  lambda: self._execute_teach_memory(label, full_text))
            elif action == 'ingest':
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(step.get('delay', 300),
                                  lambda: self._win._on_ingest_knowledge())
            elif action == 'command':
                ad = step.get('action_data', {})
                cmd_text = ad.get('text', '')
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(step.get('delay', 400),
                                  lambda t=cmd_text: self._execute_command(t))

        # Position panel at bottom center
        self._panel.move(
            (self._win.centralWidget().width() - 560) // 2,
            self._win.centralWidget().height() - 200)
        self._panel.show()
        self._panel.raise_()
        self._panel.setFocus()

        # Highlight relevant area
        self._highlight_area(step.get('highlight'))

    def _highlight_area(self, area):
        """Show a subtle highlight on the target UI area."""
        if hasattr(self, '_highlight_frame') and self._highlight_frame:
            self._highlight_frame.hide()
            self._highlight_frame.deleteLater()
            self._highlight_frame = None
        if not area:
            return

        target = None
        if area == 'tabs':
            target = self._win.findChild(QTabWidget)
        elif area == 'teach':
            target = self._win._teach_input
        elif area == 'command':
            target = self._win._cmd_input
        elif area == 'view_controls':
            target = self._win._view_prev
        elif area == 'ingest':
            target = self._win._ingest_btn
        elif area == 'object_info':
            target = self._win._obj_info

        if target and target.isVisible():
            geo = target.geometry()
            pos = target.mapTo(self._win.centralWidget(), geo.topLeft())

            h = QFrame(self._win.centralWidget())
            h.setGeometry(pos.x() - 4, pos.y() - 4, geo.width() + 8, geo.height() + 8)
            h.setStyleSheet(
                f'background:transparent;border:2px solid {ACCENT};border-radius:8px;')
            h.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            h.show()
            self._highlight_frame = h

    def _execute_teach_memory(self, label, full_text):
        """Auto-execute teaching with memory slot extraction."""
        if not self._win or not self._win._engine:
            return
        mu = self._win._engine.teach(label, full_text=full_text)
        if mu:
            mem = mu.get('memory')
            if mem and mem.slots:
                slot_str = ' · '.join(f'{k}={v}' for k, v in mem.slots.items())
                self._win._expr_overlay.show_expr('surprised', f'记住了: 「{label}」\n{slot_str}')
            else:
                self._win._expr_overlay.show_expr('happy', f'学会了: 「{label}」')
            self._win._char_emoji.setText('😊')
            self._win._relationship = min(100, self._win._relationship + 2)
            self._win._refresh_panels()

    def _execute_command(self, text):
        """Auto-execute a dialogue command."""
        if not self._win or not self._win._engine:
            return
        self._win._cmd_input.setText(text)
        result = self._win._engine.respond_to_command(text)
        self._win._cmd_input.clear()
        r = result['response']
        self._win._expr_overlay.show_expr(r.expression, r.text)
        self._win._char_emoji.setText(EXPRESSIONS.get(r.expression, ('', ''))[0])
        if result.get('obj_id') is not None:
            from PyQt6.QtCore import QTimer
            QTimer.singleShot(1500, lambda: self._win._on_show_object(result['obj_id'], 0))
        self._win._refresh_panels()

    def _next(self):
        self._step_idx += 1
        self._show_step(self._step_idx)

    def _skip(self):
        self._finish()

    def _finish(self):
        self._active = False
        if self._panel:
            self._panel.hide()
            self._panel.deleteLater()
            self._panel = None
        if hasattr(self, '_highlight_frame') and self._highlight_frame:
            self._highlight_frame.hide()
            self._highlight_frame.deleteLater()
            self._highlight_frame = None
        if self._win:
            self._win._demo_btn.setEnabled(True)
            self._win._demo_btn.setText('▶ 开始演示')
            self._win._demo_btn.setStyleSheet(
                'background:#50A060;color:#fff;border:none;border-radius:6px;padding:5px 16px;font-weight:bold;')
            self._win._demo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._win._status.showMessage('演示结束 · 自由探索吧！')


class GenesisDemoWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Genesis · 36物体世界模型教学演示')
        self.setMinimumSize(1520, 920)
        self.setStyleSheet(f'background-color:{BG_DEEP};')

        self._engine = None
        self._loader = None
        self._relationship = 0
        self._demo_guide = None

        os.makedirs(os.path.join(SCRIPT_DIR, 'saves'), exist_ok=True)
        self._memory_path = os.path.join(SCRIPT_DIR, 'saves', 'memory.json')
        self._concept_path = os.path.join(SCRIPT_DIR, 'saves', 'concept.json')

        self._setup_ui()
        self._init_engine()

        self._emotion_timer = QTimer(self)
        self._emotion_timer.timeout.connect(self._tick); self._emotion_timer.start(100)

    def _setup_ui(self):
        c = QWidget(); self.setCentralWidget(c)
        root = QVBoxLayout(c); root.setContentsMargins(10,8,10,6); root.setSpacing(6)

        root.addLayout(self._title_bar())

        # Main row: frame view + sidebar
        main = QHBoxLayout(); main.setSpacing(8)

        # ── Frame panel ──
        vf, vl = _panel(); vl.setContentsMargins(2,2,2,2)
        self._frame_label = QLabel()
        self._frame_label.setMinimumSize(540, 540)
        self._frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_label.setStyleSheet('border:none;background-color:#000;border-radius:8px;')
        vl.addWidget(self._frame_label)

        # Expression overlay
        self._expr_overlay = ExprOverlay(self._frame_label)
        self._expr_overlay.setGeometry(100, 30, 340, 100)

        # View controls
        view_row = QHBoxLayout(); view_row.setSpacing(8)
        self._view_prev = QPushButton('◀')
        self._view_next = QPushButton('▶')
        for b in [self._view_prev, self._view_next]:
            b.setFont(QFont('Helvetica Neue', 14))
            b.setStyleSheet(f'background:transparent;color:{TEXT_SECONDARY};border:none;padding:4px 8px;')
            b.setFixedWidth(36)
        self._view_label = QLabel('视角 1/4'); self._view_label.setFont(QFont('Helvetica Neue',9))
        self._view_label.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        view_row.addStretch(); view_row.addWidget(self._view_prev)
        view_row.addWidget(self._view_label); view_row.addWidget(self._view_next); view_row.addStretch()
        vl.addLayout(view_row)
        self._view_prev.clicked.connect(lambda: self._cycle_view(-1))
        self._view_next.clicked.connect(lambda: self._cycle_view(1))

        # Camera orbit controls (real-time 3D only)
        orbit_row = QHBoxLayout(); orbit_row.setSpacing(8)
        self._orbit_left = QPushButton('↺')
        self._orbit_right = QPushButton('↻')
        for b in [self._orbit_left, self._orbit_right]:
            b.setFont(QFont('Helvetica Neue', 12))
            b.setStyleSheet(f'background:transparent;color:{TEXT_DIM};border:none;padding:4px 8px;')
            b.setFixedWidth(36)
            b.setToolTip('旋转摄像机')
        self._orbit_label = QLabel('旋转'); self._orbit_label.setFont(QFont('Helvetica Neue',8))
        self._orbit_label.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        orbit_row.addStretch(); orbit_row.addWidget(self._orbit_left)
        orbit_row.addWidget(self._orbit_label); orbit_row.addWidget(self._orbit_right); orbit_row.addStretch()
        vl.addLayout(orbit_row)
        self._orbit_left.clicked.connect(lambda: self._orbit_camera(-0.3))
        self._orbit_right.clicked.connect(lambda: self._orbit_camera(0.3))
        self._camera_azimuth = 0.0

        # Object info line
        self._frame_info = QLabel('')
        self._frame_info.setFont(QFont('Helvetica Neue',9))
        self._frame_info.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        self._frame_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vl.addWidget(self._frame_info)

        main.addWidget(vf, 5)

        # ── Right sidebar ──
        sb = QVBoxLayout(); sb.setSpacing(6)

        # Character
        cf, cl = _panel('角色状态')
        self._char_emoji = QLabel('😶'); self._char_emoji.setFont(QFont('Apple Color Emoji', 40))
        self._char_emoji.setAlignment(Qt.AlignmentFlag.AlignCenter); self._char_emoji.setStyleSheet('border:none;background:transparent;')
        cl.addWidget(self._char_emoji)
        self._char_text = QLabel('准备就绪'); self._char_text.setFont(QFont('Helvetica Neue',11))
        self._char_text.setStyleSheet(f'color:{TEXT_PRIMARY};border:none;'); self._char_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(self._char_text)
        self._char_known = QLabel('已知: 0 物品'); self._char_known.setFont(QFont('Helvetica Neue',9))
        self._char_known.setStyleSheet(f'color:{TEXT_SECONDARY};border:none;'); self._char_known.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(self._char_known)
        self._rel_bar = QLabel('▁▁▁▁▁▁▁▁▁▁'); self._rel_bar.setFont(QFont('Helvetica Neue',9))
        self._rel_bar.setStyleSheet(f'color:{ACCENT};border:none;'); self._rel_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cl.addWidget(self._rel_bar)
        sb.addWidget(cf)

        # Teach
        tf, tl = _panel('教学')
        tr = QHBoxLayout()
        self._teach_input = QLineEdit(); self._teach_input.setPlaceholderText('输入标签...')
        self._teach_input.setFont(QFont('Helvetica Neue',10))
        self._teach_input.setStyleSheet(f'background:{BG_ELEVATED};color:{TEXT_PRIMARY};border:1px solid {BORDER_SUBTLE};border-radius:6px;padding:5px 8px;')
        self._teach_input.returnPressed.connect(self._on_teach); tr.addWidget(self._teach_input)
        tb = QPushButton('教'); tb.setFont(QFont('Helvetica Neue',10))
        tb.setStyleSheet(f'background:{ACCENT};color:{BG_PANEL};border:none;border-radius:6px;padding:5px 12px;')
        tb.clicked.connect(self._on_teach); tr.addWidget(tb); tl.addLayout(tr); sb.addWidget(tf)

        # Knowledge ingestion
        kf, kl = _panel('知识库')
        kr = QHBoxLayout()
        self._ingest_btn = QPushButton('📖 批量教学'); self._ingest_btn.setFont(QFont('Helvetica Neue',10))
        self._ingest_btn.setStyleSheet(f'background:#50A060;color:#fff;border:none;border-radius:6px;padding:6px 12px;')
        self._ingest_btn.clicked.connect(self._on_ingest_knowledge); kr.addWidget(self._ingest_btn)
        self._sgs_btn = QPushButton('🔬 泛化验证'); self._sgs_btn.setFont(QFont('Helvetica Neue',10))
        self._sgs_btn.setStyleSheet(f'background:{BG_ELEVATED};color:{ACCENT};border:1px solid {ACCENT};border-radius:6px;padding:6px 10px;')
        self._sgs_btn.clicked.connect(self._on_run_sgs)
        self._sgs_btn.setToolTip('运行 Leave-K-Out 交叉验证，测试跨物体语义泛化能力')
        kr.addWidget(self._sgs_btn)
        kl.addLayout(kr)

        # DP-Means toggle
        dpm_row = QHBoxLayout()
        self._dpm_toggle = QPushButton('⎇ 切换到无监督符号')
        self._dpm_toggle.setFont(QFont('Helvetica Neue',9))
        self._dpm_toggle.setStyleSheet(
            f'background:{BG_ELEVATED};color:{ACCENT};border:1px solid {ACCENT};border-radius:4px;padding:4px 8px;')
        self._dpm_toggle.clicked.connect(self._on_toggle_dpmeans)
        self._dpm_toggle.setToolTip('切换 pos_head ↔ DP-Means 符号系统')
        dpm_row.addWidget(self._dpm_toggle)
        kl.addLayout(dpm_row)

        # Lambda slider row
        lam_row = QHBoxLayout(); lam_row.setSpacing(4)
        lam_lbl = QLabel('λ:'); lam_lbl.setFont(QFont('Helvetica Neue',8))
        lam_lbl.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        lam_row.addWidget(lam_lbl)
        from PyQt6.QtWidgets import QSlider
        self._lam_slider = QSlider(Qt.Orientation.Horizontal)
        self._lam_slider.setRange(40, 80); self._lam_slider.setValue(60)
        self._lam_slider.setStyleSheet(f'background:transparent;')
        self._lam_slider.valueChanged.connect(self._on_lambda_changed)
        lam_row.addWidget(self._lam_slider)
        self._lam_label = QLabel('0.55'); self._lam_label.setFont(QFont('Helvetica Neue',8))
        self._lam_label.setStyleSheet(f'color:{TEXT_SECONDARY};border:none;')
        lam_row.addWidget(self._lam_label)
        kl.addLayout(lam_row)

        self._k_stats = QLabel('未加载文档'); self._k_stats.setFont(QFont('Helvetica Neue',8))
        self._k_stats.setStyleSheet(f'color:{TEXT_DIM};border:none;'); self._k_stats.setWordWrap(True)
        kl.addWidget(self._k_stats); sb.addWidget(kf)

        # Command
        cmf, cml = _panel('对话')
        cr = QHBoxLayout()
        self._cmd_input = QLineEdit(); self._cmd_input.setPlaceholderText('"你是我的爱人"...')
        self._cmd_input.setFont(QFont('Helvetica Neue',10))
        self._cmd_input.setStyleSheet(f'background:{BG_ELEVATED};color:{TEXT_PRIMARY};border:1px solid {BORDER_SUBTLE};border-radius:6px;padding:5px 8px;')
        self._cmd_input.returnPressed.connect(self._on_command); cr.addWidget(self._cmd_input)
        sb2 = QPushButton('说'); sb2.setFont(QFont('Helvetica Neue',10))
        sb2.setStyleSheet(f'background:{CHARACTER_ACCENT};color:{BG_PANEL};border:none;border-radius:6px;padding:5px 12px;')
        sb2.clicked.connect(self._on_command); cr.addWidget(sb2); cml.addLayout(cr); sb.addWidget(cmf)

        # Object info
        self._obj_info = QLabel('')
        self._obj_info.setFont(QFont('Helvetica Neue',9)); self._obj_info.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        self._obj_info.setWordWrap(True); sb.addWidget(self._obj_info)
        sb.addStretch()
        main.addLayout(sb, 2)
        root.addLayout(main, 5)

        # Category tabs
        self._build_tabs(root)

        # Bottom row
        bot = QHBoxLayout(); bot.setSpacing(8)
        self._blackboard = Blackboard(); bot.addWidget(self._blackboard, 3)
        hf, hl = _panel('符号分布')
        self._hist_label = QLabel(''); self._hist_label.setFont(QFont('Menlo',8))
        self._hist_label.setStyleSheet(f'color:{TEXT_SECONDARY};border:none;'); hl.addWidget(self._hist_label)
        bot.addWidget(hf, 2)
        root.addLayout(bot)

        self._status = QStatusBar(); self._status.setFont(QFont('Helvetica Neue',9))
        self._status.setStyleSheet(f'color:{TEXT_DIM};background:transparent;border:none;'); self.setStatusBar(self._status)

    def _build_tabs(self, root):
        tw = QTabWidget()
        tw.setStyleSheet(f'''
            QTabWidget::pane {{ border:1px solid {BORDER_SUBTLE}; border-radius:8px; background:{BG_PANEL}; }}
            QTabBar::tab {{ background:{BG_ELEVATED}; color:{TEXT_SECONDARY}; padding:5px 16px; border-radius:4px; margin:2px; }}
            QTabBar::tab:selected {{ background:{BG_PANEL}; color:{TEXT_PRIMARY}; }}
        ''')
        for cat in CATEGORIES:
            cat_objs = [(oid, info) for oid, info in GENESIS_OBJECTS.items() if info['category'] == cat]
            cw = QWidget(); gl = QGridLayout(cw); gl.setSpacing(4)
            for i, (oid, info) in enumerate(cat_objs):
                btn = QPushButton(info['name']); btn.setFont(QFont('Helvetica Neue',9))
                c = info['color']; hc = '#{:02x}{:02x}{:02x}'.format(int(c[0]*255),int(c[1]*255),int(c[2]*255))
                btn.setStyleSheet(f'''
                    QPushButton {{ background:{BG_ELEVATED}; color:{hc}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:6px 12px; }}
                    QPushButton:hover {{ background:{ACCENT}; color:{BG_PANEL}; border:1px solid {ACCENT}; }}
                ''')
                btn.clicked.connect(lambda checked, o=oid: self._on_show_object(o, 0))
                gl.addWidget(btn, i // 3, i % 3)
            tw.addTab(cw, f'{CAT_NAMES_CN.get(cat,cat)} ({len(cat_objs)})')
        tw.setMaximumHeight(160)
        root.addWidget(tw)

        # ── Causal action exploration panel ──
        af, al = _panel('🔧 动作探索 (因果知识)')
        ar = QHBoxLayout(); ar.setSpacing(4)
        self._action_btns = []
        for ai, aname in enumerate(ACTION_NAMES):
            ab = QPushButton(aname); ab.setFont(QFont('Helvetica Neue',9))
            ab.setStyleSheet(f'''
                QPushButton {{ background:{BG_ELEVATED}; color:{TEXT_SECONDARY}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:5px 8px; }}
                QPushButton:hover {{ background:{ACCENT}; color:{BG_PANEL}; border:1px solid {ACCENT}; }}
            ''')
            ab.setToolTip(f'对当前选中物品执行"{aname}"动作')
            ab.clicked.connect(lambda checked, a=ai: self._on_act(a))
            ar.addWidget(ab)
            self._action_btns.append(ab)
        al.addLayout(ar)

        self._causal_info = QLabel('选择物品后点击动作按钮探索因果知识')
        self._causal_info.setFont(QFont('Helvetica Neue',8))
        self._causal_info.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        self._causal_info.setWordWrap(True)
        al.addWidget(self._causal_info)

        # Auto-explore row
        aer = QHBoxLayout(); aer.setSpacing(6)
        self._explore_btn = QPushButton('🔍 自动探索')
        self._explore_btn.setFont(QFont('Helvetica Neue',9))
        self._explore_btn.setStyleSheet(
            f'background:{BG_ELEVATED};color:{ACCENT};border:1px solid {ACCENT};border-radius:4px;padding:4px 10px;')
        self._explore_btn.clicked.connect(self._on_start_explore)
        self._explore_btn.setToolTip('好奇心驱动自动探索: 优先选择最不确定的(物品,动作)组合')
        aer.addWidget(self._explore_btn)
        self._explore_steps = QLineEdit('20'); self._explore_steps.setFont(QFont('Helvetica Neue',9))
        self._explore_steps.setFixedWidth(36)
        self._explore_steps.setStyleSheet(f'background:{BG_ELEVATED};color:{TEXT_PRIMARY};border:1px solid {BORDER_SUBTLE};border-radius:4px;padding:3px 4px;')
        aer.addWidget(self._explore_steps)
        self._explore_stop = QPushButton('⏹'); self._explore_stop.setFont(QFont('Helvetica Neue',9))
        self._explore_stop.setFixedWidth(28)
        self._explore_stop.setStyleSheet(f'background:{BG_ELEVATED};color:{TEXT_DIM};border:1px solid {BORDER_SUBTLE};border-radius:4px;padding:3px 4px;')
        self._explore_stop.clicked.connect(self._on_stop_explore)
        self._explore_stop.setEnabled(False)
        aer.addWidget(self._explore_stop)
        self._explore_progress = QLabel(''); self._explore_progress.setFont(QFont('Helvetica Neue',8))
        self._explore_progress.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        aer.addWidget(self._explore_progress)
        aer.addStretch()
        al.addLayout(aer)

        # Batch train button
        btr = QHBoxLayout(); btr.setSpacing(6)
        self._causal_train_btn = QPushButton('⚡ 批量训练因果模型')
        self._causal_train_btn.setFont(QFont('Helvetica Neue',9))
        self._causal_train_btn.setStyleSheet(
            f'background:{BG_ELEVATED};color:{ACCENT};border:1px solid {ACCENT};border-radius:4px;padding:4px 10px;')
        self._causal_train_btn.clicked.connect(self._on_train_causal)
        self._causal_train_btn.setToolTip('在所有收集的交互经验上训练 CausalPredictor')
        btr.addWidget(self._causal_train_btn)
        btr.addStretch()
        al.addLayout(btr)

        root.addWidget(af)

        # ── Causal chain panel ──
        cf2, cl2 = _panel('🔗 因果链 (多步序列)')
        # Toolbar
        ctr = QHBoxLayout(); ctr.setSpacing(6)
        self._chain_undo = QPushButton('↩ 撤销'); self._chain_undo.setFont(QFont('Helvetica Neue',8))
        self._chain_undo.setStyleSheet(f'background:{BG_ELEVATED};color:{TEXT_SECONDARY};border:1px solid {BORDER_SUBTLE};border-radius:4px;padding:3px 8px;')
        self._chain_undo.clicked.connect(self._on_chain_undo)
        ctr.addWidget(self._chain_undo)
        self._chain_clear = QPushButton('✕ 清空'); self._chain_clear.setFont(QFont('Helvetica Neue',8))
        self._chain_clear.setStyleSheet(f'background:{BG_ELEVATED};color:{TEXT_SECONDARY};border:1px solid {BORDER_SUBTLE};border-radius:4px;padding:3px 8px;')
        self._chain_clear.clicked.connect(self._on_chain_clear)
        ctr.addWidget(self._chain_clear)
        ctr.addStretch()
        self._chain_stats = QLabel(''); self._chain_stats.setFont(QFont('Helvetica Neue',8))
        self._chain_stats.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        ctr.addWidget(self._chain_stats)
        cl2.addLayout(ctr)
        # Chain display
        self._chain_view = QLabel('因果链为空 · 选物品后点击动作按钮开始构建')
        self._chain_view.setFont(QFont('Helvetica Neue',8))
        self._chain_view.setStyleSheet(f'color:{TEXT_DIM};border:none;background:{BG_ELEVATED};border-radius:4px;padding:6px;')
        self._chain_view.setWordWrap(True)
        self._chain_view.setMaximumHeight(140)
        cl2.addWidget(self._chain_view)
        root.addWidget(cf2)

    def _title_bar(self):
        row = QHBoxLayout()
        t = QLabel('✦  Genesis World Model'); t.setFont(QFont('Helvetica Neue',16,QFont.Weight.Light))
        t.setStyleSheet(f'color:{TEXT_PRIMARY};border:none;'); row.addWidget(t)
        row.addSpacing(10)
        s = QLabel('·  36物体 · 6类别 · 教学驱动语义涌现')
        s.setFont(QFont('Helvetica Neue',11,QFont.Weight.Light)); s.setStyleSheet(f'color:{TEXT_SECONDARY};border:none;')
        row.addWidget(s); row.addStretch()
        self._demo_btn = QPushButton('▶ 开始演示'); self._demo_btn.setFont(QFont('Helvetica Neue',10))
        self._demo_btn.setStyleSheet(
            f'background:#50A060;color:#fff;border:none;border-radius:6px;padding:5px 16px;font-weight:bold;')
        self._demo_btn.clicked.connect(self._on_start_demo); row.addWidget(self._demo_btn)
        row.addSpacing(6)
        sb = QPushButton('保存'); sb.setFont(QFont('Helvetica Neue',9))
        sb.setStyleSheet(f'background:{ACCENT};color:{BG_DEEP};border:none;border-radius:4px;padding:3px 12px;')
        sb.clicked.connect(self._on_save); row.addWidget(sb)
        return row

    # ═══════════════════════════════════════════════════════
    # Engine init — one-time V-JEPA pass
    # ═══════════════════════════════════════════════════════

    def _init_engine(self):
        self._status.showMessage('加载 Genesis WM + 预编码 148 帧 (~90秒)...')
        QApplication.processEvents()

        device = ('cuda' if torch.cuda.is_available()
                  else 'mps' if torch.backends.mps.is_available()
                  else 'cpu')

        t0 = time.time()
        # Use semantic weights (contrastive-trained) — pos_head is disabled, use DP-Means
        semantic_path = os.path.join(SCRIPT_DIR, 'weights', 'genesis_wm_semantic_s42.pt')
        if os.path.exists(semantic_path):
            self._loader = GenesisWMLoader(weights_path=semantic_path, device=device)
            use_semantic = True
        else:
            self._loader = GenesisWMLoader(device=device)
            use_semantic = False

        self._status.showMessage('预编码 148 帧到符号空间...'); QApplication.processEvents()
        self._engine = GenesisDemoEngine(self._loader, device=device,
            memory_path=self._memory_path, concept_path=self._concept_path, personality_name='温润')

        # With semantic weights, pos_head is random → default to DP-Means mode
        if use_semantic:
            self._engine._use_dpmeans = True
            self._engine._run_dpmeans(lam=0.60)  # optimal λ for semantic z-space
            # Update UI to reflect DP-Means mode
            self._dpm_toggle.setText('⎇ 无监督视觉 (DP-Means)')
            self._lam_label.setText('0.60')

        elapsed = time.time() - t0
        syms = self._engine.get_symbol_distribution()
        n_active = len(syms)
        self._status.showMessage(
            f'就绪 · {N_OBJECTS}物体 · {n_active}符号活跃 · '
            f'{len(CATEGORIES)}类别 · 预编码{elapsed:.0f}s · '
            f'{self._engine.character_mind.personality.describe()}')
        self._show_frame(self._engine.get_frame(0, 0))
        self._refresh_panels()

    # ═══════════════════════════════════════════════════════
    # Interactions (instant)
    # ═══════════════════════════════════════════════════════

    def _on_show_object(self, obj_id, view=0):
        if self._engine is None: return
        result = self._engine.show_object(obj_id, view)
        if result is None: return

        # Display: use real-time 3D renderer if available, else cached PNG
        if self._engine.renderer is not None:
            frame = self._engine.renderer.render_closeup(obj_id, view, size=512)
        else:
            frame = self._engine.get_frame(obj_id, view)
        self._show_frame(frame)
        self._view_label.setText(f'视角 {view+1}/{self._engine.n_views(obj_id)}')

        sym = result['symbol']; best_label = result['best_label']
        confidence = result['confidence']; obj_name = result['obj_name']

        # DP-Means symbol (if available)
        dpm_sym = self._engine._dpmeans_obj_sym.get(obj_id, -1) if self._engine else -1
        dpm_stats = self._engine._dpmeans_stats if self._engine else None

        if best_label is None:
            expr, txt = 'curious', '「这是...？」'
        elif confidence >= 0.7:
            expr, txt = 'happy', f'「{best_label}」'
            self._relationship = min(100, self._relationship + 3)
        elif confidence < 0.5:
            expr, txt = 'confused', f'「{best_label}...？」'
        else:
            expr, txt = 'neutral', f'好像是「{best_label}」'

        # ── Metacognition: proactive help request ──
        if result.get('should_ask_for_help') and result.get('ask_text'):
            txt = result['ask_text']
            self._teach_input.setPlaceholderText(result['ask_text'])
            self._teach_input.setFocus()
        else:
            self._teach_input.setPlaceholderText('输入标签...')

        self._expr_overlay.show_expr(expr, txt)
        self._char_emoji.setText(EXPRESSIONS[expr][0])

        info = [obj_name, f'pos_s{sym:02d}']
        if dpm_stats:
            info.append(f'dpm_sym_{dpm_sym:02d}')
        if best_label: info.append(f'「{best_label}」({int(confidence*100)}%)')
        # Show personal memory if exists
        pmem = result.get('personal_memory')
        if pmem:
            info.append(f'记忆: {pmem[:50]}')
            self._obj_info.setStyleSheet(f'color:{ACCENT};border:none;')
        else:
            self._obj_info.setStyleSheet(f'color:{TEXT_DIM};border:none;')
        self._obj_info.setText(' · '.join(info))

        cat = GENESIS_OBJECTS.get(obj_id, {}).get('category','')
        self._frame_info.setText(f'{CAT_NAMES_CN.get(cat,"")} · {obj_name} · 视角 {view+1}/4')

        for i, trigger in enumerate(result.get('active_triggers', [])):
            QTimer.singleShot(600*(i+1), lambda t=trigger: self._expr_overlay.show_expr(t['expression'], t['text']))

        self._refresh_panels()
        self._refresh_causal_predictions(obj_id)

    def _on_act(self, action_idx: int):
        """Execute an action on the currently selected object."""
        if self._engine is None:
            return
        obj_id = self._engine.current_obj_id
        result = self._engine.act_on_object(obj_id, action_idx)
        if 'error' in result:
            self._causal_info.setText(f'⚠ {result["error"]}')
            return

        # Update display
        pred_p = result['prediction']
        actual = '✓' if result['actual_success'] else '✗'
        surprise = ' 😮出乎意料!' if result.get('surprised') else ''
        status_color = ACCENT if result['actual_success'] else TEXT_DIM

        self._causal_info.setText(
            f'<span style="color:{ACCENT}">{result["action_name"]}</span> '
            f'{result["obj_name"]}: '
            f'预测={pred_p:.2f} → 实际=<span style="color:{status_color}">{actual}</span>'
            f'{surprise} · '
            f'总经验={result["total_experiences"]}组')

        # Show character expression
        if result.get('surprised'):
            self._expr_overlay.show_expr('surprised',
                f'预测错了! {result["action_name"]}{result["obj_name"]}→{actual}')
            self._char_emoji.setText('😮')
        elif result['actual_success']:
            self._expr_overlay.show_expr('happy',
                f'{result["action_name"]}{result["obj_name"]}成功!')
            self._char_emoji.setText('😊')
        else:
            self._expr_overlay.show_expr('neutral',
                f'{result["action_name"]}{result["obj_name"]}失败')
            self._char_emoji.setText('😐')

        # Refresh causal predictions display + chain
        self._refresh_causal_predictions(obj_id)
        self._refresh_chain_view()

    def _refresh_causal_predictions(self, obj_id: int):
        """Update action button labels to show prediction probabilities."""
        if self._engine is None or not self._engine._causal_trained:
            for ab in self._action_btns:
                ab.setStyleSheet(f'''
                    QPushButton {{ background:{BG_ELEVATED}; color:{TEXT_SECONDARY}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:5px 8px; }}
                    QPushButton:hover {{ background:{ACCENT}; color:{BG_PANEL}; border:1px solid {ACCENT}; }}
                ''')
            return
        preds = self._engine.get_causal_predictions(obj_id)
        if not preds:
            return

        for ai, ab in enumerate(self._action_btns):
            p = preds.get(ai, 0.5)
            outcome = run_physics_oracle(obj_id, ai)
            correct = (int(p > 0.5) == outcome['success'])
            aname = ACTION_NAMES[ai]
            sym_pred = '✓' if p > 0.5 else '✗'
            sym_truth = '✓' if outcome['success'] else '✗'
            ab.setText(f'{aname} {sym_pred}({p:.0%})')

            border = '#50A060' if correct else '#C05050'
            ab.setStyleSheet(f'''
                QPushButton {{ background:#1E1E26; color:{TEXT_PRIMARY}; border:1.5px solid {border}; border-radius:6px; padding:5px 6px; font-size:8pt; }}
                QPushButton:hover {{ background:{ACCENT}; color:{BG_PANEL}; }}
            ''')

    def _on_train_causal(self):
        """Batch train the causal predictor on all collected experiences."""
        if self._engine is None:
            return
        self._status.showMessage('批量训练因果预测器...'); QApplication.processEvents()
        result = self._engine.train_causal_batch()
        n = result.get('n', 0)
        if n < 4:
            self._causal_info.setText('需要至少4组交互经验才能训练')
            return
        acc = result.get('acc', 0)
        self._causal_train_btn.setText(f'✓ 已训练 (acc={acc:.2f})')
        self._causal_train_btn.setStyleSheet(
            f'background:{BG_ELEVATED};color:{TEXT_SECONDARY};border:1px solid {BORDER_SUBTLE};border-radius:4px;padding:4px 10px;')
        self._status.showMessage(f'因果模型训练完成 · {n}组经验 · ACC={acc:.3f}')
        self._expr_overlay.show_expr('happy', f'因果知识已更新!\n{n}组交互经验, 准确率={acc:.1%}')
        self._char_emoji.setText('😊')
        # Refresh predictions for current object
        self._refresh_causal_predictions(self._engine.current_obj_id)

    # ═══════════════════════════════════════════════════════
    # Auto-exploration (curiosity-driven, QTimer-stepped)
    # ═══════════════════════════════════════════════════════

    def _on_start_explore(self):
        if self._engine is None: return
        try:
            n_steps = int(self._explore_steps.text() or '20')
        except ValueError:
            n_steps = 20

        # Get object z-vectors and train IDs from engine
        obj_z = {}
        obj_ids = list(range(N_OBJECTS))
        for oid in obj_ids:
            z = self._engine._get_obj_z(oid)
            if z is not None:
                obj_z[oid] = z

        if not obj_z:
            self._causal_info.setText('⚠ 没有可用的对象 z 向量')
            return

        # Share engine's causal predictor with the explorer
        self._engine._causal_trained = True  # mark as trained for predictions
        explorer = CuriosityExplorer(self._engine.causal, device=self._engine.device)

        # Copy existing experiences into explorer
        for exp in self._engine._causal_history:
            explorer.experiences.append(exp)
            explorer.action_counts[exp['obj_id']] += 1
            explorer.known_outcomes[(exp['obj_id'], exp['action'])] = (
                exp['outcome'], exp.get('uncertainty_before', 0.5))

        self._explore_state = {
            'explorer': explorer, 'obj_z': obj_z, 'obj_ids': obj_ids,
            'total': n_steps, 'step': 0, 'discoveries': 0,
        }
        self._explore_timer = QTimer(self)
        self._explore_timer.timeout.connect(self._on_explore_tick)
        self._explore_btn.setEnabled(False)
        self._explore_stop.setEnabled(True)
        self._explore_progress.setText(f'0/{n_steps}')
        self._explore_timer.start(5)  # 5ms between steps = fast but UI-responsive

    def _on_explore_tick(self):
        state = self._explore_state
        if state is None or state['step'] >= state['total']:
            self._on_stop_explore()
            return

        explorer = state['explorer']
        obj_z = state['obj_z']
        obj_ids = state['obj_ids']

        result = explorer.step(obj_z, obj_ids)
        if 'error' in result:
            self._causal_info.setText(f'⚠ {result["error"]}')
            self._on_stop_explore()
            return

        state['step'] += 1
        if result.get('surprised'):
            state['discoveries'] += 1

        # Record in engine history too
        self._engine._causal_history.append({
            'obj_id': result['obj_id'], 'action': result['action'],
            'outcome': result['actual_success'],
            'z_obj': obj_z.get(result['obj_id']),
            'uncertainty_before': result['uncertainty_before'],
        })
        self._engine._causal_trained = True

        step = state['step']
        total = state['total']
        name = result['obj_name']
        aname = result['action_name']
        status = '✓' if result['actual_success'] else '✗'
        surprise = '!' if result['surprised'] else ''

        self._explore_progress.setText(f'{step}/{total}')
        self._causal_info.setText(
            f'探索 {step}/{total}: {aname}{name}→{status}{surprise} '
            f'预测={result["prediction"]:.2f} U={result["uncertainty_before"]:.3f}')

        # Auto-train every 5 steps
        if step % 5 == 0:
            self._engine.causal.batch_train(
                self._engine._causal_history, epochs=5, lr=0.001,
                lambda_contrast=0.1, batch_size=min(32, len(self._engine._causal_history)),
                verbose=False)

    def _on_stop_explore(self):
        if hasattr(self, '_explore_timer') and self._explore_timer:
            self._explore_timer.stop()
        self._explore_btn.setEnabled(True)
        self._explore_stop.setEnabled(False)

        state = getattr(self, '_explore_state', None)
        if state and state['step'] > 0:
            # Final batch train
            n_exp = len(self._engine._causal_history)
            if n_exp >= 4:
                batch_result = self._engine.train_causal_batch()
                acc = batch_result.get('acc', 0)
            else:
                acc = 0
            self._causal_info.setText(
                f'探索完成: {state["step"]}步 · {state["discoveries"]}次意外发现 · '
                f'{n_exp}组经验 · ACC={acc:.3f}')
            self._explore_progress.setText(f'✓ {state["step"]}步 完成')
            self._refresh_causal_predictions(self._engine.current_obj_id)
            self._causal_train_btn.setText(f'⚡ 批量训练因果模型 ({n_exp}组)')
            self._expr_overlay.show_expr('happy',
                f'探索完成! {state["step"]}步交互\n{state["discoveries"]}次意外发现')
            self._char_emoji.setText('😊')
        self._explore_state = None

    # ═══════════════════════════════════════════════════════
    # Causal chain handlers
    # ═══════════════════════════════════════════════════════

    def _refresh_chain_view(self):
        if self._engine is None: return
        chain = self._engine.chain
        html = chain.to_html().replace('{ACCENT}', ACCENT)
        self._chain_view.setText(html)
        s = chain.summary()
        self._chain_stats.setText(
            f'{s["steps"]}步 · {s["success_rate"]:.0%}成功 · {s["surprise_rate"]:.0%}意外')
        self._chain_undo.setEnabled(len(chain.steps) > 0)
        self._chain_clear.setEnabled(len(chain.steps) > 0)

    def _on_chain_undo(self):
        if self._engine is None: return
        removed = self._engine.chain.undo()
        if removed:
            self._causal_info.setText(
                f'撤销: {removed["action_name"]}{removed["obj_name"]}')
        self._refresh_chain_view()

    def _on_chain_clear(self):
        if self._engine is None: return
        self._engine.chain.clear()
        self._chain_view.setText('因果链为空 · 选物品后点击动作按钮开始构建')
        self._chain_stats.setText('')
        self._chain_undo.setEnabled(False)
        self._chain_clear.setEnabled(False)
        self._causal_info.setText('因果链已清空')

    def _cycle_view(self, direction):
        obj_id = self._engine.current_obj_id
        n = self._engine.n_views(obj_id)
        new_view = (self._engine.current_view + direction) % n
        self._on_show_object(obj_id, new_view)

    def _orbit_camera(self, delta):
        """Cycle through 4 camera viewpoints (real-time 3D only)."""
        if not self._engine or not self._engine.renderer:
            return
        self._camera_view = (getattr(self, '_camera_view', 0) + (1 if delta > 0 else -1)) % 4
        obj_id = self._engine.current_obj_id if self._engine else 0
        frame = self._engine.renderer.render_view(obj_id, self._camera_view, size=512)
        self._show_frame(frame)
        self._view_label.setText(f'视角 {self._camera_view+1}/4')

    def _on_teach(self):
        label = self._teach_input.text().strip()
        if not label or self._engine is None: return
        self._teach_input.clear()
        self._teach_input.setPlaceholderText('输入标签...')
        # Pass full text for memory slot extraction (e.g. "奶奶留下的青花茶杯")
        mu = self._engine.teach(label, full_text=label)
        if mu:
            # Acknowledge help received — reset metacognition confusion
            self._engine.character_mind.acknowledge_help()
            mem = mu.get('memory')
            if mem and mem.slots:
                slot_str = ' · '.join(f'{k}={v}' for k, v in mem.slots.items())
                self._expr_overlay.show_expr('surprised', f'记住了: 「{label}」\n{slot_str}')
            else:
                self._expr_overlay.show_expr('happy', f'学会了: 「{label}」')
            self._char_emoji.setText('😊'); self._relationship = min(100, self._relationship + 2)
            self._refresh_panels()

    def _on_command(self):
        text = self._cmd_input.text().strip()
        if not text or self._engine is None: return
        self._cmd_input.clear()
        result = self._engine.respond_to_command(text)
        r = result['response']
        self._expr_overlay.show_expr(r.expression, r.text)
        self._char_emoji.setText(EXPRESSIONS.get(r.expression, ('',''))[0])
        if result.get('obj_id') is not None:
            QTimer.singleShot(1500, lambda: self._on_show_object(result['obj_id'], 0))
        self._refresh_panels()

    def _on_ingest_knowledge(self):
        if self._engine is None: return
        self._status.showMessage('正在批量教学：注入知识文档...'); QApplication.processEvents()
        stats = self._engine.ingest_knowledge()
        if stats:
            self._status.showMessage(
                f'知识注入完成 · {stats["names"]}名称 + {stats["facts"]}事实 + '
                f'{stats["props"]}属性 + {stats["relations"]}关系')
            self._expr_overlay.show_expr('surprised',
                f'学会了！{stats["names"]}个物体，{stats["facts"]}条知识')
            self._char_emoji.setText('😮')
            self._relationship = min(100, self._relationship + 20)
            self._ingest_btn.setText('✓ 已教学')
            self._ingest_btn.setStyleSheet(
                f'background:{BG_ELEVATED};color:{TEXT_SECONDARY};border:1px solid {BORDER_SUBTLE};border-radius:6px;padding:6px 12px;')
        self._refresh_panels()

    def _on_run_sgs(self):
        """Run Semantic Grounding Score evaluation on current engine state."""
        if self._engine is None:
            return

        self._status.showMessage('运行语义泛化验证 (Leave-K-Out 交叉验证)...')
        self._sgs_btn.setEnabled(False)
        self._sgs_btn.setText('⏳ 验证中...')
        QApplication.processEvents()

        try:
            from eval_semantic_generalization import (
                run_evaluation, load_ground_truth, build_sym_to_z,
                compute_sgs, leave_k_out_folds, to_latex)

            knowledge_path = os.path.join(SCRIPT_DIR, 'genesis_knowledge.json')
            summary, all_transfers = run_evaluation(
                self._engine, knowledge_path, k=5, n_folds=5, verbose=False)

            self._show_sgs_results(summary, all_transfers)

        except Exception as e:
            self._status.showMessage(f'泛化验证失败: {e}')
            self._expr_overlay.show_expr('confused', f'验证出错: {str(e)[:60]}')
        finally:
            self._sgs_btn.setEnabled(True)
            self._sgs_btn.setText('🔬 泛化验证')

    def _show_sgs_results(self, summary, all_transfers):
        """Display SGS results in a formatted dialog."""
        sig = summary.get('significant_at_001', False)
        p_val = summary['p_value']
        p_str = f'{p_val:.6f}' if p_val > 0.0001 else '< 0.0001'
        sig_icon = '✓ 显著 (p<0.001)' if sig else f'✗ 未达显著 (p={p_str})'

        key_acc = summary.get('vjepa_key_accuracy', 0)
        key_std = summary.get('vjepa_key_std', 0)
        n_key = summary.get('n_key_correct', 0)
        n_val = summary.get('n_val_correct', 0)
        n_total = summary['n_total_transfers']

        lines = [
            '══════════════════════════════════════',
            '  语义泛化形式验证 (SGS) 结果',
            '══════════════════════════════════════',
            '',
            f'  属性KEY迁移:  {key_acc:.4f} ± {key_std:.4f}',
            f'  属性VAL迁移:  {summary["vjepa_transfer_accuracy"]:.4f} ± {summary["vjepa_transfer_std"]:.4f}',
            f'  Random 基线:  {summary["random_transfer_accuracy"]:.4f} ± {summary["random_transfer_std"]:.4f}',
            f'  泛化差距 (Δ): {summary["generalization_gap"]:.4f}',
            '',
            f'  Silhouette:   {summary["silhouette_score"]:.4f}',
            f'  Symbol Purity:{summary["symbol_purity"]:.4f}',
            '',
            f'  t = {summary["t_statistic"]:.4f}, p = {p_str}',
            f'  {sig_icon}',
            '',
            f'  KEY正确: {n_key}/{n_total}, VAL正确: {n_val}/{n_total}',
            f'  用时:     {summary["elapsed_seconds"]:.1f}s',
            '',
            '══════════════════════════════════════',
        ]

        # ── Per-category breakdown ──
        from genesis_objects import GENESIS_OBJECTS
        cat_transfers = {}
        for t in all_transfers:
            b_sym, a_sym, sim, prop_key, prop_val, key_ok, val_ok = t
            b_cat = GENESIS_OBJECTS.get(b_sym, {}).get('category', '?')
            if b_cat not in cat_transfers:
                cat_transfers[b_cat] = {'key_correct': 0, 'val_correct': 0, 'total': 0}
            cat_transfers[b_cat]['total'] += 1
            if key_ok:
                cat_transfers[b_cat]['key_correct'] += 1
            if val_ok:
                cat_transfers[b_cat]['val_correct'] += 1

        if cat_transfers:
            lines.append('')
            lines.append('  按类别 KEY 迁移准确率:')
            lines.append('  ─────────────────────')
            for cat in ['fruit', 'container', 'utensil', 'food', 'decor', 'tool']:
                if cat in cat_transfers:
                    stats = cat_transfers[cat]
                    acc = stats['key_correct'] / max(stats['total'], 1)
                    bar = '█' * int(acc * 10) + '░' * (10 - int(acc * 10))
                    cat_cn = CAT_NAMES_CN.get(cat, cat)
                    lines.append(f'  {cat_cn:<6} {bar} {acc:.1%} ({stats["key_correct"]}/{stats["total"]})')

        # ── Symbol-by-symbol SGS from all_transfers ──
        from collections import defaultdict
        sym_sgs = defaultdict(lambda: {'key_correct': 0, 'total': 0})
        for t in all_transfers:
            b_sym, a_sym, sim, prop_key, prop_val, key_ok, val_ok = t
            sym_sgs[b_sym]['key_correct'] += int(key_ok)
            sym_sgs[b_sym]['total'] += 1

        if sym_sgs:
            lines.append('')
            lines.append('  按物体KEY迁移率 (top-5 最佳):')
            lines.append('  ─────────────────────────────')
            ranked = sorted(sym_sgs.items(),
                          key=lambda x: x[1]['key_correct']/max(x[1]['total'],1),
                          reverse=True)
            for sym, stats in ranked[:5]:
                acc = stats['key_correct'] / max(stats['total'], 1)
                name = GENESIS_OBJECTS.get(sym, {}).get('name', f's{sym}')
                lines.append(f'  sym_{sym:02d} {name:<8} {acc:.1%} ({stats["key_correct"]}/{stats["total"]})')

        lines.append('')
        lines.append('══════════════════════════════════════')
        result_text = '\n'.join(lines)

        # Show in blackboard area with monospace styling
        self._blackboard._content.setText(result_text)
        self._blackboard._content.setStyleSheet(
            f'color:{TEXT_PRIMARY};border:none;font-family:Menlo;')

        # Expression
        if sig:
            self._expr_overlay.show_expr('surprised',
                f'泛化验证通过！SGS={summary["vjepa_transfer_accuracy"]:.1%} p{p_str}')
            self._char_emoji.setText('😮')
        else:
            self._expr_overlay.show_expr('neutral',
                f'泛化测试: SGS={summary["generalization_gap"]:.3f}')
            self._char_emoji.setText('🤔')

        self._status.showMessage(
            f'SGS验证完成 · V-JEPA={summary["vjepa_transfer_accuracy"]:.3f} '
            f'vs Random={summary["random_transfer_accuracy"]:.3f} · '
            f'Δ={summary["generalization_gap"]:.4f} · p={p_str}')
        self._relationship = min(100, self._relationship + 5)
        self._refresh_panels()

    # ═══════════════════════════════════════════════════════
    # Display
    # ═══════════════════════════════════════════════════════

    def _show_frame(self, frame):
        if frame is None: return
        h, w = frame.shape[:2]
        qimg = QImage(frame.data, w, h, w*3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(540, 540, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self._frame_label.setPixmap(pixmap)

    def _refresh_panels(self):
        if self._engine is None: return
        self._blackboard.refresh(self._engine.memory, self._engine)
        dist = self._engine.get_symbol_distribution()
        n_active = len(dist)
        lines = [f'{n_active}/36 符号活跃']
        for s in sorted(dist.keys()):
            info = GENESIS_OBJECTS.get(s, {})
            lines.append(f'  s{s:02d} {info.get("name",f"s{s}"):<6} {CAT_NAMES_CN.get(info.get("category",""),""):<4}')
        self._hist_label.setText('\n'.join(lines[:22]))
        n_known = sum(1 for c in self._engine.memory.counts.values() if c)
        n_mem = self._engine.narrative.n_memories()
        self._char_known.setText(f'已知: {n_known} 物品 · {n_mem} 记忆')
        bar_n = min(20, self._relationship // 5)
        self._rel_bar.setText('█' * bar_n + '▁' * (20 - bar_n))
        mind = self._engine.character_mind.get_state_summary()
        self._char_text.setText(f'{mind.get("expression","neutral")} · valence={mind.get("valence",0):+.2f}')
        # Knowledge stats
        kstats = self._engine.get_knowledge_stats()
        if kstats:
            self._k_stats.setText(
                f'知识库: {kstats["names"]}名称 + {kstats["facts"]}事实 + '
                f'{kstats["props"]}属性 + {kstats["relations"]}关系\n'
                f'Q: "红苹果有什么故事" / "水果有哪些" / "茶杯有什么用"\n'
                f'记忆Q: "奶奶留下了什么" — 先在教学栏输入"这是奶奶留下的青花茶杯"')
        else:
            self._k_stats.setText('未加载文档 — 点击"批量教学"注入知识')

    def _tick(self):
        if self._engine and self._engine.character_mind:
            self._engine.character_mind.update(0.1)

    def _on_start_demo(self):
        if self._demo_guide is None:
            self._demo_guide = DemoGuide(self)
        self._demo_btn.setEnabled(False)
        self._demo_btn.setText('● 演示中')
        self._demo_btn.setStyleSheet(
            f'background:{BG_ELEVATED};color:{TEXT_SECONDARY};border:1px solid {BORDER_SUBTLE};border-radius:6px;padding:5px 16px;')
        self._demo_btn.setCursor(Qt.CursorShape.ArrowCursor)
        self._status.showMessage('演示模式 · 按「下一步」跟随引导')
        self._demo_guide.start()

    def _on_toggle_dpmeans(self):
        if not self._engine: return
        mode = self._engine.cycle_symbol_system()
        labels = {'pos_head': '监督 pos_head (36符号)',
                  'dpmeans': '无监督视觉 (DP-Means)',
                  'functional': '功能因果 (纯物理)',
                  'fused': '视觉+功能融合'}
        self._status.showMessage(f'符号系统: {labels.get(mode, mode)}')
        self._dpm_toggle.setText(f'⎇ {labels.get(mode, mode)}')

        # Adjust lambda slider range and default for each system
        ranges = {'dpmeans': (30, 70, 55), 'functional': (2, 20, 8),
                  'fused': (5, 30, 12), 'pos_head': (30, 70, 55)}
        r = ranges.get(mode, (30, 70, 55))
        self._lam_slider.blockSignals(True)
        self._lam_slider.setRange(r[0], r[1])
        self._lam_slider.setValue(r[2])
        self._lam_slider.blockSignals(False)
        self._lam_label.setText(f'{r[2]/100:.2f}')
        self._refresh_panels()

    def _on_lambda_changed(self, val):
        lam = val / 100.0
        self._lam_label.setText(f'{lam:.2f}')
        if self._engine:
            self._engine.set_active_lambda(lam)
            self._refresh_panels()

    def _on_save(self):
        if self._engine:
            self._engine.save_memory(); self._engine.concept.save()
            self._status.showMessage('已保存')

    def closeEvent(self, event):
        if self._engine:
            self._engine.save_memory(); self._engine.concept.save()
        event.accept()


def run():
    app = QApplication(sys.argv); app.setStyle('Fusion')
    p = QPalette()
    for role, color in [(QPalette.ColorRole.Window, BG_DEEP), (QPalette.ColorRole.WindowText, TEXT_PRIMARY),
                          (QPalette.ColorRole.Base, BG_PANEL), (QPalette.ColorRole.Text, TEXT_PRIMARY)]:
        p.setColor(role, QColor(color))
    app.setPalette(p)
    w = GenesisDemoWindow(); w.show(); app.exec()


if __name__ == '__main__':
    run()
