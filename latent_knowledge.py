"""Latent-space grounded knowledge base.

Replaces JSON dict-lookup with V-JEPA z-vector indexed semantic retrieval.
Each knowledge entry is anchored to its symbol's average latent vector,
enabling cosine-similarity search, cross-object queries, and nearest-neighbor
discovery in the V-JEPA semantic space.

Architecture:
  ingest:   JSON facts → embed with symbol z-vector → store in vector index
  query:    text → reverse_query → symbol → z-vector → cosine sim search
  cross:    "哪些是红色的" → search all entries for "红色" → group by symbol
  similar:  sym → compute k-NN in z-space → return nearest objects

This turns the knowledge layer from a CRUD wrapper into actual latent-space
semantic retrieval — the same z-vectors that V-JEPA uses for visual recognition
now anchor language knowledge.
"""

import numpy as np
import torch
import json
import os
import math
from collections import defaultdict
from typing import Optional, Dict, List, Tuple


class LatentKnowledgeBase:
    """Knowledge entries indexed by V-JEPA latent vectors (z-space).

    Each entry = (z_vector, symbol, key, value, confidence, category)
    where z_vector is the 32-dim VAE latent of the symbol it describes.

    Retrieval uses cosine similarity in z-space, NOT string matching.
    """

    def __init__(self, dim: int = 32):
        self.dim = dim
        self._entries: List[dict] = []           # [{z, sym, key, val, conf, cat}, ...]
        self._sym_index: Dict[int, List[int]] = defaultdict(list)  # sym → [entry_idx, ...]
        self._key_index: Dict[str, List[int]] = defaultdict(list)  # key → [entry_idx, ...]
        self._z_matrix: Optional[np.ndarray] = None  # (N, dim) for fast cosine sim
        self._sym_to_z: Dict[int, np.ndarray] = {}   # sym → average z

    # ═══════════════════════════════════════════════════════════
    # Ingestion
    # ═══════════════════════════════════════════════════════════

    def set_symbol_vectors(self, sym_to_z: Dict[int, torch.Tensor]):
        """Register per-symbol average z-vectors (from V-JEPA precompute)."""
        for sym, z in sym_to_z.items():
            self._sym_to_z[sym] = z.detach().cpu().numpy().astype(np.float32)

    def ingest_from_json(self, json_path: str, obj_to_sym: Dict[int, int],
                         sym_to_z: Dict[int, torch.Tensor]):
        """Load genesis_knowledge.json and ground all entries in z-space.

        Each fact/story/property/use is stored as a separate entry anchored
        to its object's average z-vector, enabling semantic retrieval.
        """
        self.set_symbol_vectors(sym_to_z)

        with open(json_path, 'r') as f:
            data = json.load(f)

        count = 0
        for oid_str, obj_data in data.get('objects', {}).items():
            oid = int(oid_str)
            sym = obj_to_sym.get(oid, oid)
            z = self._sym_to_z.get(sym)
            if z is None:
                continue
            name = obj_data['name']

            # Properties: key=value pairs
            for prop_k, prop_v in obj_data.get('properties', {}).items():
                self._add_entry(z, sym, f'prop:{prop_k}', f'{name}的{prop_k}是{prop_v}',
                                confidence=0.95, category='property')
                count += 1

            # Facts
            for fact in obj_data.get('facts', []):
                self._add_entry(z, sym, 'fact', fact, confidence=0.9, category='fact')
                count += 1

            # Stories
            for story in obj_data.get('stories', []):
                self._add_entry(z, sym, 'story', story, confidence=0.85, category='story')
                count += 1

            # Uses
            for use in obj_data.get('uses', []):
                self._add_entry(z, sym, 'use', use, confidence=0.9, category='use')
                count += 1

            # Relations
            for rel_oid_str, rel_desc in obj_data.get('relations', {}).items():
                rel_oid = int(rel_oid_str)
                rel_sym = obj_to_sym.get(rel_oid, rel_oid)
                rel_name = data['objects'].get(rel_oid_str, {}).get('name', f'obj_{rel_oid}')
                rel_z = self._sym_to_z.get(rel_sym, z)
                self._add_entry(z, sym, f'rel:{rel_sym}',
                                f'{name}与{rel_name}：{rel_desc}',
                                confidence=0.8, category='relation',
                                related_sym=rel_sym, related_z=rel_z)
                count += 1

        self._build_z_matrix()
        return {'total_entries': count, 'symbols_grounded': len(self._sym_index),
                'dim': self.dim}

    def _add_entry(self, z: np.ndarray, sym: int, key: str, value: str,
                   confidence: float = 0.9, category: str = 'fact',
                   related_sym: int = None, related_z: np.ndarray = None):
        idx = len(self._entries)
        entry = {
            'z': z.astype(np.float32),
            'sym': sym, 'key': key, 'value': value,
            'confidence': confidence, 'category': category,
            'related_sym': related_sym, 'related_z': related_z,
        }
        self._entries.append(entry)
        self._sym_index[sym].append(idx)
        self._key_index[key].append(idx)

    def _build_z_matrix(self):
        if self._entries:
            self._z_matrix = np.stack([e['z'] for e in self._entries])
        else:
            self._z_matrix = np.empty((0, self.dim), dtype=np.float32)

    # ═══════════════════════════════════════════════════════════
    # Semantic retrieval
    # ═══════════════════════════════════════════════════════════

    def query_by_symbol(self, sym: int, category: str = None,
                        top_k: int = 10) -> List[dict]:
        """Retrieve all knowledge entries for a symbol, ranked by confidence."""
        indices = self._sym_index.get(sym, [])
        results = [self._entries[i] for i in indices]
        if category:
            results = [r for r in results if r['category'] == category]
        results.sort(key=lambda r: r['confidence'], reverse=True)
        return results[:top_k]

    def query_semantic(self, query_z: np.ndarray, top_k: int = 10,
                       exclude_sym: int = None) -> List[dict]:
        """Find knowledge entries closest to query_z in latent space."""
        if self._z_matrix is None or len(self._entries) == 0:
            return []
        q = np.asarray(query_z, dtype=np.float32).reshape(1, -1)
        q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
        z_norm = self._z_matrix / (np.linalg.norm(self._z_matrix, axis=1, keepdims=True) + 1e-8)
        scores = (q_norm @ z_norm.T).flatten()

        # Get top-k indices
        if top_k >= len(scores):
            top_indices = np.argsort(-scores)
        else:
            top_indices = np.argpartition(-scores, top_k)[:top_k]
            top_indices = top_indices[np.argsort(-scores[top_indices])]

        results = []
        for i in top_indices:
            if exclude_sym is not None and self._entries[i]['sym'] == exclude_sym:
                continue
            entry = dict(self._entries[i])
            entry['similarity'] = float(scores[i])
            results.append(entry)
            if len(results) >= top_k:
                break
        return results

    def query_cross_object(self, keyword: str, top_k: int = 10) -> List[dict]:
        """Search all knowledge entries for a keyword across all symbols.

        E.g., "红色" → finds all objects with "红色" in their properties/facts.
        Uses substring matching on value text, then ranks by similarity in z-space.
        """
        matches = []
        for i, entry in enumerate(self._entries):
            if keyword in entry['value']:
                matches.append(i)

        if not matches:
            return []

        # Group by symbol, keep best match per symbol
        sym_best = {}
        for i in matches:
            sym = self._entries[i]['sym']
            if sym not in sym_best:
                sym_best[sym] = i

        results = [dict(self._entries[i]) for i in sym_best.values()]
        results.sort(key=lambda r: r['confidence'], reverse=True)
        return results[:top_k]

    def nearest_neighbors(self, sym: int, k: int = 5) -> List[dict]:
        """Find k nearest symbols in V-JEPA latent space (cosine similarity).

        This reveals the emergent semantic topology: similar-looking objects
        cluster together in z-space, even without being taught to do so.
        """
        if sym not in self._sym_to_z:
            return []
        query_z = self._sym_to_z[sym]

        # Compute similarity to all other symbols
        neighbors = []
        for other_sym, other_z in self._sym_to_z.items():
            if other_sym == sym:
                continue
            sim = float(np.dot(query_z, other_z) / (
                np.linalg.norm(query_z) * np.linalg.norm(other_z) + 1e-8))
            neighbors.append({'sym': other_sym, 'similarity': sim})

        neighbors.sort(key=lambda n: n['similarity'], reverse=True)
        return neighbors[:k]

    def get_symbol_z(self, sym: int) -> Optional[np.ndarray]:
        return self._sym_to_z.get(sym)

    # ═══════════════════════════════════════════════════════════
    # Query interface used by the demo engine
    # ═══════════════════════════════════════════════════════════

    def ask_property(self, sym: int) -> Optional[str]:
        entries = self.query_by_symbol(sym, category='property', top_k=10)
        if not entries:
            return None
        props = [e['value'] for e in entries]
        return '；'.join(props)

    def ask_story(self, sym: int) -> Optional[str]:
        entries = self.query_by_symbol(sym, category='story', top_k=5)
        if not entries:
            return None
        import random
        return random.choice(entries)['value']

    def ask_fact(self, sym: int, hint: str = '') -> Optional[str]:
        entries = self.query_by_symbol(sym, category='fact', top_k=20)
        if not entries:
            return None
        if hint:
            for e in entries:
                if hint in e['value']:
                    return e['value']
        import random
        return random.choice(entries)['value']

    def ask_use(self, sym: int) -> Optional[str]:
        entries = self.query_by_symbol(sym, category='use', top_k=5)
        if not entries:
            return None
        return '、'.join([e['value'] for e in entries])

    def ask_category(self, keyword: str) -> Optional[dict]:
        """List all objects matching a category keyword via cross-object search."""
        results = self.query_cross_object(keyword, top_k=20)
        if not results:
            return None
        syms = list(set(r['sym'] for r in results))
        return {'items': syms, 'count': len(syms),
                'examples': [r['value'] for r in results[:5]]}

    def ask_similar(self, sym: int, k: int = 5) -> List[dict]:
        """Find objects similar to this one in z-space."""
        return self.nearest_neighbors(sym, k)

    # ═══════════════════════════════════════════════════════════
    # Cross-object property inference (for SGS evaluation)
    # ═══════════════════════════════════════════════════════════

    def infer_property(self, sym: int, property_key: str, k: int = 5) -> dict:
        """Infer a property value for `sym` from its z-space nearest neighbors.

        Returns {'value': str, 'confidence': float, 'source_syms': [int], 'method': str}.
        confidence is similarity-weighted — neighbors that are closer in z-space
        contribute more to the inferred value.
        """
        if sym not in self._sym_to_z:
            return {'value': None, 'confidence': 0.0, 'source_syms': [], 'method': 'none'}

        # Check if sym already has this property (direct knowledge)
        direct = self._find_property_entry(sym, property_key)
        if direct is not None:
            return {'value': direct['value'], 'confidence': direct['confidence'],
                    'source_syms': [sym], 'method': 'direct'}

        # Find nearest neighbors and transfer
        neighbors = self.nearest_neighbors(sym, k=k)
        if not neighbors:
            return {'value': None, 'confidence': 0.0, 'source_syms': [], 'method': 'none'}

        weighted_values = {}  # value → accumulated similarity*confidence
        source_syms = []
        total_weight = 0.0

        for n in neighbors:
            n_sym = n['sym']
            sim = n['similarity']
            entry = self._find_property_entry(n_sym, property_key)
            if entry is not None:
                val = entry['value']
                weight = sim * entry['confidence']
                weighted_values[val] = weighted_values.get(val, 0.0) + weight
                total_weight += sim
                source_syms.append(n_sym)

        if not weighted_values:
            return {'value': None, 'confidence': 0.0, 'source_syms': [], 'method': 'none'}

        best_val = max(weighted_values, key=weighted_values.get)
        confidence = weighted_values[best_val] / (total_weight + 1e-8)
        return {'value': best_val, 'confidence': min(confidence, 1.0),
                'source_syms': source_syms, 'method': 'neighbor_transfer'}

    def _find_property_entry(self, sym: int, property_key: str) -> dict:
        """Find a property entry for a symbol. Returns {value, confidence} or None."""
        for idx in self._sym_index.get(sym, []):
            entry = self._entries[idx]
            if entry['key'] == property_key:
                return {'value': entry['value'], 'confidence': entry['confidence']}
        return None

    def get_property_keys(self, sym: int) -> List[str]:
        """Return all property keys known for a symbol."""
        keys = set()
        for idx in self._sym_index.get(sym, []):
            entry = self._entries[idx]
            if entry['key'].startswith('prop:'):
                keys.add(entry['key'])
        return sorted(keys)

    def infer_all_properties(self, sym: int, k: int = 5,
                             exclude_sym: int = None) -> List[dict]:
        """Infer all properties for a symbol from its neighbors.

        Returns list of {key, value, confidence, source_sym, method}.
        Used for zero-shot property prediction in Leave-K-Out evaluation.
        """
        if sym not in self._sym_to_z:
            return []

        neighbors = self.nearest_neighbors(sym, k=k)
        if not neighbors:
            return []

        # Collect all property keys from neighbors
        neighbor_keys = {}
        for n in neighbors:
            n_sym = n['sym']
            if exclude_sym is not None and n_sym == exclude_sym:
                continue
            for idx in self._sym_index.get(n_sym, []):
                entry = self._entries[idx]
                if entry['key'].startswith('prop:'):
                    prop_key = entry['key']
                    if prop_key not in neighbor_keys:
                        neighbor_keys[prop_key] = []
                    neighbor_keys[prop_key].append({
                        'sym': n_sym, 'value': entry['value'],
                        'confidence': entry['confidence'],
                        'similarity': n['similarity'],
                    })

        results = []
        for prop_key, sources in neighbor_keys.items():
            # Weighted vote for best value
            val_weights = {}
            total_w = 0.0
            for s in sources:
                w = s['similarity'] * s['confidence']
                val = s['value']
                val_weights[val] = val_weights.get(val, 0.0) + w
                total_w += s['similarity']

            best_val = max(val_weights, key=val_weights.get)
            confidence = val_weights[best_val] / (total_w + 1e-8)
            best_source = max(sources, key=lambda s: s['similarity'])

            results.append({
                'key': prop_key,
                'value': best_val,
                'confidence': min(confidence, 1.0),
                'source_sym': best_source['sym'],
                'method': 'neighbor_transfer',
            })

        return sorted(results, key=lambda r: r['confidence'], reverse=True)

    # ═══════════════════════════════════════════════════════════
    # Persistence
    # ═══════════════════════════════════════════════════════════

    @property
    def n_entries(self) -> int:
        return len(self._entries)

    @property
    def n_symbols_grounded(self) -> int:
        return len(self._sym_index)
