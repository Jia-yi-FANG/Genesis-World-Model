#!/usr/bin/env python3
"""Streaming DP-Means — unsupervised symbol discovery from V-JEPA z-vectors.

Replaces the supervised 36-way position head with density-based clustering:
  - New symbols are created when a z-vector is farther than λ from any existing cluster
  - Similar objects naturally share symbols (many:1 mapping)
  - Number of symbols adapts to data — no preset K
  - Cluster merge detection prevents fragmentation

Reference: "Revisiting DP-Means: Fast Scalable Algorithms via Parallelism
and Delayed Cluster Creation" (Kulis & Jordan, 2012)

Architecture:
  V-JEPA → z (32-dim) → StreamingDPMeans.assign(z) → sym (dynamic)
                              ↑
                      ∂cluster/∂θ_V-JEPA = 0  (FrozenBottleneck, write-protected)
"""

import numpy as np
from collections import defaultdict
from typing import Optional, Dict, List, Tuple


class StreamingDPMeans:
    """Dirichlet Process Means — online clustering with unbounded symbol count.

    Parameters:
      lambda_threshold: distance threshold for creating new clusters.
        Lower λ → more clusters (fine-grained). Higher λ → fewer clusters (coarse).
      dim: z-vector dimensionality.
      metric: 'euclidean' or 'cosine'. Cosine mode normalizes vectors to unit sphere.
        Use 'cosine' when z-vectors are near-orthogonal (e.g. from classification-trained VAE).
        Use 'euclidean' when z-space has natural density structure.
      normalize: if True, normalize input vectors before assignment.
    """

    def __init__(self, lambda_threshold: float = 0.15, dim: int = 32,
                 metric: str = 'euclidean', normalize: bool = False):
        self.lambda_threshold = lambda_threshold
        self.dim = dim
        self.metric = metric
        self.normalize = normalize or (metric == 'cosine')
        self.clusters: List[dict] = []
        self.next_sym = 0
        self._assignments: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        self._step_count = 0

    # ═══════════════════════════════════════════════════════════
    # Core assignment
    # ═══════════════════════════════════════════════════════════

    def assign(self, z: np.ndarray, obj_id: int = None) -> Tuple[int, float]:
        """Assign a z-vector to an existing or new cluster.

        Returns (symbol_id, distance_to_centroid).
        Smaller distance = more certain assignment.
        """
        z = np.asarray(z, dtype=np.float32).flatten()
        if self.normalize:
            z = z / (np.linalg.norm(z) + 1e-8)
        self._step_count += 1

        if not self.clusters:
            return self._create_cluster(z, obj_id)

        # Find nearest cluster
        centroids = np.stack([c['centroid'] for c in self.clusters])
        if self.metric == 'cosine':
            distances = 1.0 - centroids @ z  # cosine distance on normalized vectors
        else:
            distances = np.linalg.norm(centroids - z, axis=1)

        d_min = float(np.min(distances))
        idx_min = int(np.argmin(distances))

        if d_min > self.lambda_threshold:
            return self._create_cluster(z, obj_id)

        # Update existing cluster centroid (incremental mean)
        c = self.clusters[idx_min]
        c['centroid'] = (c['centroid'] * c['n_members'] + z) / (c['n_members'] + 1)
        if self.normalize:
            c['centroid'] /= (np.linalg.norm(c['centroid']) + 1e-8)
        c['n_members'] += 1

        sym = c['sym_id']
        if obj_id is not None:
            self._assignments[obj_id].append((sym, d_min))

        return sym, d_min

    def _create_cluster(self, z: np.ndarray, obj_id: int = None) -> Tuple[int, float]:
        sym = self.next_sym
        self.next_sym += 1
        self.clusters.append({
            'centroid': z.copy(),
            'sym_id': sym,
            'n_members': 1,
            'created_step': self._step_count,
        })
        if obj_id is not None:
            self._assignments[obj_id].append((sym, 0.0))
        return sym, 0.0

    # ═══════════════════════════════════════════════════════════
    # Batch mode
    # ═══════════════════════════════════════════════════════════

    def batch_fit(self, z_dict: Dict[int, np.ndarray],
                  order: List[int] = None) -> Dict:
        """Fit on precomputed z-vectors.

        Args:
          z_dict: {obj_id: z_vector} — typically average z per object from 4 views.
          order: optional ordering for assignment (affects cluster formation).

        Returns stats dict.
        """
        keys = order if order else sorted(z_dict.keys())
        for obj_id in keys:
            self.assign(z_dict[obj_id], obj_id)
        return self.get_stats()

    def batch_fit_multi_view(self, z_cache: Dict[Tuple[int, int], np.ndarray],
                             n_views: int = 4) -> Dict:
        """Fit on multi-view z-vectors. Each view of the same object is independently
        assigned — objects with consistent views will have all 4 views in the same cluster.

        Returns stats dict and per-view assignments.
        """
        for (obj_id, view), z in sorted(z_cache.items()):
            if isinstance(z, (np.ndarray,)):
                z_np = z
            else:
                z_np = z.cpu().numpy().astype(np.float32)
            self.assign(z_np, obj_id)
        return self.get_stats()

    # ═══════════════════════════════════════════════════════════
    # Cluster management
    # ═══════════════════════════════════════════════════════════

    def merge_nearby(self, threshold_ratio: float = 0.5) -> int:
        """Merge clusters whose centroids are within λ * threshold_ratio.

        Returns number of merges performed.
        """
        merge_threshold = self.lambda_threshold * threshold_ratio
        n_merged = 0

        # Repeatedly find and merge the closest pair until none are below threshold
        while True:
            if len(self.clusters) < 2:
                break

            centroids = np.stack([c['centroid'] for c in self.clusters])
            # Compute pairwise distances (only upper triangle)
            best_dist = float('inf')
            best_pair = None

            for i in range(len(self.clusters)):
                for j in range(i + 1, len(self.clusters)):
                    d = float(np.linalg.norm(centroids[i] - centroids[j]))
                    if d < best_dist:
                        best_dist = d
                        best_pair = (i, j)

            if best_pair is None or best_dist > merge_threshold:
                break

            i, j = best_pair
            # Merge j into i (weighted centroid)
            ci, cj = self.clusters[i], self.clusters[j]
            total_n = ci['n_members'] + cj['n_members']
            ci['centroid'] = (ci['centroid'] * ci['n_members'] +
                             cj['centroid'] * cj['n_members']) / total_n
            ci['n_members'] = total_n

            # Remap assignments from j → i
            old_sym = cj['sym_id']
            new_sym = ci['sym_id']
            for obj_id, assigns in self._assignments.items():
                self._assignments[obj_id] = [
                    (new_sym if s == old_sym else s, d)
                    for s, d in assigns
                ]

            self.clusters.pop(j)
            n_merged += 1

        return n_merged

    def get_voting_symbol(self, obj_id: int) -> Tuple[int, float]:
        """Get the majority-vote symbol for an object across its multi-view assignments.

        Returns (symbol_id, consistency_score).
        consistency_score = fraction of views assigned to the majority symbol.
        """
        assigns = self._assignments.get(obj_id, [])
        if not assigns:
            return -1, 0.0

        syms = [s for s, d in assigns]
        from collections import Counter
        counts = Counter(syms)
        majority_sym = counts.most_common(1)[0][0]
        consistency = counts[majority_sym] / len(syms)
        return majority_sym, consistency

    # ═══════════════════════════════════════════════════════════
    # Statistics
    # ═══════════════════════════════════════════════════════════

    def get_stats(self) -> Dict:
        """Return clustering statistics."""
        sizes = [c['n_members'] for c in self.clusters]
        return {
            'n_clusters': len(self.clusters),
            'n_objects_assigned': len(self._assignments),
            'cluster_sizes': {c['sym_id']: c['n_members'] for c in self.clusters},
            'mean_cluster_size': float(np.mean(sizes)) if sizes else 0.0,
            'min_cluster_size': min(sizes) if sizes else 0,
            'max_cluster_size': max(sizes) if sizes else 0,
            'lambda': self.lambda_threshold,
        }

    def get_obj_to_sym(self) -> Dict[int, int]:
        """Get obj_id → majority-vote symbol mapping."""
        return {oid: self.get_voting_symbol(oid)[0]
                for oid in self._assignments}

    def get_sym_to_objs(self) -> Dict[int, List[int]]:
        """Get symbol → list of object IDs (inverse mapping)."""
        mapping = defaultdict(list)
        for oid in self._assignments:
            sym, _ = self.get_voting_symbol(oid)
            mapping[sym].append(oid)
        return dict(mapping)

    def compute_silhouette(self, z_dict: Dict[int, np.ndarray]) -> float:
        """Compute silhouette score using DP-Means cluster assignments."""
        try:
            from sklearn.metrics import silhouette_score
        except ImportError:
            return float('nan')

        obj_to_sym = self.get_obj_to_sym()
        valid_objs = [oid for oid in z_dict if oid in obj_to_sym]
        labels = [obj_to_sym[o] for o in valid_objs]
        n_unique = len(set(labels))
        if n_unique < 2 or n_unique >= len(valid_objs):
            return float('nan')  # silhouette undefined for 1 cluster or all-singletons

        X = np.stack([z_dict[oid] for oid in valid_objs])
        return float(silhouette_score(X, labels))

    def compute_category_purity(self, obj_to_category: Dict[int, str]) -> float:
        """Measure per-cluster category homogeneity.

        Returns mean purity across clusters (1.0 = each cluster contains only one category).
        """
        sym_to_objs = self.get_sym_to_objs()
        if not sym_to_objs:
            return 0.0

        from collections import Counter
        purities = []
        for sym, objs in sym_to_objs.items():
            cats = [obj_to_category.get(o, '?') for o in objs]
            if cats:
                dominant = Counter(cats).most_common(1)[0][1]
                purities.append(dominant / len(cats))

        return float(np.mean(purities)) if purities else 0.0

    # ═══════════════════════════════════════════════════════════
    # Convenience
    # ═══════════════════════════════════════════════════════════

    @property
    def n_clusters(self) -> int:
        return len(self.clusters)

    def describe(self) -> str:
        stats = self.get_stats()
        return (f'DP-Means: {stats["n_clusters"]} symbols, '
                f'λ={self.lambda_threshold}, '
                f'size range [{stats["min_cluster_size"]}–{stats["max_cluster_size"]}]')


# ═══════════════════════════════════════════════════════════
# Comparison utilities
# ═══════════════════════════════════════════════════════════

def compare_symbol_systems(pos_head_syms: Dict[int, int],
                           dpmeans_syms: Dict[int, int]) -> Dict:
    """Compare supervised pos_head vs unsupervised DP-Means symbol assignments.

    Args:
      pos_head_syms: {obj_id: sym} from 36-way classifier
      dpmeans_syms: {obj_id: sym} from DP-Means clustering

    Returns comparison dict with metrics and per-object details.
    """
    all_objs = sorted(set(pos_head_syms.keys()) & set(dpmeans_syms.keys()))

    # How many DP-Means symbols were created?
    n_pos = len(set(pos_head_syms.values()))
    n_dpm = len(set(dpmeans_syms.values()))

    # How many objects share each DP-Means symbol?
    from collections import Counter
    dpm_counts = Counter(dpmeans_syms.values())
    pos_counts = Counter(pos_head_syms.values())

    # Per-object comparison
    per_obj = []
    for oid in all_objs:
        per_obj.append({
            'obj_id': oid,
            'pos_sym': pos_head_syms[oid],
            'dpm_sym': dpmeans_syms[oid],
        })

    # Which objects got grouped together by DP-Means?
    groups = defaultdict(list)
    for oid in all_objs:
        groups[dpmeans_syms[oid]].append(oid)
    multi_obj_groups = {s: objs for s, objs in groups.items() if len(objs) > 1}

    return {
        'n_pos_symbols': n_pos,
        'n_dpm_symbols': n_dpm,
        'compression_ratio': n_pos / max(n_dpm, 1),
        'multi_object_groups': len(multi_obj_groups),
        'per_object': per_obj,
        'dpm_cluster_sizes': dict(dpm_counts),
        'pos_cluster_sizes': dict(pos_counts),
        'groups': {s: objs for s, objs in groups.items()},
        'multi_groups_detail': multi_obj_groups,
    }


# ═══════════════════════════════════════════════════════════
# Lambda sweeper
# ═══════════════════════════════════════════════════════════

def sweep_lambda(z_dict: Dict[int, np.ndarray],
                 obj_to_category: Dict[int, str],
                 lambda_range: List[float] = None) -> List[Dict]:
    """Sweep λ values and record clustering metrics at each level.

    Returns list of {lambda, n_clusters, purity, silhouette} dicts.
    """
    if lambda_range is None:
        lambda_range = np.arange(0.05, 0.50, 0.02)

    results = []
    for lam in lambda_range:
        dpm = StreamingDPMeans(lambda_threshold=float(lam))
        dpm.batch_fit(z_dict)
        purity = dpm.compute_category_purity(obj_to_category)
        sil = dpm.compute_silhouette(z_dict)
        results.append({
            'lambda': float(lam),
            'n_clusters': dpm.n_clusters,
            'category_purity': purity,
            'silhouette': sil,
        })
    return results
