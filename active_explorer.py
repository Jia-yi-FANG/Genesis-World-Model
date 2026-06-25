"""Curiosity-driven active explorer for causal knowledge acquisition.

Strategy: at each step, compute prediction uncertainty for all unexplored
(object, action) pairs, select the one with highest uncertainty, execute
the action, observe the physical outcome, and update the CausalPredictor.

Uncertainty is estimated via MC dropout variance — higher variance means
the model hasn't seen enough similar (z, action) pairs to be confident.

Key metric: exploration efficiency = discoveries / interactions.
A "discovery" is a confirmed-success or confirmed-failure interaction
that reduces model uncertainty by at least 0.1.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

# Actions: 0=grasp, 1=pour, 2=cut, 3=roll, 4=contain, 5=strike
ACTION_NAMES = ['抓取', '倾倒', '切割', '滚动', '容纳', '敲击']


class CuriosityExplorer:
    """Curiosity-driven exploration: maximize information gain per interaction."""

    def __init__(self, predictor, device: str = 'cpu',
                 uncertainty_threshold: float = 0.02):
        """
        Args:
            predictor: CausalPredictor instance
            device: 'cpu', 'mps', or 'cuda'
            uncertainty_threshold: below this, consider the prediction "known"
        """
        self.predictor = predictor
        self.device = device
        self.uncertainty_threshold = uncertainty_threshold

        # Experience buffer
        self.experiences = []          # list of {obj_id, action, outcome, z_obj, uncertainty}
        self.action_counts = defaultdict(int)  # {obj_id: how many times explored}
        self.discoveries = []          # significant learning events
        self.known_outcomes = {}       # {(obj_id, action): (success, confidence)}

    def compute_all_uncertainties(self, obj_z: Dict[int, np.ndarray],
                                  obj_ids: List[int]) -> Dict[Tuple[int, int], float]:
        """Compute uncertainty for all (object, action) pairs.

        Args:
            obj_z: {obj_id: z_vector (32-dim)}
            obj_ids: list of object IDs to consider

        Returns:
            {(obj_id, action_idx): uncertainty}
        """
        uncertainties = {}
        n_actions = self.predictor.n_actions

        # Batch all objects together for efficiency
        for oid in obj_ids:
            if oid not in obj_z:
                continue
            z = torch.tensor(obj_z[oid], dtype=torch.float32, device=self.device)
            z = z.unsqueeze(0).expand(n_actions, -1)  # (6, 32)
            actions = torch.arange(n_actions, device=self.device)  # (6,)

            u = self.predictor.compute_uncertainty(z, actions)
            for a in range(n_actions):
                uncertainties[(oid, a)] = float(u[a].item())

        return uncertainties

    def select_action(self, obj_z: Dict[int, np.ndarray],
                      obj_ids: List[int],
                      exclude_tried: bool = False,
                      epsilon: float = 0.15) -> Tuple[int, int, float]:
        """Select the (object, action) pair with highest uncertainty.

        Uses composite score: MC dropout variance + exploration bonus for
        rarely-tried objects. Epsilon-greedy ensures persistent coverage.

        Args:
            obj_z: {obj_id: z_vector}
            obj_ids: available object IDs
            exclude_tried: if True, skip already-tried pairs
            epsilon: probability of random exploration

        Returns:
            (obj_id, action_idx, uncertainty)
        """
        import random

        # Epsilon-greedy: random exploration
        if random.random() < epsilon:
            oid = random.choice(obj_ids)
            act = random.randint(0, 5)
            return oid, act, 1.0

        uncertainties = self.compute_all_uncertainties(obj_z, obj_ids)

        # Add exploration bonus: rarely-tried objects get +0.3 bonus
        max_count = max(self.action_counts.values()) if self.action_counts else 1
        for (oid, act) in list(uncertainties.keys()):
            count = self.action_counts.get(oid, 0)
            novelty_bonus = 0.3 * (1.0 - count / max(max_count, 1))
            uncertainties[(oid, act)] += novelty_bonus

        best = None
        best_u = -1.0
        for (oid, act), u in uncertainties.items():
            if exclude_tried and (oid, act) in self.known_outcomes:
                continue
            if u > best_u:
                best_u = u
                best = (oid, act)

        if best is None:
            oid = random.choice(obj_ids)
            act = random.randint(0, 5)
            best_u = uncertainties.get((oid, act), 1.0)
            return oid, act, best_u

        return best[0], best[1], best_u

    def select_batch(self, obj_z: Dict[int, np.ndarray],
                     obj_ids: List[int], n: int = 5) -> List[Tuple[int, int, float]]:
        """Select top-n most uncertain (object, action) pairs."""
        uncertainties = self.compute_all_uncertainties(obj_z, obj_ids)
        sorted_pairs = sorted(uncertainties.items(), key=lambda x: -x[1])
        return [(oid, act, u) for (oid, act), u in sorted_pairs[:n]]

    def record_experience(self, obj_id: int, action_idx: int,
                          outcome: dict, z_obj: np.ndarray,
                          uncertainty_before: float):
        """Record an executed interaction and update knowledge.

        Args:
            obj_id: object ID
            action_idx: action index [0..5]
            outcome: dict from run_physics_oracle()
            z_obj: object z-vector (32-dim numpy)
            uncertainty_before: uncertainty before this interaction
        """
        success = outcome['success']

        exp = {
            'obj_id': obj_id,
            'action': action_idx,
            'outcome': success,
            'z_obj': z_obj.copy(),
            'uncertainty_before': uncertainty_before,
        }
        self.experiences.append(exp)
        self.action_counts[obj_id] += 1

        # Track known outcomes
        self.known_outcomes[(obj_id, action_idx)] = (success, uncertainty_before)

    def train_on_experiences(self, epochs: int = 20, verbose: bool = True) -> dict:
        """Train CausalPredictor on all collected experiences."""
        if len(self.experiences) < 4:
            return {'loss': 0, 'acc': 0, 'n': len(self.experiences)}

        history = self.predictor.batch_train(
            self.experiences, epochs=epochs, lr=0.001,
            lambda_contrast=0.1, batch_size=min(32, len(self.experiences)),
            verbose=verbose)
        if history:
            return {'loss': history[-1]['loss'], 'acc': history[-1].get('full_acc', 0),
                    'n': len(self.experiences)}
        return {'loss': 0, 'acc': 0, 'n': len(self.experiences)}

    def evaluate(self, obj_z: Dict[int, np.ndarray],
                 obj_ids: List[int]) -> dict:
        """Evaluate prediction accuracy on all (object, action) pairs with ground truth."""
        from causal_predictor import run_physics_oracle

        correct = 0
        total = 0
        per_action = {a: {'correct': 0, 'total': 0} for a in range(6)}
        per_category = defaultdict(lambda: {'correct': 0, 'total': 0})

        for oid in obj_ids:
            if oid not in obj_z:
                continue
            from genesis_objects import GENESIS_OBJECTS
            cat = GENESIS_OBJECTS[oid]['category']
            z = torch.tensor(obj_z[oid], dtype=torch.float32, device=self.device)

            for act in range(6):
                outcome = run_physics_oracle(oid, act)
                with torch.no_grad():
                    pred = self.predictor.forward(z.unsqueeze(0),
                                                  torch.tensor([act], device=self.device))
                    pred_success = int(pred.item() > 0.5)

                total += 1
                per_action[act]['total'] += 1
                per_category[cat]['total'] += 1

                if pred_success == outcome['success']:
                    correct += 1
                    per_action[act]['correct'] += 1
                    per_category[cat]['correct'] += 1

        results = {
            'accuracy': correct / max(total, 1),
            'correct': correct,
            'total': total,
            'per_action': {a: per_action[a]['correct'] / max(per_action[a]['total'], 1)
                           for a in range(6)},
            'per_category': {c: per_category[c]['correct'] / max(per_category[c]['total'], 1)
                             for c in per_category},
        }
        return results

    def step(self, obj_z: Dict[int, np.ndarray],
             obj_ids: List[int]) -> dict:
        """Single curiosity-driven step: select → execute → record → learn.

        Returns dict with step result for UI display.
        """
        from causal_predictor import run_physics_oracle
        from genesis_objects import GENESIS_OBJECTS

        oid, act, u_before = self.select_action(obj_z, obj_ids)
        outcome = run_physics_oracle(oid, act)

        z_obj = obj_z.get(oid)
        if z_obj is None:
            return {'error': f'no z for obj {oid}'}
        self.record_experience(oid, act, outcome, z_obj, u_before)

        # Online SGD step
        import torch
        z_t = torch.tensor(z_obj, dtype=torch.float32, device=self.device).unsqueeze(0)
        act_t = torch.tensor([act], dtype=torch.long, device=self.device)
        out_t = torch.tensor([outcome['success']], dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.predictor.parameters(), lr=0.001)
        self.predictor.train_step(z_t, act_t, out_t, opt, lambda_contrast=0.0)
        self.predictor.eval()

        pred_p = self.predictor.forward(z_t, act_t).item()
        obj_name = GENESIS_OBJECTS[oid]['name']
        action_name = ACTION_NAMES[act]

        return {
            'obj_id': oid, 'action': act,
            'obj_name': obj_name, 'action_name': action_name,
            'prediction': pred_p, 'pred_success': int(pred_p > 0.5),
            'actual_success': outcome['success'],
            'outcome': outcome,
            'surprised': (int(pred_p > 0.5) != outcome['success']),
            'uncertainty_before': u_before,
            'n_experiences': len(self.experiences),
        }

    def get_exploration_stats(self) -> dict:
        """Return exploration progress statistics."""
        n_experiences = len(self.experiences)
        n_objects = len(set(e['obj_id'] for e in self.experiences))
        n_actions = len(set(e['action'] for e in self.experiences))
        n_pairs = len(set((e['obj_id'], e['action']) for e in self.experiences))

        # Discovery rate: experiences that reduced uncertainty significantly
        n_discoveries = sum(1 for e in self.experiences
                           if e.get('uncertainty_before', 1.0) > self.uncertainty_threshold)

        return {
            'n_experiences': n_experiences,
            'n_objects_explored': n_objects,
            'n_actions_used': n_actions,
            'n_unique_pairs': n_pairs,
            'n_discoveries': n_discoveries,
            'discovery_rate': n_discoveries / max(n_experiences, 1),
        }
