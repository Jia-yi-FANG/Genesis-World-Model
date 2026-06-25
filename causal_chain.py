"""Causal chain: multi-step interaction sequence storage and analysis.

Stores (obj→action→outcome→z_after) transitions, enabling multi-step
causal reasoning. Each step records the state before/after and the
predicted vs actual outcome.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class CausalChain:
    """Ordered sequence of causal steps: obj → action → outcome.

    Used to visualize and analyze multi-step causal interactions:
      pick apple → grasp → success → pour → success → ...
    """

    def __init__(self, max_steps: int = 20):
        self.steps: List[dict] = []
        self.max_steps = max_steps

    def add(self, obj_id: int, obj_name: str, action_idx: int,
            action_name: str, outcome: dict, prediction: float,
            z_before: Optional[np.ndarray] = None,
            z_after: Optional[np.ndarray] = None,
            surprised: bool = False) -> dict:
        """Append a step. Returns the step dict."""
        if len(self.steps) >= self.max_steps:
            self.steps.pop(0)
        step = {
            'step': len(self.steps) + 1,
            'obj_id': obj_id,
            'obj_name': obj_name,
            'action_idx': action_idx,
            'action_name': action_name,
            'success': outcome['success'],
            'prediction': prediction,
            'pred_correct': (int(prediction > 0.5) == outcome['success']),
            'surprised': surprised,
            'z_before': z_before.copy() if z_before is not None else None,
            'z_after': z_after.copy() if z_after is not None else None,
        }
        self.steps.append(step)
        return step

    def undo(self) -> Optional[dict]:
        """Remove and return the last step."""
        if self.steps:
            return self.steps.pop()
        return None

    def clear(self):
        self.steps = []

    def summary(self) -> dict:
        """Statistics over the chain."""
        n = len(self.steps)
        if n == 0:
            return {'steps': 0, 'success_rate': 0, 'surprise_rate': 0,
                    'unique_objects': 0, 'unique_actions': 0}
        n_success = sum(1 for s in self.steps if s['success'])
        n_surprise = sum(1 for s in self.steps if s['surprised'])
        objs = set(s['obj_id'] for s in self.steps)
        acts = set(s['action_idx'] for s in self.steps)
        return {
            'steps': n,
            'success_rate': n_success / n,
            'surprise_rate': n_surprise / n,
            'unique_objects': len(objs),
            'unique_actions': len(acts),
        }

    def to_dict(self) -> List[dict]:
        """Serialize chain to list of dicts."""
        result = []
        for s in self.steps:
            d = {k: v for k, v in s.items() if k not in ('z_before', 'z_after')}
            result.append(d)
        return result

    def to_html(self) -> str:
        """Render chain as HTML for display in QLabel."""
        if not self.steps:
            return ('<span style="color:#666;">'
                    '因果链为空 · 选物品后执行动作开始构建因果链'
                    '</span>')

        lines = ['<div style="font-family:monospace;line-height:1.6;">']
        for s in self.steps:
            icon = '✓' if s['success'] else '✗'
            color = '#50A060' if s['success'] else '#C05050'
            surprise_mark = ' 😮' if s['surprised'] else ''
            pred_str = f'{s["prediction"]:.0%}'
            lines.append(
                f'<span style="color:#888;">#{s["step"]}</span> '
                f'<span style="color:#E8E3DC;">{s["obj_name"]}</span> '
                f'<span style="color:{ACCENT};">{s["action_name"]}</span> '
                f'→ <span style="color:{color};">{icon}</span> '
                f'<span style="color:#666;">(pred={pred_str})</span>'
                f'{surprise_mark}<br>'
            )
        lines.append('</div>')
        return ''.join(lines)


# Color constant (matches genesis_demo_app.py theme)
ACCENT = '#C8A97E'
