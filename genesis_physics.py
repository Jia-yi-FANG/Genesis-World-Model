"""MuJoCo-based physics oracle — real rigid-body dynamics.

Replaces functional_physics.py analytic approximations for grasp,
roll, strike, and contain actions. Pour and cut remain analytic
(require fluid simulation and mesh deformation respectively).

Interface matches run_physics_oracle() from causal_predictor.py:
    outcome = oracle.run_action(obj_id, action_idx)
    # → {'success': 0|1, 'success_prob': float, 'force': float,
    #     'stability': float, 'precision': float}
"""

import numpy as np
import mujoco
from genesis_renderer import GenesisRenderer
from genesis_objects import GENESIS_OBJECTS, N_OBJECTS

ACTION_NAMES = ['grasp', 'pour', 'cut', 'roll', 'contain', 'strike']


class MuJoCoPhysicsOracle:
    """Real physics engine using MuJoCo gripper + rigid-body dynamics.

    Four actions use real physics (grasp, roll, strike, contain).
    Two actions fall back to functional_physics (pour, cut).

    Each run_action call creates a fresh GenesisRenderer to avoid state
    accumulation across actions.
    """

    def __init__(self, seed=42):
        self.seed = seed
        self._call_count = 0

    def _make_renderer(self):
        return GenesisRenderer(seed=self.seed + self._call_count)

    def run_action(self, obj_id, action_idx):
        """Execute one action and return outcome dict."""
        self._call_count += 1

        if action_idx == 0:
            return self._action_grasp(obj_id)
        elif action_idx == 1:
            return self._action_pour(obj_id)
        elif action_idx == 2:
            return self._action_cut(obj_id)
        elif action_idx == 3:
            return self._action_roll(obj_id)
        elif action_idx == 4:
            return self._action_contain(obj_id)
        elif action_idx == 5:
            return self._action_strike(obj_id)
        else:
            return {'success': 0, 'success_prob': 0.0, 'force': 0.0,
                    'stability': 0.0, 'precision': 0.0}

    # ═══════════════════════════════════════════════════════════
    # Action 0: Grasp
    # ═══════════════════════════════════════════════════════════

    def _action_grasp(self, obj_id):
        """Pick up object with two-finger gripper.

        Success = object is lifted ≥ 0.1m above its start position.
        Force = normalized contact force during lift.
        Stability = 1 - (position variance / object_size).
        Precision = 1 - (min_object_dim / finger_range).
        """
        r = self._make_renderer()
        obj_pos = r.get_object_position(obj_id)
        info = GENESIS_OBJECTS[obj_id]
        obj_size = info['size'][0]

        # Compute object half-width in y for grip sizing
        shape = info['shape']
        if shape == 'sphere':
            obj_half_y = info['size'][0]
        elif shape in ('capsule', 'cylinder'):
            obj_half_y = info['size'][0]  # radius
        elif shape == 'box':
            obj_half_y = info['size'][1] / 2 if len(info['size']) > 1 else info['size'][0] / 2
        else:
            obj_half_y = 0.03

        # Grip amount: close fingers to obj_half_y + 2mm overlap
        grip_target = -(0.08 - (obj_half_y + 0.002))
        grip_target = max(-0.10, min(0.0, grip_target))  # clamp

        # Phase 1: Navigate to safe height above object
        r.set_fingers(0.0)
        r.set_gripper_pose(0.0, 0.0, 1.3)
        r.step_physics(100)
        r.set_gripper_pose(obj_pos[0], obj_pos[1], obj_pos[2] + 0.12)
        r.step_physics(150)

        # Phase 2: Lower to grasp height
        r.set_gripper_pose(obj_pos[0], obj_pos[1], obj_pos[2] + 0.02)
        r.step_physics(150)

        # Phase 3: Close fingers
        r.set_fingers(grip_target)
        r.step_physics(200)
        contact_pre = r.get_contact_force(obj_id)

        # Phase 4: Unweld and lift
        r.unweld_object(obj_id)
        r.step_physics(80)
        z_positions = []
        for _ in range(5):
            r.set_gripper_pose(obj_pos[0], obj_pos[1], obj_pos[2] + 0.3)
            r.step_physics(80)
            z_positions.append(r.get_object_position(obj_id)[2])

        # Phase 5: Assess outcome
        obj_after = r.get_object_position(obj_id)
        dz = obj_after[2] - obj_pos[2]
        success = 1 if dz > 0.10 else 0

        contact_during = r.get_contact_force(obj_id)
        force = min(1.0, (contact_pre + contact_during) / 20.0)

        z_var = np.var(z_positions) if len(z_positions) > 1 else 0.0
        stability = max(0.0, 1.0 - z_var / (obj_size + 1e-8))
        stability = min(1.0, stability)

        precision = min(1.0, obj_size / 0.06)

        return {
            'success': success,
            'success_prob': float(success),
            'force': float(force),
            'stability': float(stability),
            'precision': float(precision),
        }

    # ═══════════════════════════════════════════════════════════
    # Action 1: Pour (analytic fallback)
    # ═══════════════════════════════════════════════════════════

    def _action_pour(self, obj_id):
        from functional_physics import action_pour, infer_material
        info = GENESIS_OBJECTS[obj_id]
        mat = infer_material(info)
        result = action_pour(info, mat)
        return {
            'success': int(result[0] > 0.5),
            'success_prob': float(result[0]),
            'force': float(result[1]) if len(result) > 1 else 0.0,
            'stability': float(result[2]) if len(result) > 2 else 0.0,
            'precision': float(result[3]) if len(result) > 3 else 0.0,
        }

    # ═══════════════════════════════════════════════════════════
    # Action 2: Cut (analytic fallback)
    # ═══════════════════════════════════════════════════════════

    def _action_cut(self, obj_id):
        from functional_physics import action_cut, infer_material
        info = GENESIS_OBJECTS[obj_id]
        mat = infer_material(info)
        result = action_cut(info, mat)
        return {
            'success': int(result[0] > 0.5),
            'success_prob': float(result[0]),
            'force': float(result[1]) if len(result) > 1 else 0.0,
            'stability': float(result[2]) if len(result) > 2 else 0.0,
            'precision': float(result[3]) if len(result) > 3 else 0.0,
        }

    # ═══════════════════════════════════════════════════════════
    # Action 3: Roll
    # ═══════════════════════════════════════════════════════════

    def _action_roll(self, obj_id):
        """Push object horizontally and measure displacement.

        Success = object moved ≥ 0.05m horizontally.
        Force = normalized push force.
        """
        r = self._make_renderer()
        obj_pos = r.get_object_position(obj_id)
        info = GENESIS_OBJECTS[obj_id]
        obj_radius = info['size'][0]

        # Navigate to one side of object
        r.set_fingers(0.0)
        r.set_gripper_pose(0.0, 0.0, 1.3)
        r.step_physics(100)
        # Position gripper to the left of object, at object height
        r.set_gripper_pose(obj_pos[0], obj_pos[1] - 0.08, obj_pos[2] + 0.01)
        r.step_physics(150)

        # Unweld the object so it can move
        r.unweld_object(obj_id)
        r.step_physics(50)

        # Record start position
        start_xy = r.get_object_position(obj_id)[:2].copy()

        # Push rightward (positive y)
        for _ in range(8):
            r.set_gripper_pose(obj_pos[0], obj_pos[1] + 0.15, obj_pos[2] + 0.01)
            r.step_physics(50)

        # Measure displacement
        end_xy = r.get_object_position(obj_id)[:2]
        displacement = np.linalg.norm(end_xy - start_xy)

        success = 1 if displacement > 0.05 else 0
        force = min(1.0, displacement / 0.15)
        stability = 0.5  # neutral for rolling
        precision = min(1.0, obj_radius / 0.06)

        return {
            'success': success,
            'success_prob': float(success),
            'force': float(force),
            'stability': float(stability),
            'precision': float(precision),
        }

    # ═══════════════════════════════════════════════════════════
    # Action 4: Contain
    # ═══════════════════════════════════════════════════════════

    def _action_contain(self, obj_id):
        """Test if object fits inside a container by dropping a small
        test object (grape, obj 5) and checking containment.

        For containers (bowl, cup, etc.): drop grape → check if captured.
        For non-containers: always fails (not a container).
        """
        info = GENESIS_OBJECTS[obj_id]
        if info['category'] != 'container':
            return {'success': 0, 'success_prob': 0.0, 'force': 0.0,
                    'stability': 0.0, 'precision': 0.0}

        r = self._make_renderer()
        container_pos = r.get_object_position(obj_id)
        # Use grape (obj 5) as test object
        test_pos = r.get_object_position(5)

        # Unweld the test object
        r.unweld_object(5)
        r.step_physics(50)

        # Grab the grape
        r.set_fingers(0.0)
        r.set_gripper_pose(0.0, 0.0, 1.3)
        r.step_physics(100)
        r.set_gripper_pose(test_pos[0], test_pos[1], test_pos[2] + 0.10)
        r.step_physics(150)
        r.set_fingers(-0.06)
        r.step_physics(200)
        r.unweld_object(5)
        r.step_physics(80)

        # Move above container
        r.set_gripper_pose(container_pos[0], container_pos[1],
                          container_pos[2] + 0.25)
        r.step_physics(200)

        # Drop by opening fingers
        r.set_fingers(0.0)
        r.step_physics(300)

        # Check containment: is grape inside container bounds?
        grape_after = r.get_object_position(5)
        dx = abs(grape_after[0] - container_pos[0])
        dy = abs(grape_after[1] - container_pos[1])
        dz = grape_after[2] - container_pos[2]

        # Container geom extends upward from container_pos
        container_size = info['size']
        if info['shape'] in ('bowl', 'goblet', 'cylinder'):
            r_container = container_size[0]
            h_container = container_size[1] if len(container_size) > 1 else r_container
        else:
            r_container = container_size[0]
            h_container = container_size[1] / 2 if len(container_size) > 1 else r_container

        # Grape radius
        grape_info = GENESIS_OBJECTS[5]
        grape_r = grape_info['size'][0]

        contained = (dx < r_container - grape_r and
                    dy < r_container - grape_r and
                    0 < dz < h_container)
        success = 1 if contained else 0

        return {
            'success': success,
            'success_prob': float(success),
            'force': 0.1 if success else 0.0,
            'stability': 0.8 if success else 0.2,
            'precision': min(1.0, grape_r / r_container) if r_container > 0 else 0.0,
        }

    # ═══════════════════════════════════════════════════════════
    # Action 5: Strike
    # ═══════════════════════════════════════════════════════════

    def _action_strike(self, obj_id):
        """Strike object with gripper from above and measure impact.

        Success = peak contact force exceeds threshold.
        Force = normalized peak impact force.
        """
        r = self._make_renderer()
        obj_pos = r.get_object_position(obj_id)

        # Position above object
        r.set_fingers(-0.08)  # fingers tight (acting as hammer head)
        r.set_gripper_pose(0.0, 0.0, 1.3)
        r.step_physics(100)
        r.set_gripper_pose(obj_pos[0], obj_pos[1], obj_pos[2] + 0.30)
        r.step_physics(150)

        # Record pre-impact position
        r.unweld_object(obj_id)
        r.step_physics(50)
        obj_before = r.get_object_position(obj_id).copy()

        # Strike: rapid downward motion
        peak_force = 0.0
        for _ in range(10):
            r.set_gripper_pose(obj_pos[0], obj_pos[1], obj_pos[2] - 0.05)
            r.step_physics(30)
            cf = r.get_contact_force(obj_id)
            peak_force = max(peak_force, cf)

        # Measure displacement
        obj_after = r.get_object_position(obj_id)
        displacement = np.linalg.norm(obj_after - obj_before)

        success = 1 if (peak_force > 2.0 or displacement > 0.03) else 0
        force = min(1.0, peak_force / 30.0)
        stability = min(1.0, displacement / 0.10)
        precision = 0.7  # striking is inherently imprecise

        return {
            'success': success,
            'success_prob': float(success),
            'force': float(force),
            'stability': float(stability),
            'precision': float(precision),
        }


# ═══════════════════════════════════════════════════════════
# Drop-in replacement for causal_predictor.run_physics_oracle
# ═══════════════════════════════════════════════════════════

_mujoco_oracle = None


def set_physics_backend(backend='mujoco'):
    """Switch between 'mujoco' (real physics) and 'functional' (analytic).

    Call once at startup. Default is 'mujoco'.
    """
    global _physics_backend
    _physics_backend = backend


_physics_backend = 'mujoco'


def run_physics_oracle_mujoco(obj_id, action_idx):
    """MuJoCo-based physics oracle — drop-in replacement.

    Same signature and return type as causal_predictor.run_physics_oracle.
    """
    global _mujoco_oracle
    if _mujoco_oracle is None:
        _mujoco_oracle = MuJoCoPhysicsOracle()
    return _mujoco_oracle.run_action(obj_id, action_idx)
