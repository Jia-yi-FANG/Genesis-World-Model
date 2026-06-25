"""Genesis real-time 3D renderer — MuJoCo-based replacement for static PNGs.

Renders 36 Genesis objects in a kitchen scene with 4 camera viewpoints.
Replaces the pre-rendered PNG loading in genesis_demo_app.py with dynamic
MuJoCo rendering, enabling real-time camera rotation, zoom, and interactive
object viewing.

API-compatible with the existing frame cache system:
  renderer.render_view(obj_id, cam_idx) → (256, 256, 3) uint8 RGB
  renderer.render_display(obj_id, cam_idx) → (512, 512, 3) uint8 RGB
"""

import mujoco
import numpy as np
import os, sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from genesis_objects import GENESIS_OBJECTS, CATEGORIES, N_OBJECTS


# Shape → MuJoCo geom type mapping
SHAPE_TO_GEOM = {
    'sphere':   'sphere',
    'cylinder': 'cylinder',
    'capsule':  'capsule',
    'box':      'box',
    'bowl':     'cylinder',  # short wide cylinder
    'goblet':   'cylinder',  # approximated
    'spoon':    'capsule',   # approximated
    'fork':     'capsule',   # approximated
    'knife':    'box',       # thin box
    'stick':    'cylinder',  # thin cylinder
    'lamp':     'cylinder',  # approximated
    'scissors': 'box',       # approximated
    'key':      'capsule',   # approximated
    'hammer':   'cylinder',  # approximated
}


class GenesisRenderer:
    """MuJoCo-based real-time renderer for the 36 Genesis objects.

    Layout (kitchen/living room):
      - 3.5×3.0m wood floor room with cream walls
      - Kitchen counter (left):  fruits (0-5) + containers (6-11)
      - Dining table (center):   utensils (12-17) + food items (18-23)
      - Shelf unit (right):      decorations (24-29) + tools (30-35)
      - 4 cameras for multi-angle data collection
      - Ceiling light source
    """

    def __init__(self, seed=42):
        self.rng = np.random.RandomState(seed)
        self._obj_geom_map = {}     # obj_id → [geom_name, ...]
        self._obj_body_map = {}     # obj_id → body_name
        self._geom_name_to_id = {}  # geom_name → geom_id
        self._build_scene()

    # ═══════════════════════════════════════════════════════════
    # Scene construction
    # ═══════════════════════════════════════════════════════════

    def _build_scene(self):
        xml = self._make_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.display_renderer = mujoco.Renderer(self.model, 512, 512)
        self.encode_renderer = mujoco.Renderer(self.model, 256, 256)

        # Index geoms for expression/movement control
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
            if name:
                self._geom_name_to_id[name] = i

        # Index actuators and equality constraints for physics control
        self._actuator_ids = {}
        for i in range(self.model.nu):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if name:
                self._actuator_ids[name] = i
        self._equality_ids = {}
        for i in range(self.model.neq):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, i)
            if name:
                self._equality_ids[name] = i

        # Cache body IDs for fast object lookup
        self._obj_body_ids = {}
        for obj_id in range(N_OBJECTS):
            body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                        f'obj_{obj_id}')
            self._obj_body_ids[obj_id] = body_id

    def _make_xml(self):
        return f'''
<mujoco>
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>
  <visual>
    <global offwidth="512" offheight="512"/>
  </visual>

  <asset>
    <texture name="floor_tex" type="2d" builtin="gradient"
             rgb1="0.35 0.20 0.10" rgb2="0.50 0.33 0.18" width="256" height="256"/>
    <material name="floor_mat" texture="floor_tex"/>
    <material name="wall_mat" rgba="0.92 0.89 0.82 1.0"/>
    <material name="counter_mat" rgba="0.55 0.45 0.35 1.0"/>
    <material name="table_mat" rgba="0.40 0.25 0.12 1.0"/>
    <material name="shelf_mat" rgba="0.45 0.30 0.18 1.0"/>
    <material name="leg_mat" rgba="0.30 0.20 0.10 1.0"/>
  </asset>

  <worldbody>
    {self._room_xml()}
    {self._counter_xml()}
    {self._dining_table_xml()}
    {self._shelf_xml()}
    {self._objects_xml()}
    {self._gripper_xml()}
    {self._cameras_xml()}
    {self._lighting_xml()}
  </worldbody>
  {self._actuators_xml()}
  {self._equality_xml()}
</mujoco>'''

    def _room_xml(self):
        return f'''
    <!-- Floor -->
    <geom type="plane" size="2.0 2.0 0.01" material="floor_mat" pos="0 0 0"/>
    <!-- Back wall -->
    <geom type="box" size="2.0 0.02 1.5" material="wall_mat" pos="0 -1.5 1.2"/>
    <!-- Left wall -->
    <geom type="box" size="0.02 1.5 1.5" material="wall_mat" pos="-1.5 0 1.2"/>
    <!-- Right wall -->
    <geom type="box" size="0.02 1.5 1.5" material="wall_mat" pos="1.5 0 1.2"/>'''

    def _counter_xml(self):
        # Kitchen counter on the left side, for fruits + containers
        return f'''
    <!-- Kitchen counter (left) -->
    <body name="counter" pos="-0.8 0.0 0">
      <geom type="box" size="0.8 0.5 0.03" material="counter_mat" pos="0 0 0.85"/>
      <!-- Legs -->
      <geom type="cylinder" size="0.02 0.42" material="leg_mat" pos="-0.75 0.45 0.42"/>
      <geom type="cylinder" size="0.02 0.42" material="leg_mat" pos="0.75 0.45 0.42"/>
      <geom type="cylinder" size="0.02 0.42" material="leg_mat" pos="-0.75 -0.45 0.42"/>
      <geom type="cylinder" size="0.02 0.42" material="leg_mat" pos="0.75 -0.45 0.42"/>
    </body>'''

    def _dining_table_xml(self):
        # Dining table in the center, for utensils + food
        return f'''
    <!-- Dining table (center) -->
    <body name="dining_table" pos="0.3 0.0 0">
      <geom type="box" size="0.9 0.55 0.025" material="table_mat" pos="0 0 0.72"/>
      <geom type="cylinder" size="0.025 0.36" material="leg_mat" pos="-0.85 0.50 0.36"/>
      <geom type="cylinder" size="0.025 0.36" material="leg_mat" pos="0.85 0.50 0.36"/>
      <geom type="cylinder" size="0.025 0.36" material="leg_mat" pos="-0.85 -0.50 0.36"/>
      <geom type="cylinder" size="0.025 0.36" material="leg_mat" pos="0.85 -0.50 0.36"/>
    </body>'''

    def _shelf_xml(self):
        # Shelf unit on the right, for decorations + tools
        return f'''
    <!-- Shelf unit (right) -->
    <body name="shelf" pos="1.1 0.0 0">
      <!-- Top shelf: decorations -->
      <geom type="box" size="0.65 0.4 0.015" material="shelf_mat" pos="0 0 1.15"/>
      <!-- Bottom shelf: tools -->
      <geom type="box" size="0.65 0.4 0.015" material="shelf_mat" pos="0 0 0.75"/>
      <!-- Side panels -->
      <geom type="box" size="0.015 0.4 0.6" material="leg_mat" pos="-0.64 0 0.95"/>
      <geom type="box" size="0.015 0.4 0.6" material="leg_mat" pos="0.64 0 0.95"/>
    </body>'''

    def _objects_xml(self):
        """Place all 36 objects on their assigned surfaces."""
        placements = self._compute_placements()
        xml_parts = []
        for obj_id in range(N_OBJECTS):
            info = GENESIS_OBJECTS[obj_id]
            pos = placements[obj_id]
            xml_parts.append(self._object_geom(obj_id, info, pos))
        return '\n'.join(xml_parts)

    def _object_geom(self, obj_id, info, pos):
        """Generate MuJoCo XML geom(s) for one object."""
        shape = info['shape']
        geom_type = SHAPE_TO_GEOM.get(shape, 'box')
        color = info['color']
        rgba = f'{color[0]:.3f} {color[1]:.3f} {color[2]:.3f} 1.0'
        name = f'obj_{obj_id}'

        # Size normalization to MuJoCo conventions
        sizes = info['size']
        if geom_type == 'sphere':
            r = sizes[0]
            size_str = f'{r:.4f}'
        elif geom_type == 'capsule':
            r = sizes[0]
            h = sizes[1] / 2 if len(sizes) > 1 else sizes[0]
            size_str = f'{r:.4f} {h:.4f}'
        elif geom_type == 'cylinder':
            r = sizes[0]
            h = sizes[1] / 2 if len(sizes) > 1 else sizes[0]
            size_str = f'{r:.4f} {h:.4f}'
        elif geom_type == 'box':
            sx = sizes[0] / 2
            sy = sizes[1] / 2 if len(sizes) > 1 else sizes[0] / 2
            sz = sizes[2] / 2 if len(sizes) > 2 else sizes[0] / 2
            size_str = f'{sx:.4f} {sy:.4f} {sz:.4f}'
        else:
            size_str = f'{sizes[0]:.4f} {sizes[0]:.4f} {sizes[0]:.4f}'

        # Some objects get special orientation
        euler = ''
        if shape in ('bowl',):
            # Bowl: cylinder standing up
            pass
        elif shape in ('knife', 'spoon', 'fork', 'stick'):
            # Lay flat on surface
            euler = ' euler="1.57 0 0"'
        elif shape == 'box' and len(sizes) > 2 and sizes[2] < sizes[0]:
            # Thin box (like cutting board, book): lay flat
            if sizes[2] < 0.02:
                euler = ''

        return f'''    <!-- {info['name']} -->
    <body name="{name}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}"{euler}>
      <freejoint name="{name}_fj"/>
      <geom name="{name}_g" type="{geom_type}" size="{size_str}" rgba="{rgba}" density="10"/>
    </body>'''

    def _cameras_xml(self):
        """4 fixed cameras for multi-angle views."""
        return f'''
    <camera name="cam_front" pos="0 1.5 1.0" xyaxes="1 0 0 0 0.3 1" fovy="50"/>
    <camera name="cam_left" pos="-1.5 0 1.0" xyaxes="0 1 0 0.3 0 1" fovy="50"/>
    <camera name="cam_top" pos="0 0 2.8" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <camera name="cam_angled" pos="0.3 1.2 1.8" xyaxes="0.97 0.24 0 -0.15 0.6 0.7" fovy="48"/>'''

    def _lighting_xml(self):
        return f'''
    <light directional="true" pos="0 1.0 3.0" dir="0 -1.0 -3.0"/>'''

    def _gripper_xml(self):
        """Two-finger gripper: 60mm fingers, ±80mm base, compressive grip.

        Base offset ±80mm: qpos=0 puts fingers at ±80mm (outside objects).
        Fingers close INWARD for grip (negative qpos):
          - qpos=+0.08: max open, fingers at ±88mm, gap 164mm
          - qpos=0: neutral, fingers at ±80mm (wider than any object)
          - qpos=-0.04: grip, fingers at ±40mm, holds 50mm sphere
          - qpos=-0.08: tight, fingers meet at center
        """
        return '''
    <!-- Gripper (initially parked above scene center) -->
    <body name="gripper_base" pos="0 0 1.5">
      <joint name="grip_x" type="slide" axis="1 0 0" range="-1.5 1.5" damping="3.0"/>
      <joint name="grip_y" type="slide" axis="0 1 0" range="-1.5 1.5" damping="3.0"/>
      <joint name="grip_z" type="slide" axis="0 0 1" range="-1.48 0.0" damping="3.0"/>
      <joint name="grip_ball" type="ball" damping="5.0"/>
      <geom name="gripper_hub" type="box" size="0.012 0.012 0.012" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0"/>
      <!-- Left finger: base at y=-80mm, 60mm long -->
      <body name="finger_left" pos="0 -0.08 0">
        <joint name="finger_left_j" type="slide" axis="0 -1 0" range="-0.12 0.08" damping="5.0"/>
        <geom name="finger_left_g" type="box" size="0.004 0.006 0.06" rgba="0.55 0.55 0.55 1" friction="3.0 0.8 0.8"/>
      </body>
      <!-- Right finger: base at y=+80mm -->
      <body name="finger_right" pos="0 0.08 0">
        <joint name="finger_right_j" type="slide" axis="0 1 0" range="-0.12 0.08" damping="5.0"/>
        <geom name="finger_right_g" type="box" size="0.004 0.006 0.06" rgba="0.55 0.55 0.55 1" friction="3.0 0.8 0.8"/>
      </body>
    </body>'''

    def _actuators_xml(self):
        """Position actuators for gripper control (x/y/z slide joints + 2 fingers)."""
        return '''
    <actuator>
      <position name="grip_x" joint="grip_x" kp="200"/>
      <position name="grip_y" joint="grip_y" kp="200"/>
      <position name="grip_z" joint="grip_z" kp="200"/>
      <position name="finger_l" joint="finger_left_j" kp="500" ctrlrange="-0.12 0.08"/>
      <position name="finger_r" joint="finger_right_j" kp="500" ctrlrange="-0.12 0.08"/>
    </actuator>'''

    def _equality_xml(self):
        """Weld all 36 objects to world (toggled per-object during physics actions)."""
        lines = ['    <equality>']
        for obj_id in range(N_OBJECTS):
            lines.append(
                f'      <weld name="weld_{obj_id}" body1="world" body2="obj_{obj_id}" '
                f'active="true"/>')
        lines.append('    </equality>')
        return '\n'.join(lines)

    def _bottom_offset(self, info):
        """World-z distance from object center to its lowest point.

        Accounts for euler rotation (knife/spoon/fork/stick lay flat).
        """
        shape = info['shape']
        geom_type = SHAPE_TO_GEOM.get(shape, 'box')
        sizes = info['size']
        laid_flat = shape in ('knife', 'spoon', 'fork', 'stick')

        if geom_type == 'sphere':
            return sizes[0]
        elif geom_type == 'capsule':
            r = sizes[0]
            h = sizes[1] / 2 if len(sizes) > 1 else sizes[0]
            return r if laid_flat else h + r
        elif geom_type == 'cylinder':
            r = sizes[0]
            h = sizes[1] / 2 if len(sizes) > 1 else sizes[0]
            return r if laid_flat else h
        elif geom_type == 'box':
            if laid_flat:
                return sizes[1] / 2 if len(sizes) > 1 else sizes[0] / 2
            else:
                return sizes[2] / 2 if len(sizes) > 2 else sizes[0] / 2
        return 0.05

    def _compute_placements(self):
        """Distribute 36 objects across 3 surfaces by category.

        Objects are placed with their bottom on the surface + 0.5mm gap
        to prevent initial penetration with the supporting geometry.
        """
        placements = {}
        _GAP = 0.0005

        # Surface definitions: (center_x, center_y, z_surface, spacing_x, spacing_y, cols)
        surfaces = {
            'fruit':     (-0.8, -0.15, 0.88, 0.10, 0.12, 3),   # counter left
            'container': (-0.8,  0.15, 0.88, 0.10, 0.12, 3),   # counter right
            'utensil':   ( 0.3, -0.15, 0.745, 0.10, 0.13, 3),  # table left
            'food':      ( 0.3,  0.15, 0.745, 0.10, 0.13, 3),  # table right
            'decor':     ( 1.1,  0.0,  1.165, 0.10, 0.0, 6),   # shelf top
            'tool':      ( 1.1,  0.0,  0.765, 0.10, 0.0, 6),   # shelf bottom
        }

        cat_counters = {c: 0 for c in CATEGORIES}
        for obj_id in range(N_OBJECTS):
            info = GENESIS_OBJECTS[obj_id]
            cat = info['category']
            s = surfaces[cat]
            idx = cat_counters[cat]
            col = idx % s[5]
            row = idx // s[5]
            x = s[0] + (col - (s[5] - 1) / 2) * s[3]
            y = s[1] + (row - 0.5) * s[4]
            z = s[2] + self._bottom_offset(info) + _GAP
            x += self.rng.uniform(-0.005, 0.005)
            y += self.rng.uniform(-0.005, 0.005)
            placements[obj_id] = (x, y, z)
            cat_counters[cat] += 1

        return placements

    # ═══════════════════════════════════════════════════════════
    # Physics control API (MuJoCo gripper + object manipulation)
    # ═══════════════════════════════════════════════════════════

    _GRIP_HOME = (0.0, 0.0, 1.5)  # world coords of home position
    _GRIP_HOME_CTRL = [0.0, 0.0, 0.0, 0.0, 0.0]  # home: origin, fingers wide (qpos=0 = ±80mm)

    def set_gripper_pose(self, x, y, z):
        """Set target (x,y,z) in world coordinates for the gripper base.
        Joint positions are relative to home (0,0,1.5)."""
        self.data.ctrl[self._actuator_ids['grip_x']] = x - self._GRIP_HOME[0]
        self.data.ctrl[self._actuator_ids['grip_y']] = y - self._GRIP_HOME[1]
        self.data.ctrl[self._actuator_ids['grip_z']] = z - self._GRIP_HOME[2]

    def set_fingers(self, amount):
        """Set finger position. 0=wide (160mm gap), -0.04=grip (~80mm gap).
        Negative values close fingers inward from ±80mm base offset."""
        self.data.ctrl[self._actuator_ids['finger_l']] = amount
        self.data.ctrl[self._actuator_ids['finger_r']] = amount

    def get_gripper_position(self):
        """Get current (x,y,z) of gripper hub."""
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                    'gripper_base')
        return self.data.xpos[body_id].copy()

    def unweld_object(self, obj_id):
        """Release weld constraint — object falls / is free."""
        self.data.eq_active[self._equality_ids[f'weld_{obj_id}']] = 0

    def reweld_object(self, obj_id):
        """Re-lock object to world at its current position."""
        self.data.eq_active[self._equality_ids[f'weld_{obj_id}']] = 1

    def step_physics(self, n_steps=50):
        """Advance simulation by n_steps (timestep=0.002s)."""
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)

    def reset_gripper(self):
        """Return gripper to home, fingers open, teleport qpos."""
        for i, v in enumerate(self._GRIP_HOME_CTRL):
            self.data.ctrl[i] = v
        for jname, jval in [('grip_x', 0.0), ('grip_y', 0.0), ('grip_z', 0.0),
                             ('finger_left_j', 0.0), ('finger_right_j', 0.0)]:  # wide
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            self.data.qpos[self.model.jnt_qposadr[jid]] = jval
        ball_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, 'grip_ball')
        adr = self.model.jnt_qposadr[ball_id]
        self.data.qpos[adr:adr+4] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

    def get_object_position(self, obj_id):
        """Get current (x,y,z) of an object body."""
        body_id = self._obj_body_ids.get(obj_id)
        if body_id is None:
            return np.zeros(3)
        mujoco.mj_forward(self.model, self.data)
        return self.data.xpos[body_id].copy()

    def get_contact_force(self, obj_id):
        """Total contact force between object and gripper fingers."""
        obj_geom_name = f'obj_{obj_id}_g'
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
            if obj_geom_name in (g1, g2) and \
               ('finger' in (g1 or '') or 'finger' in (g2 or '')):
                total += sum(abs(c.frame[cidx]) for cidx in range(3))
        return total

    @staticmethod
    def _normalize_brightness(pixels):
        """Gamma-correct MuJoCo [0,255] to match Genesis rasterizer [0,90] style."""
        gamma = 0.45
        normalized = np.power(pixels.astype(np.float32) / 255.0, 1.0 / gamma) * 90.0
        return np.clip(normalized, 0, 255).astype(np.uint8)

    # ═══════════════════════════════════════════════════════════
    # Render API (compatible with existing PNG-based pipeline)
    # ═══════════════════════════════════════════════════════════

    # Pre-defined camera views: (azimuth, elevation, distance)
    _VIEWS = [
        (0,   -15, 1.8),   # front — outside room looking in (no wall)
        (90,  -15, 1.2),   # side — inside room, looking across counters
        (0,   -30, 1.2),   # elevated — above scene looking down
        (35,  -20, 1.6),   # angled — diagonal overview
    ]

    def _make_free_cam(self, cam_idx=0):
        """Create an MjvCamera free camera for the given view index."""
        az, el, dist = self._VIEWS[cam_idx % len(self._VIEWS)]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat = np.array([0.0, 0.0, 0.8])
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        return cam

    def render_view(self, obj_id=0, cam_idx=0, size=256):
        """Render one view of the scene as an RGB numpy array."""
        mujoco.mj_forward(self.model, self.data)
        cam = self._make_free_cam(cam_idx)
        renderer = self.encode_renderer if size <= 256 else self.display_renderer
        renderer.update_scene(self.data, camera=cam)
        return renderer.render()

    def render_closeup(self, obj_id, cam_idx=0, size=256, normalize_for_wm=False):
        """Render with camera centered on a specific object.

        Args:
            obj_id: 0-35 object index
            cam_idx: camera view index (0-3)
            size: render resolution
            normalize_for_wm: apply gamma correction to match training PNG distribution
        """
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f'obj_{obj_id}')
        if body_id < 0:
            return self.render_view(obj_id, cam_idx, size)

        mujoco.mj_forward(self.model, self.data)
        obj_pos = self.data.xpos[body_id].copy()

        az, el, _ = self._VIEWS[cam_idx % len(self._VIEWS)]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat = obj_pos
        cam.distance = 0.35
        cam.azimuth = az
        cam.elevation = el

        renderer = self.encode_renderer if size <= 256 else self.display_renderer
        renderer.update_scene(self.data, camera=cam)
        pixels = renderer.render()
        if normalize_for_wm:
            pixels = self._normalize_brightness(pixels)
        return pixels

    def render_free_cam(self, azimuth=0.0, elevation=-20.0, distance=1.8, size=512):
        """Render from an arbitrary camera angle."""
        mujoco.mj_forward(self.model, self.data)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat = np.array([0.0, 0.0, 0.8])
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        renderer = self.display_renderer if size > 256 else self.encode_renderer
        renderer.update_scene(self.data, camera=cam)
        return renderer.render()

    def render_sequence(self, obj_id, n_frames=4, size=256):
        """Render a short frame sequence with viewpoint variation.

        Uses small azimuth offsets to create real frame-to-frame variation
        that activates V-JEPA's temporal branch, replacing the single-frame
        repetition hack with genuine multi-view sequences.

        Returns:
            list of n_frames RGB numpy arrays: [(H,W,3), ...]
        """
        frames = []
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                     f'obj_{obj_id}')
        base_az = 0.0
        for i in range(n_frames):
            # Small azimuth sweep: -15°, -5°, +5°, +15°
            offset = (i - (n_frames - 1) / 2) * 10.0
            az = base_az + offset

            mujoco.mj_forward(self.model, self.data)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            if body_id >= 0:
                cam.lookat = self.data.xpos[body_id].copy()
            else:
                cam.lookat = np.array([0.0, 0.0, 0.8])
            cam.distance = 0.35
            cam.azimuth = az
            cam.elevation = -15.0

            renderer = self.encode_renderer if size <= 256 else self.display_renderer
            renderer.update_scene(self.data, camera=cam)
            frames.append(renderer.render())
        return frames

    def render_all_views(self, n_objects=N_OBJECTS, n_angles=4):
        """Pre-render all object views (replaces PNG loading).

        Returns:
            frames: {(obj_id, view): np.ndarray}
        """
        frames = {}
        for obj_id in range(n_objects):
            for view in range(n_angles):
                frames[(obj_id, view)] = self.render_closeup(obj_id, view, size=256)
        return frames

    def render_display(self, obj_id=0, cam_idx=0):
        """512×512 display-quality render for the UI."""
        return self.render_closeup(obj_id, cam_idx, size=512)

    # ═══════════════════════════════════════════════════════════
    # Interactive camera
    # ═══════════════════════════════════════════════════════════

    def set_camera_orbit(self, cam_name='cam_front', azimuth=0.0, elevation=0.4, distance=1.5):
        """Set camera in orbit around scene center."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        if cam_id < 0:
            return
        x = distance * np.cos(elevation) * np.sin(azimuth)
        y = distance * np.cos(elevation) * np.cos(azimuth)
        z = distance * np.sin(elevation) + 0.8
        self.model.cam_pos[cam_id] = np.array([x, y, z])

    def render_free_cam(self, azimuth=0.0, elevation=0.4, distance=1.5, size=512):
        """Render from an arbitrary camera angle."""
        # Use cam_front and reposition it
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, 'cam_front')
        orig_pos = self.model.cam_pos[cam_id].copy()

        self.set_camera_orbit('cam_front', azimuth, elevation, distance)

        renderer = self.display_renderer if size > 256 else self.encode_renderer
        renderer.update_scene(self.data, camera=cam_id)
        pixels = renderer.render()

        self.model.cam_pos[cam_id] = orig_pos
        return pixels


# ═══════════════════════════════════════════════════════════════
# Quick test
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print('Building Genesis MuJoCo scene...')
    renderer = GenesisRenderer(seed=42)
    print(f'  Geoms: {renderer.model.ngeom}, Bodies: {renderer.model.nbody}')

    # Render test
    import time
    t0 = time.time()
    frame = renderer.render_display(obj_id=0, cam_idx=0)
    dt = time.time() - t0
    print(f'  Render: {frame.shape}, {dt*1000:.0f}ms')

    # Render all 148 views
    t0 = time.time()
    frames = renderer.render_all_views(36, 4)
    dt = time.time() - t0
    print(f'  All 144 views: {dt:.1f}s ({dt/144*1000:.0f}ms/view)')
    print('OK')
