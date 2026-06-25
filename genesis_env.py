"""Genesis simulation environment — 36 objects across kitchen/living room.

Drop-in replacement for room_env.py. API-compatible with existing WM pipeline:
  env.render_view(obj_id) → (256, 256, 3) uint8 RGB frame
  env.render_all_views() → list of frames for all objects

Uses Genesis 1.1.2 for fast GPU-accelerated rendering (43M FPS on RTX 4090,
CPU mode on M5 Pro for compatibility).
"""

import numpy as np
import sys, os

try:
    import genesis as gs
    HAS_GENESIS = True
except ImportError:
    HAS_GENESIS = False


class GenesisKitchen:
    """Indoor kitchen/living room with 36 objects across 6 categories.

    Layout:
      - Floor plane with wood texture
      - Kitchen counter (left): fruits + containers
      - Dining table (center): utensils + food items
      - Shelf (right): decorations + tools
      - 4 camera viewpoints for multi-angle data collection
    """

    def __init__(self, res=(256, 256), visible=False):
        if not HAS_GENESIS:
            raise ImportError(
                "Genesis not installed. Run: pip install genesis-world")
        self.res = res
        self.visible = visible

        gs.init(backend=gs.cpu, seed=42)

        self.scene = gs.Scene(show_viewer=visible)
        self._entities = {}
        self._build_scene()

    def _build_scene(self):
        """Build the indoor scene with counters, tables, shelves, and objects."""
        # ── Floor ──
        self.scene.add_entity(
            gs.morphs.Plane(),
            surface=gs.surfaces.Default(color=(0.55, 0.35, 0.2, 1.0)),
        )

        # ── Walls (simple backdrops) ──
        wall_color = (0.92, 0.9, 0.85, 1.0)
        self.scene.add_entity(
            gs.morphs.Box(pos=(0.0, 1.0, -1.5), size=(3.0, 2.0, 0.05)),
            surface=gs.surfaces.Default(color=wall_color),
        )

        # ── Kitchen counter (left, z < 0) ──
        self._add_counter(pos=(-0.7, 0.4, -0.4), size=(0.8, 0.02, 0.5),
                          color=(0.6, 0.5, 0.4))
        self._add_counter(pos=(-0.7, 0.4, 0.3), size=(0.8, 0.02, 0.5),
                          color=(0.6, 0.5, 0.4))

        # ── Dining table (center) ──
        self._add_counter(pos=(0.3, 0.35, 0.0), size=(1.0, 0.02, 0.6),
                          color=(0.45, 0.3, 0.15))

        # ── Shelf (right, elevated) ──
        self._add_counter(pos=(1.0, 0.6, -0.3), size=(0.7, 0.015, 0.4),
                          color=(0.5, 0.35, 0.2))
        self._add_counter(pos=(1.0, 0.6, 0.3), size=(0.7, 0.015, 0.4),
                          color=(0.5, 0.35, 0.2))

        # ── Place objects ──
        from genesis_objects import GENESIS_OBJECTS
        placements = self._compute_placements()
        for obj_id, info in GENESIS_OBJECTS.items():
            pos = placements[obj_id]
            entity = self._add_primitive(
                info['shape'], pos, info['size'], info['color'])
            self._entities[obj_id] = entity

        # Note: Lighting requires BatchRenderer (Linux-only) or RayTracer (LuisaRender).
        # Default Rasterizer on macOS renders darker frames — fine for V-JEPA encoding
        # since relative visual features are preserved.

        # ── Cameras ──
        self.cameras = []
        cam_positions = [
            ((1.8, 1.3, 1.0),  (0.0, 0.5, 0.0)),    # front-right overview
            ((-1.5, 1.3, 0.5), (0.0, 0.5, 0.0)),     # left overview
            ((0.0, 0.8, 1.5),  (0.0, 0.5, 0.0)),     # front center
            ((0.0, 1.5, -1.5), (0.0, 0.5, 0.0)),     # top-down
        ]
        for pos, lookat in cam_positions:
            cam = self.scene.add_camera(
                res=self.res, pos=pos, lookat=lookat, fov=50)
            self.cameras.append(cam)

        self.scene.build()

    def _compute_placements(self):
        """Distribute 36 objects across counter/table/shelf surfaces."""
        import numpy as np
        placements = {}
        from genesis_objects import GENESIS_OBJECTS, CATEGORIES

        # Assign surfaces by category
        surfaces = {
            'fruit':     {'center': (-0.7, 0.42, -0.4), 'spacing': 0.09, 'cols': 3},
            'container': {'center': (-0.7, 0.42, 0.3),  'spacing': 0.09, 'cols': 3},
            'utensil':   {'center': (0.3, 0.37, 0.0),   'spacing': 0.10, 'cols': 3},
            'food':      {'center': (0.3, 0.37, 0.0),   'spacing': 0.10, 'cols': 3, 'row_offset': 1},
            'decor':     {'center': (1.0, 0.62, -0.3),  'spacing': 0.09, 'cols': 3},
            'tool':      {'center': (1.0, 0.62, 0.3),   'spacing': 0.09, 'cols': 3},
        }

        cat_counters = {c: 0 for c in CATEGORIES}
        for obj_id, info in GENESIS_OBJECTS.items():
            cat = info['category']
            s = surfaces[cat]
            idx = cat_counters[cat]
            row = (idx // s['cols'])
            # If row_offset specified, offset second batch
            row += s.get('row_offset', 0)
            col = idx % s['cols']
            x = s['center'][0] + (col - (s['cols'] - 1) / 2) * s['spacing']
            y = s['center'][1]
            z = s['center'][2] + (row - 0.5) * s['spacing']
            placements[obj_id] = (x, y, z)
            cat_counters[cat] += 1

        return placements

    def _add_primitive(self, shape, pos, size, color):
        """Add a primitive shape entity to the scene."""
        rgba = (*color, 1.0)
        if shape == 'sphere':
            return self.scene.add_entity(
                gs.morphs.Sphere(pos=pos, radius=size[0]),
                surface=gs.surfaces.Default(color=rgba))
        elif shape == 'cylinder':
            r, h = size[0], size[1] if len(size) > 1 else size[0] * 2
            return self.scene.add_entity(
                gs.morphs.Cylinder(pos=pos, radius=r, height=h),
                surface=gs.surfaces.Default(color=rgba))
        elif shape == 'capsule':
            r, h = size[0], size[1] if len(size) > 1 else size[0] * 3
            # Genesis doesn't have native capsule; use cylinder with rounded look
            return self.scene.add_entity(
                gs.morphs.Cylinder(pos=pos, radius=r, height=h),
                surface=gs.surfaces.Default(color=rgba))
        elif shape == 'box':
            sx, sy, sz = size[0], size[1] if len(size) > 1 else size[0], size[2] if len(size) > 2 else size[0]
            return self.scene.add_entity(
                gs.morphs.Box(pos=pos, size=(sx, sy, sz)),
                surface=gs.surfaces.Default(color=rgba))
        elif shape == 'bowl':
            # Bowl = short wide cylinder
            r, h = size[0], size[1] if len(size) > 1 else size[0] * 0.5
            return self.scene.add_entity(
                gs.morphs.Cylinder(pos=pos, radius=r, height=h),
                surface=gs.surfaces.Default(color=rgba))
        else:
            # Default to small box for complex shapes (goblet, spoon, etc.)
            return self.scene.add_entity(
                gs.morphs.Box(pos=pos, size=(0.03, 0.06, 0.03)),
                surface=gs.surfaces.Default(color=rgba))

    def _add_counter(self, pos, size, color):
        """Add a counter/table surface."""
        rgba = (*color, 1.0)
        # Tabletop
        self.scene.add_entity(
            gs.morphs.Box(pos=pos, size=size),
            surface=gs.surfaces.Default(color=rgba))
        # Legs (4 corners)
        leg_h = pos[1] / 2
        for dx in [-size[0]/2 + 0.05, size[0]/2 - 0.05]:
            for dz in [-size[2]/2 + 0.05, size[2]/2 - 0.05]:
                leg_pos = (pos[0] + dx, leg_h, pos[2] + dz)
                self.scene.add_entity(
                    gs.morphs.Cylinder(pos=leg_pos, radius=0.02, height=pos[1]),
                    surface=gs.surfaces.Default(color=(0.3, 0.2, 0.1, 1.0)))

    # ── Render API (compatible with existing WM pipeline) ──

    def render_view(self, cam_idx=0):
        """Render RGB frame from a camera viewpoint.

        Returns:
            (H, W, 3) uint8 numpy array
        """
        if cam_idx >= len(self.cameras):
            cam_idx = 0
        rgb, _, _, _ = self.cameras[cam_idx].render(
            rgb=True, depth=False, segmentation=False, normal=False)
        return rgb

    def render_all_views(self):
        """Render from all 4 camera angles.

        Returns:
            list of (H, W, 3) uint8 arrays
        """
        frames = []
        for i in range(len(self.cameras)):
            frames.append(self.render_view(i))
        return frames

    def render_closeup(self, obj_id, cam_dist=0.3):
        """Render a close-up view centered on a specific object.

        Temporarily moves the first camera near the object for a close-up shot.

        Args:
            obj_id: 0-35 object ID
            cam_dist: camera distance from object

        Returns:
            (H, W, 3) uint8 numpy array
        """
        from genesis_objects import GENESIS_OBJECTS
        if obj_id not in GENESIS_OBJECTS:
            return None

        # Get object position from entity
        entity = self._entities.get(obj_id)
        if entity is None:
            return None

        obj_pos = entity.get_pos()
        if obj_pos is None:
            return None

        # Move camera 0 close to the object
        cam = self.cameras[0]
        cam_pos = (obj_pos[0] + cam_dist, obj_pos[1] + cam_dist * 0.5, obj_pos[2] + cam_dist)
        cam.set_pose(pos=cam_pos, lookat=obj_pos)
        rgb, _, _, _ = cam.render(rgb=True, depth=False, segmentation=False, normal=False)
        return rgb

    def render_object_views(self, obj_id, n_angles=4):
        """Render an object from multiple angles by orbiting camera around it.

        Args:
            obj_id: object ID
            n_angles: number of viewpoints (camera orbits around object)

        Returns:
            list of (H, W, 3) uint8 arrays
        """
        from genesis_objects import GENESIS_OBJECTS
        if obj_id not in GENESIS_OBJECTS:
            return []

        entity = self._entities.get(obj_id)
        if entity is None:
            return []

        obj_pos = entity.get_pos()
        if obj_pos is None:
            return []

        cam = self.cameras[0]
        frames = []
        import math
        for i in range(n_angles):
            angle = 2 * math.pi * i / n_angles
            cam_pos = (
                obj_pos[0] + 0.25 * math.cos(angle),
                obj_pos[1] + 0.15,
                obj_pos[2] + 0.25 * math.sin(angle),
            )
            cam.set_pose(pos=cam_pos, lookat=obj_pos)
            rgb, _, _, _ = cam.render(rgb=True, depth=False, segmentation=False, normal=False)
            frames.append(rgb)
        return frames

    def get_object_positions(self):
        """Return {obj_id: (x, y, z)} for all objects."""
        positions = {}
        for obj_id, entity in self._entities.items():
            pos = entity.get_pos()
            if pos is not None:
                positions[obj_id] = tuple(float(p) for p in pos)
        return positions

    def n_objects(self):
        return len(self._entities)

    def close(self):
        pass  # Genesis handles cleanup automatically


# ═══════════════════════════════════════════════════════════════════
# Quick test
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Creating Genesis kitchen with 36 objects...")
    env = GenesisKitchen(res=(512, 512), visible=False)
    print(f"  Objects: {env.n_objects()}")
    print(f"  Cameras: {len(env.cameras)}")

    # Test overview render
    frame = env.render_view(0)
    print(f"  Overview RGB: {frame.shape}, range [{frame.min()}, {frame.max()}]")

    # Test close-up render
    closeup = env.render_closeup(0)  # 红苹果
    if closeup is not None:
        print(f"  Close-up (红苹果): {closeup.shape}")

    # Test multi-angle
    angles = env.render_object_views(0, n_angles=4)
    print(f"  Multi-angle views: {len(angles)}")

    positions = env.get_object_positions()
    print(f"  Object positions: {len(positions)} tracked")
    print("Done!")
