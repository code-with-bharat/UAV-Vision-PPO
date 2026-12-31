"""
farm_sixrow_vision_world.py
High-fidelity agricultural farm PyBullet simulation world for autonomous six-row UAV coverage.

Geometry aligned with Gazebo Harmonic farm.sdf:
- Field coordinate frame: Gazebo ENU (+X East, +Y North, +Z Up)
- Field boundary: X, Y in [-25.0, 25.0] m
- Six crop rows centered at X = [-14.0, -10.0, -6.0, -2.0, 2.0, 6.0] m
  Spanning Y from -20.0 m to +20.0 m (width: 0.56 m, height: 0.90 m)
- Static farm obstacles:
  * 4 Trees:
      [-8.0, -4.0]: trunk r=0.35 h=4.0, canopy sphere r=1.5 at z=4.5
      [8.0, 7.0]: trunk r=0.35 h=4.0, canopy sphere r=1.5 at z=4.5
      [-7.0, 15.0]: trunk r=0.35 h=4.0, canopy sphere r=1.5 at z=4.5
      [10.0, -11.0]: trunk r=0.35 h=4.0, canopy sphere r=1.5 at z=4.5
  * 3 Utility / Irrigation poles:
      [-1.0, 3.0, 2.5]: r=0.18, h=5.0
      [5.0, 12.0, 2.5]: r=0.18, h=5.0
      [12.0, -5.0, 2.5]: r=0.18, h=5.0
  * Farm shed: [17.0, 17.0, 2.0], box extents [4.0, 4.0, 4.0] (half-extents [2.0, 2.0, 2.0])
  * Machinery structure / cistern: [7.0, -14.0, 1.5], box extents [2.4, 2.4, 3.0] (half-extents [1.2, 1.2, 1.5])
  * Landing approach point: [6.0, -22.5, 2.5]
  * Ground touchdown zone: [6.0, -22.5, 0.0]

Observations provided to PPO:
  - RGB image: (128, 128, 3) uint8
  - Normalized relative goal vector: (3,) float32
Obstacle geometry is internal simulator information only.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pybullet as p
import pybullet_data


class FarmSixRowVisionWorld:
    """
    Agricultural farm simulation world accurately modeling six crop rows
    and static obstacles for vision-based PPO training.
    """

    CROP_ROW_X = [-14.0, -10.0, -6.0, -2.0, 2.0, 6.0]
    ROW_Y_MIN = -20.0
    ROW_Y_MAX = 20.0
    ROW_WIDTH = 0.56
    ROW_HEIGHT = 0.90

    # Obstacle ground-truth positions from farm.sdf
    TREE_POSITIONS = [
        (-8.0, -4.0),
        (8.0, 7.0),
        (-7.0, 15.0),
        (10.0, -11.0),
    ]

    POLE_POSITIONS = [
        (-1.0, 3.0),
        (5.0, 12.0),
        (12.0, -5.0),
    ]

    SHED_POSITION = (17.0, 17.0, 2.0)
    SHED_HALF_EXTENTS = (2.0, 2.0, 2.0)

    MACHINERY_POSITION = (7.0, -14.0, 1.5)
    MACHINERY_HALF_EXTENTS = (1.2, 1.2, 1.5)

    LANDING_APPROACH_POINT = (6.0, -22.5, 2.5)
    TOUCHDOWN_ZONE = (6.0, -22.5, 0.0)

    def __init__(
        self,
        gui: bool = False,
        image_width: int = 128,
        image_height: int = 128,
        seed: int = 42,
    ):
        self.gui = gui
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.seed_value = int(seed)
        self.random = random.Random(seed)

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1.0 / 60.0, physicsClientId=self.client)

        self.drone_id: Optional[int] = None
        self.ground_id: Optional[int] = None
        self.obstacle_ids: List[int] = []
        self.crop_obstacle_ids: List[int] = []
        self.tall_obstacle_ids: List[int] = []
        self.obstacle_half_extents: Dict[int, Tuple[float, float, float]] = {}

        self.goal_id: Optional[int] = None
        self.goal_position: List[float] = [0.0, 0.0, 2.5]

        self.reset()

    # =========================================================================
    # RESET
    # =========================================================================

    def reset(self):
        p.resetSimulation(physicsClientId=self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1.0 / 60.0, physicsClientId=self.client)

        self.obstacle_ids.clear()
        self.crop_obstacle_ids.clear()
        self.tall_obstacle_ids.clear()
        self.obstacle_half_extents.clear()

        self._create_ground()
        self._create_drone()
        self._create_crop_rows()
        self._create_farm_obstacles()
        self._create_landing_marker()

        self.goal_position = [-14.0, -18.5, 2.5]
        self._create_goal()

    # =========================================================================
    # WORLD ENTITIES
    # =========================================================================

    def _create_ground(self):
        ground_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[25.0, 25.0, 0.05],
            physicsClientId=self.client,
        )
        self.ground_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=ground_shape,
            basePosition=[0.0, 0.0, -0.05],
            physicsClientId=self.client,
        )
        ground_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[25.0, 25.0, 0.05],
            rgbaColor=[0.28, 0.42, 0.18, 1.0],  # Farm terrain green
            physicsClientId=self.client,
        )
        p.changeVisualShape(
            self.ground_id,
            -1,
            shapeIndex=ground_visual,
            physicsClientId=self.client,
        )

    def _create_drone(self):
        drone_radius = 0.25
        drone_collision = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=drone_radius,
            physicsClientId=self.client,
        )
        drone_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=drone_radius,
            rgbaColor=[0.1, 0.5, 0.9, 1.0],
            physicsClientId=self.client,
        )
        self.drone_id = p.createMultiBody(
            baseMass=1.5,
            baseCollisionShapeIndex=drone_collision,
            baseVisualShapeIndex=drone_visual,
            basePosition=[-20.0, -20.0, 2.5],
            physicsClientId=self.client,
        )

    def _create_crop_rows(self):
        """
        Creates 6 crop rows extending along Y from -20m to +20m at X in [-14, -10, -6, -2, 2, 6].
        Populates rows with individual agricultural plants spaced along Y for realistic camera input.
        """
        plant_radius = 0.22
        plant_height = 0.90
        y_step = 0.80
        y_positions = np.arange(self.ROW_Y_MIN + 0.5, self.ROW_Y_MAX, y_step)

        col_shape = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=plant_radius,
            height=plant_height,
            physicsClientId=self.client,
        )
        vis_shape = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=plant_radius,
            length=plant_height,
            rgbaColor=[0.15, 0.52, 0.10, 1.0],  # Crop foliage green
            physicsClientId=self.client,
        )

        for row_idx, rx in enumerate(self.CROP_ROW_X):
            for y_val in y_positions:
                px = float(rx + self.random.uniform(-0.06, 0.06))
                py = float(y_val + self.random.uniform(-0.05, 0.05))
                plant_id = p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=col_shape,
                    baseVisualShapeIndex=vis_shape,
                    basePosition=[px, py, plant_height / 2.0],
                    physicsClientId=self.client,
                )
                self.crop_obstacle_ids.append(plant_id)
                self.obstacle_ids.append(plant_id)
                self.obstacle_half_extents[plant_id] = (plant_radius, plant_radius, plant_height / 2.0)

    def _create_farm_obstacles(self):
        # 1. Trees (Trunk + Canopy)
        for tx, ty in self.TREE_POSITIONS:
            # Trunk: radius 0.35, height 4.0, center z=2.0
            t_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.35, height=4.0, physicsClientId=self.client)
            t_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.35, length=4.0, rgbaColor=[0.38, 0.22, 0.08, 1.0], physicsClientId=self.client)
            trunk_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=t_col, baseVisualShapeIndex=t_vis, basePosition=[tx, ty, 2.0], physicsClientId=self.client)
            self.tall_obstacle_ids.append(trunk_id)
            self.obstacle_ids.append(trunk_id)
            self.obstacle_half_extents[trunk_id] = (0.35, 0.35, 2.0)

            # Canopy: sphere radius 1.5, center z=4.5
            c_col = p.createCollisionShape(p.GEOM_SPHERE, radius=1.5, physicsClientId=self.client)
            c_vis = p.createVisualShape(p.GEOM_SPHERE, radius=1.5, rgbaColor=[0.08, 0.38, 0.08, 1.0], physicsClientId=self.client)
            canopy_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=c_col, baseVisualShapeIndex=c_vis, basePosition=[tx, ty, 4.5], physicsClientId=self.client)
            self.tall_obstacle_ids.append(canopy_id)
            self.obstacle_ids.append(canopy_id)
            self.obstacle_half_extents[canopy_id] = (1.5, 1.5, 1.5)

        # 2. Irrigation / Utility Poles: radius 0.18, height 5.0, center z=2.5
        for px, py in self.POLE_POSITIONS:
            p_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.18, height=5.0, physicsClientId=self.client)
            p_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.18, length=5.0, rgbaColor=[0.22, 0.22, 0.22, 1.0], physicsClientId=self.client)
            pole_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=p_col, baseVisualShapeIndex=p_vis, basePosition=[px, py, 2.5], physicsClientId=self.client)
            self.tall_obstacle_ids.append(pole_id)
            self.obstacle_ids.append(pole_id)
            self.obstacle_half_extents[pole_id] = (0.18, 0.18, 2.5)

        # 3. Farm Shed: box 4.0 x 4.0 x 4.0 at [17.0, 17.0, 2.0]
        shed_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(self.SHED_HALF_EXTENTS), physicsClientId=self.client)
        shed_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=list(self.SHED_HALF_EXTENTS), rgbaColor=[0.55, 0.32, 0.14, 1.0], physicsClientId=self.client)
        shed_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shed_col, baseVisualShapeIndex=shed_vis, basePosition=list(self.SHED_POSITION), physicsClientId=self.client)
        self.tall_obstacle_ids.append(shed_id)
        self.obstacle_ids.append(shed_id)
        self.obstacle_half_extents[shed_id] = self.SHED_HALF_EXTENTS

        # 4. Machinery Structure / Cistern: box 2.4 x 2.4 x 3.0 at [7.0, -14.0, 1.5]
        mach_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=list(self.MACHINERY_HALF_EXTENTS), physicsClientId=self.client)
        mach_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=list(self.MACHINERY_HALF_EXTENTS), rgbaColor=[0.35, 0.45, 0.52, 1.0], physicsClientId=self.client)
        mach_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=mach_col, baseVisualShapeIndex=mach_vis, basePosition=list(self.MACHINERY_POSITION), physicsClientId=self.client)
        self.tall_obstacle_ids.append(mach_id)
        self.obstacle_ids.append(mach_id)
        self.obstacle_half_extents[mach_id] = self.MACHINERY_HALF_EXTENTS

    def _create_landing_marker(self):
        """Creates landing visual pad at [6.0, -22.5, 0.02]"""
        pad_vis = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[1.0, 1.0, 0.02],
            rgbaColor=[0.85, 0.85, 0.20, 0.8],  # Yellow landing pad
            physicsClientId=self.client,
        )
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=pad_vis,
            basePosition=[6.0, -22.5, 0.02],
            physicsClientId=self.client,
        )

    def _create_goal(self):
        goal_vis = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.30,
            rgbaColor=[1.0, 0.85, 0.0, 0.9],
            physicsClientId=self.client,
        )
        self.goal_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=goal_vis,
            basePosition=self.goal_position,
            physicsClientId=self.client,
        )

    # =========================================================================
    # STATE AND TELEMETRY
    # =========================================================================

    def set_goal_position(self, position):
        self.goal_position = [float(position[0]), float(position[1]), float(position[2])]
        if self.goal_id is not None:
            p.resetBasePositionAndOrientation(
                self.goal_id,
                self.goal_position,
                [0.0, 0.0, 0.0, 1.0],
                physicsClientId=self.client,
            )

    def get_goal_position(self) -> Tuple[float, float, float]:
        return tuple(self.goal_position)

    def get_drone_position(self) -> Tuple[float, float, float]:
        pos, _ = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.client)
        return float(pos[0]), float(pos[1]), float(pos[2])

    def set_drone_position(self, position):
        p.resetBasePositionAndOrientation(
            self.drone_id,
            [float(position[0]), float(position[1]), float(position[2])],
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client,
        )

    def get_distance_to_goal(self) -> float:
        dpos = self.get_drone_position()
        return math.sqrt(
            (dpos[0] - self.goal_position[0]) ** 2
            + (dpos[1] - self.goal_position[1]) ** 2
            + (dpos[2] - self.goal_position[2]) ** 2
        )

    def get_relative_goal_vector(self) -> np.ndarray:
        dpos = self.get_drone_position()
        return np.array([
            self.goal_position[0] - dpos[0],
            self.goal_position[1] - dpos[1],
            self.goal_position[2] - dpos[2],
        ], dtype=np.float32)

    # =========================================================================
    # SENSOR RENDERING (RGB CAMERA)
    # =========================================================================

    def get_camera_image(self) -> np.ndarray:
        """
        Simulates onboard downward-angled agricultural survey camera.
        Returns uint8 RGB array of shape (height, width, 3).
        """
        pos, ori = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.client)
        rot_mat = p.getMatrixFromQuaternion(ori)

        # Angled camera: looking 35 degrees downward along local +Y (forward along rows)
        forward = [rot_mat[1], rot_mat[4], rot_mat[7]]   # local Y
        down = [-rot_mat[2], -rot_mat[5], -rot_mat[8]]  # local -Z

        look_dir = [
            0.6 * forward[0] + 0.8 * down[0],
            0.6 * forward[1] + 0.8 * down[1],
            0.6 * forward[2] + 0.8 * down[2],
        ]

        target = [pos[0] + look_dir[0], pos[1] + look_dir[1], pos[2] + look_dir[2]]
        up = [rot_mat[1], rot_mat[4], rot_mat[7]]

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=pos,
            cameraTargetPosition=target,
            cameraUpVector=up,
        )

        proj_matrix = p.computeProjectionMatrixFOV(
            fov=80,
            aspect=float(self.image_width) / float(self.image_height),
            nearVal=0.1,
            farVal=40.0,
        )

        try:
            renderer = p.ER_BULLET_HARDWARE_OPENGL if self.gui else p.ER_TINY_RENDERER
            img_data = p.getCameraImage(
                width=self.image_width,
                height=self.image_height,
                viewMatrix=view_matrix,
                projectionMatrix=proj_matrix,
                renderer=renderer,
                physicsClientId=self.client,
            )
            # img_data[2] is RGBA uint8 array (height, width, 4)
            rgb = img_data[2][:, :, :3]
            return np.ascontiguousarray(rgb, dtype=np.uint8)
        except Exception:
            # Fallback synthetic frame if renderer unavailable
            return np.full((self.image_height, self.image_width, 3), 110, dtype=np.uint8)

    # =========================================================================
    # ACTUATION AND PHYSICS
    # =========================================================================

    def move_drone(self, dx: float, dy: float, dz: float):
        pos, ori = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.client)
        new_pos = [
            float(pos[0] + dx),
            float(pos[1] + dy),
            max(0.0, float(pos[2] + dz)),
        ]
        p.resetBasePositionAndOrientation(self.drone_id, new_pos, ori, physicsClientId=self.client)

    def hold_drone_position(self, pos: Tuple[float, float, float]):
        _, ori = p.getBasePositionAndOrientation(self.drone_id, physicsClientId=self.client)
        p.resetBasePositionAndOrientation(self.drone_id, list(pos), ori, physicsClientId=self.client)

    def step(self):
        p.stepSimulation(physicsClientId=self.client)

    # =========================================================================
    # COLLISION & CLEARANCE
    # =========================================================================

    def check_collision(self) -> bool:
        """Checks for collisions with terrain, crops, or static structures."""
        dpos = self.get_drone_position()
        # Ground collision
        if dpos[2] <= 0.20:
            return True
        # Out-of-bounds field geofence
        if abs(dpos[0]) > 25.0 or abs(dpos[1]) > 25.0:
            return True

        contact_pts = p.getContactPoints(bodyA=self.drone_id, physicsClientId=self.client)
        return len(contact_pts) > 0

    def get_nearest_obstacle_distance(self, include_crops: bool = False) -> float:
        """
        Ground-truth obstacle clearance calculation (internal simulator only).
        Not part of PPO observation.
        """
        dpos = self.get_drone_position()
        drone_radius = 0.25
        min_clearance = float("inf")
        candidate_ids = self.obstacle_ids if include_crops else self.tall_obstacle_ids

        for obs_id in candidate_ids:
            opos, _ = p.getBasePositionAndOrientation(obs_id, physicsClientId=self.client)
            he = self.obstacle_half_extents.get(obs_id)
            if he is None:
                continue
            dx = max(abs(dpos[0] - opos[0]) - he[0], 0.0)
            dy = max(abs(dpos[1] - opos[1]) - he[1], 0.0)
            dz = max(abs(dpos[2] - opos[2]) - he[2], 0.0)
            dist = math.sqrt(dx * dx + dy * dy + dz * dz) - drone_radius
            min_clearance = min(min_clearance, max(0.0, dist))

        return float(min_clearance)

    def close(self):
        if p.isConnected(physicsClientId=self.client):
            p.disconnect(physicsClientId=self.client)
