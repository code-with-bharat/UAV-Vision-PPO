import math
import random

import numpy as np
import pybullet as p
import pybullet_data


class FarmVisionWorld:
    """
    Lightweight agricultural farm PyBullet world for PPO9.

    The PPO observation remains:
        RGB image (128x128x3)
        normalized relative goal vector (3,)

    The farm contains:
        - Individual crop plants arranged in agricultural rows
        - Trees
        - Irrigation / utility poles
        - Farm shed
        - Water / equipment structure
        - Open field corridors

    Obstacle geometry is internal simulator information only.
    It is used for collision checking, evaluation and visualization.
    It is NOT provided to PPO as an observation.
    """

    def __init__(
        self,
        gui=True,
        image_width=128,
        image_height=128,
        seed=42,
    ):
        self.gui = gui
        self.image_width = image_width
        self.image_height = image_height
        self.seed_value = seed
        self.random = random.Random(seed)

        if gui:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        p.setGravity(
            0,
            0,
            -9.81,
            physicsClientId=self.client,
        )

        p.setTimeStep(
            1.0 / 60.0,
            physicsClientId=self.client,
        )

        self.drone_id = None
        self.ground_id = None

        self.obstacle_ids = []
        self.crop_obstacle_ids = []
        self.tall_obstacle_ids = []
        self.obstacle_half_extents = {}

        self.goal_id = None
        self.goal_position = None

        self.reset()

    # ==================================================================
    # RESET
    # ==================================================================

    def reset(self):
        p.resetSimulation(physicsClientId=self.client)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        p.setGravity(
            0,
            0,
            -9.81,
            physicsClientId=self.client,
        )

        p.setTimeStep(
            1.0 / 60.0,
            physicsClientId=self.client,
        )

        self.obstacle_ids.clear()
        self.crop_obstacle_ids.clear()
        self.tall_obstacle_ids.clear()
        self.obstacle_half_extents.clear()

        self._create_ground()
        self._create_drone()
        self._create_crop_rows()
        self._create_farm_obstacles()

        # Initial visualization goal.
        # PPO9 replaces this with the active waypoint immediately
        # after reset.
        self.goal_position = [0.0, 0.0, 3.0]

        self._create_goal()

    # ==================================================================
    # GROUND
    # ==================================================================

    def _create_ground(self):
        """
        Large agricultural field ground plane.

        The field is intentionally larger than the waypoint mission
        so that the drone has sufficient visual surroundings.
        """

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
            rgbaColor=[0.30, 0.45, 0.20, 1.0],
            physicsClientId=self.client,
        )

        p.changeVisualShape(
            self.ground_id,
            -1,
            shapeIndex=ground_visual,
            physicsClientId=self.client,
        )

    # ==================================================================
    # DRONE
    # ==================================================================

    def _create_drone(self):
        drone_collision = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=0.25,
            physicsClientId=self.client,
        )

        drone_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.25,
            rgbaColor=[0.1, 0.5, 1.0, 1.0],
            physicsClientId=self.client,
        )

        self.drone_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=drone_collision,
            baseVisualShapeIndex=drone_visual,
            basePosition=[-20.0, -20.0, 3.0],
            physicsClientId=self.client,
        )

    # ==================================================================
    # CROP ROWS
    # ==================================================================

    def _create_crop_rows(self):
        """
        Create individual agricultural crop plants arranged in rows.

        IMPORTANT:
        The old environment represented each crop row as one huge
        rectangular box. That made the scene visually look like
        artificial blocks.

        Here every crop is represented by an individual low-poly
        cylindrical plant. This creates visible agricultural rows
        while preserving open corridors for UAV navigation.

        Rows run approximately along the X direction.
        """

        row_y_values = [
            -14.0,
            -10.0,
            -6.0,
            -2.0,
            2.0,
            6.0,
            10.0,
            14.0,
        ]

        # Keep plants away from the very edge of the field.
        x_positions = np.arange(-18.0, 18.1, 1.8)

        for row_y in row_y_values:

            # Small deterministic row variation.
            row_offset = self.random.uniform(-0.25, 0.25)

            for x in x_positions:

                plant_x = float(x + row_offset)

                # Small lateral variation makes the farm look less
                # perfectly synthetic while retaining row structure.
                plant_y = float(
                    row_y + self.random.uniform(-0.10, 0.10)
                )

                self._register_crop(
                    x=plant_x,
                    y=plant_y,
                )

    def _register_crop(self, x, y):
        """
        Create one crop plant.

        The crop is represented as a short cylindrical plant so
        that the RGB camera sees a collection of individual plants
        rather than large rectangular barriers.
        """

        radius = 0.24
        height = 1.5

        collision_shape = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=radius,
            height=height,
            physicsClientId=self.client,
        )

        visual_shape = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=height,
            rgbaColor=[
                0.12,
                0.48,
                0.08,
                1.0,
            ],
            physicsClientId=self.client,
        )

        crop_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=[
                x,
                y,
                height / 2.0,
            ],
            physicsClientId=self.client,
        )

        self.crop_obstacle_ids.append(crop_id)
        self.obstacle_ids.append(crop_id)

        # Conservative cylindrical-to-box approximation.
        self.obstacle_half_extents[crop_id] = (
            float(radius),
            float(radius),
            float(height / 2.0),
        )

    # ==================================================================
    # FARM OBSTACLES
    # ==================================================================

    def _register_box(self, position, half_extents, rgba):
        """
        Register a box-shaped farm obstacle.

        Used only for structures such as the shed.
        """

        collision_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=list(half_extents),
            physicsClientId=self.client,
        )

        visual_shape = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=list(half_extents),
            rgbaColor=list(rgba),
            physicsClientId=self.client,
        )

        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=list(position),
            physicsClientId=self.client,
        )

        self.tall_obstacle_ids.append(obstacle_id)
        self.obstacle_ids.append(obstacle_id)

        self.obstacle_half_extents[obstacle_id] = tuple(
            float(v) for v in half_extents
        )

    def _register_cylinder(
        self,
        position,
        radius,
        height,
        rgba,
    ):
        """
        Register a cylindrical obstacle.

        Used for tree trunks and irrigation poles.
        """

        collision_shape = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=radius,
            height=height,
            physicsClientId=self.client,
        )

        visual_shape = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=radius,
            length=height,
            rgbaColor=list(rgba),
            physicsClientId=self.client,
        )

        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=list(position),
            physicsClientId=self.client,
        )

        self.tall_obstacle_ids.append(obstacle_id)
        self.obstacle_ids.append(obstacle_id)

        # Conservative box approximation for clearance analysis.
        self.obstacle_half_extents[obstacle_id] = (
            float(radius),
            float(radius),
            float(height / 2.0),
        )

    def _register_sphere(
        self,
        position,
        radius,
        rgba,
    ):
        """
        Register a spherical obstacle.

        Used for tree canopies.
        """

        collision_shape = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=radius,
            physicsClientId=self.client,
        )

        visual_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=radius,
            rgbaColor=list(rgba),
            physicsClientId=self.client,
        )

        obstacle_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=list(position),
            physicsClientId=self.client,
        )

        self.tall_obstacle_ids.append(obstacle_id)
        self.obstacle_ids.append(obstacle_id)

        # Conservative cube approximation for clearance analysis.
        self.obstacle_half_extents[obstacle_id] = (
            float(radius),
            float(radius),
            float(radius),
        )

    def _register_tree(self, x, y):
        """
        Create a simple farm tree:

            spherical green canopy
                    O
                    |
                    |
                  trunk

        Both trunk and canopy are collision objects.
        """

        # --------------------------------------------------------------
        # Trunk
        # --------------------------------------------------------------

        self._register_cylinder(
            position=[
                x,
                y,
                2.0,
            ],
            radius=0.35,
            height=4.0,
            rgba=[
                0.35,
                0.18,
                0.05,
                1.0,
            ],
        )

        # --------------------------------------------------------------
        # Canopy
        # --------------------------------------------------------------

        self._register_sphere(
            position=[
                x,
                y,
                4.5,
            ],
            radius=1.5,
            rgba=[
                0.06,
                0.36,
                0.06,
                1.0,
            ],
        )

    def _create_farm_obstacles(self):
        """
        Additional farm infrastructure.

        These objects provide larger visual landmarks and occasional
        obstacles without turning the environment into an obstacle
        maze.
        """

        # --------------------------------------------------------------
        # FARM TREES
        # --------------------------------------------------------------

        tree_positions = [
            (-4.0, -8.0),
            (7.0, 8.0),
            (15.0, -7.0),
            (-11.0, 10.0),
        ]

        for x, y in tree_positions:
            self._register_tree(x, y)

        # --------------------------------------------------------------
        # IRRIGATION / UTILITY POLES
        # --------------------------------------------------------------

        pole_positions = [
            (3.0, -1.0),
            (12.0, 5.0),
            (-5.0, 12.0),
        ]

        for x, y in pole_positions:
            self._register_cylinder(
                position=[
                    x,
                    y,
                    2.5,
                ],
                radius=0.18,
                height=5.0,
                rgba=[
                    0.20,
                    0.20,
                    0.20,
                    1.0,
                ],
            )

        # --------------------------------------------------------------
        # SMALL FARM SHED
        # --------------------------------------------------------------

        self._register_box(
            position=[
                17.0,
                17.0,
                2.0,
            ],
            half_extents=[
                2.0,
                2.0,
                2.0,
            ],
            rgba=[
                0.55,
                0.32,
                0.12,
                1.0,
            ],
        )

        # --------------------------------------------------------------
        # WATER / EQUIPMENT STRUCTURE
        # --------------------------------------------------------------

        self._register_box(
            position=[
                -14.0,
                7.0,
                1.5,
            ],
            half_extents=[
                1.2,
                1.2,
                1.5,
            ],
            rgba=[
                0.35,
                0.45,
                0.50,
                1.0,
            ],
        )

    # ==================================================================
    # OBSTACLE DATA
    # ==================================================================

    def get_obstacle_data(self):
        """
        Return simulator-side obstacle information.

        This is NOT part of the PPO observation.
        """

        obstacles = []

        for obstacle_id in self.obstacle_ids:

            position, orientation = p.getBasePositionAndOrientation(
                obstacle_id,
                physicsClientId=self.client,
            )

            obstacles.append(
                {
                    "id": obstacle_id,
                    "position": tuple(position),
                    "orientation": tuple(orientation),
                    "half_extents": self.obstacle_half_extents.get(
                        obstacle_id
                    ),
                }
            )

        return obstacles

    def get_nearest_obstacle_distance(self, include_crops=False):
        """
        Calculate nearest obstacle clearance.

        This is simulator-side information only.

        PPO does NOT receive this value as an observation.
        """

        drone_position = self.get_drone_position()

        drone_radius = 0.25

        nearest_clearance = float("inf")

        candidate_ids = self.obstacle_ids if include_crops else self.tall_obstacle_ids

        for obstacle_id in candidate_ids:

            obstacle_position, _ = p.getBasePositionAndOrientation(
                obstacle_id,
                physicsClientId=self.client,
            )

            half_extents = self.obstacle_half_extents.get(
                obstacle_id
            )

            if half_extents is None:
                continue

            dx = max(
                abs(
                    drone_position[0]
                    - obstacle_position[0]
                )
                - half_extents[0],
                0.0,
            )

            dy = max(
                abs(
                    drone_position[1]
                    - obstacle_position[1]
                )
                - half_extents[1],
                0.0,
            )

            dz = max(
                abs(
                    drone_position[2]
                    - obstacle_position[2]
                )
                - half_extents[2],
                0.0,
            )

            center_to_box_distance = math.sqrt(
                dx * dx
                + dy * dy
                + dz * dz
            )

            clearance = max(
                0.0,
                center_to_box_distance
                - drone_radius,
            )

            nearest_clearance = min(
                nearest_clearance,
                clearance,
            )

        if nearest_clearance == float("inf"):
            return float("inf")

        return float(nearest_clearance)

    # ==================================================================
    # GOAL
    # ==================================================================

    def _create_goal(self):
        goal_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.35,
            rgbaColor=[
                1.0,
                0.9,
                0.0,
                1.0,
            ],
            physicsClientId=self.client,
        )

        self.goal_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=goal_visual,
            basePosition=self.goal_position,
            physicsClientId=self.client,
        )

    def set_goal_position(self, position):
        self.goal_position = [
            float(position[0]),
            float(position[1]),
            float(position[2]),
        ]

        if self.goal_id is not None:
            p.resetBasePositionAndOrientation(
                self.goal_id,
                self.goal_position,
                [
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ],
                physicsClientId=self.client,
            )

    def get_goal_position(self):
        return tuple(self.goal_position)

    def get_relative_goal_vector(self):
        drone_position = self.get_drone_position()

        return np.array(
            [
                self.goal_position[0]
                - drone_position[0],

                self.goal_position[1]
                - drone_position[1],

                self.goal_position[2]
                - drone_position[2],
            ],
            dtype=np.float32,
        )

    def get_distance_to_goal(self):
        drone_position = self.get_drone_position()

        return math.sqrt(
            (
                drone_position[0]
                - self.goal_position[0]
            ) ** 2
            + (
                drone_position[1]
                - self.goal_position[1]
            ) ** 2
            + (
                drone_position[2]
                - self.goal_position[2]
            ) ** 2
        )

    def is_goal_reached(self, threshold=0.75):
        return self.get_distance_to_goal() <= threshold

    # ==================================================================
    # CAMERA
    # ==================================================================

    def get_camera_image(self):
        """
        RGB camera mounted on the UAV.

        Camera convention is unchanged:
        camera looks along the UAV's local +X direction.
        """

        position, orientation = p.getBasePositionAndOrientation(
            self.drone_id,
            physicsClientId=self.client,
        )

        rotation_matrix = p.getMatrixFromQuaternion(
            orientation
        )

        # Camera looks along local +X.
        forward = [
            rotation_matrix[0],
            rotation_matrix[3],
            rotation_matrix[6],
        ]

        camera_target = [
            position[0] + forward[0],
            position[1] + forward[1],
            position[2] + forward[2],
        ]

        up = [
            rotation_matrix[2],
            rotation_matrix[5],
            rotation_matrix[8],
        ]

        view_matrix = p.computeViewMatrix(
            cameraEyePosition=position,
            cameraTargetPosition=camera_target,
            cameraUpVector=up,
        )

        projection_matrix = p.computeProjectionMatrixFOV(
            fov=90,
            aspect=float(self.image_width)
            / self.image_height,
            nearVal=0.1,
            farVal=50.0,
        )

        image = p.getCameraImage(
            width=self.image_width,
            height=self.image_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client,
        )

        return image[2]

    # ==================================================================
    # DRONE MOVEMENT
    # ==================================================================

    def move_drone(self, dx, dy, dz):
        position, orientation = p.getBasePositionAndOrientation(
            self.drone_id,
            physicsClientId=self.client,
        )

        new_position = [
            position[0] + dx,
            position[1] + dy,
            max(
                0.0,
                position[2] + dz,
            ),
        ]

        p.resetBasePositionAndOrientation(
            self.drone_id,
            new_position,
            orientation,
            physicsClientId=self.client,
        )

    def hold_drone_position(self, position):
        position = [
            float(position[0]),
            float(position[1]),
            float(position[2]),
        ]

        _, orientation = p.getBasePositionAndOrientation(
            self.drone_id,
            physicsClientId=self.client,
        )

        p.resetBasePositionAndOrientation(
            self.drone_id,
            position,
            orientation,
            physicsClientId=self.client,
        )

        p.resetBaseVelocity(
            self.drone_id,
            linearVelocity=[
                0.0,
                0.0,
                0.0,
            ],
            angularVelocity=[
                0.0,
                0.0,
                0.0,
            ],
            physicsClientId=self.client,
        )

    def set_drone_position(self, position):
        """Set drone position and zero out velocity."""
        self.hold_drone_position(position)

    # ==================================================================
    # PHYSICS / POSITION / COLLISION
    # ==================================================================

    def step(self):
        p.stepSimulation(
            physicsClientId=self.client
        )

    def get_drone_position(self):
        position, _ = p.getBasePositionAndOrientation(
            self.drone_id,
            physicsClientId=self.client,
        )

        return position

    def check_collision(self):
        drone_pos = self.get_drone_position()
        if drone_pos[2] <= 0.55:
            return True

        if hasattr(self, "ground_id") and self.ground_id is not None:
            contacts = p.getContactPoints(
                bodyA=self.drone_id,
                bodyB=self.ground_id,
                physicsClientId=self.client,
            )
            if contacts:
                return True

        for obstacle_id in self.obstacle_ids:

            contacts = p.getContactPoints(
                bodyA=self.drone_id,
                bodyB=obstacle_id,
                physicsClientId=self.client,
            )

            if contacts:
                return True

        return False

    # ==================================================================
    # CLOSE
    # ==================================================================

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)