import math
import random

import numpy as np
import pybullet as p
import pybullet_data


class VisionWorld:
    """
    3D PyBullet world for UAV vision navigation.

    Phase 1:
    - Physics world
    - Ground
    - Obstacles
    - Drone
    - RGB camera
    - Depth camera
    - Segmentation camera

    Phase 2:
    - Goal position
    - Collision checking
    - Distance-to-goal calculation
    - Goal marker
    - Navigation support

    Phase 8:
    - Relative goal information support
    - Obstacle metadata access for evaluation/visualization only

    IMPORTANT:
    Obstacle coordinates are NOT provided to the PPO agent.

    They are only available internally for:
    - collision checking
    - trajectory visualization
    - evaluation
    - debugging
    """

    def __init__(
        self,
        gui=True,
        image_width=128,
        image_height=128,
        number_of_obstacles=8,
        seed=42,
    ):

        self.gui = gui
        self.image_width = image_width
        self.image_height = image_height
        self.number_of_obstacles = number_of_obstacles

        self.random = random.Random(seed)

        if gui:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )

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
        self.goal_id = None
        self.goal_position = None

        # Exact obstacle metadata.
        # Stores the same half-extents used to create
        # the actual PyBullet geometry.
        self.obstacle_half_extents = {}

        self.reset()

    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------

    def reset(self):

        p.resetSimulation(
            physicsClientId=self.client
        )

        p.setAdditionalSearchPath(
            pybullet_data.getDataPath()
        )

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
        self.obstacle_half_extents.clear()

        self.goal_id = None
        self.goal_position = None

        self._create_ground()
        self._create_drone()
        self._create_obstacles()
        self._create_goal()

    # ------------------------------------------------------------------
    # GROUND
    # ------------------------------------------------------------------

    def _create_ground(self):

        ground_shape = p.createCollisionShape(
            p.GEOM_PLANE,
            physicsClientId=self.client,
        )

        self.ground_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=ground_shape,
            physicsClientId=self.client,
        )

    # ------------------------------------------------------------------
    # DRONE
    # ------------------------------------------------------------------

    def _create_drone(self):

        drone_collision = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=0.25,
            physicsClientId=self.client,
        )

        drone_visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.25,
            rgbaColor=[
                0.1,
                0.5,
                1.0,
                1.0,
            ],
            physicsClientId=self.client,
        )

        self.drone_id = p.createMultiBody(
            baseMass=1.0,
            baseCollisionShapeIndex=drone_collision,
            baseVisualShapeIndex=drone_visual,
            basePosition=[
                0,
                0,
                2,
            ],
            physicsClientId=self.client,
        )

    # ------------------------------------------------------------------
    # OBSTACLES
    # ------------------------------------------------------------------

    def _create_obstacles(self):

        # Keep generating obstacles until the requested number
        # has actually been created.
        while len(self.obstacle_ids) < self.number_of_obstacles:

            x = self.random.uniform(
                -8,
                8,
            )

            y = self.random.uniform(
                -8,
                8,
            )

            z = self.random.uniform(
                1.0,
                3.0,
            )

            # Keep obstacles away from the initial drone position.
            if math.sqrt(
                x * x + y * y
            ) < 3.0:
                continue

            size_x = self.random.uniform(
                0.5,
                1.5,
            )

            size_y = self.random.uniform(
                0.5,
                1.5,
            )

            size_z = z

            half_extents = (
                size_x,
                size_y,
                size_z,
            )

            collision_shape = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[
                    size_x,
                    size_y,
                    size_z,
                ],
                physicsClientId=self.client,
            )

            visual_shape = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[
                    size_x,
                    size_y,
                    size_z,
                ],
                rgbaColor=[
                    self.random.uniform(
                        0.2,
                        0.9,
                    ),
                    self.random.uniform(
                        0.2,
                        0.9,
                    ),
                    self.random.uniform(
                        0.2,
                        0.9,
                    ),
                    1.0,
                ],
                physicsClientId=self.client,
            )

            obstacle_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=collision_shape,
                baseVisualShapeIndex=visual_shape,
                basePosition=[
                    x,
                    y,
                    size_z,
                ],
                physicsClientId=self.client,
            )

            self.obstacle_ids.append(
                obstacle_id
            )

            # Store the exact dimensions used by PyBullet.
            self.obstacle_half_extents[
                obstacle_id
            ] = (
                float(size_x),
                float(size_y),
                float(size_z),
            )

    # ------------------------------------------------------------------
    # OBSTACLE INFORMATION
    # ------------------------------------------------------------------

    def get_obstacle_data(self):
        """
        Return obstacle positions and exact dimensions.

        IMPORTANT:
        This method is NOT used to construct the PPO observation.

        It exists only for:
        - trajectory visualization
        - evaluation
        - debugging
        - collision analysis
        """

        obstacles = []

        for obstacle_id in self.obstacle_ids:

            position, orientation = (
                p.getBasePositionAndOrientation(
                    obstacle_id,
                    physicsClientId=self.client,
                )
            )

            # Use the exact half-extents that were used
            # when creating the obstacle.
            half_extents = (
                self.obstacle_half_extents.get(
                    obstacle_id
                )
            )

            obstacles.append(
                {
                    "id": obstacle_id,
                    "position": tuple(position),
                    "orientation": tuple(orientation),
                    "half_extents": half_extents,
                }
            )

        return obstacles

    def get_nearest_obstacle_distance(self):
        """
        Return the nearest obstacle clearance from the drone surface.

        IMPORTANT:
        This value is INTERNAL simulator information.
        It is NOT included in the PPO observation.

        The calculation uses the exact obstacle box geometry and the
        drone sphere radius, so a value near 0 means the drone is at
        or very close to contact with an obstacle.
        """

        drone_position = self.get_drone_position()
        drone_radius = 0.25

        nearest_clearance = float("inf")

        for obstacle_id in self.obstacle_ids:

            obstacle_position, _ = (
                p.getBasePositionAndOrientation(
                    obstacle_id,
                    physicsClientId=self.client,
                )
            )

            half_extents = self.obstacle_half_extents.get(
                obstacle_id
            )

            if half_extents is None:
                continue

            dx = max(
                abs(drone_position[0] - obstacle_position[0])
                - half_extents[0],
                0.0,
            )

            dy = max(
                abs(drone_position[1] - obstacle_position[1])
                - half_extents[1],
                0.0,
            )

            dz = max(
                abs(drone_position[2] - obstacle_position[2])
                - half_extents[2],
                0.0,
            )

            center_to_box_distance = math.sqrt(
                dx * dx + dy * dy + dz * dz
            )

            clearance = max(
                0.0,
                center_to_box_distance - drone_radius,
            )

            nearest_clearance = min(
                nearest_clearance,
                clearance,
            )

        if nearest_clearance == float("inf"):
            return float("inf")

        return float(nearest_clearance)

    # ------------------------------------------------------------------
    # GOAL
    # ------------------------------------------------------------------

    def _create_goal(self):

        drone_position = (
            self.get_drone_position()
        )

        while True:

            x = self.random.uniform(
                -8,
                8,
            )

            y = self.random.uniform(
                -8,
                8,
            )

            z = self.random.uniform(
                1.5,
                3.0,
            )

            distance_from_drone = math.sqrt(
                (x - drone_position[0]) ** 2
                + (y - drone_position[1]) ** 2
                + (z - drone_position[2]) ** 2
            )

            if distance_from_drone < 6.0:
                continue

            # Keep goal away from obstacles.
            valid = True

            for obstacle_id in self.obstacle_ids:

                obstacle_position, _ = (
                    p.getBasePositionAndOrientation(
                        obstacle_id,
                        physicsClientId=self.client,
                    )
                )

                obstacle_distance = math.sqrt(
                    (x - obstacle_position[0]) ** 2
                    + (y - obstacle_position[1]) ** 2
                    + (z - obstacle_position[2]) ** 2
                )

                if obstacle_distance < 2.0:
                    valid = False
                    break

            if valid:
                break

        self.goal_position = [
            x,
            y,
            z,
        ]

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

    # ------------------------------------------------------------------
    # CAMERA
    # ------------------------------------------------------------------

    def get_camera_image(self):

        position, orientation = (
            p.getBasePositionAndOrientation(
                self.drone_id,
                physicsClientId=self.client,
            )
        )

        rotation_matrix = (
            p.getMatrixFromQuaternion(
                orientation
            )
        )

        # Camera looks along local +X direction.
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

        projection_matrix = (
            p.computeProjectionMatrixFOV(
                fov=90,
                aspect=(
                    float(self.image_width)
                    / self.image_height
                ),
                nearVal=0.1,
                farVal=30.0,
            )
        )

        image = p.getCameraImage(
            width=self.image_width,
            height=self.image_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
            physicsClientId=self.client,
        )

        rgb = image[2]

        return rgb

    # ------------------------------------------------------------------
    # DRONE MOVEMENT
    # ------------------------------------------------------------------

    def move_drone(
        self,
        dx,
        dy,
        dz,
    ):

        position, orientation = (
            p.getBasePositionAndOrientation(
                self.drone_id,
                physicsClientId=self.client,
            )
        )

        new_position = [
            position[0] + dx,
            position[1] + dy,
            max(
                0.5,
                position[2] + dz,
            ),
        ]

        p.resetBasePositionAndOrientation(
            self.drone_id,
            new_position,
            orientation,
            physicsClientId=self.client,
        )

    # ------------------------------------------------------------------
    # HOLD DRONE POSITION
    # ------------------------------------------------------------------

    def hold_drone_position(
        self,
        position,
    ):
        """
        Hold the drone at the supplied position.

        This is used by the Hover / Stay action.

        PyBullet gravity is enabled in this environment, so simply
        issuing dx=dy=dz=0 does not completely prevent vertical
        drift during p.stepSimulation().

        This method restores the desired position and clears the
        accumulated linear/angular velocity so the drone remains
        stationary.
        """

        position = [
            float(position[0]),
            float(position[1]),
            float(position[2]),
        ]

        _, orientation = (
            p.getBasePositionAndOrientation(
                self.drone_id,
                physicsClientId=self.client,
            )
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

    # ------------------------------------------------------------------
    # PHYSICS
    # ------------------------------------------------------------------

    def step(self):

        p.stepSimulation(
            physicsClientId=self.client
        )

    # ------------------------------------------------------------------
    # POSITION
    # ------------------------------------------------------------------

    def get_drone_position(self):

        position, _ = (
            p.getBasePositionAndOrientation(
                self.drone_id,
                physicsClientId=self.client,
            )
        )

        return position

    # ------------------------------------------------------------------
    # GOAL INFORMATION
    # ------------------------------------------------------------------

    def get_goal_position(self):

        return tuple(
            self.goal_position
        )

    def get_relative_goal_vector(self):

        drone_position = (
            self.get_drone_position()
        )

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

        drone_position = (
            self.get_drone_position()
        )

        return math.sqrt(
            (drone_position[0]
             - self.goal_position[0]) ** 2

            + (drone_position[1]
               - self.goal_position[1]) ** 2

            + (drone_position[2]
               - self.goal_position[2]) ** 2
        )

    def is_goal_reached(
        self,
        threshold=0.75,
    ):

        return (
            self.get_distance_to_goal()
            <= threshold
        )

    # ------------------------------------------------------------------
    # COLLISION
    # ------------------------------------------------------------------

    def check_collision(self):

        for obstacle_id in self.obstacle_ids:

            contacts = p.getContactPoints(
                bodyA=self.drone_id,
                bodyB=obstacle_id,
                physicsClientId=self.client,
            )

            if len(contacts) > 0:
                return True

        return False

    # ------------------------------------------------------------------
    # CLOSE
    # ------------------------------------------------------------------

    def close(self):

        if p.isConnected(self.client):

            p.disconnect(
                self.client
            )