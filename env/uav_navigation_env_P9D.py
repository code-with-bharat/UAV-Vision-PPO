"""
P9D agricultural UAV navigation environment.

FarmPPO2 mission:
- RGB camera observation: 128x128x3
- normalized relative waypoint vector: 3 values
- no obstacle coordinates are provided to PPO
- 15 waypoint lawnmower/boustrophedon mission
- 8 crop-row passes, alternating direction
- target altitude: 3 m
- maximum episode length: 1500 steps
"""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.farm_vision_world import FarmVisionWorld
from env.waypoint_manager import WaypointMission


class UAVNavigationEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        gui=False,
        image_width=128,
        image_height=128,
        seed=42,
        max_steps=1500,
    ):
        super().__init__()

        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.seed_value = int(seed)
        self.max_steps = int(max_steps)

        self.world = FarmVisionWorld(
            gui=gui,
            image_width=self.image_width,
            image_height=self.image_height,
            seed=self.seed_value,
        )

        # --------------------------------------------------------------
        # Agricultural spraying route
        #
        # Start: (-20, -20, 3)
        # Enter first row at (-20, -14, 3)
        #
        # Row directions alternate:
        #   row 1: left  -> right
        #   row 2: right -> left
        #   row 3: left  -> right
        #   ...
        #
        # The drone flies along the crop rows and changes rows at the
        # field edge, matching a standard lawnmower/boustrophedon route.
        # --------------------------------------------------------------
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

        spraying_waypoints = []

        for row_index, y in enumerate(row_y_values):
            if row_index % 2 == 0:
                start_x = -20.0
                end_x = 20.0
            else:
                start_x = 20.0
                end_x = -20.0

            # First point of every row.
            spraying_waypoints.append([start_x, y, 3.0])

            # Full row pass.
            spraying_waypoints.append([end_x, y, 3.0])

        self.waypoint_mission = WaypointMission(
            waypoints=spraying_waypoints,
            reach_threshold=0.75,
            target_altitude=3.0,
            normalize_scale=40.0,
        )

        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.image_height, self.image_width, 3),
                    dtype=np.uint8,
                ),
                "goal": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(3,),
                    dtype=np.float32,
                ),
            }
        )

        self.action_space = spaces.Discrete(7)

        self.step_count = 0
        self.previous_distance = None
        self.previous_action = None
        self.reversal_count = 0
        self.recent_distances = []
        self.consecutive_hover_steps = 0

    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.seed_value = int(seed)

        self.world.reset()
        self.waypoint_mission.reset()
        self._sync_current_waypoint()

        self.step_count = 0
        self.previous_distance = self.world.get_distance_to_goal()
        self.previous_action = None
        self.reversal_count = 0
        self.recent_distances = [self.previous_distance]
        self.consecutive_hover_steps = 0

        observation = self._get_observation()

        info = self._build_info(
            collision=False,
            goal_reached=False,
            waypoint_reached=False,
        )

        return observation, info

    # ------------------------------------------------------------------
    # STEP
    # ------------------------------------------------------------------

    def step(self, action):
        self.step_count += 1
        action = int(action)

        hover_position = None

        if action == 6:
            hover_position = self.world.get_drone_position()

        self._apply_action(action)
        self.world.step()

        if action == 6:
            self.world.hold_drone_position(hover_position)

        distance_for_reward = self.world.get_distance_to_goal()
        collision = self.world.check_collision()

        waypoint_reached = (
            self.waypoint_mission.is_current_waypoint_reached(
                self.world.get_drone_position()
            )
        )

        mission_complete = self.waypoint_mission.update(
            self.world.get_drone_position()
        )

        goal_reached = mission_complete

        if waypoint_reached and not mission_complete:
            self._sync_current_waypoint()

        current_distance = self.world.get_distance_to_goal()

        # --------------------------------------------------------------
        # PPO8/PPO6 locked reward structure
        # --------------------------------------------------------------
        reward = 0.0

        distance_change = (
            self.previous_distance - distance_for_reward
        )
        reward += distance_change * 2.0

        opposite_actions = {
            0: 1,
            1: 0,
            2: 3,
            3: 2,
            4: 5,
            5: 4,
        }

        is_reversal = (
            self.previous_action in opposite_actions
            and opposite_actions[self.previous_action] == action
        )

        if is_reversal:
            self.reversal_count += 1

        self.recent_distances.append(current_distance)

        if len(self.recent_distances) > 8:
            self.recent_distances.pop(0)

        recent_progress = (
            self.recent_distances[0]
            - self.recent_distances[-1]
        )

        if (
            is_reversal
            and self.reversal_count >= 3
            and recent_progress < 0.15
        ):
            reward -= 0.05

        if action == 6:
            self.consecutive_hover_steps += 1
        else:
            self.consecutive_hover_steps = 0

        if (
            action == 6
            and self.consecutive_hover_steps > 5
            and current_distance > 1.5
        ):
            reward -= 0.05

        reward -= 0.01

        self.previous_action = action

        if collision:
            reward -= 10.0

        if goal_reached:
            reward += 100.0

        self.previous_distance = current_distance

        terminated = collision or goal_reached
        truncated = self.step_count >= self.max_steps

        observation = self._get_observation()

        info = self._build_info(
            collision=collision,
            goal_reached=goal_reached,
            waypoint_reached=waypoint_reached,
        )

        return observation, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # WAYPOINT
    # ------------------------------------------------------------------

    def _sync_current_waypoint(self):
        self.world.set_goal_position(
            self.waypoint_mission.current_waypoint
        )

    # ------------------------------------------------------------------
    # ACTIONS
    # ------------------------------------------------------------------

    def _apply_action(self, action):
        movement = 0.30

        if action == 0:
            self.world.move_drone(movement, 0.0, 0.0)
        elif action == 1:
            self.world.move_drone(-movement, 0.0, 0.0)
        elif action == 2:
            self.world.move_drone(0.0, movement, 0.0)
        elif action == 3:
            self.world.move_drone(0.0, -movement, 0.0)
        elif action == 4:
            self.world.move_drone(0.0, 0.0, movement)
        elif action == 5:
            self.world.move_drone(0.0, 0.0, -movement)
        elif action == 6:
            pass
        else:
            raise ValueError(
                f"Invalid action: {action}. Expected 0-6."
            )

    # ------------------------------------------------------------------
    # OBSERVATION
    # ------------------------------------------------------------------

    def _get_observation(self):
        image = np.asarray(
            self.world.get_camera_image(),
            dtype=np.uint8,
        )

        # PyBullet may return a flat RGBA/RGB buffer on Linux/WSL.
        if image.ndim == 1:
            rgba_size = self.image_height * self.image_width * 4
            rgb_size = self.image_height * self.image_width * 3

            if image.size == rgba_size:
                image = image.reshape(
                    self.image_height,
                    self.image_width,
                    4,
                )[:, :, :3]
            elif image.size == rgb_size:
                image = image.reshape(
                    self.image_height,
                    self.image_width,
                    3,
                )
            else:
                raise ValueError(
                    "Unexpected flat camera buffer size: "
                    f"{image.size}. Expected {rgba_size} or {rgb_size}."
                )

        elif image.ndim == 3:
            if image.shape == (
                self.image_height,
                self.image_width,
                4,
            ):
                image = image[:, :, :3]

            elif image.shape != (
                self.image_height,
                self.image_width,
                3,
            ):
                raise ValueError(
                    f"Unexpected camera shape: {image.shape}"
                )
        else:
            raise ValueError(
                f"Unexpected camera dimensions: {image.ndim}"
            )

        image = np.ascontiguousarray(image, dtype=np.uint8)

        if image.shape != (
            self.image_height,
            self.image_width,
            3,
        ):
            raise ValueError(
                f"Final camera shape is {image.shape}, expected "
                f"({self.image_height}, {self.image_width}, 3)"
            )

        relative_goal = self.world.get_relative_goal_vector()
        relative_goal = relative_goal / 40.0
        relative_goal = np.clip(
            relative_goal,
            -1.0,
            1.0,
        ).astype(np.float32)

        return {
            "image": image,
            "goal": relative_goal,
        }

    # ------------------------------------------------------------------
    # INFO
    # ------------------------------------------------------------------

    def _build_info(
        self,
        collision,
        goal_reached,
        waypoint_reached,
    ):
        return {
            "drone_position": self.world.get_drone_position(),
            "goal_position": self.world.get_goal_position(),
            "distance_to_goal": self.world.get_distance_to_goal(),
            "relative_goal": self.world.get_relative_goal_vector(),
            "nearest_obstacle_clearance":
                self.world.get_nearest_obstacle_distance(),
            "collision": collision,
            "goal_reached": goal_reached,
            "waypoint_reached": waypoint_reached,
            "waypoint_number":
                self.waypoint_mission.current_waypoint_number,
            "total_waypoints":
                self.waypoint_mission.total_waypoints,
            "mission_complete":
                self.waypoint_mission.mission_complete,
            "step": self.step_count,
        }

    def close(self):
        self.world.close()
