import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.farm_vision_world import FarmVisionWorld
from env.waypoint_manager import WaypointMission


class UAVNavigationEnv(gym.Env):
    """
    PPO9 agricultural UAV navigation environment.

    Observation:
        image = 128x128 RGB image
        goal  = normalized relative goal [dx, dy, dz]

    The policy does NOT receive obstacle coordinates.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        gui=False,
        image_width=128,
        image_height=128,
        seed=42,
        max_steps=1000,
    ):
        super().__init__()

        self.image_width = image_width
        self.image_height = image_height
        self.seed_value = seed
        self.max_steps = max_steps

        self.world = FarmVisionWorld(
            gui=gui,
            image_width=image_width,
            image_height=image_height,
            seed=seed,
        )

        # Agricultural spraying mission at approximately 3 m altitude.
        # The first version deliberately uses a small number of waypoints.
        self.waypoint_mission = WaypointMission(
            waypoints=[
                [-10.0, -20.0, 3.0],
                [10.0, -20.0, 3.0],
                [20.0, -5.0, 3.0],
                [20.0, 10.0, 3.0],
                [5.0, 20.0, 3.0],
                [-10.0, 20.0, 3.0],
            ],
            reach_threshold=0.75,
            target_altitude=3.0,
            normalize_scale=40.0,
        )

        # --------------------------------------------------------------
        # OBSERVATION SPACE
        # --------------------------------------------------------------

        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(
                    low=0,
                    high=255,
                    shape=(
                        image_height,
                        image_width,
                        3,
                    ),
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

        # --------------------------------------------------------------
        # ACTION SPACE
        # --------------------------------------------------------------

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

        self.world.reset()
        self.waypoint_mission.reset()

        self._sync_current_waypoint()

        self.step_count = 0

        self.previous_distance = (
            self.world.get_distance_to_goal()
        )

        self.previous_action = None
        self.reversal_count = 0

        self.recent_distances = [
            self.previous_distance
        ]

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

            hover_position = (
                self.world.get_drone_position()
            )

        self._apply_action(action)

        self.world.step()

        if action == 6:

            self.world.hold_drone_position(
                hover_position
            )

        distance_for_reward = (
            self.world.get_distance_to_goal()
        )

        collision = (
            self.world.check_collision()
        )

        waypoint_reached = (
            self.waypoint_mission
            .is_current_waypoint_reached(
                self.world.get_drone_position()
            )
        )

        mission_complete = (
            self.waypoint_mission.update(
                self.world.get_drone_position()
            )
        )

        goal_reached = mission_complete

        if waypoint_reached and not mission_complete:

            self._sync_current_waypoint()

        current_distance = (
            self.world.get_distance_to_goal()
        )

        # --------------------------------------------------------------
        # PPO8-LOCKED REWARD
        # --------------------------------------------------------------

        reward = 0.0

        distance_change = (
            self.previous_distance
            - distance_for_reward
        )

        reward += distance_change * 2.0

        # --------------------------------------------------------------
        # ANTI-OSCILLATION
        # --------------------------------------------------------------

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
            and opposite_actions[
                self.previous_action
            ] == action
        )

        if is_reversal:

            self.reversal_count += 1

        self.recent_distances.append(
            current_distance
        )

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

        # --------------------------------------------------------------
        # CONTROLLED HOVER PENALTY
        # --------------------------------------------------------------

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

        # --------------------------------------------------------------
        # TIME PENALTY
        # --------------------------------------------------------------

        reward -= 0.01

        self.previous_action = action

        # --------------------------------------------------------------
        # TERMINAL REWARDS
        # --------------------------------------------------------------

        if collision:

            reward -= 10.0

        if goal_reached:

            reward += 100.0

        self.previous_distance = current_distance

        terminated = (
            collision
            or goal_reached
        )

        truncated = (
            self.step_count >= self.max_steps
        )

        observation = self._get_observation()

        info = self._build_info(
            collision=collision,
            goal_reached=goal_reached,
            waypoint_reached=waypoint_reached,
        )

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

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

            # Forward
            self.world.move_drone(
                movement,
                0.0,
                0.0,
            )

        elif action == 1:

            # Backward
            self.world.move_drone(
                -movement,
                0.0,
                0.0,
            )

        elif action == 2:

            # Left
            self.world.move_drone(
                0.0,
                movement,
                0.0,
            )

        elif action == 3:

            # Right
            self.world.move_drone(
                0.0,
                -movement,
                0.0,
            )

        elif action == 4:

            # Up
            self.world.move_drone(
                0.0,
                0.0,
                movement,
            )

        elif action == 5:

            # Down
            self.world.move_drone(
                0.0,
                0.0,
                -movement,
            )

        elif action == 6:

            # Hover / Stay
            pass

        else:

            raise ValueError(
                f"Invalid action: {action}. "
                f"Expected 0-6."
            )

    # ------------------------------------------------------------------
    # OBSERVATION
    # ------------------------------------------------------------------

    def _get_observation(self):

        # --------------------------------------------------------------
        # RGB CAMERA
        # --------------------------------------------------------------

        image = (
            self.world.get_camera_image()
        )

        image = np.asarray(
            image,
            dtype=np.uint8,
        )

        expected_rgba_size = (
            self.image_height
            * self.image_width
            * 4
        )

        expected_rgb_size = (
            self.image_height
            * self.image_width
            * 3
        )

        # --------------------------------------------------------------
        # CASE 1:
        # Flat PyBullet RGBA buffer
        #
        # Example:
        # 128 x 128 x 4 = 65536
        # --------------------------------------------------------------

        if image.ndim == 1:

            if image.size == expected_rgba_size:

                image = image.reshape(
                    self.image_height,
                    self.image_width,
                    4,
                )

                # Remove alpha channel.
                image = image[:, :, :3]

            elif image.size == expected_rgb_size:

                image = image.reshape(
                    self.image_height,
                    self.image_width,
                    3,
                )

            else:

                raise ValueError(
                    "Unexpected camera buffer size: "
                    f"{image.size}. "
                    f"Expected "
                    f"{expected_rgba_size} "
                    f"(RGBA) or "
                    f"{expected_rgb_size} "
                    f"(RGB)."
                )

        # --------------------------------------------------------------
        # CASE 2:
        # Already-shaped RGBA image
        # --------------------------------------------------------------

        elif image.ndim == 3:

            if image.shape == (
                self.image_height,
                self.image_width,
                4,
            ):

                image = image[:, :, :3]

            # ----------------------------------------------------------
            # CASE 3:
            # Already-shaped RGB image
            # ----------------------------------------------------------

            elif image.shape == (
                self.image_height,
                self.image_width,
                3,
            ):

                pass

            else:

                raise ValueError(
                    "Unexpected camera image shape: "
                    f"{image.shape}. "
                    f"Expected "
                    f"({self.image_height}, "
                    f"{self.image_width}, 3) "
                    f"or "
                    f"({self.image_height}, "
                    f"{self.image_width}, 4)."
                )

        # --------------------------------------------------------------
        # INVALID IMAGE DIMENSION
        # --------------------------------------------------------------

        else:

            raise ValueError(
                "Unexpected camera image dimensions: "
                f"{image.ndim}. "
                f"Expected 1-D or 3-D image data."
            )

        # --------------------------------------------------------------
        # FINAL IMAGE VALIDATION
        # --------------------------------------------------------------

        if image.shape != (
            self.image_height,
            self.image_width,
            3,
        ):

            raise ValueError(
                "Final PPO image has incorrect shape: "
                f"{image.shape}. "
                f"Expected "
                f"({self.image_height}, "
                f"{self.image_width}, 3)."
            )

        image = image.astype(
            np.uint8,
            copy=False,
        )

        # --------------------------------------------------------------
        # RELATIVE GOAL
        # --------------------------------------------------------------

        relative_goal = (
            self.world.get_relative_goal_vector()
        )

        relative_goal = (
            relative_goal / 40.0
        )

        relative_goal = np.clip(
            relative_goal,
            -1.0,
            1.0,
        ).astype(
            np.float32
        )

        # --------------------------------------------------------------
        # FINAL PPO OBSERVATION
        # --------------------------------------------------------------

        observation = {
            "image": image,
            "goal": relative_goal,
        }

        return observation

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
            "drone_position":
                self.world.get_drone_position(),

            "goal_position":
                self.world.get_goal_position(),

            "distance_to_goal":
                self.world.get_distance_to_goal(),

            "relative_goal":
                self.world.get_relative_goal_vector(),

            "nearest_obstacle_clearance":
                self.world.get_nearest_obstacle_distance(),

            "collision":
                collision,

            "goal_reached":
                goal_reached,

            "waypoint_reached":
                waypoint_reached,

            "waypoint_number":
                self.waypoint_mission.current_waypoint_number,

            "mission_complete":
                self.waypoint_mission.mission_complete,

            "step":
                self.step_count,
        }

    # ------------------------------------------------------------------
    # CLOSE
    # ------------------------------------------------------------------

    def close(self):

        self.world.close()