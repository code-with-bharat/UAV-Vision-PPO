import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.vision_world import VisionWorld
from env.waypoint_manager import WaypointMission


class UAVNavigationEnv(gym.Env):
    """
    Gymnasium environment for image-based UAV navigation.

    PHASE 5 OBSERVATION:

        {
            "image": RGB camera image,
            "goal": relative goal vector
        }

    Image:
        128 x 128 RGB camera image.

    Goal:
        Relative position of the goal from the drone.

        [dx, dy, dz]

        This tells PPO where the goal is.

    IMPORTANT:

        Obstacle coordinates are NOT included
        in the observation.

        PPO must learn obstacle avoidance from
        the RGB camera image.

    ACTION SPACE:

        0 = forward
        1 = backward
        2 = left
        3 = right
        4 = up
        5 = down
        6 = hover / stay
    """

    metadata = {
        "render_modes": ["human"]
    }

    def __init__(
        self,
        gui=False,
        image_width=128,
        image_height=128,
        number_of_obstacles=8,
        seed=42,
        max_steps=500,
    ):

        super().__init__()

        self.image_width = image_width
        self.image_height = image_height

        self.number_of_obstacles = number_of_obstacles

        self.max_steps = max_steps
        self.seed_value = seed

        self.world = VisionWorld(
            gui=gui,
            image_width=image_width,
            image_height=image_height,
            number_of_obstacles=number_of_obstacles,
            seed=seed,
        )

        # --------------------------------------------------------------
        # PHASE 9A WAYPOINT MISSION
        # --------------------------------------------------------------
        # Temporary square mission for integration testing. The outdoor
        # agricultural waypoints will be generated in Phase 9C.
        # PPO still receives only RGB + normalized relative goal.
        self.waypoint_mission = WaypointMission(
            waypoints=[
                [6.0, 0.0, 2.0],
                [6.0, 6.0, 2.0],
                [0.0, 6.0, 2.0],
                [0.0, 0.0, 2.0],
            ],
            reach_threshold=0.75,
            target_altitude=2.0,
            normalize_scale=16.0,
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
        #
        # 0 = Forward
        # 1 = Backward
        # 2 = Left
        # 3 = Right
        # 4 = Up
        # 5 = Down
        # 6 = Hover / Stay
        # --------------------------------------------------------------

        self.action_space = spaces.Discrete(7)

        self.step_count = 0

        self.previous_distance = None

        # --------------------------------------------------------------
        # PPO9A BEHAVIOR TRACKING
        # --------------------------------------------------------------
        #
        # These variables are used only for reward shaping.
        # They are NOT part of the PPO observation.
        #
        # The goal is to discourage repeated ineffective oscillation
        # and prolonged hovering far from the goal, while preserving
        # useful direction changes during obstacle avoidance.
        # --------------------------------------------------------------

        self.previous_action = None
        self.reversal_count = 0
        self.recent_distances = []
        self.consecutive_hover_steps = 0


    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ):

        super().reset(seed=seed)

        self.world.reset()

        self.waypoint_mission.reset()
        self._sync_current_waypoint()

        self.step_count = 0

        self.previous_distance = (
            self.world.get_distance_to_goal()
        )

        # Reset PPO9A reward-shaping state.
        self.previous_action = None
        self.reversal_count = 0
        self.recent_distances = [
            self.previous_distance
        ]
        self.consecutive_hover_steps = 0

        observation = (
            self._get_observation()
        )

        info = {
            "drone_position":
                self.world.get_drone_position(),

            "goal_position":
                self.world.get_goal_position(),

            "distance_to_goal":
                self.previous_distance,

            "relative_goal":
                self.world.get_relative_goal_vector(),

            "nearest_obstacle_clearance":
                self.world.get_nearest_obstacle_distance(),

            "collision":
                False,

            "goal_reached":
                False,

            "waypoint_reached":
                False,

            "waypoint_number":
                self.waypoint_mission.current_waypoint_number,

            "mission_complete":
                self.waypoint_mission.mission_complete,

            "step":
                0,
        }

        return observation, info

    # ------------------------------------------------------------------
    # STEP
    # ------------------------------------------------------------------

    def step(self, action):

        self.step_count += 1

        action = int(action)

        # --------------------------------------------------------------
        # HOVER POSITION
        # --------------------------------------------------------------
        #
        # Save the position BEFORE the physics step.
        #
        # Gravity is enabled in VisionWorld, so if action 6 is selected,
        # PyBullet can otherwise move the drone slightly downward.
        #
        # After the physics step we restore this exact position.
        # --------------------------------------------------------------

        hover_position = None

        if action == 6:

            hover_position = (
                self.world.get_drone_position()
            )

        # --------------------------------------------------------------
        # APPLY ACTION
        # --------------------------------------------------------------

        self._apply_action(action)

        # --------------------------------------------------------------
        # PHYSICS
        # --------------------------------------------------------------

        self.world.step()

        # --------------------------------------------------------------
        # HOLD POSITION FOR HOVER
        # --------------------------------------------------------------

        if action == 6:

            self.world.hold_drone_position(
                hover_position
            )

        # --------------------------------------------------------------
        # CURRENT STATE
        # --------------------------------------------------------------

        current_distance = (
            self.world.get_distance_to_goal()
        )

        collision = (
            self.world.check_collision()
        )

        waypoint_reached = (
            self.waypoint_mission.is_current_waypoint_reached(
                self.world.get_drone_position()
            )
        )

        # Keep the distance to the waypoint that was active during this
        # action for reward calculation. When an intermediate waypoint is
        # reached, the active goal changes immediately after this reward.
        distance_for_reward = current_distance

        # A waypoint is a navigation milestone. Only the final waypoint
        # ends the episode. Intermediate waypoints switch the active goal.
        mission_complete = self.waypoint_mission.update(
            self.world.get_drone_position()
        )

        goal_reached = mission_complete

        if waypoint_reached and not mission_complete:
            self._sync_current_waypoint()
            current_distance = self.world.get_distance_to_goal()

        # --------------------------------------------------------------
        # REWARD
        # --------------------------------------------------------------

        reward = 0.0

        # Reward progress toward goal.

        distance_change = (
            self.previous_distance
            - distance_for_reward
        )

        reward += (
            distance_change * 2.0
        )

        # --------------------------------------------------------------
        # PPO9A TARGETED ANTI-OSCILLATION REWARD
        # --------------------------------------------------------------
        #
        # Do NOT penalize every direction change.
        #
        # Useful obstacle avoidance can require changing direction.
        # Instead, penalize repeated opposite-direction switching only
        # when the UAV is making very little net goal progress.
        # --------------------------------------------------------------

        opposite_actions = {
            0: 1,   # forward <-> backward
            1: 0,
            2: 3,   # left <-> right
            3: 2,
            4: 5,   # up <-> down
            5: 4,
        }

        is_reversal = (
            self.previous_action in opposite_actions
            and opposite_actions[self.previous_action] == action
        )

        if is_reversal:
            self.reversal_count += 1

        # Keep a short history of goal distances.
        self.recent_distances.append(
            current_distance
        )

        if len(self.recent_distances) > 8:
            self.recent_distances.pop(0)

        # Meaningful progress over the recent window.
        recent_progress = (
            self.recent_distances[0]
            - self.recent_distances[-1]
        )

        # Repeated reversals + little/no net progress means the
        # policy is oscillating without accomplishing navigation.
        if (
            is_reversal
            and self.reversal_count >= 3
            and recent_progress < 0.15
        ):
            reward -= 0.05

        # --------------------------------------------------------------
        # TARGETED STUCK/HOVER PENALTY
        # --------------------------------------------------------------
        #
        # Hover is useful near the goal and for controlled stopping.
        # Therefore, only penalize prolonged hovering when the UAV is
        # still clearly away from the goal.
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

        # Small time penalty.

        reward -= 0.01

        # Remember action for the next step.
        self.previous_action = action

        # Collision penalty.

        if collision:

            reward -= 10.0

        # Goal reward.

        if goal_reached:

            reward += 100.0

        self.previous_distance = (
            current_distance
        )

        # --------------------------------------------------------------
        # TERMINATION
        # --------------------------------------------------------------

        terminated = (
            collision
            or goal_reached
        )

        truncated = (
            self.step_count
            >= self.max_steps
        )

        # --------------------------------------------------------------
        # NEW OBSERVATION
        # --------------------------------------------------------------

        observation = (
            self._get_observation()
        )

        info = {
            "drone_position":
                self.world.get_drone_position(),

            "goal_position":
                self.world.get_goal_position(),

            "distance_to_goal":
                current_distance,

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

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )

    # ------------------------------------------------------------------
    # WAYPOINT SYNCHRONIZATION
    # ------------------------------------------------------------------

    def _sync_current_waypoint(self):
        """Make the active waypoint the environment's current navigation goal."""
        self.world.goal_position = self.waypoint_mission.current_waypoint.tolist()

        # Move the visual goal marker when it exists. This is visualization
        # only and is never included in the PPO observation.
        if self.world.goal_id is not None:
            import pybullet as p
            p.resetBasePositionAndOrientation(
                self.world.goal_id,
                self.world.goal_position,
                [0.0, 0.0, 0.0, 1.0],
                physicsClientId=self.world.client,
            )

    # ------------------------------------------------------------------
    # ACTION APPLICATION
    # ------------------------------------------------------------------

    def _apply_action(self, action):

        movement = 0.30

        action = int(action)

        # --------------------------------------------------------------
        # ACTION 0: FORWARD
        # --------------------------------------------------------------

        if action == 0:

            self.world.move_drone(
                dx=movement,
                dy=0.0,
                dz=0.0,
            )

        # --------------------------------------------------------------
        # ACTION 1: BACKWARD
        # --------------------------------------------------------------

        elif action == 1:

            self.world.move_drone(
                dx=-movement,
                dy=0.0,
                dz=0.0,
            )

        # --------------------------------------------------------------
        # ACTION 2: LEFT
        # --------------------------------------------------------------

        elif action == 2:

            self.world.move_drone(
                dx=0.0,
                dy=movement,
                dz=0.0,
            )

        # --------------------------------------------------------------
        # ACTION 3: RIGHT
        # --------------------------------------------------------------

        elif action == 3:

            self.world.move_drone(
                dx=0.0,
                dy=-movement,
                dz=0.0,
            )

        # --------------------------------------------------------------
        # ACTION 4: UP
        # --------------------------------------------------------------

        elif action == 4:

            self.world.move_drone(
                dx=0.0,
                dy=0.0,
                dz=movement,
            )

        # --------------------------------------------------------------
        # ACTION 5: DOWN
        # --------------------------------------------------------------

        elif action == 5:

            self.world.move_drone(
                dx=0.0,
                dy=0.0,
                dz=-movement,
            )

        # --------------------------------------------------------------
        # ACTION 6: HOVER / STAY
        # --------------------------------------------------------------
        #
        # No commanded movement.
        #
        # The actual position hold is handled in step() after
        # the PyBullet physics step.
        # --------------------------------------------------------------

        elif action == 6:

            pass

        else:

            raise ValueError(
                f"Invalid action: {action}. "
                f"Expected an integer from 0 to 6."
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

        image = np.asarray(image)

        if image.shape[-1] == 4:

            image = image[:, :, :3]

        image = image.astype(
            np.uint8
        )

        # --------------------------------------------------------------
        # RELATIVE GOAL
        # --------------------------------------------------------------

        relative_goal = (
            self.world.get_relative_goal_vector()
        )

        # Normalize relative goal.

        relative_goal = (
            relative_goal / 16.0
        )

        relative_goal = np.clip(
            relative_goal,
            -1.0,
            1.0,
        )

        relative_goal = (
            relative_goal.astype(
                np.float32
            )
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
    # CLOSE
    # ------------------------------------------------------------------

    def close(self):

        self.world.close()