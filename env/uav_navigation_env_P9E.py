"""
P9E agricultural UAV navigation environment.

FarmPPO3 improvements:
- RGB camera observation: 128x128x3 uint8
- Normalized relative waypoint vector: 3 float values
- Obstacle coordinates are NOT provided to PPO
- Sequential lawnmower/boustrophedon waypoint mission (up to 16 waypoints across 8 rows)
- Intermediate waypoint completion reward (+15.0) to resolve sparse-reward bottleneck
- Mission completion bonus (+100.0) when all waypoints are completed
- Reset of anti-oscillation sliding window and reversal count upon waypoint transition
  (fixes severe bug where jumping from 0.75m to 40m distance falsely triggered penalties)
- PPO6-style bounded obstacle-clearance shaping (internal simulator check, clearance < 1.2m)
- Controlled hover penalty without the >1.5m loophole
- Increased episode step limit (max_steps=1800) to allow realistic turning and avoidance margins
- Headless execution support (gui=False)
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.farm_vision_world import FarmVisionWorld
from env.waypoint_manager import WaypointMission


class UAVNavigationEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        gui: bool = False,
        image_width: int = 128,
        image_height: int = 128,
        seed: int = 42,
        max_steps: int = 1800,
        num_waypoints: int = 16,
        start_waypoint: int | str | None = None,
        mixed_curriculum: bool = False,
        p_full: float = 0.40,
        p_mid: float = 0.30,
        p_late: float = 0.30,
        curriculum_seed: int | None = None,
    ):
        super().__init__()

        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.seed_value = int(seed)
        self.max_steps = int(max_steps)
        self.num_waypoints = int(num_waypoints)
        self.start_waypoint = start_waypoint
        self.mixed_curriculum = bool(mixed_curriculum)

        # Validate and normalize curriculum probabilities
        for name, val in [("p_full", p_full), ("p_mid", p_mid), ("p_late", p_late)]:
            try:
                f_val = float(val)
            except (TypeError, ValueError):
                raise ValueError(f"Curriculum probability '{name}' must be a valid real number, got: {val}")
            if not np.isfinite(f_val):
                raise ValueError(f"Curriculum probability '{name}' must be finite (got {f_val}).")
            if f_val < 0.0:
                raise ValueError(f"Curriculum probability '{name}' cannot be negative (got {f_val}).")

        p_sum = float(p_full) + float(p_mid) + float(p_late)
        if p_sum <= 0.0:
            raise ValueError(f"Curriculum probabilities (p_full, p_mid, p_late) must sum to > 0, got total {p_sum}.")

        self.p_full = float(p_full) / p_sum
        self.p_mid = float(p_mid) / p_sum
        self.p_late = float(p_late) / p_sum

        c_seed = curriculum_seed if curriculum_seed is not None else (self.seed_value + 12345)
        self.curriculum_rng = np.random.RandomState(c_seed)
        self.last_start_category = "default_full_mission"
        self.last_start_waypoint = 1

        self.world = FarmVisionWorld(
            gui=gui,
            image_width=self.image_width,
            image_height=self.image_height,
            seed=self.seed_value,
        )

        # --------------------------------------------------------------
        # Agricultural spraying route (16 waypoints across 8 crop rows)
        #
        # Start: (-20, -20, 3)
        # Row 1: (-20, -14, 3) -> (20, -14, 3)
        # Row 2: (20, -10, 3)  -> (-20, -10, 3)
        # Row 3: (-20, -6, 3)  -> (20, -6, 3)
        # Row 4: (20, -2, 3)   -> (-20, -2, 3)
        # Row 5: (-20, 2, 3)   -> (20, 2, 3)
        # Row 6: (20, 6, 3)    -> (-20, 6, 3)
        # Row 7: (-20, 10, 3)  -> (20, 10, 3)
        # Row 8: (20, 14, 3)   -> (-20, 14, 3)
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

            # Start of row pass
            spraying_waypoints.append([start_x, y, 3.0])
            # End of row pass
            spraying_waypoints.append([end_x, y, 3.0])

        if self.num_waypoints < len(spraying_waypoints):
            spraying_waypoints = spraying_waypoints[: self.num_waypoints]

        self.spraying_waypoints = spraying_waypoints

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
        self.segment_start = np.array([-20.0, -20.0, 3.0], dtype=np.float32)

    # ------------------------------------------------------------------
    # RESET
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.seed_value = int(seed)

        self.world.reset()

        # Check for configurable diagnostic starting waypoint or mixed curriculum
        start_wp = None
        start_category = "default_full_mission"

        if options and "start_waypoint" in options:
            start_wp = options["start_waypoint"]
            start_category = "explicit_options"
        elif self.mixed_curriculum:
            category = self.curriculum_rng.choice(
                ["full", "mid", "late"],
                p=[self.p_full, self.p_mid, self.p_late],
            )
            if category == "full":
                start_wp = 1
            elif category == "mid":
                start_wp = int(self.curriculum_rng.choice([7, 9]))
            else:  # "late"
                start_wp = int(self.curriculum_rng.choice([11, 12]))
            start_category = category
        elif self.start_waypoint is not None:
            start_wp = self.start_waypoint
            start_category = "fixed_start"

        self.last_start_category = start_category
        self.last_start_waypoint = start_wp if start_wp is not None else 1

        # Parse start_wp: None or 1 or "WP1" is the default full-mission start
        spawn_pos = [-20.0, -20.0, 3.0]
        target_idx = 0
        seg_start = [-20.0, -20.0, 3.0]

        if start_wp is not None:
            if isinstance(start_wp, str):
                s = start_wp.strip().upper()
                if s.startswith("WP"):
                    s = s[2:]
                k = int(s)
            else:
                k = int(start_wp)

            if k < 1 or k > len(self.spraying_waypoints):
                raise ValueError(
                    f"start_waypoint {start_wp} invalid. Expected 1 to {len(self.spraying_waypoints)}."
                )

            if k > 1:
                # Spawn at Waypoint k (0-indexed: k - 1)
                spawn_pos = list(self.spraying_waypoints[k - 1])
                # Target is Waypoint k + 1 (0-indexed: min(k, len - 1))
                target_idx = min(k, len(self.spraying_waypoints) - 1)
                seg_start = list(self.spraying_waypoints[k - 1])
                self.world.set_drone_position(spawn_pos)

        self.waypoint_mission.reset(start_index=target_idx)
        self._sync_current_waypoint()

        self.step_count = 0
        self.previous_distance = self.world.get_distance_to_goal()
        self.previous_action = None
        self.reversal_count = 0
        self.recent_distances = [self.previous_distance]
        self.consecutive_hover_steps = 0
        self.segment_start = np.array(seg_start, dtype=np.float32)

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

        # Distance to the target waypoint BEFORE updating waypoint mission
        distance_for_reward = self.world.get_distance_to_goal()
        collision = self.world.check_collision()

        drone_pos = np.asarray(self.world.get_drone_position(), dtype=np.float32)

        waypoint_reached = self.waypoint_mission.is_current_waypoint_reached(
            drone_pos
        )

        reached_wp = None
        if waypoint_reached:
            reached_wp = np.array(self.waypoint_mission.current_waypoint, dtype=np.float32)

        mission_complete = self.waypoint_mission.update(
            drone_pos
        )

        goal_reached = mission_complete

        # --------------------------------------------------------------
        # WAYPOINT TRANSITION & REWARD
        # --------------------------------------------------------------
        reward = 0.0

        # 1. Progress toward current waypoint
        distance_change = self.previous_distance - distance_for_reward
        reward += distance_change * 2.0

        # 2. Waypoint completion reward (Intermediate milestones)
        if waypoint_reached and not mission_complete:
            reward += 15.0
            # Sync new waypoint target in PyBullet
            self._sync_current_waypoint()
            self.segment_start = reached_wp

            # IMPORTANT FIX: Reset anti-oscillation history for new waypoint
            # This prevents the sudden distance jump (e.g. 0.75m -> 40.0m)
            # from falsely triggering the negative progress penalty.
            new_distance = self.world.get_distance_to_goal()
            self.recent_distances = [new_distance]
            self.reversal_count = 0
            self.consecutive_hover_steps = 0
            current_distance = new_distance
        else:
            current_distance = distance_for_reward

        # 3. Full mission completion bonus
        if mission_complete:
            reward += 100.0

        # 4. Anti-oscillation penalty (PPO5/PPO6/PPO8 principles)
        opposite_actions = {
            0: 1,  # forward <-> backward
            1: 0,
            2: 3,  # left <-> right
            3: 2,
            4: 5,  # up <-> down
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

        recent_progress = self.recent_distances[0] - self.recent_distances[-1]

        if is_reversal and self.reversal_count >= 3 and recent_progress < 0.15:
            reward -= 0.05

        # 5. Controlled hover penalty
        if action == 6:
            self.consecutive_hover_steps += 1
        else:
            self.consecutive_hover_steps = 0

        # Penalize hovering more than 5 consecutive steps
        if action == 6 and self.consecutive_hover_steps > 5:
            reward -= 0.05

        # 6. PPO6-style bounded obstacle-clearance shaping (internal simulator check, tall obstacles only)
        clearance = self.world.get_nearest_obstacle_distance(include_crops=False)
        if clearance < 1.2:
            # Bounded penalty up to -0.05 as clearance approaches 0
            obstacle_penalty = 0.05 * ((1.2 - clearance) / 1.2)
            reward -= obstacle_penalty

        # 7. Cross-track lane adherence penalty
        # Keeps UAV centered within the active crop row corridor (0.8m tolerance matches 0.75m reach threshold)
        cross_track_err = self._compute_cross_track_error(drone_pos)
        if cross_track_err > 0.8:
            lane_penalty = 0.03 * min(1.0, (cross_track_err - 0.8) / 1.2)
            reward -= lane_penalty

        # 8. Altitude corridor penalty
        # Maintains agricultural spraying altitude at ~3.0m (0.4m tolerance)
        altitude_err = abs(float(drone_pos[2]) - 3.0)
        if altitude_err > 0.4:
            alt_penalty = 0.03 * min(1.0, (altitude_err - 0.4) / 1.0)
            reward -= alt_penalty

        # 9. Time penalty
        reward -= 0.01

        # 10. Collision penalty (obstacles or ground contact)
        if collision:
            reward -= 10.0

        self.previous_action = action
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

    def _apply_action(self, action: int):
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
            raise ValueError(f"Invalid action: {action}. Expected 0-6.")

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
                    f"Unexpected flat camera buffer size: {image.size}. "
                    f"Expected {rgba_size} or {rgb_size}."
                )
        elif image.ndim == 3:
            if image.shape == (self.image_height, self.image_width, 4):
                image = image[:, :, :3]
            elif image.shape != (self.image_height, self.image_width, 3):
                raise ValueError(f"Unexpected camera shape: {image.shape}")
        else:
            raise ValueError(f"Unexpected camera dimensions: {image.ndim}")

        image = np.ascontiguousarray(image, dtype=np.uint8)

        relative_goal = self.world.get_relative_goal_vector()
        relative_goal = relative_goal / 40.0
        relative_goal = np.clip(relative_goal, -1.0, 1.0).astype(np.float32)

        return {
            "image": image,
            "goal": relative_goal,
        }

    def _compute_cross_track_error(self, drone_pos: np.ndarray) -> float:
        """
        Compute orthogonal lateral distance from current drone position
        to the active 2D path segment (from segment_start to current_waypoint).
        """
        p_xy = drone_pos[:2]
        a_xy = self.segment_start[:2]
        b_xy = self.waypoint_mission.current_waypoint[:2]

        v = b_xy - a_xy
        v_len_sq = float(np.dot(v, v))
        if v_len_sq < 1e-6:
            return float(np.linalg.norm(p_xy - b_xy))

        u = p_xy - a_xy
        t = np.clip(np.dot(u, v) / v_len_sq, 0.0, 1.0)
        closest_point = a_xy + t * v
        return float(np.linalg.norm(p_xy - closest_point))

    # ------------------------------------------------------------------
    # INFO
    # ------------------------------------------------------------------

    def _build_info(
        self,
        collision: bool,
        goal_reached: bool,
        waypoint_reached: bool,
    ):
        return {
            "drone_position": self.world.get_drone_position(),
            "goal_position": self.world.get_goal_position(),
            "distance_to_goal": self.world.get_distance_to_goal(),
            "relative_goal": self.world.get_relative_goal_vector(),
            "nearest_obstacle_clearance": self.world.get_nearest_obstacle_distance(include_crops=False),
            "cross_track_error": self._compute_cross_track_error(np.asarray(self.world.get_drone_position(), dtype=np.float32)),
            "collision": collision,
            "goal_reached": goal_reached,
            "waypoint_reached": waypoint_reached,
            "waypoint_number": self.waypoint_mission.current_waypoint_number,
            "total_waypoints": self.waypoint_mission.total_waypoints,
            "mission_complete": self.waypoint_mission.mission_complete,
            "step": self.step_count,
            "start_category": self.last_start_category,
            "start_waypoint": self.last_start_waypoint,
            "environment_seed": self.seed_value,
        }

    def close(self):
        self.world.close()
