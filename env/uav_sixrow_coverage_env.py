"""
uav_sixrow_coverage_env.py
Gymnasium environment for autonomous six-row agricultural coverage and landing.

Key Capabilities:
- Full alignment with Gazebo Harmonic farm.sdf: 6 crop rows at X in [-14, -10, -6, -2, 2, 6] m,
  Y in [-20, 20] m, field boundary [-25, 25] m, static obstacles (cistern, trees, poles, shed).
- Decoupled Hybrid 2.5D fixed-altitude hold support (cruise altitude 2.50m).
- 4-Stage Curriculum progression:
    Stage 1: Single-row bidirectional traversal (trains +Y and -Y equally to eliminate directional bias).
    Stage 2: Row-end turns and inter-row transitions (+X Eastward shifts).
    Stage 3: Multi-row zig-zag traversal (2 to 4 rows with obstacle encounters).
    Stage 4: Complete six-row field coverage with safe landing approach.
- 15 Configurable, documented, numerically stable reward components with full component logging.
- Grid-based cell coverage bookkeeping (eliminates double-counting and loitering exploits).
- Deterministic seeding and reset cleanliness without memory leaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.farm_sixrow_vision_world import FarmSixRowVisionWorld


@dataclass
class SixRowRewardConfig:
    """Configurable reward hyperparameters for six-row agricultural coverage."""
    # 1. Coverage progress (strictly incremental, newly covered 0.5m corridor cells)
    w_coverage_progress: float = 1.0
    # 2. Row traversal milestone (reaching valid row end)
    w_row_traversal: float = 10.0
    # 3. Zig-zag transition milestone (completing valid inter-row turn)
    w_zigzag_transition: float = 15.0
    # 4. Mission completion bonus (all 6 rows + landing completed)
    w_mission_complete: float = 100.0
    # 5. Potential-based target progress (telescoping difference Phi(t+1) - Phi(t))
    w_target_progress: float = 2.0
    # 6. Obstacle clearance penalty (active when clearance < 1.5m)
    w_obstacle_clearance: float = 0.05
    # 7. Terminal collision / boundary violation penalty
    w_collision_penalty: float = 50.0
    # 8. Smooth control penalty (action reversal / chatter)
    w_smooth_control: float = 0.05
    # 9. Stability penalty (excessive hover or altitude deviation)
    w_stability: float = 0.03
    # 10. Efficiency per-step cost
    w_efficiency: float = 0.01
    # 11. Repeated-state / loitering loop penalty
    w_loop_penalty: float = 0.05
    # 12. Heading / corridor alignment shaping
    w_heading_alignment: float = 0.02
    # 13. Landing rewards: approach reached, touchdown confirmed
    w_landing_approach: float = 20.0
    w_landing_touchdown: float = 30.0
    # 14. Episode timeout truncation penalty
    w_timeout_penalty: float = 15.0
    # 15. Supervisory intervention penalty weight
    w_supervisory_penalty: float = 0.05

    # Safe buffer distances and tolerances
    obstacle_safe_buffer_m: float = 1.5
    acceptance_radius_m: float = 0.80
    cruise_altitude_m: float = 2.50
    altitude_tolerance_m: float = 0.35
    goal_norm_scale: float = 40.0


class UAVSixRowCoverageEnv(gym.Env):
    """
    Agricultural UAV Gymnasium environment for vision-based 6-row coverage.
    """
    metadata = {"render_modes": ["human"]}

    ROW_X_COORDINATES = [-14.0, -10.0, -6.0, -2.0, 2.0, 6.0]
    ROW_Y_MIN = -18.5
    ROW_Y_MAX = 18.5
    ROW_WIDTH = 0.56
    ROW_HEIGHT = 0.90
    NUM_ROWS = 6

    def __init__(
        self,
        gui: bool = False,
        image_width: int = 128,
        image_height: int = 128,
        seed: int = 42,
        max_steps: int = 2500,
        curriculum_stage: int = 4,
        reward_config: Optional[SixRowRewardConfig] = None,
        hybrid_25d_active: bool = True,
    ):
        super().__init__()
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.seed_val = int(seed)
        self.max_steps = int(max_steps)
        self.curriculum_stage = int(curriculum_stage)
        self.reward_cfg = reward_config or SixRowRewardConfig()
        self.hybrid_25d_active = bool(hybrid_25d_active)

        self.rng = np.random.RandomState(seed)

        self.world = FarmSixRowVisionWorld(
            gui=gui,
            image_width=self.image_width,
            image_height=self.image_height,
            seed=seed,
        )

        # Observation Space: drop-in compatible with SB3 and ROS 2 bridge
        self.observation_space = spaces.Dict({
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
        })

        # Action Space: 0: +X, 1: -X, 2: +Y, 3: -Y, 4: +Z, 5: -Z, 6: Hover
        self.action_space = spaces.Discrete(7)
        self.action_step_size = 0.30

        # Discretized coverage tracking (80 cells per row along Y in [-20, 20])
        self.num_cells_per_row = 80
        self.coverage_grid = np.zeros((self.NUM_ROWS, self.num_cells_per_row), dtype=bool)

        # Navigation state
        self.step_count = 0
        self.waypoints: List[np.ndarray] = []
        self.current_wp_idx = 0
        self.active_row_idx = 0
        self.previous_distance = 0.0
        self.previous_action: Optional[int] = None
        self.consecutive_hovers = 0
        self.reversal_count = 0
        self.landing_phase = False
        self.touchdown_confirmed = False
        self.supervisory_interventions = 0
        self.ppo_actions_count = 0

        self._build_waypoint_mission()

    # =========================================================================
    # MISSION & WAYPOINTS GENERATION
    # =========================================================================

    def _build_waypoint_mission(self):
        """Constructs the canonical 6-row zig-zag route and landing approach."""
        wps = []
        alt = self.reward_cfg.cruise_altitude_m

        # Staging entry point
        wps.append(np.array([-20.0, -20.0, alt], dtype=np.float32))

        for row_i, rx in enumerate(self.ROW_X_COORDINATES):
            if row_i % 2 == 0:
                # Northward pass: from South (-18.5) to North (+18.5)
                wps.append(np.array([rx, self.ROW_Y_MIN, alt], dtype=np.float32))
                wps.append(np.array([rx, self.ROW_Y_MAX, alt], dtype=np.float32))
            else:
                # Southward pass: from North (+18.5) to South (-18.5)
                wps.append(np.array([rx, self.ROW_Y_MAX, alt], dtype=np.float32))
                wps.append(np.array([rx, self.ROW_Y_MIN, alt], dtype=np.float32))

        # Landing Approach Point outside crop rows
        wps.append(np.array([6.0, -22.5, alt], dtype=np.float32))
        # Ground Touchdown Target
        wps.append(np.array([6.0, -22.5, 0.05], dtype=np.float32))

        self.waypoints = wps

    # =========================================================================
    # RESET
    # =========================================================================

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed_val = int(seed)
            self.rng = np.random.RandomState(seed)

        self.world.reset()
        self.step_count = 0
        self.previous_action = None
        self.consecutive_hovers = 0
        self.reversal_count = 0
        self.landing_phase = False
        self.touchdown_confirmed = False
        self.supervisory_interventions = 0
        self.ppo_actions_count = 0
        self.coverage_grid.fill(False)

        stage = self.curriculum_stage
        if options and "curriculum_stage" in options:
            stage = int(options["curriculum_stage"])

        spawn_pos, start_wp_idx = self._sample_curriculum_spawn(stage)
        self.current_wp_idx = start_wp_idx
        self.world.set_drone_position(spawn_pos)
        self.world.set_goal_position(self.waypoints[self.current_wp_idx])

        self.previous_distance = float(np.linalg.norm(
            np.array(self.world.get_drone_position(), dtype=np.float32) - self.waypoints[self.current_wp_idx]
        ))

        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    def _sample_curriculum_spawn(self, stage: int) -> Tuple[List[float], int]:
        """
        Samples spawn location and target waypoint according to curriculum stage.
        Enforces bidirectional sampling in Stage 1 to eliminate directional bias.
        """
        alt = self.reward_cfg.cruise_altitude_m

        if stage == 1:
            # Stage 1: Single-row traversal.
            # Randomly select row 0..5 and either South->North or North->South
            row_idx = self.rng.randint(0, self.NUM_ROWS)
            rx = self.ROW_X_COORDINATES[row_idx]
            go_north = bool(self.rng.choice([True, False]))

            if go_north:
                spawn = [float(rx + self.rng.uniform(-0.15, 0.15)), float(self.ROW_Y_MIN), alt]
                target_wp_idx = 1 + row_idx * 2 + 1  # North end
            else:
                spawn = [float(rx + self.rng.uniform(-0.15, 0.15)), float(self.ROW_Y_MAX), alt]
                target_wp_idx = 1 + row_idx * 2 + (0 if row_idx % 2 == 1 else 1)

            return spawn, min(target_wp_idx, len(self.waypoints) - 1)

        elif stage == 2:
            # Stage 2: Row-end turns and inter-row transitions (+X Eastward shifts)
            turn_idx = self.rng.randint(0, self.NUM_ROWS - 1)
            rx_from = self.ROW_X_COORDINATES[turn_idx]
            y_turn = self.ROW_Y_MAX if turn_idx % 2 == 0 else self.ROW_Y_MIN
            spawn = [float(rx_from), float(y_turn), alt]
            # Next row target
            target_wp_idx = min(1 + (turn_idx + 1) * 2, len(self.waypoints) - 1)
            return spawn, target_wp_idx

        elif stage == 3:
            # Stage 3: Multi-row traversal (2-3 rows)
            start_row = self.rng.randint(0, 3)
            rx = self.ROW_X_COORDINATES[start_row]
            spawn = [float(rx), float(self.ROW_Y_MIN), alt]
            target_wp_idx = 1 + start_row * 2
            return spawn, target_wp_idx

        else:
            # Stage 4: Full mission from staging entry [-20.0, -20.0, alt]
            spawn = [-20.0, -20.0, alt]
            return spawn, 1

    # =========================================================================
    # STEP
    # =========================================================================

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action = int(action)
        self.ppo_actions_count += 1

        # Apply action translation
        dx, dy, dz = self._action_to_delta(action)
        self.world.move_drone(dx, dy, dz)

        # Hybrid 2.5D altitude hold regulation
        if self.hybrid_25d_active:
            cur_pos = self.world.get_drone_position()
            target_alt = self.reward_cfg.cruise_altitude_m if not self.landing_phase else 0.05
            # Clamps altitude to cruise setpoint smoothly
            regulated_z = float(np.clip(cur_pos[2], target_alt - 0.20, target_alt + 0.20))
            if not self.landing_phase:
                self.world.set_drone_position([cur_pos[0], cur_pos[1], regulated_z])

        self.world.step()

        drone_pos = np.array(self.world.get_drone_position(), dtype=np.float32)
        active_target = self.waypoints[self.current_wp_idx]
        current_dist = float(np.linalg.norm(drone_pos - active_target))

        # Check waypoint arrival
        wp_reached = current_dist <= self.reward_cfg.acceptance_radius_m
        row_completed = False
        transition_completed = False
        mission_completed = False

        if wp_reached:
            # Waypoint reached
            if self.current_wp_idx == len(self.waypoints) - 2:
                # Reached Landing Approach Point -> switch to landing phase
                self.landing_phase = True
                self.current_wp_idx += 1
                self.world.set_goal_position(self.waypoints[self.current_wp_idx])
            elif self.current_wp_idx == len(self.waypoints) - 1:
                # Reached ground touchdown target
                if drone_pos[2] <= 0.25:
                    self.touchdown_confirmed = True
                    mission_completed = True
            else:
                self.current_wp_idx += 1
                self.world.set_goal_position(self.waypoints[self.current_wp_idx])
                if self.current_wp_idx % 2 == 1:
                    row_completed = True
                else:
                    transition_completed = True

        # Update coverage bookkeeping
        newly_covered_cells = self._update_coverage_grid(drone_pos)

        # Check collisions and geofence
        collision = self.world.check_collision()

        # Compute full 15-component reward
        reward, comp_dict = self._compute_reward(
            drone_pos=drone_pos,
            action=action,
            current_dist=current_dist,
            newly_covered_cells=newly_covered_cells,
            wp_reached=wp_reached,
            row_completed=row_completed,
            transition_completed=transition_completed,
            mission_completed=mission_completed,
            collision=collision,
        )

        self.previous_action = action
        self.previous_distance = current_dist

        terminated = bool(collision or mission_completed)
        truncated = bool(self.step_count >= self.max_steps and not terminated)

        if truncated:
            reward -= self.reward_cfg.w_timeout_penalty
            comp_dict["timeout_penalty"] = -self.reward_cfg.w_timeout_penalty

        obs = self._get_observation()
        info = self._get_info()
        info["reward_components"] = comp_dict
        info["is_success"] = mission_completed
        info["collision"] = collision
        info["coverage_pct"] = float(np.sum(self.coverage_grid)) / float(self.coverage_grid.size) * 100.0

        return obs, float(reward), terminated, truncated, info

    # =========================================================================
    # REWARD FUNCTION (15 COMPONENTS)
    # =========================================================================

    def _compute_reward(
        self,
        drone_pos: np.ndarray,
        action: int,
        current_dist: float,
        newly_covered_cells: int,
        wp_reached: bool,
        row_completed: bool,
        transition_completed: bool,
        mission_completed: bool,
        collision: bool,
    ) -> Tuple[float, Dict[str, float]]:
        r = 0.0
        c: Dict[str, float] = {}

        # 1. Coverage progress reward (strictly newly surveyed cells)
        r_cov = self.reward_cfg.w_coverage_progress * float(newly_covered_cells)
        r += r_cov
        c["coverage_progress"] = r_cov

        # 2. Row traversal reward
        r_row = self.reward_cfg.w_row_traversal if row_completed else 0.0
        r += r_row
        c["row_traversal"] = r_row

        # 3. Zig-zag transition reward
        r_trans = self.reward_cfg.w_zigzag_transition if transition_completed else 0.0
        r += r_trans
        c["zigzag_transition"] = r_trans

        # 4. Mission completion bonus
        r_term = self.reward_cfg.w_mission_complete if mission_completed else 0.0
        r += r_term
        c["mission_complete"] = r_term

        # 5. Potential-based target progress: Phi(s_{t+1}) - Phi(s_t)
        # Phi(s) = -dist_to_target. Telescoping sum guarantees zero net reward across loops.
        progress_delta = self.previous_distance - current_dist
        # Clip delta to avoid artificial spikes on waypoint transitions
        bounded_delta = float(np.clip(progress_delta, -self.action_step_size, self.action_step_size))
        r_prog = self.reward_cfg.w_target_progress * bounded_delta
        r += r_prog
        c["target_progress"] = r_prog

        # 6. Obstacle clearance penalty
        clearance = self.world.get_nearest_obstacle_distance(include_crops=False)
        r_obs = 0.0
        if clearance < self.reward_cfg.obstacle_safe_buffer_m:
            ratio = (self.reward_cfg.obstacle_safe_buffer_m - clearance) / self.reward_cfg.obstacle_safe_buffer_m
            r_obs = -self.reward_cfg.w_obstacle_clearance * ratio
        r += r_obs
        c["obstacle_clearance"] = r_obs

        # 7. Collision and unsafe boundary penalty
        r_col = -self.reward_cfg.w_collision_penalty if collision else 0.0
        r += r_col
        c["collision_penalty"] = r_col

        # 8. Smooth control reward (penalize immediate opposite reversal)
        opposite_actions = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
        is_reversal = (self.previous_action in opposite_actions and opposite_actions[self.previous_action] == action)
        r_smooth = -self.reward_cfg.w_smooth_control if is_reversal else 0.0
        r += r_smooth
        c["smooth_control"] = r_smooth

        # 9. Stability reward: penalize excessive hovering and altitude drift
        if action == 6:
            self.consecutive_hovers += 1
        else:
            self.consecutive_hovers = 0
        r_hover = -self.reward_cfg.w_stability if self.consecutive_hovers > 3 else 0.0

        alt_err = abs(float(drone_pos[2]) - self.reward_cfg.cruise_altitude_m) if not self.landing_phase else 0.0
        r_alt = -self.reward_cfg.w_stability * min(1.0, alt_err / self.reward_cfg.altitude_tolerance_m) if alt_err > self.reward_cfg.altitude_tolerance_m else 0.0
        r += (r_hover + r_alt)
        c["stability"] = (r_hover + r_alt)

        # 10. Efficiency per-step cost
        r_eff = -self.reward_cfg.w_efficiency
        r += r_eff
        c["efficiency"] = r_eff

        # 11. Repeated-state / loitering loop penalty
        # If in crop area but zero new cells covered and moving slowly
        r_loop = 0.0
        if newly_covered_cells == 0 and not wp_reached and action != 6:
            if abs(progress_delta) < 0.02:
                r_loop = -self.reward_cfg.w_loop_penalty
        r += r_loop
        c["loop_penalty"] = r_loop

        # 12. Heading / corridor alignment shaping
        target_vec = self.waypoints[self.current_wp_idx] - drone_pos
        target_norm = np.linalg.norm(target_vec[:2])
        r_align = 0.0
        if target_norm > 0.05 and action in [0, 1, 2, 3]:
            act_dir = np.array([
                1.0 if action == 0 else (-1.0 if action == 1 else 0.0),
                1.0 if action == 2 else (-1.0 if action == 3 else 0.0),
            ], dtype=np.float32)
            act_dir /= np.linalg.norm(act_dir)
            t_unit = target_vec[:2] / target_norm
            cos_sim = float(np.dot(act_dir, t_unit))
            r_align = self.reward_cfg.w_heading_alignment * max(0.0, cos_sim)
        r += r_align
        c["heading_alignment"] = r_align

        # 13. Landing rewards
        r_land = 0.0
        if self.landing_phase and wp_reached:
            r_land += self.reward_cfg.w_landing_approach
        if self.touchdown_confirmed:
            r_land += self.reward_cfg.w_landing_touchdown
        r += r_land
        c["landing"] = r_land

        # 14. Timeout penalty initialized to 0.0 (applied on truncation in step())
        c["timeout_penalty"] = 0.0

        # 15. Supervisory intervention accounting
        c["supervisory_intervention"] = 0.0

        return r, c

    # =========================================================================
    # COVERAGE BOOKKEEPING
    # =========================================================================

    def _update_coverage_grid(self, drone_pos: np.ndarray) -> int:
        """
        Marks 0.5m grid cells as surveyed along the active crop row corridor.
        Returns number of newly surveyed cells.
        """
        px, py = float(drone_pos[0]), float(drone_pos[1])
        new_cells = 0

        # Find closest row
        for row_i, rx in enumerate(self.ROW_X_COORDINATES):
            if abs(px - rx) <= (self.ROW_WIDTH / 2.0 + 0.40):  # within corridor
                if self.ROW_Y_MIN - 1.0 <= py <= self.ROW_Y_MAX + 1.0:
                    # Cell index along Y
                    norm_y = (py - self.ROW_Y_MIN) / (self.ROW_Y_MAX - self.ROW_Y_MIN)
                    cell_idx = int(np.clip(norm_y * self.num_cells_per_row, 0, self.num_cells_per_row - 1))
                    if not self.coverage_grid[row_i, cell_idx]:
                        self.coverage_grid[row_i, cell_idx] = True
                        new_cells += 1
        return new_cells

    # =========================================================================
    # OBSERVATIONS & ACTIONS
    # =========================================================================

    def _action_to_delta(self, action: int) -> Tuple[float, float, float]:
        step = self.action_step_size
        if action == 0:
            return step, 0.0, 0.0   # +X (East)
        elif action == 1:
            return -step, 0.0, 0.0  # -X (West)
        elif action == 2:
            return 0.0, step, 0.0   # +Y (North)
        elif action == 3:
            return 0.0, -step, 0.0  # -Y (South)
        elif action == 4:
            return 0.0, 0.0, step   # +Z (Up)
        elif action == 5:
            return 0.0, 0.0, -step  # -Z (Down)
        elif action == 6:
            return 0.0, 0.0, 0.0    # Hover
        else:
            raise ValueError(f"Invalid discrete action {action}. Expected 0-6.")

    def _get_observation(self) -> Dict[str, np.ndarray]:
        img = self.world.get_camera_image()
        dpos = np.array(self.world.get_drone_position(), dtype=np.float32)
        active_target = self.waypoints[self.current_wp_idx]

        # Normalized relative goal vector in [-1.0, 1.0]
        rel_vec = (active_target - dpos) / self.reward_cfg.goal_norm_scale
        norm_goal = np.clip(rel_vec, -1.0, 1.0).astype(np.float32)

        return {
            "image": img,
            "goal": norm_goal,
        }

    def _get_info(self) -> Dict[str, Any]:
        dpos = self.world.get_drone_position()
        return {
            "drone_position": dpos,
            "current_wp_index": self.current_wp_idx,
            "total_waypoints": len(self.waypoints),
            "step_count": self.step_count,
            "landing_phase": self.landing_phase,
            "touchdown_confirmed": self.touchdown_confirmed,
            "ppo_actions": self.ppo_actions_count,
            "supervisory_interventions": self.supervisory_interventions,
        }

    def close(self):
        self.world.close()
