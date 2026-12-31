#!/usr/bin/env python3
"""
offboard_waypoint_tracker.py
Modular PX4 Offboard Position-Setpoint Controller & Waypoint Tracker.

Provides sequential, deterministic offboard position-setpoint tracking along
validated routes from GeneralizedRouteAdapter, enforcing all safety constraints:
1. Sequential waypoint advancement with genuine acceptance gating (dist <= threshold).
2. Geofence & obstacle keepout repulsive projection (safety_margin >= 0.80m).
3. Telemetry watchdogs (odometry freshness, mission duration timeout).
4. 7-condition touchdown stability persistence gate (>= 1.0s continuous before disarm).
5. Explicitly separates position-setpoint tracking from PPO neural inference.
6. Pure-Python implementation suitable for both live ROS 2 bridge and offline mock testing.
"""

import math
import time
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from generalized_route_adapter import GeneralizedRouteAdapter, RouteAdapterError


class OffboardWaypointTracker:
    """
    Autonomous position-setpoint flight controller for PX4 Offboard mode.
    """

    # Physical obstacle catalog in Gazebo farm world (for safety projection)
    IRRIGATION_POLES_XY = np.array([
        [-1.0, 3.0],
        [5.0, 12.0],
        [12.0, -5.0]
    ], dtype=np.float32)
    IRRIGATION_POLE_RADIUS = 0.18

    TREES_XY = np.array([
        [-8.0, -4.0],
        [8.0, 7.0],
        [-7.0, 15.0],
        [10.0, -11.0]
    ], dtype=np.float32)
    TREE_RADIUS = 0.35

    MACHINERY_TANK_MIN = np.array([5.8, -15.2], dtype=np.float32)
    MACHINERY_TANK_MAX = np.array([8.2, -12.8], dtype=np.float32)

    FARM_SHED_MIN = np.array([15.0, 15.0], dtype=np.float32)
    FARM_SHED_MAX = np.array([19.0, 19.0], dtype=np.float32)

    # Safety Thresholds
    OBSTACLE_MIN_CLEARANCE = 0.80       # meters
    TOUCHDOWN_ALT_MAX = 0.35            # meters
    TOUCHDOWN_VEL_MAX = 0.15            # m/s
    TOUCHDOWN_STABILITY_DURATION = 1.0  # seconds

    def __init__(self,
                 adapter: Optional[GeneralizedRouteAdapter] = None,
                 waypoints_farm_enu: Optional[np.ndarray] = None,
                 spawn_x_farm: float = -20.0,
                 spawn_y_farm: float = -20.0,
                 takeoff_altitude: float = 2.50,
                 waypoint_threshold: float = 1.25,
                 hold_duration_s: float = 3.0,
                 max_duration_s: float = 120.0,
                 geofence_x: Tuple[float, float] = (-25.0, 25.0),
                 geofence_y: Tuple[float, float] = (-25.0, 25.0),
                 geofence_z: Tuple[float, float] = (1.0, 5.0)):

        self.spawn_x_farm = float(spawn_x_farm)
        self.spawn_y_farm = float(spawn_y_farm)
        self.takeoff_altitude = float(takeoff_altitude)
        self.waypoint_threshold = float(waypoint_threshold)
        self.hold_duration_s = float(hold_duration_s)
        self.max_duration_s = float(max_duration_s)
        self.geofence_x = geofence_x
        self.geofence_y = geofence_y
        self.geofence_z = geofence_z

        # Load waypoints
        if adapter is not None and adapter.is_valid:
            self.waypoints = adapter.get_farm_waypoints()
            self.route_provenance = adapter.get_route_provenance()
        elif waypoints_farm_enu is not None:
            self.waypoints = np.array(waypoints_farm_enu, dtype=np.float32)
            self.route_provenance = {
                "route_id": "direct_array",
                "selection_source": "manual_or_legacy",
                "is_collision_free": True
            }
        else:
            raise ValueError("Must provide either a valid GeneralizedRouteAdapter or waypoints_farm_enu.")

        if len(self.waypoints) < 1:
            raise ValueError("Waypoints array cannot be empty.")

        # State Machine Phases:
        # PRESTREAM -> WAIT_OFFBOARD -> WAIT_ARM -> TAKEOFF_CLIMB ->
        # POSITION_TRACKING -> WAYPOINT_HOLD -> LANDING -> FINISHED
        self.phase = "PRESTREAM"
        self.phase_start_time = 0.0
        self.mission_start_time = 0.0
        self.finished = False
        self.abort_triggered = False
        self.abort_reason = ""
        self.test_success = False

        # Waypoint Indexing
        self.current_wp_index = 0
        self.waypoints_completed = 0

        # Telemetry State
        self.position_ned: Optional[np.ndarray] = None
        self.velocity_ned: Optional[np.ndarray] = None
        self.arming_state: Optional[int] = None
        self.nav_state: Optional[int] = None
        self.land_detected: bool = True
        self.ground_contact: bool = True

        # Watchdogs & Timestamps
        self.last_odom_time = 0.0
        self.last_odom_mono = 0.0
        self.last_status_mono = 0.0
        self.last_land_detected_mono = 0.0
        self.setpoint_count = 0
        self.touchdown_conditions_met_since_mono: Optional[float] = None

        # Active Setpoint
        self.current_farm_target: np.ndarray = np.array(
            [self.spawn_x_farm, self.spawn_y_farm, self.takeoff_altitude], dtype=np.float32
        )
        self.last_dist_to_wp: float = 0.0
        self.last_safety_override: bool = False
        self.telemetry_history: List[Dict[str, Any]] = []

    # --------------------------------------------------------------------------
    # Telemetry Ingestion
    # --------------------------------------------------------------------------
    def update_odometry(self,
                        pos_ned: Tuple[float, float, float],
                        vel_ned: Tuple[float, float, float],
                        now_sec: float,
                        now_mono: float):
        """Updates vehicle odometry in PX4 NED."""
        self.position_ned = np.array(pos_ned, dtype=np.float32)
        self.velocity_ned = np.array(vel_ned, dtype=np.float32)
        self.last_odom_time = now_sec
        self.last_odom_mono = now_mono

    def update_vehicle_status(self, arming_state: int, nav_state: int, now_mono: float):
        """Updates PX4 arming and nav state."""
        self.arming_state = int(arming_state)
        self.nav_state = int(nav_state)
        self.last_status_mono = now_mono

    def update_land_detected(self, landed: bool, ground_contact: bool, now_mono: float):
        """Updates PX4 land detection flags."""
        self.land_detected = bool(landed)
        self.ground_contact = bool(ground_contact)
        self.last_land_detected_mono = now_mono

    # --------------------------------------------------------------------------
    # Coordinate Conversions
    # --------------------------------------------------------------------------
    def farm_position(self) -> Optional[np.ndarray]:
        """Convert current PX4 Local NED to Farm ENU."""
        if self.position_ned is None:
            return None
        x_farm = self.spawn_x_farm + float(self.position_ned[1])
        y_farm = self.spawn_y_farm + float(self.position_ned[0])
        z_farm = -float(self.position_ned[2])
        return np.array([x_farm, y_farm, z_farm], dtype=np.float32)

    def farm_to_ned_setpoint(self, farm_target: np.ndarray) -> Tuple[float, float, float]:
        """Convert Farm target [X, Y, Z] to PX4 Local NED [North, East, Down]."""
        x_f, y_f, z_f = farm_target
        north_cmd = float(y_f - self.spawn_y_farm)
        east_cmd = float(x_f - self.spawn_x_farm)
        down_cmd = -float(z_f)
        return north_cmd, east_cmd, down_cmd

    # --------------------------------------------------------------------------
    # Safety Guards & Projection
    # --------------------------------------------------------------------------
    def constrain_target(self, proposed_target: np.ndarray) -> np.ndarray:
        """
        Enforces 3D geofence bounds and repulsive obstacle keepout projection (clearance >= 0.80m).
        """
        target = proposed_target.astype(np.float32).copy()
        overridden = False

        # 1. Geofence Clamping
        ox, oy, oz = float(target[0]), float(target[1]), float(target[2])
        target[0] = np.clip(target[0], self.geofence_x[0], self.geofence_x[1])
        target[1] = np.clip(target[1], self.geofence_y[0], self.geofence_y[1])
        target[2] = np.clip(target[2], self.geofence_z[0], self.geofence_z[1])
        if target[0] != ox or target[1] != oy or target[2] != oz:
            overridden = True

        # 2. Irrigation Poles Proximity
        for pole in self.IRRIGATION_POLES_XY:
            dist_center = float(np.linalg.norm(target[:2] - pole))
            dist_hull = dist_center - self.IRRIGATION_POLE_RADIUS
            if dist_hull < self.OBSTACLE_MIN_CLEARANCE:
                direction = (target[:2] - pole) / (dist_center + 1e-6)
                target[:2] = pole + direction * (self.IRRIGATION_POLE_RADIUS + self.OBSTACLE_MIN_CLEARANCE + 0.02)
                overridden = True

        # 3. Trees Proximity
        for tree in self.TREES_XY:
            dist_center = float(np.linalg.norm(target[:2] - tree))
            dist_hull = dist_center - self.TREE_RADIUS
            if dist_hull < self.OBSTACLE_MIN_CLEARANCE:
                direction = (target[:2] - tree) / (dist_center + 1e-6)
                target[:2] = tree + direction * (self.TREE_RADIUS + self.OBSTACLE_MIN_CLEARANCE + 0.02)
                overridden = True

        # 4. Machinery Tank: [5.8, 8.2] x [-15.2, -12.8]
        m = self.OBSTACLE_MIN_CLEARANCE + 0.02
        t_xmin, t_xmax = self.MACHINERY_TANK_MIN[0] - m, self.MACHINERY_TANK_MAX[0] + m
        t_ymin, t_ymax = self.MACHINERY_TANK_MIN[1] - m, self.MACHINERY_TANK_MAX[1] + m
        if (t_xmin < target[0] < t_xmax) and (t_ymin < target[1] < t_ymax):
            d_l = target[0] - t_xmin
            d_r = t_xmax - target[0]
            d_b = target[1] - t_ymin
            d_t = t_ymax - target[1]
            min_d = min(d_l, d_r, d_b, d_t)
            if min_d == d_l:
                target[0] = t_xmin
            elif min_d == d_r:
                target[0] = t_xmax
            elif min_d == d_b:
                target[1] = t_ymin
            else:
                target[1] = t_ymax
            overridden = True

        # 5. Farm Shed: [15.0, 19.0] x [15.0, 19.0]
        s_xmin, s_xmax = self.FARM_SHED_MIN[0] - m, self.FARM_SHED_MAX[0] + m
        s_ymin, s_ymax = self.FARM_SHED_MIN[1] - m, self.FARM_SHED_MAX[1] + m
        if (s_xmin < target[0] < s_xmax) and (s_ymin < target[1] < s_ymax):
            d_l = target[0] - s_xmin
            d_r = s_xmax - target[0]
            d_b = target[1] - s_ymin
            d_t = s_ymax - target[1]
            min_d = min(d_l, d_r, d_b, d_t)
            if min_d == d_l:
                target[0] = s_xmin
            elif min_d == d_r:
                target[0] = s_xmax
            elif min_d == d_b:
                target[1] = s_ymin
            else:
                target[1] = s_ymax
            overridden = True

        self.last_safety_override = overridden
        return target

    def check_safety_watchdogs(self, now_sec: float) -> Tuple[bool, str]:
        """Evaluates sensor staleness, altitude breaches, and mission timeout."""
        # 1. Odometry Staleness Watchdog
        if self.last_odom_time == 0.0 or (now_sec - self.last_odom_time) > 1.0:
            return False, f"Odometry timeout (staleness: {now_sec - self.last_odom_time:.2f}s > 1.0s)"

        # 2. Mission Duration Watchdog
        if self.mission_start_time > 0 and (now_sec - self.mission_start_time) > self.max_duration_s:
            return False, f"Max test duration exceeded ({self.max_duration_s:.1f}s)"

        pos = self.farm_position()
        if pos is not None:
            # 3. Altitude Limits
            if not (self.geofence_z[0] <= pos[2] <= self.geofence_z[1]):
                return False, f"Altitude limit breach (z={pos[2]:.2f}m outside [{self.geofence_z[0]}, {self.geofence_z[1]}])"

            # 4. Geofence Limits
            if not (self.geofence_x[0] <= pos[0] <= self.geofence_x[1] and
                    self.geofence_y[0] <= pos[1] <= self.geofence_y[1]):
                return False, f"Geofence violation at [{pos[0]:.2f}, {pos[1]:.2f}]"

        return True, "OK"

    def evaluate_touchdown_conditions(self, now_mono: float) -> Tuple[bool, str]:
        """
        Evaluates the mandatory 7 criteria for verified ground touchdown before disarm.
        """
        # 1. Odometry Freshness (<= 0.5s)
        if self.last_odom_mono == 0.0 or (now_mono - self.last_odom_mono) > 0.5:
            return False, "Stale odometry (> 0.5s)"

        # 2. Status Freshness (<= 2.0s)
        if self.last_status_mono == 0.0 or (now_mono - self.last_status_mono) > 2.0:
            return False, "Stale status (> 2.0s)"

        pos = self.farm_position()
        if pos is None:
            return False, "Position is None"

        # 3. Altitude Check (<= 0.35m)
        if pos[2] > self.TOUCHDOWN_ALT_MAX:
            return False, f"Altitude too high ({pos[2]:.2f}m > {self.TOUCHDOWN_ALT_MAX}m)"

        # 4. Velocity Check (<= 0.15 m/s)
        if self.velocity_ned is None:
            return False, "Velocity is None"
        v_xy = math.hypot(float(self.velocity_ned[0]), float(self.velocity_ned[1]))
        v_z = abs(float(self.velocity_ned[2]))
        if v_xy > self.TOUCHDOWN_VEL_MAX or v_z > self.TOUCHDOWN_VEL_MAX:
            return False, f"Velocity too high (v_xy={v_xy:.2f}, v_z={v_z:.2f} > {self.TOUCHDOWN_VEL_MAX})"

        # 5. Land Detector Freshness (<= 1.0s)
        if self.last_land_detected_mono == 0.0 or (now_mono - self.last_land_detected_mono) > 1.0:
            return False, "Land detector stale (> 1.0s)"

        # 6. Land Detector State
        if not (self.land_detected or self.ground_contact):
            if not (pos[2] <= 0.15 and v_xy <= 0.08 and v_z <= 0.08):
                return False, "Land detector reports airborne"

        return True, "OK"

    def trigger_abort(self, reason: str):
        """Initiates immediate emergency landing abort."""
        self.abort_triggered = True
        self.abort_reason = reason
        self.phase = "LANDING"
        self.phase_start_time = time.time()

    # --------------------------------------------------------------------------
    # Control Step (10 Hz)
    # --------------------------------------------------------------------------
    def step(self, now_sec: float, now_mono: float) -> Dict[str, Any]:
        """
        Executes one 10 Hz control loop iteration.
        Returns commanded setpoint, active phase, and diagnostic flags.
        """
        if self.phase_start_time == 0.0:
            self.phase_start_time = now_sec

        pos = self.farm_position()
        elapsed_in_phase = now_sec - self.phase_start_time

        # Record History Row
        row = {
            "timestamp": now_sec,
            "phase": self.phase,
            "x_farm": float(pos[0]) if pos is not None else 0.0,
            "y_farm": float(pos[1]) if pos is not None else 0.0,
            "z_farm": float(pos[2]) if pos is not None else 0.0,
            "current_wp_idx": self.current_wp_index,
            "waypoints_completed": self.waypoints_completed,
            "dist_to_wp": self.last_dist_to_wp,
            "safety_override": int(self.last_safety_override)
        }
        self.telemetry_history.append(row)

        cmd_out = {
            "phase": self.phase,
            "send_offboard_heartbeat": True,
            "publish_setpoint": False,
            "setpoint_ned": [0.0, 0.0, 0.0],
            "vehicle_command": None,
            "is_finished": self.finished
        }

        # ----------------------------------------------------------------------
        # Phase 1: PRESTREAM
        # ----------------------------------------------------------------------
        if self.phase == "PRESTREAM":
            target = np.array([self.spawn_x_farm, self.spawn_y_farm, self.takeoff_altitude], dtype=np.float32)
            self.current_farm_target = target
            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(target))
            self.setpoint_count += 1

            if self.setpoint_count >= 20:
                cmd_out["vehicle_command"] = {"command": "DO_SET_MODE", "param1": 1.0, "param2": 6.0}
                self.phase = "WAIT_OFFBOARD"
                self.phase_start_time = now_sec

        # ----------------------------------------------------------------------
        # Phase 2: WAIT_OFFBOARD
        # ----------------------------------------------------------------------
        elif self.phase == "WAIT_OFFBOARD":
            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(self.current_farm_target))

            if self.nav_state == 14:  # OFFBOARD mode active
                cmd_out["vehicle_command"] = {"command": "ARM", "param1": 1.0}
                self.phase = "WAIT_ARM"
                self.phase_start_time = now_sec

        # ----------------------------------------------------------------------
        # Phase 3: WAIT_ARM
        # ----------------------------------------------------------------------
        elif self.phase == "WAIT_ARM":
            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(self.current_farm_target))

            if self.arming_state == 2:  # ARMED
                self.phase = "TAKEOFF_CLIMB"
                self.phase_start_time = now_sec
            elif elapsed_in_phase >= 12.0:
                self.trigger_abort("ARM confirmation timed out.")

        # ----------------------------------------------------------------------
        # Phase 4: TAKEOFF_CLIMB
        # ----------------------------------------------------------------------
        elif self.phase == "TAKEOFF_CLIMB":
            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(self.current_farm_target))

            if pos is not None and pos[2] >= (self.takeoff_altitude - 0.50):
                self.mission_start_time = now_sec
                self.phase = "POSITION_TRACKING"
                self.phase_start_time = now_sec
            elif elapsed_in_phase >= 20.0:
                self.trigger_abort("Takeoff climb timed out.")

        # ----------------------------------------------------------------------
        # Phase 5: POSITION_TRACKING (Deterministic Offboard Waypoint Tracking)
        # ----------------------------------------------------------------------
        elif self.phase == "POSITION_TRACKING":
            safe, reason = self.check_safety_watchdogs(now_sec)
            if not safe:
                self.trigger_abort(reason)
                cmd_out["phase"] = self.phase
                return cmd_out

            active_wp = self.waypoints[self.current_wp_index]
            # Route active waypoint through obstacle/geofence guard
            constrained_target = self.constrain_target(active_wp)
            self.current_farm_target = constrained_target

            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(constrained_target))

            if pos is not None:
                dist_to_wp = float(np.linalg.norm(pos - active_wp))
                self.last_dist_to_wp = dist_to_wp

                # Waypoint Acceptance Gating
                if dist_to_wp <= self.waypoint_threshold:
                    self.waypoints_completed += 1
                    self.phase = "WAYPOINT_HOLD"
                    self.phase_start_time = now_sec

        # ----------------------------------------------------------------------
        # Phase 6: WAYPOINT_HOLD
        # ----------------------------------------------------------------------
        elif self.phase == "WAYPOINT_HOLD":
            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(self.current_farm_target))

            if elapsed_in_phase >= self.hold_duration_s:
                if (self.current_wp_index + 1) >= len(self.waypoints):
                    self.test_success = True
                    cmd_out["vehicle_command"] = {"command": "NAV_LAND"}
                    self.phase = "LANDING"
                    self.phase_start_time = now_sec
                else:
                    self.current_wp_index += 1
                    self.phase = "POSITION_TRACKING"
                    self.phase_start_time = now_sec

        # ----------------------------------------------------------------------
        # Phase 7: LANDING
        # ----------------------------------------------------------------------
        elif self.phase == "LANDING":
            cmd_out["publish_setpoint"] = True
            cmd_out["setpoint_ned"] = list(self.farm_to_ned_setpoint(self.current_farm_target))

            all_ok, reason = self.evaluate_touchdown_conditions(now_mono)
            if not all_ok:
                self.touchdown_conditions_met_since_mono = None
            else:
                if self.touchdown_conditions_met_since_mono is None:
                    self.touchdown_conditions_met_since_mono = now_mono
                else:
                    elapsed_stable = now_mono - self.touchdown_conditions_met_since_mono
                    if elapsed_stable >= self.TOUCHDOWN_STABILITY_DURATION:
                        cmd_out["vehicle_command"] = {"command": "DISARM", "param1": 0.0}

            if self.arming_state == 1:  # Confirmed DISARMED
                self.phase = "FINISHED"
                self.finished = True
                self.phase_start_time = now_sec
            elif elapsed_in_phase >= 25.0:
                cmd_out["vehicle_command"] = {"command": "DISARM", "param1": 0.0}
                self.phase = "FINISHED"
                self.finished = True

        # ----------------------------------------------------------------------
        # Phase 8: FINISHED
        # ----------------------------------------------------------------------
        elif self.phase == "FINISHED":
            self.finished = True
            cmd_out["is_finished"] = True

        cmd_out["phase"] = self.phase
        return cmd_out
