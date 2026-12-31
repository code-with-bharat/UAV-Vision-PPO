#!/usr/bin/env python3
"""
deterministic_coverage_node.py

Autonomous Deterministic Field Coverage Guidance & Safety Node for PX4 SITL in Gazebo.
Connects the boustrophedon CoveragePlanner and CoordinateTransformer to closed-loop waypoint
guidance with multi-layer safety supervision.

Architecture:
1. Decoupled Core Logic (`DeterministicCoverageCore`):
   - Pure Python state machine and guidance engine.
   - 100% testable offline via mock simulation harness without ROS 2 or PX4.
   - Supports full coverage mission, two-lane verification mode (W0->W1->W2->W3), and single-waypoint mode.
2. ROS 2 Node Wrapper (`DeterministicCoverageNode`):
   - Subscribes to PX4 telemetry (VehicleOdometry, VehicleStatus, VehicleLandDetected, VehicleCommandAck).
   - Strict actuation gating: Actuation publishers are disabled by default.
   - Gated flight setpoints (TrajectorySetpoint, OffboardControlMode, VehicleCommand).
   - Detailed trajectory logging (CSV) and automated mission plotting.
3. State Machine:
   - INITIALIZATION
   - PRESTREAM_SIMULATION
   - TAKEOFF_SIMULATION
   - TAKEOFF_HOLD (altitude stabilization gate)
   - COVERAGE_NAVIGATION
   - TURN_HANDLING
   - WAYPOINT_HOLD (5-second hold at target completion waypoint)
   - MISSION_COMPLETE
   - LANDING_SIMULATION
   - ABORT
   - FINISHED
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

# Import Stage 1 verified modules
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from coverage_planner import CoveragePlanner
from coordinate_transforms import CoordinateTransformer


class DeterministicCoverageCore:
    """
    Core deterministic guidance, state machine, and safety logic.
    Decoupled from ROS 2 communication to enable comprehensive offline mock testing.
    """

    STATES = [
        "INITIALIZATION",
        "PRESTREAM_SIMULATION",
        "TAKEOFF_SIMULATION",
        "TAKEOFF_HOLD",
        "COVERAGE_NAVIGATION",
        "TURN_HANDLING",
        "WAYPOINT_HOLD",
        "MISSION_COMPLETE",
        "LANDING_SIMULATION",
        "ABORT",
        "FINISHED",
    ]

    def __init__(
        self,
        field_origin: Tuple[float, float] = (-18.0, -16.0),
        field_width: float = 36.0,
        field_length: float = 32.0,
        line_spacing: float = 4.0,
        safety_margin: float = 2.0,
        flight_altitude: float = 2.5,
        coverage_angle_deg: float = 0.0,
        spacing_mode: str = "strict",
        spawn_enu: Tuple[float, float, float] = (-20.0, -20.0, 0.0),
        acceptance_radius: float = 0.75,
        cruise_speed: float = 1.0,
        yaw_rate_max_rad_s: float = math.radians(30.0),
        geofence_xy_min: float = -24.0,
        geofence_xy_max: float = 24.0,
        altitude_min: float = 1.5,
        altitude_max: float = 3.5,
        telemetry_timeout_s: float = 0.5,
        status_timeout_s: float = 3.0,
        land_timeout_s: float = 5.0,
        touchdown_stability_duration_s: float = 1.0,
        single_waypoint_mode: bool = False,
        two_lane_mode: bool = False,
        detour_obstacles: bool = False,
        target_waypoint_limit: Optional[int] = None,
        hold_duration_s: float = 5.0,
        takeoff_hold_duration_s: float = 2.0,
    ):
        # 1. Mission Configuration
        self.field_origin = tuple(field_origin)
        self.field_width = float(field_width)
        self.field_length = float(field_length)
        self.line_spacing = float(line_spacing)
        self.safety_margin = float(safety_margin)
        self.flight_altitude = float(flight_altitude)
        self.coverage_angle_deg = float(coverage_angle_deg)
        self.spacing_mode = spacing_mode

        # Mission mode & waypoint limits
        self.detour_obstacles = bool(detour_obstacles)
        if target_waypoint_limit is not None and int(target_waypoint_limit) > 0:
            self.target_waypoint_limit = int(target_waypoint_limit)
        elif bool(two_lane_mode):
            self.target_waypoint_limit = 12 if self.detour_obstacles else 4
        elif bool(single_waypoint_mode):
            self.target_waypoint_limit = 1
        else:
            self.target_waypoint_limit = 999999

        self.single_waypoint_mode = (self.target_waypoint_limit == 1)
        self.two_lane_mode = bool(two_lane_mode) or (self.target_waypoint_limit in [4, 12])
        self.hold_duration_s = float(hold_duration_s)
        self.takeoff_hold_duration_s = float(takeoff_hold_duration_s)

        # 2. Flight & Safety Parameters
        self.spawn_enu = tuple(spawn_enu)
        self.acceptance_radius = float(acceptance_radius)
        self.cruise_speed = float(cruise_speed)
        self.yaw_rate_max = float(yaw_rate_max_rad_s)
        self.geofence_min = float(geofence_xy_min)
        self.geofence_max = float(geofence_xy_max)
        self.altitude_min = float(altitude_min)
        self.altitude_max = float(altitude_max)
        self.telemetry_timeout_s = float(telemetry_timeout_s)
        self.odom_timeout_s = float(telemetry_timeout_s)
        self.status_timeout_s = float(status_timeout_s)
        self.land_timeout_s = float(land_timeout_s)
        self.touchdown_stability_duration_s = float(touchdown_stability_duration_s)

        # 3. Instantiate Planner & Transformer
        self.transformer = CoordinateTransformer(spawn_gazebo_enu=self.spawn_enu)
        self.planner = CoveragePlanner(
            origin=self.field_origin,
            width=self.field_width,
            height=self.field_length,
            coverage_angle_deg=self.coverage_angle_deg,
            line_spacing=self.line_spacing,
            margin=self.safety_margin,
            altitude=self.flight_altitude,
            spacing_mode=self.spacing_mode,
            detour_obstacles=self.detour_obstacles,
        )
        self.plan_result = self.planner.plan(detour_obstacles=self.detour_obstacles)
        self.waypoints = self.plan_result["waypoints"]
        self.num_waypoints = len(self.waypoints)
        if self.num_waypoints == 0:
            raise ValueError("Coverage planner produced 0 waypoints.")

        if self.target_waypoint_limit > self.num_waypoints:
            self.target_waypoint_limit = self.num_waypoints

        # Verify all waypoints satisfy geofence on initialization (NO silent clamping)
        for i, wp in enumerate(self.waypoints):
            if not (self.geofence_min <= wp[0] <= self.geofence_max and
                    self.geofence_min <= wp[1] <= self.geofence_max and
                    self.altitude_min <= wp[2] <= self.altitude_max):
                raise ValueError(
                    f"Planned waypoint {i} at {wp} violates geofence bounds "
                    f"[{self.geofence_min}, {self.geofence_max}] or altitude limits [{self.altitude_min}, {self.altitude_max}]."
                )

        # 4. State Machine Tracking
        self.state = "INITIALIZATION"
        self.state_start_time = 0.0
        self.current_wp_index = 0
        self.waypoints_reached = 0

        # Command & Guidance State: smoothly initialized at spawn position
        self.current_setpoint_enu = np.array([self.spawn_enu[0], self.spawn_enu[1], 0.0], dtype=np.float32)
        self.target_yaw_rad = 0.0
        self.current_cmd_yaw_rad = 0.0

        # Telemetry State (Simulated or Real)
        self.current_pos_enu = np.array([self.spawn_enu[0], self.spawn_enu[1], 0.0], dtype=np.float32)
        self.current_vel_enu = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.current_yaw_rad = 0.0
        self.last_telemetry_time: Optional[float] = None
        self.last_odom_time: Optional[float] = None
        self.last_status_time: Optional[float] = None
        self.last_land_time: Optional[float] = None
        self.is_land_detected = True
        self.arming_state = 1  # 1 = DISARMED, 2 = ARMED
        self.nav_state = 4     # 4 = AUTO_LOITER, 14 = OFFBOARD

        # Safety & Recovery Tracking
        self.touchdown_conditions_met_since: Optional[float] = None
        self.abort_reason: str = ""
        self.prestream_count: int = 0
        self.simulated_flight_distance: float = 0.0
        self.last_pos_for_distance: Optional[np.ndarray] = None

    def update_telemetry(
        self,
        current_time: float,
        pos_enu: np.ndarray,
        vel_enu: np.ndarray,
        yaw_rad: float,
        arming_state: int,
        nav_state: int,
        land_detected: bool,
        odom_time: Optional[float] = None,
        status_time: Optional[float] = None,
        land_time: Optional[float] = None,
    ):
        """Update vehicle telemetry and track flight distance."""
        now = float(current_time)
        self.last_telemetry_time = now
        self.last_odom_time = float(odom_time) if odom_time is not None else now
        self.last_status_time = float(status_time) if status_time is not None else now
        self.last_land_time = float(land_time) if land_time is not None else now
        pos_arr = np.asarray(pos_enu, dtype=np.float32)
        if self.last_pos_for_distance is not None:
            self.simulated_flight_distance += float(np.linalg.norm(pos_arr - self.last_pos_for_distance))
        self.last_pos_for_distance = pos_arr.copy()

        self.current_pos_enu = pos_arr
        self.current_vel_enu = np.asarray(vel_enu, dtype=np.float32)
        self.current_yaw_rad = float(yaw_rad)
        self.arming_state = int(arming_state)
        self.nav_state = int(nav_state)
        self.is_land_detected = bool(land_detected)

    def set_state(self, new_state: str, current_time: float):
        if new_state not in self.STATES:
            raise ValueError(f"Invalid state: {new_state}")
        self.state = new_state
        self.state_start_time = current_time
        self.touchdown_conditions_met_since = None

    def check_safety_watchdogs(self, current_time: float) -> Tuple[bool, str]:
        """Verify multi-channel telemetry freshness, geofence, and altitude limits."""
        # 1. Odometry Freshness (Primary 30-65 Hz loop: limit 0.5s)
        t_odom = self.last_odom_time if self.last_odom_time is not None else self.last_telemetry_time
        if t_odom is None or (current_time - t_odom) > self.odom_timeout_s:
            age = (current_time - t_odom) if t_odom is not None else 999.0
            return False, f"Stale telemetry watchdog breach (odometry: age={age:.3f}s > {self.odom_timeout_s:.3f}s)"

        # 2. VehicleStatus Freshness (Supervisor ~1.2 Hz loop: limit 3.0s)
        if self.last_status_time is not None and (current_time - self.last_status_time) > self.status_timeout_s:
            age = current_time - self.last_status_time
            return False, f"Stale telemetry watchdog breach (status: age={age:.3f}s > {self.status_timeout_s:.3f}s)"

        # 3. VehicleLandDetected Freshness (Land detector ~0.66 Hz loop: limit 5.0s)
        if self.last_land_time is not None and (current_time - self.last_land_time) > self.land_timeout_s:
            age = current_time - self.last_land_time
            return False, f"Stale telemetry watchdog breach (land_detector: age={age:.3f}s > {self.land_timeout_s:.3f}s)"

        # 4. Geofence Horizontal Bounds
        x, y, z = self.current_pos_enu
        if not (self.geofence_min <= x <= self.geofence_max and
                self.geofence_min <= y <= self.geofence_max):
            return False, f"Geofence horizontal violation: pos=[{x:.2f}, {y:.2f}] outside [{self.geofence_min}, {self.geofence_max}]"

        # 5. Altitude Bounds (Checked only when airborne)
        if self.state in ["TAKEOFF_HOLD", "COVERAGE_NAVIGATION", "TURN_HANDLING", "WAYPOINT_HOLD", "MISSION_COMPLETE"]:
            if z < (self.altitude_min - 0.50):
                return False, f"Altitude floor breach: alt={z:.2f}m < {self.altitude_min - 0.50:.2f}m"
            if z > (self.altitude_max + 0.30):
                return False, f"Altitude ceiling breach: alt={z:.2f}m > {self.altitude_max + 0.30:.2f}m"
        elif self.state == "TAKEOFF_SIMULATION":
            if z > (self.altitude_max + 0.30):
                return False, f"Altitude ceiling breach during takeoff: alt={z:.2f}m > {self.altitude_max + 0.30:.2f}m"

        return True, "OK"

    def step(self, current_time: float, dt: float) -> Dict[str, Any]:
        """
        Execute one control cycle of the coverage guidance state machine.
        Returns command setpoints and current mission status.
        """
        dt = max(1e-3, float(dt))

        # Check safety watchdogs
        is_safe, reason = self.check_safety_watchdogs(current_time)
        if not is_safe and self.state not in ["ABORT", "LANDING_SIMULATION", "FINISHED"]:
            self.abort_reason = reason
            self.set_state("ABORT", current_time)

        # State Machine Transitions
        if self.state == "INITIALIZATION":
            self.set_state("PRESTREAM_SIMULATION", current_time)

        elif self.state == "PRESTREAM_SIMULATION":
            self.current_setpoint_enu = np.array([self.spawn_enu[0], self.spawn_enu[1], 0.0], dtype=np.float32)
            self.prestream_count += 1
            if self.prestream_count >= 10:  # Simulated prestream count
                self.set_state("TAKEOFF_SIMULATION", current_time)

        elif self.state == "TAKEOFF_SIMULATION":
            target_z = self.flight_altitude
            current_z = self.current_setpoint_enu[2]
            step_z = min(self.cruise_speed * dt, abs(target_z - current_z))
            self.current_setpoint_enu[2] = current_z + step_z

            # Check if takeoff altitude reached in telemetry
            if self.current_pos_enu[2] >= (self.flight_altitude - 0.20):
                self.set_state("TAKEOFF_HOLD", current_time)

        elif self.state == "TAKEOFF_HOLD":
            # Hold at takeoff altitude to verify stable altitude before translating horizontally
            self.current_setpoint_enu = np.array([self.spawn_enu[0], self.spawn_enu[1], self.flight_altitude], dtype=np.float32)
            alt_stable = (abs(self.current_pos_enu[2] - self.flight_altitude) <= 0.35) and (abs(self.current_vel_enu[2]) <= 0.20)
            elapsed_hold = current_time - self.state_start_time

            if (elapsed_hold >= self.takeoff_hold_duration_s and alt_stable) or (elapsed_hold >= self.takeoff_hold_duration_s + 4.0):
                wp0 = self.waypoints[0]
                self.target_yaw_rad = CoordinateTransformer.compute_bearing_yaw(
                    self.current_pos_enu[:2], wp0[:2], frame="ENU"
                )
                self.set_state("TURN_HANDLING", current_time)

        elif self.state == "TURN_HANDLING":
            yaw_err = (self.target_yaw_rad - self.current_cmd_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            max_dyaw = self.yaw_rate_max * dt
            if abs(yaw_err) <= max_dyaw:
                self.current_cmd_yaw_rad = self.target_yaw_rad
            else:
                self.current_cmd_yaw_rad += math.copysign(max_dyaw, yaw_err)

            if abs(yaw_err) <= math.radians(10.0):
                self.set_state("COVERAGE_NAVIGATION", current_time)

        elif self.state == "COVERAGE_NAVIGATION":
            target_wp = self.waypoints[self.current_wp_index]
            dist_to_wp = float(np.linalg.norm(self.current_pos_enu - target_wp))

            # Step setpoint smoothly toward target waypoint (bounded by cruise_speed * dt)
            delta = target_wp - self.current_setpoint_enu
            dist_setpoint = float(np.linalg.norm(delta))
            if dist_setpoint > 1e-4:
                step_dist = min(self.cruise_speed * dt, dist_setpoint)
                self.current_setpoint_enu += (delta / dist_setpoint) * step_dist

            # Check waypoint acceptance radius
            if dist_to_wp <= self.acceptance_radius:
                self.waypoints_reached += 1
                if (self.current_wp_index + 1 >= self.target_waypoint_limit) or (self.current_wp_index + 1 >= self.num_waypoints):
                    # Target limit reached: hold at this waypoint
                    self.set_state("WAYPOINT_HOLD", current_time)
                else:
                    self.current_wp_index += 1
                    next_wp = self.waypoints[self.current_wp_index]
                    self.target_yaw_rad = CoordinateTransformer.compute_bearing_yaw(
                        target_wp[:2], next_wp[:2], frame="ENU"
                    )
                    self.set_state("TURN_HANDLING", current_time)

        elif self.state == "WAYPOINT_HOLD":
            target_wp = self.waypoints[self.current_wp_index]
            self.current_setpoint_enu = target_wp.copy()
            if (current_time - self.state_start_time) >= self.hold_duration_s:
                self.set_state("MISSION_COMPLETE", current_time)

        elif self.state == "MISSION_COMPLETE":
            self.set_state("LANDING_SIMULATION", current_time)

        elif self.state == "ABORT":
            self.set_state("LANDING_SIMULATION", current_time)

        elif self.state == "LANDING_SIMULATION":
            # Descend setpoint toward ground level
            current_z = self.current_setpoint_enu[2]
            step_z = min(0.50 * dt, current_z)  # 0.5 m/s descent
            self.current_setpoint_enu[2] = max(0.0, current_z - step_z)

            # Touchdown Stability Gate (All conditions must hold for stability duration)
            current_alt = self.current_pos_enu[2]
            horiz_vel = float(np.linalg.norm(self.current_vel_enu[:2]))
            vert_vel = abs(float(self.current_vel_enu[2]))

            touchdown_valid = (
                current_alt <= 0.35 and
                horiz_vel <= 0.15 and
                vert_vel <= 0.15 and
                self.is_land_detected is True
            )

            if touchdown_valid:
                if self.touchdown_conditions_met_since is None:
                    self.touchdown_conditions_met_since = current_time
                elif (current_time - self.touchdown_conditions_met_since) >= self.touchdown_stability_duration_s:
                    if self.arming_state == 1:  # DISARMED
                        self.set_state("FINISHED", current_time)
            else:
                self.touchdown_conditions_met_since = None

            # Hard timeout on landing recovery (30s max)
            if (current_time - self.state_start_time) >= 30.0 and self.arming_state == 1:
                self.set_state("FINISHED", current_time)

        # Convert commanded setpoint into Project NEU and PX4 Local NED
        setpoint_neu = self.transformer.gazebo_enu_to_project_neu(self.current_setpoint_enu)
        setpoint_ned = self.transformer.project_neu_to_px4_ned(setpoint_neu)

        active_wp = (
            self.waypoints[self.current_wp_index]
            if self.current_wp_index < self.num_waypoints
            else self.waypoints[-1]
        )
        dist_to_active = float(np.linalg.norm(self.current_pos_enu - active_wp))

        return {
            "state": self.state,
            "current_wp_index": self.current_wp_index,
            "waypoints_reached": self.waypoints_reached,
            "total_waypoints": self.num_waypoints,
            "dist_to_active_wp_m": dist_to_active,
            "active_waypoint_enu": active_wp,
            "setpoint_enu": self.current_setpoint_enu.copy(),
            "setpoint_neu": setpoint_neu,
            "setpoint_ned": setpoint_ned,
            "target_yaw_rad": self.current_cmd_yaw_rad,
            "abort_reason": self.abort_reason,
            "is_finished": (self.state == "FINISHED"),
            "simulated_flight_distance_m": self.simulated_flight_distance,
        }


# ==============================================================================
# ROS 2 NODE WRAPPER: DeterministicCoverageNode
# ==============================================================================

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from px4_msgs.msg import (
        VehicleOdometry,
        VehicleStatus,
        VehicleLandDetected,
        VehicleCommand,
        VehicleCommandAck,
        OffboardControlMode,
        TrajectorySetpoint,
    )
    HAVE_ROS2 = True
except ImportError:
    HAVE_ROS2 = False


if HAVE_ROS2:
    class DeterministicCoverageNode(Node):
        """
        ROS 2 Node for Deterministic UAV Field Coverage in Gazebo with PX4 SITL.
        Features strict actuation gating (enable_actuation=False by default) to guarantee
        zero unintended movement or setpoint publication during inspection and testing.
        """

        ODOM_TOPIC = "/fmu/out/vehicle_odometry"
        STATUS_TOPIC = "/fmu/out/vehicle_status_v4"
        LAND_DETECTED_TOPIC = "/fmu/out/vehicle_land_detected"
        COMMAND_ACK_TOPIC = "/fmu/out/vehicle_command_ack_v1"

        def __init__(self):
            super().__init__("deterministic_coverage_node")

            # Declare ROS 2 parameters
            self.declare_parameter("enable_actuation", False)
            self.declare_parameter("single_waypoint_mode", False)
            self.declare_parameter("two_lane_mode", False)
            self.declare_parameter("detour_obstacles", True)
            self.declare_parameter("target_waypoint_limit", 0)
            self.declare_parameter("hold_duration_s", 5.0)
            self.declare_parameter("field_origin_x", -18.0)
            self.declare_parameter("field_origin_y", -16.0)
            self.declare_parameter("field_width", 36.0)
            self.declare_parameter("field_length", 32.0)
            self.declare_parameter("line_spacing", 4.0)
            self.declare_parameter("safety_margin", 2.0)
            self.declare_parameter("flight_altitude", 2.5)
            self.declare_parameter("cruise_speed", 1.0)
            self.declare_parameter("acceptance_radius", 0.75)
            self.declare_parameter("log_file_path", "")
            self.declare_parameter("plot_file_path", "")

            self.enable_actuation = bool(self.get_parameter("enable_actuation").value)
            self.single_waypoint_mode = bool(self.get_parameter("single_waypoint_mode").value)
            self.two_lane_mode = bool(self.get_parameter("two_lane_mode").value)
            self.detour_obstacles = bool(self.get_parameter("detour_obstacles").value)
            self.target_waypoint_limit = int(self.get_parameter("target_waypoint_limit").value)
            self.hold_duration_s = float(self.get_parameter("hold_duration_s").value)
            origin_x = float(self.get_parameter("field_origin_x").value)
            origin_y = float(self.get_parameter("field_origin_y").value)
            width = float(self.get_parameter("field_width").value)
            length = float(self.get_parameter("field_length").value)
            spacing = float(self.get_parameter("line_spacing").value)
            margin = float(self.get_parameter("safety_margin").value)
            alt = float(self.get_parameter("flight_altitude").value)
            speed = float(self.get_parameter("cruise_speed").value)
            radius = float(self.get_parameter("acceptance_radius").value)

            log_param = str(self.get_parameter("log_file_path").value)
            plot_param = str(self.get_parameter("plot_file_path").value)
            if log_param:
                self.log_file_path = log_param
            else:
                self.log_file_path = "/home/bharat/ros2_px4_ws/stage3c_flight_log.csv" if (self.two_lane_mode or self.target_waypoint_limit in [4, 12]) else "/home/bharat/ros2_px4_ws/stage3b_flight_log.csv"

            if plot_param:
                self.plot_file_path = plot_param
            else:
                self.plot_file_path = "/home/bharat/ros2_px4_ws/stage3c_trajectory_plot.png" if (self.two_lane_mode or self.target_waypoint_limit in [4, 12]) else "/home/bharat/ros2_px4_ws/stage3b_trajectory_plot.png"

            # Initialize Core
            self.core = DeterministicCoverageCore(
                field_origin=(origin_x, origin_y),
                field_width=width,
                field_length=length,
                line_spacing=spacing,
                safety_margin=margin,
                flight_altitude=alt,
                cruise_speed=speed,
                acceptance_radius=radius,
                single_waypoint_mode=self.single_waypoint_mode,
                two_lane_mode=self.two_lane_mode,
                detour_obstacles=self.detour_obstacles,
                target_waypoint_limit=self.target_waypoint_limit,
                hold_duration_s=self.hold_duration_s,
            )
            self.transformer = self.core.transformer

            mode_str = "Two-Lane (W0-W3)" if self.core.two_lane_mode else ("Single Waypoint (W0)" if self.core.single_waypoint_mode else f"Target Limit {self.core.target_waypoint_limit}")
            self.get_logger().info("======================================================")
            self.get_logger().info("  Deterministic Coverage Guidance & Safety Node")
            self.get_logger().info(f"  Mission Mode: {mode_str} (Target Waypoint Limit: {self.core.target_waypoint_limit})")
            self.get_logger().info(f"  Field: Origin=({origin_x}, {origin_y}), Size=({width}x{length})m")
            self.get_logger().info(f"  Hold Duration: {self.hold_duration_s:.1f}s at completion")
            self.get_logger().info(f"  Actuation Gate: enable_actuation = {self.enable_actuation}")
            if not self.enable_actuation:
                self.get_logger().warn("  [SAFETY INTERLOCK ACTIVE] ACTUATION DISABLED.")
                self.get_logger().warn("  Zero command publishers will be registered.")
            else:
                self.get_logger().info("  [ACTUATION ENABLED] Command publishers will be registered.")
            self.get_logger().info("======================================================")

            # Strict Actuation Gating:
            # If actuation is disabled, do NOT register publishers!
            if self.enable_actuation:
                self.trajectory_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10)
                self.offboard_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", 10)
                self.vehicle_cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", 10)
                self.get_logger().warn("Actuation publishers REGISTERED (Flight authority ENABLED).")
            else:
                self.trajectory_pub = None
                self.offboard_pub = None
                self.vehicle_cmd_pub = None
                self.get_logger().info("Telemetry-Only Mode: Zero command publishers created.")

            # Telemetry Subscriptions (QoS: Best Effort, Keep Last 10)
            px4_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
            )

            self.odom_sub = self.create_subscription(
                VehicleOdometry, self.ODOM_TOPIC, self.odometry_callback, px4_qos
            )
            self.status_sub = self.create_subscription(
                VehicleStatus, self.STATUS_TOPIC, self.status_callback, px4_qos
            )
            self.land_sub = self.create_subscription(
                VehicleLandDetected, self.LAND_DETECTED_TOPIC, self.land_callback, px4_qos
            )
            self.ack_sub = self.create_subscription(
                VehicleCommandAck, self.COMMAND_ACK_TOPIC, self.command_ack_callback, px4_qos
            )

            # Telemetry Metrics Tracking
            self.odom_count = 0
            self.status_count = 0
            self.land_count = 0
            self.ack_count = 0
            self.last_odom_mono = 0.0
            self.last_status_mono = 0.0
            self.last_land_mono = 0.0
            self.last_px4_timestamp_us = 0

            # State cache
            self.arming_state = 1  # 1=Disarmed, 2=Armed
            self.nav_state = 4     # 4=Hold
            self.is_landed = True
            self.ground_contact = True
            self.current_pos_enu = np.array([-20.0, -20.0, 0.0], dtype=np.float32)
            self.current_vel_enu = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            self.current_yaw_enu = 0.0

            # Actuation Flight Control Phase Tracking
            self.flight_phase = "PRESTREAM"  # PRESTREAM -> WAIT_OFFBOARD -> WAIT_ARM -> FLYING -> LANDING -> FINISHED
            self.prestream_setpoints_sent = 0
            self.last_cmd_sent_mono = 0.0
            self.flight_start_mono: Optional[float] = None
            self.touchdown_met_since_mono: Optional[float] = None
            self.last_touchdown_refusal_mono = 0.0
            self.turn_start_mono: float = 0.0
            self.turn_target_wp: int = 0

            # Comprehensive Flight Metrics Recording
            self.metrics: Dict[str, Any] = {
                "initial_pos_enu": None,
                "takeoff_altitude_m": None,
                "waypoints_visited": {},      # wp_index -> Dict of metrics
                "turn_durations_s": {},        # wp_index -> duration
                "segment_headings_deg": {},
                "max_altitude_m": -999.0,
                "max_horizontal_deviation_m": 0.0,
                "flight_duration_s": 0.0,
                "hold_completed": False,
                "hold_waypoint_index": None,
                "landing_result": "PENDING",
                "disarm_confirmed": False,
                "safety_events": [],
                "nav_state_transitions": [],
                "final_result": "PENDING",
                "total_trajectory_distance_m": 0.0,
                # Backwards-compatible fields for single-waypoint mode
                "actual_w0_reached_enu": None,
                "position_tracking_error_w0_m": None,
                "time_to_w0_s": 0.0,
            }
            self.trajectory_history: List[Dict] = []
            self.mission_finished = False

            # Timers
            self.timer = self.create_timer(0.1, self.control_loop)       # 10 Hz Control Loop
            self.diag_timer = self.create_timer(1.0, self.diagnostic_log) # 1 Hz Diagnostics

            self.start_mono = time.monotonic()
            self.last_diag_mono = self.start_mono
            self.last_diag_odom_count = 0
            self.last_diag_status_count = 0
            self.last_diag_land_count = 0

        def now_us(self) -> int:
            return int(self.get_clock().now().nanoseconds // 1000)

        def publish_offboard_control_mode(self):
            if self.offboard_pub is None:
                return
            msg = OffboardControlMode()
            msg.timestamp = self.now_us()
            msg.position = True
            msg.velocity = False
            msg.acceleration = False
            msg.attitude = False
            msg.body_rate = False
            self.offboard_pub.publish(msg)

        def publish_trajectory_setpoint(self, pos_ned: np.ndarray, yaw_ned: float):
            if self.trajectory_pub is None:
                return
            msg = TrajectorySetpoint()
            msg.timestamp = self.now_us()
            msg.position = [float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2])]
            msg.yaw = float(yaw_ned)
            msg.velocity = [float("nan"), float("nan"), float("nan")]
            msg.acceleration = [float("nan"), float("nan"), float("nan")]
            msg.jerk = [float("nan"), float("nan"), float("nan")]
            self.trajectory_pub.publish(msg)

        def send_vehicle_command(self, command: int, param1: float = 0.0, param2: float = 0.0):
            if self.vehicle_cmd_pub is None:
                return
            msg = VehicleCommand()
            msg.timestamp = self.now_us()
            msg.param1 = float(param1)
            msg.param2 = float(param2)
            msg.command = int(command)
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True
            self.vehicle_cmd_pub.publish(msg)

        def command_ack_callback(self, msg: VehicleCommandAck):
            self.ack_count += 1
            res_str = "ACCEPTED" if msg.result == 0 else f"RESULT_{msg.result}"
            self.get_logger().info(f"CommandAck: cmd={msg.command} -> {res_str}")

        def odometry_callback(self, msg: VehicleOdometry):
            now_mono = time.monotonic()
            self.last_odom_mono = now_mono
            self.odom_count += 1
            self.last_px4_timestamp_us = msg.timestamp

            pos_ned = np.array([msg.position[0], msg.position[1], msg.position[2]], dtype=np.float32)
            self.current_pos_enu = CoordinateTransformer.ned_to_enu(pos_ned, spawn_enu=self.core.spawn_enu)

            vel_ned = np.array([msg.velocity[0], msg.velocity[1], msg.velocity[2]], dtype=np.float32)
            self.current_vel_enu = np.array([vel_ned[1], vel_ned[0], -vel_ned[2]], dtype=np.float32)

            q = msg.q
            siny_cosp = 2.0 * (q[0] * q[3] + q[1] * q[2])
            cosy_cosp = 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3])
            yaw_ned = math.atan2(siny_cosp, cosy_cosp)
            self.current_yaw_enu = CoordinateTransformer.ned_to_enu_yaw(yaw_ned)

            if self.metrics["initial_pos_enu"] is None:
                self.metrics["initial_pos_enu"] = [float(x) for x in self.current_pos_enu]

            self.core.update_telemetry(
                current_time=now_mono,
                pos_enu=self.current_pos_enu,
                vel_enu=self.current_vel_enu,
                yaw_rad=self.current_yaw_enu,
                arming_state=self.arming_state,
                nav_state=self.nav_state,
                land_detected=self.is_landed,
                odom_time=self.last_odom_mono,
                status_time=self.last_status_mono if self.status_count > 0 else None,
                land_time=self.last_land_mono if self.land_count > 0 else None,
            )

        def status_callback(self, msg: VehicleStatus):
            now_mono = time.monotonic()
            self.last_status_mono = now_mono
            self.status_count += 1
            old_nav = self.nav_state
            self.arming_state = msg.arming_state
            self.nav_state = msg.nav_state
            self.core.last_status_time = self.last_status_mono

            if old_nav != self.nav_state:
                transition = f"t={now_mono - self.start_mono:.2f}s: nav_state {old_nav} -> {self.nav_state}"
                self.metrics["nav_state_transitions"].append(transition)
                self.get_logger().info(f"[NAV STATE TRANSITION] {transition}")

        def land_callback(self, msg: VehicleLandDetected):
            self.last_land_mono = time.monotonic()
            self.land_count += 1
            self.is_landed = bool(msg.landed)
            self.ground_contact = bool(msg.ground_contact)
            self.core.last_land_time = self.last_land_mono

        def control_loop(self):
            if self.mission_finished:
                return

            now_mono = time.monotonic()

            # -------------------------------------------------------------
            # Telemetry-Only Mode
            # -------------------------------------------------------------
            if not self.enable_actuation:
                if self.odom_count > 0:
                    safe, reason = self.core.check_safety_watchdogs(now_mono)
                    if not safe and self.core.state != "ABORT":
                        self.get_logger().warn(f"[Safety Supervisor in Telemetry Mode] Watchdog condition: {reason}")
                return

            # -------------------------------------------------------------
            # Live Actuation Flight Control
            # -------------------------------------------------------------
            if self.odom_count == 0:
                if (now_mono - self.start_mono) % 2.0 < 0.1:
                    self.get_logger().info("Waiting for VehicleOdometry telemetry before initiating prestream...")
                return

            # Safety Watchdog Verification
            safe, reason = self.core.check_safety_watchdogs(now_mono)
            if not safe and self.flight_phase not in ["LANDING", "FINISHED"]:
                self.get_logger().error(f"SAFETY WATCHDOG BREACH: {reason}! Triggering immediate ABORT.")
                self.metrics["safety_events"].append(f"t={now_mono - self.start_mono:.2f}s: WATCHDOG_BREACH: {reason}")
                self.core.abort_reason = reason
                self.core.set_state("ABORT", now_mono)
                self.flight_phase = "LANDING"
                self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                return

            # Always publish OffboardControlMode in active flight phases
            if self.flight_phase in ["PRESTREAM", "WAIT_OFFBOARD", "WAIT_ARM", "FLYING"]:
                self.publish_offboard_control_mode()

            # Track peak altitude
            current_alt = float(self.current_pos_enu[2])
            if current_alt > float(self.metrics["max_altitude_m"]):
                self.metrics["max_altitude_m"] = current_alt

            # 1. PRESTREAM Phase
            if self.flight_phase == "PRESTREAM":
                pos_ned = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                self.publish_trajectory_setpoint(pos_ned, 0.0)
                self.prestream_setpoints_sent += 1

                if self.prestream_setpoints_sent >= 20:
                    self.get_logger().info("Prestream complete (>= 20 setpoints). Requesting OFFBOARD mode.")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
                    self.flight_phase = "WAIT_OFFBOARD"
                    self.last_cmd_sent_mono = now_mono

            # 2. WAIT_OFFBOARD Phase
            elif self.flight_phase == "WAIT_OFFBOARD":
                pos_ned = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                self.publish_trajectory_setpoint(pos_ned, 0.0)

                if self.nav_state == 14:  # NAVIGATION_STATE_OFFBOARD confirmed
                    self.get_logger().info("OFFBOARD mode confirmed (nav_state=14). Sending ARM command.")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
                    self.flight_phase = "WAIT_ARM"
                    self.last_cmd_sent_mono = now_mono
                elif (now_mono - self.last_cmd_sent_mono) >= 1.5:
                    self.get_logger().info("Re-requesting OFFBOARD mode...")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, param1=1.0, param2=6.0)
                    self.last_cmd_sent_mono = now_mono

            # 3. WAIT_ARM Phase
            elif self.flight_phase == "WAIT_ARM":
                pos_ned = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                self.publish_trajectory_setpoint(pos_ned, 0.0)

                if self.arming_state == 2:  # ARMING_STATE_ARMED confirmed
                    self.get_logger().info("ARM confirmed (arming_state=2)! Initiating takeoff climb.")
                    self.flight_start_mono = now_mono
                    self.core.set_state("TAKEOFF_SIMULATION", now_mono)
                    self.flight_phase = "FLYING"
                elif (now_mono - self.last_cmd_sent_mono) >= 1.5:
                    self.get_logger().info("Re-sending ARM command...")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=1.0)
                    self.last_cmd_sent_mono = now_mono

            # 4. FLYING Phase (Takeoff, Stabilization, Turns, Navigation, Holds)
            elif self.flight_phase == "FLYING":
                prev_core_state = self.core.state
                prev_wp_index = self.core.current_wp_index
                prev_reached_count = self.core.waypoints_reached

                out = self.core.step(now_mono, 0.1)

                sp_ned = out["setpoint_ned"]
                yaw_ned = CoordinateTransformer.enu_to_ned_yaw(out["target_yaw_rad"])
                self.publish_trajectory_setpoint(sp_ned, yaw_ned)

                # Track takeoff completion
                if prev_core_state == "TAKEOFF_SIMULATION" and out["state"] == "TAKEOFF_HOLD":
                    self.metrics["takeoff_altitude_m"] = current_alt
                    self.get_logger().info(f"Takeoff target reached: Alt={current_alt:.2f}m. Stabilizing altitude...")

                # Track Turn transitions and durations
                if prev_core_state != "TURN_HANDLING" and out["state"] == "TURN_HANDLING":
                    self.turn_start_mono = now_mono
                    self.turn_target_wp = self.core.current_wp_index
                elif prev_core_state == "TURN_HANDLING" and out["state"] != "TURN_HANDLING":
                    t_turn = now_mono - getattr(self, "turn_start_mono", now_mono)
                    wp_t = getattr(self, "turn_target_wp", self.core.current_wp_index)
                    self.metrics["turn_durations_s"][wp_t] = t_turn
                    self.get_logger().info(f"Turn transition toward W{wp_t} complete in {t_turn:.2f}s.")

                # Track Waypoint Arrivals
                if self.core.waypoints_reached > prev_reached_count:
                    wp_idx = prev_wp_index
                    target_wp = self.core.waypoints[wp_idx]
                    dist_to_target = float(np.linalg.norm(self.current_pos_enu - target_wp))
                    t_arrival = now_mono - (self.flight_start_mono or self.start_mono)
                    deg_heading = math.degrees(self.current_yaw_enu)

                    self.metrics["waypoints_visited"][wp_idx] = {
                        "index": wp_idx,
                        "planned_enu": [float(x) for x in target_wp],
                        "actual_enu": [float(x) for x in self.current_pos_enu],
                        "error_m": dist_to_target,
                        "arrival_time_s": t_arrival,
                        "heading_deg": deg_heading,
                    }
                    self.get_logger().info(
                        f"WAYPOINT W{wp_idx} REACHED! Pos={self.current_pos_enu[:3].tolist()} | "
                        f"Error={dist_to_target:.3f}m (<= {self.core.acceptance_radius:.2f}m) | Time={t_arrival:.1f}s | "
                        f"Heading={deg_heading:.1f} deg"
                    )

                    # Backwards compatibility
                    if wp_idx == 0:
                        self.metrics["actual_w0_reached_enu"] = [float(x) for x in self.current_pos_enu]
                        self.metrics["position_tracking_error_w0_m"] = dist_to_target
                        self.metrics["time_to_w0_s"] = t_arrival

                # Track Cross-track deviation on current active segment
                if self.core.state == "COVERAGE_NAVIGATION":
                    active_idx = self.core.current_wp_index
                    if active_idx == 0:
                        p_start = self.core.spawn_enu[:2]
                        p_end = self.core.waypoints[0][:2]
                    else:
                        p_start = self.core.waypoints[active_idx - 1][:2]
                        p_end = self.core.waypoints[active_idx][:2]

                    lx = float(p_end[0] - p_start[0])
                    ly = float(p_end[1] - p_start[1])
                    seg_len = math.sqrt(lx * lx + ly * ly)
                    if seg_len > 1e-3:
                        dx = float(self.current_pos_enu[0] - p_start[0])
                        dy = float(self.current_pos_enu[1] - p_start[1])
                        cross_val = abs(lx * dy - ly * dx) / seg_len
                        if cross_val > float(self.metrics["max_horizontal_deviation_m"]):
                            self.metrics["max_horizontal_deviation_m"] = cross_val

                # Check if hold completed and mission finished route
                if out["state"] == "MISSION_COMPLETE":
                    self.metrics["hold_completed"] = True
                    self.metrics["hold_waypoint_index"] = self.core.current_wp_index
                    self.get_logger().info(f"5-second hold at W{self.core.current_wp_index} COMPLETED! Initiating automated landing.")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self.flight_phase = "LANDING"
                    self.last_cmd_sent_mono = now_mono
                    self.core.set_state("LANDING_SIMULATION", now_mono)

            # 5. LANDING Phase
            elif self.flight_phase == "LANDING":
                out = self.core.step(now_mono, 0.1)

                # If PX4 has not entered AUTO_LAND (18), re-send NAV_LAND every 2.0s
                if self.nav_state != 18 and (now_mono - self.last_cmd_sent_mono) >= 2.0:
                    self.get_logger().warn(f"Re-sending VEHICLE_CMD_NAV_LAND (nav_state={self.nav_state})...")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self.last_cmd_sent_mono = now_mono

                # Stream descent setpoints if still in offboard
                if self.nav_state == 14:
                    self.publish_offboard_control_mode()
                    sp_ned = out["setpoint_ned"]
                    yaw_ned = CoordinateTransformer.enu_to_ned_yaw(out["target_yaw_rad"])
                    self.publish_trajectory_setpoint(sp_ned, yaw_ned)

                # Multi-criteria persistent touchdown verification
                horiz_vel = float(np.linalg.norm(self.current_vel_enu[:2]))
                vert_vel = abs(float(self.current_vel_enu[2]))
                touchdown_valid = (
                    current_alt <= 0.35 and
                    horiz_vel <= 0.15 and
                    vert_vel <= 0.15 and
                    self.is_landed is True
                )

                if touchdown_valid:
                    if self.touchdown_met_since_mono is None:
                        self.touchdown_met_since_mono = now_mono
                        self.get_logger().info(f"Touchdown conditions met (alt={current_alt:.2f}m). Accumulating stability...")
                    elif (now_mono - self.touchdown_met_since_mono) >= 1.0:
                        # Touchdown verified continuously for >= 1.0s
                        if self.arming_state == 2 and (now_mono - self.last_cmd_sent_mono) >= 1.5:
                            self.get_logger().info("Touchdown stable for >= 1.0s. Sending explicit DISARM.")
                            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, param1=0.0)
                            self.last_cmd_sent_mono = now_mono
                else:
                    self.touchdown_met_since_mono = None

                # Confirmation of Disarm
                if self.arming_state == 1:
                    self.metrics["disarm_confirmed"] = True
                    self.metrics["landing_result"] = "TOUCHDOWN_AND_DISARM_VERIFIED"
                    self.get_logger().info(f"Landing confirmed: Vehicle EXPLICITLY DISARMED at alt={current_alt:.2f}m.")
                    self.flight_phase = "FINISHED"
                    self.core.set_state("FINISHED", now_mono)
                    self.finish_mission()

            # Record flight history row for logging and plotting
            setpoint_enu = self.core.current_setpoint_enu
            self.trajectory_history.append({
                "timestamp": now_mono - self.start_mono,
                "x_enu": float(self.current_pos_enu[0]),
                "y_enu": float(self.current_pos_enu[1]),
                "z_enu": float(self.current_pos_enu[2]),
                "vx_enu": float(self.current_vel_enu[0]),
                "vy_enu": float(self.current_vel_enu[1]),
                "vz_enu": float(self.current_vel_enu[2]),
                "yaw_enu": float(self.current_yaw_enu),
                "sp_x_enu": float(setpoint_enu[0]),
                "sp_y_enu": float(setpoint_enu[1]),
                "sp_z_enu": float(setpoint_enu[2]),
                "core_state": self.core.state,
                "nav_state": int(self.nav_state),
                "arming_state": int(self.arming_state),
                "land_detected": bool(self.is_landed),
            })

        def diagnostic_log(self):
            now_mono = time.monotonic()
            dt = now_mono - self.last_diag_mono
            if dt <= 0.0:
                dt = 1.0

            odom_hz = (self.odom_count - self.last_diag_odom_count) / dt
            status_hz = (self.status_count - self.last_diag_status_count) / dt
            land_hz = (self.land_count - self.last_diag_land_count) / dt

            self.last_diag_mono = now_mono
            self.last_diag_odom_count = self.odom_count
            self.last_diag_status_count = self.status_count
            self.last_diag_land_count = self.land_count

            odom_age = (now_mono - self.last_odom_mono) if self.odom_count > 0 else 999.0
            status_age = (now_mono - self.last_status_mono) if self.status_count > 0 else 999.0
            land_age = (now_mono - self.last_land_mono) if self.land_count > 0 else 999.0

            arm_str = "ARMED (2)" if self.arming_state == 2 else "DISARMED (1)"
            nav_str = "OFFBOARD (14)" if self.nav_state == 14 else ("AUTO_LAND (18)" if self.nav_state == 18 else f"MODE_{self.nav_state}")
            tag_str = "STAGE 3C" if self.core.two_lane_mode else ("STAGE 3B" if self.core.single_waypoint_mode else "COVERAGE")

            self.get_logger().info(
                f"[{tag_str} FLIGHT] Core: {self.core.state:18s} | Phase: {self.flight_phase:10s} | "
                f"State: {arm_str}, {nav_str}, Landed={self.is_landed} | "
                f"Pos ENU: [{self.current_pos_enu[0]:6.2f}, {self.current_pos_enu[1]:6.2f}, {self.current_pos_enu[2]:6.2f}] | "
                f"Odom: {odom_hz:4.1f}Hz ({odom_age:.2f}s)"
            )

        def finish_mission(self):
            if self.mission_finished:
                return
            self.mission_finished = True
            self.timer.cancel()
            self.diag_timer.cancel()

            end_mono = time.monotonic()
            duration = end_mono - (self.flight_start_mono if self.flight_start_mono else self.start_mono)
            self.metrics["flight_duration_s"] = duration
            self.metrics["total_trajectory_distance_m"] = self.core.simulated_flight_distance

            # Determine strictly one of: SUCCESS, FAILED, ABORTED
            target_count = self.core.target_waypoint_limit
            all_wps_ok = len(self.metrics["waypoints_visited"]) >= target_count
            for idx, wp_info in self.metrics["waypoints_visited"].items():
                if wp_info["error_m"] > self.core.acceptance_radius:
                    all_wps_ok = False

            if self.core.abort_reason != "":
                self.metrics["final_result"] = "ABORTED"
            elif (
                all_wps_ok and
                self.metrics["hold_completed"] is True and
                self.metrics["disarm_confirmed"] is True
            ):
                self.metrics["final_result"] = "SUCCESS"
            else:
                self.metrics["final_result"] = "FAILED"

            self.print_summary()
            self.save_csv_log()
            self.generate_trajectory_plot()
            rclpy.shutdown()

        def print_summary(self):
            res = self.metrics["final_result"]
            init_pos = self.metrics["initial_pos_enu"]
            tag_str = "STAGE 3C TWO-LANE" if self.core.two_lane_mode else ("STAGE 3B SINGLE-WAYPOINT" if self.core.single_waypoint_mode else "COVERAGE MISSION")

            self.get_logger().info("======================================================")
            self.get_logger().info(f"       {tag_str} MISSION RESULT: {res}               ")
            self.get_logger().info("======================================================")
            self.get_logger().info(f"Final Result:              {res}")
            self.get_logger().info(f"Initial Position ENU:      {init_pos}")
            self.get_logger().info(f"Takeoff Altitude:          {self.metrics['takeoff_altitude_m']} m")
            self.get_logger().info(f"Target Waypoints Limit:    {self.core.target_waypoint_limit}")
            self.get_logger().info(f"Waypoints Reached Count:   {len(self.metrics['waypoints_visited'])} / {self.core.target_waypoint_limit}")

            for idx in sorted(self.metrics["waypoints_visited"].keys()):
                wp_data = self.metrics["waypoints_visited"][idx]
                pl = wp_data["planned_enu"]
                ac = wp_data["actual_enu"]
                err = wp_data["error_m"]
                t_arr = wp_data["arrival_time_s"]
                hdg = wp_data.get("heading_deg", 0.0)
                self.get_logger().info(
                    f"  -> Waypoint W{idx}: Planned=[{pl[0]:.2f}, {pl[1]:.2f}, {pl[2]:.2f}] | "
                    f"Actual=[{ac[0]:.2f}, {ac[1]:.2f}, {ac[2]:.2f}] | Error={err:.3f}m | Time={t_arr:.1f}s | Heading={hdg:.1f} deg"
                )

            for wp_t, dur in sorted(self.metrics["turn_durations_s"].items()):
                self.get_logger().info(f"  -> Turn Transition to W{wp_t}: Duration={dur:.2f} s")

            self.get_logger().info(f"Maximum Altitude:          {self.metrics['max_altitude_m']:.2f} m")
            self.get_logger().info(f"Max Horizontal Deviation:  {self.metrics['max_horizontal_deviation_m']:.2f} m")
            self.get_logger().info(f"Flight Duration:           {self.metrics['flight_duration_s']:.2f} s")
            self.get_logger().info(f"Hold Completed:            {self.metrics['hold_completed']} (at W{self.metrics['hold_waypoint_index']})")
            self.get_logger().info(f"Landing Result:            {self.metrics['landing_result']}")
            self.get_logger().info(f"Disarm Confirmation:       {self.metrics['disarm_confirmed']}")
            self.get_logger().info(f"Total Trajectory Traveled: {self.metrics['total_trajectory_distance_m']:.2f} m")
            if self.core.abort_reason:
                self.get_logger().error(f"Abort Reason:              {self.core.abort_reason}")
            self.get_logger().info("======================================================")

        def save_csv_log(self):
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.log_file_path)), exist_ok=True)
                with open(self.log_file_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=[
                        "timestamp", "x_enu", "y_enu", "z_enu",
                        "vx_enu", "vy_enu", "vz_enu", "yaw_enu",
                        "sp_x_enu", "sp_y_enu", "sp_z_enu",
                        "core_state", "nav_state", "arming_state", "land_detected",
                    ])
                    writer.writeheader()
                    for row in self.trajectory_history:
                        writer.writerow(row)
                self.get_logger().info(f"Flight trajectory log written to: {self.log_file_path} ({len(self.trajectory_history)} rows)")
            except Exception as e:
                self.get_logger().error(f"Failed to save CSV log: {e}")

        def generate_trajectory_plot(self):
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from mpl_toolkits.mplot3d import Axes3D

                if len(self.trajectory_history) == 0:
                    return

                t = [r["timestamp"] for r in self.trajectory_history]
                x = [r["x_enu"] for r in self.trajectory_history]
                y = [r["y_enu"] for r in self.trajectory_history]
                z = [r["z_enu"] for r in self.trajectory_history]
                sp_x = [r["sp_x_enu"] for r in self.trajectory_history]
                sp_y = [r["sp_y_enu"] for r in self.trajectory_history]
                sp_z = [r["sp_z_enu"] for r in self.trajectory_history]
                v_xy = [math.sqrt(r["vx_enu"]**2 + r["vy_enu"]**2) for r in self.trajectory_history]
                yaws_deg = [math.degrees(r["yaw_enu"]) for r in self.trajectory_history]

                fig = plt.figure(figsize=(16, 12))
                tag_title = "Stage 3C Two-Lane" if self.core.two_lane_mode else ("Stage 3B Single-Waypoint" if self.core.single_waypoint_mode else "Coverage Mission")
                fig.suptitle(f"{tag_title} Flight Test Result: {self.metrics['final_result']}", fontsize=16, fontweight="bold")

                # Subplot 1: 3D Trajectory Profile
                ax1 = fig.add_subplot(2, 2, 1, projection="3d")
                ax1.plot(x, y, z, "b-", linewidth=2.0, label="Flown Trajectory")
                ax1.plot(sp_x, sp_y, sp_z, "r--", linewidth=1.5, alpha=0.7, label="Command Setpoints")
                ax1.scatter([self.core.spawn_enu[0]], [self.core.spawn_enu[1]], [self.core.spawn_enu[2]], color="green", s=100, label="Spawn Pad")

                # Waypoints
                num_show_wps = min(self.core.target_waypoint_limit, len(self.core.waypoints))
                for wi in range(num_show_wps):
                    wp_c = self.core.waypoints[wi]
                    ax1.scatter([wp_c[0]], [wp_c[1]], [wp_c[2]], color="red", marker="*", s=120)
                    ax1.text(wp_c[0], wp_c[1], wp_c[2] + 0.2, f"W{wi}", color="darkred", fontweight="bold")

                ax1.set_xlabel("East (m)")
                ax1.set_ylabel("North (m)")
                ax1.set_zlabel("Up (m)")
                ax1.set_title("3D Flight Trajectory Profile")
                ax1.legend(loc="upper left", fontsize=9)
                ax1.grid(True)

                # Subplot 2: Top-down 2D Horizontal Path
                ax2 = fig.add_subplot(2, 2, 2)
                ax2.plot(x, y, "b-", linewidth=2.0, label="Flown Path")
                ax2.plot(sp_x, sp_y, "r--", linewidth=1.0, alpha=0.6, label="Setpoint Path")
                ax2.scatter([self.core.spawn_enu[0]], [self.core.spawn_enu[1]], color="green", s=120, label="Spawn Pad")

                # Planned route lanes in background
                full_wps = self.core.waypoints
                ax2.plot([w[0] for w in full_wps], [w[1] for w in full_wps], ":", color="gray", alpha=0.5, label="Full Planned Route")

                # Target waypoints
                colors = ["red", "darkorange", "purple", "magenta"]
                for wi in range(num_show_wps):
                    wp_c = self.core.waypoints[wi]
                    col = colors[wi % len(colors)]
                    ax2.scatter([wp_c[0]], [wp_c[1]], color=col, marker="*", s=150, zorder=5, label=f"Target W{wi} ({wp_c[0]:.1f}, {wp_c[1]:.1f})")
                    circ = plt.Circle((wp_c[0], wp_c[1]), self.core.acceptance_radius, color=col, fill=False, linestyle="--", alpha=0.7)
                    ax2.add_patch(circ)

                # Field boundary
                fx, fy = self.core.field_origin
                fw, fl = self.core.field_width, self.core.field_length
                field_rect = plt.Rectangle((fx, fy), fw, fl, fill=False, edgecolor="black", linestyle="--", linewidth=1.2, label="Field Boundary")
                ax2.add_patch(field_rect)

                # Geofence bounds
                ax2.axvline(self.core.geofence_min, color="darkred", linestyle=":", label="Geofence (+-24m)")
                ax2.axvline(self.core.geofence_max, color="darkred", linestyle=":")
                ax2.axhline(self.core.geofence_min, color="darkred", linestyle=":")
                ax2.axhline(self.core.geofence_max, color="darkred", linestyle=":")

                ax2.set_xlabel("East (m)")
                ax2.set_ylabel("North (m)")
                ax2.set_title("Top-Down 2D Horizontal Flight Path")
                ax2.legend(loc="lower right", fontsize=8)
                ax2.grid(True)

                # Subplot 3: Altitude vs Time
                ax3 = fig.add_subplot(2, 2, 3)
                ax3.plot(t, z, "b-", linewidth=2.0, label="Actual Altitude (m)")
                ax3.plot(t, sp_z, "r--", linewidth=1.5, label="Command Setpoint Z (m)")
                ax3.axhline(self.core.flight_altitude, color="green", linestyle=":", label=f"Cruise Altitude ({self.core.flight_altitude}m)")
                ax3.axhline(self.core.altitude_max + 0.30, color="darkred", linestyle="--", label="Ceiling Guard (3.8m)")
                ax3.axhline(self.core.altitude_min - 0.50, color="orange", linestyle="--", label="Floor Guard (1.0m)")
                ax3.axhline(0.35, color="purple", linestyle=":", label="Touchdown Gate (0.35m)")
                ax3.set_xlabel("Time (s)")
                ax3.set_ylabel("Altitude Up (m)")
                ax3.set_title("Altitude Corridor Profile vs Time")
                ax3.legend(loc="upper right", fontsize=8)
                ax3.grid(True)

                # Subplot 4: Ground Speed and Yaw vs Time
                ax4 = fig.add_subplot(2, 2, 4)
                ax4.plot(t, v_xy, "c-", linewidth=1.8, label="Ground Speed (m/s)")
                ax4.axhline(self.core.cruise_speed, color="red", linestyle=":", label=f"Cruise Speed Limit ({self.core.cruise_speed}m/s)")
                ax4.set_xlabel("Time (s)")
                ax4.set_ylabel("Speed (m/s)", color="darkcyan")
                ax4.tick_params(axis="y", labelcolor="darkcyan")
                ax4.grid(True)

                ax4_yaw = ax4.twinx()
                ax4_yaw.plot(t, yaws_deg, color="darkorange", linestyle="--", alpha=0.8, label="Yaw Heading (deg)")
                ax4_yaw.set_ylabel("Yaw (deg ENU)", color="darkorange")
                ax4_yaw.tick_params(axis="y", labelcolor="darkorange")

                lines1, labels1 = ax4.get_legend_handles_labels()
                lines2, labels2 = ax4_yaw.get_legend_handles_labels()
                ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
                ax4.set_title("Ground Speed & Yaw Heading Profile")

                plt.tight_layout()
                plt.savefig(self.plot_file_path, dpi=150)
                plt.close()
                self.get_logger().info(f"Trajectory verification plot saved to: {self.plot_file_path}")
            except Exception as e:
                self.get_logger().error(f"Failed to generate trajectory plot: {e}")


    def main(args=None):
        if not HAVE_ROS2:
            print("ERROR: ROS 2 (rclpy) is not available in this environment.")
            sys.exit(1)

        rclpy.init(args=args)
        node = DeterministicCoverageNode()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            node.get_logger().warn("KeyboardInterrupt caught! Triggering safe landing if armed...")
            if node.arming_state == 2:
                node.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                node.get_logger().warn("Emergency NAV_LAND sent. Spinning to wait for disarm...")
                t_int = time.monotonic()
                while time.monotonic() - t_int < 15.0 and node.arming_state == 2:
                    rclpy.spin_once(node, timeout_sec=0.2)
        except Exception as e:
            node.get_logger().error(f"Fatal error in DeterministicCoverageNode: {e}")
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()

    if __name__ == "__main__":
        main()
