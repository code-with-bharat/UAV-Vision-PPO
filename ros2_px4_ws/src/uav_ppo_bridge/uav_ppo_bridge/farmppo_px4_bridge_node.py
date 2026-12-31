#!/usr/bin/env python3
"""
farmppo_px4_bridge_node.py

Two-Tier Hierarchical Navigation Bridge connecting the FarmPPO5 Vision-Based Navigation Policy
and Boustrophedon CoveragePlanner to PX4 Offboard Control inside Gazebo Harmonic (farm.sdf).

Architecture:
1. Tier 1 (Global Guidance):
   - CoveragePlanner generates deterministic boustrophedon waypoints with obstacle detours.
   - Farm reference origin [-18.0, -16.0], 36m x 32m field, 4.0m row spacing, 2.0m margin.
   - Start waypoint W0: [-16.0, -14.0, 2.5]m AGL.
2. Tier 2 (Local Vision-Based Reactive Policy):
   - FarmPPO5 receives 128x128x3 RGB camera feed + normalized relative 3D goal vector at 5 Hz.
   - Predicts discrete navigation actions {0..6} mapped to 0.30m step translations.
3. Multi-Layer Supervisory Safety Gate:
   - Geofence limits: X in [-25, 25], Y in [-25, 20], Z in [1.0, 5.0].
   - Known obstacle proximity guard: irrigation poles, machinery tank, and trees (0.80m CoM buffer).
   - Sensor watchdogs: camera > 1.5s, odometry > 1.0s, mission duration timeout.
   - Stage 2 verified 7-condition touchdown stability persistence gate (>= 1.0s continuous).
4. Autonomous Telemetry & Publication:
   - 10 Hz CSV flight log recording: position, velocity, setpoints, PPO actions, goals, safety overrides.
   - Automated 4-panel trajectory plot generation and artifact replication.
"""

import csv
import math
import os
import shutil
import sys
import time
from collections import Counter, deque
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleLandDetected,
    VehicleOdometry,
    VehicleStatus,
)
from stable_baselines3 import PPO

# Coverage Planner Integration
try:
    from coverage_planner import CoveragePlanner
except ImportError:
    try:
        from uav_ppo_bridge.coverage_planner import CoveragePlanner
    except ImportError:
        CoveragePlanner = None


class FarmPPOPX4BridgeNode(Node):
    """FarmPPO5 PX4 Bridge Node for Gazebo SITL."""

    # Default Topics
    CAMERA_TOPIC = (
        "/world/farm/model/x500_mono_cam_0/"
        "link/camera_link/sensor/camera/image"
    )
    ODOM_TOPIC = "/fmu/out/vehicle_odometry"
    STATUS_TOPIC = "/fmu/out/vehicle_status_v4"
    LAND_DETECTED_TOPIC = "/fmu/out/vehicle_land_detected"
    COMMAND_ACK_TOPIC = "/fmu/out/vehicle_command_ack"

    # Known Physical Obstacles in Gazebo Harmonic (farm.sdf)
    # 3 Irrigation Poles: centers [-1.0, 3.0], [5.0, 12.0], [12.0, -5.0], radius 0.18m
    IRRIGATION_POLES_XY = np.array(
        [
            [-1.0, 3.0],
            [5.0, 12.0],
            [12.0, -5.0],
        ],
        dtype=np.float32,
    )
    IRRIGATION_POLE_RADIUS = 0.18

    # 4 Trees: centers [-8.0, -4.0], [8.0, 7.0], [-7.0, 15.0], [10.0, -11.0], radius 0.35m
    TREES_XY = np.array(
        [
            [-8.0, -4.0],
            [8.0, 7.0],
            [-7.0, 15.0],
            [10.0, -11.0],
        ],
        dtype=np.float32,
    )
    TREE_RADIUS = 0.35

    # Combined vertical obstacles (Poles + Trees) for general proximity checking
    TALL_OBSTACLES_XY = np.vstack([IRRIGATION_POLES_XY, TREES_XY])

    # Machinery Tank in farm.sdf: center [7.0, -14.0], size [2.4, 2.4, 2.2], bounds [5.8, 8.2] x [-15.2, -12.8]
    MACHINERY_TANK_MIN = np.array([5.8, -15.2], dtype=np.float32)
    MACHINERY_TANK_MAX = np.array([8.2, -12.8], dtype=np.float32)

    # Farm Shed: center [17.0, 17.0], bounds [15.0, 19.0] x [15.0, 19.0]
    FARM_SHED_MIN = np.array([15.0, 15.0], dtype=np.float32)
    FARM_SHED_MAX = np.array([19.0, 19.0], dtype=np.float32)

    TREE4_CENTER = np.array([10.0, -11.0], dtype=np.float32)
    TREE4_RADIUS = 0.35
    OBSTACLE_MIN_CLEARANCE = 0.80  # meters CoM threshold

    # Touchdown Safety Thresholds
    TOUCHDOWN_ALT_MAX = 0.35            # meters max altitude for ground contact
    TOUCHDOWN_VEL_MAX = 0.15            # m/s max velocity for ground contact
    TOUCHDOWN_STABILITY_DURATION = 1.0  # seconds required continuous persistence
    LANDING_TIMEOUT_S = 25.0           # seconds maximum landing phase duration (allows low SITL RTF)
    POST_TOUCHDOWN_DISARM_TIMEOUT_S = 25.0  # seconds allowed for telemetry disarm confirmation after touchdown
    KINEMATIC_FALLBACK_LANDING_DURATION_S = 10.0  # seconds minimum landing phase duration before kinematic fallback evaluates
    KINEMATIC_FALLBACK_REST_DURATION_S = 3.0     # seconds continuous resting duration required for suspected touchdown
    NATIVE_DISARM_GRACE_DURATION_S = 3.0         # seconds grace period for PX4 AUTO_LAND native disarm
    MAX_STANDARD_DISARM_RETRIES = 2             # retries for standard disarm before escalation

    def __init__(self):
        super().__init__("farmppo_px4_bridge_node")

        self.get_logger().info("==================================================")
        self.get_logger().info("Initializing FarmPPO5 PX4 Bridge Node (Two-Tier)...")
        self.get_logger().info("==================================================")

        # ------------------------------------------------------------------
        # Declare Parameters
        # ------------------------------------------------------------------
        self.declare_parameter(
            "model_path",
            "/mnt/d/UAV_VISION_PPO/models/FarmPPO5/farm_ppo_final.zip",
        )
        self.declare_parameter("use_coverage_planner", True)
        self.declare_parameter("target_waypoint_limit", 2)  # 2 for Multi-Waypoint Staging->W0->W1
        self.declare_parameter("wp1_only", False)
        self.declare_parameter("max_waypoints", 16)
        self.declare_parameter("takeoff_altitude", 2.5)    # meters AGL cruise altitude
        self.declare_parameter("action_step", 0.30)        # meters
        self.declare_parameter("goal_scale", 40.0)         # meters normalization
        self.declare_parameter("waypoint_threshold", 1.25) # meters
        self.declare_parameter("hold_duration_s", 3.0)     # seconds to hold at waypoint
        self.declare_parameter("max_test_duration", 120.0) # seconds
        self.declare_parameter("dry_run", False)           # if True, no motion commands
        self.declare_parameter("enable_supervisory_assist", True)  # Hysteresis waypoint re-centering assist
        self.declare_parameter(
            "log_file_path",
            "/home/bharat/ros2_px4_ws/stage_ppo_flight_log.csv",
        )
        self.declare_parameter(
            "plot_file_path",
            "/home/bharat/ros2_px4_ws/stage_ppo_trajectory_plot.png",
        )
        self.declare_parameter("spawn_x_farm", -20.0)
        self.declare_parameter("spawn_y_farm", -20.0)
        self.declare_parameter("mission_route", "coverage")  # "coverage", "westward_c", "westward_a", "north_b", "generalized_route"
        self.declare_parameter("route_json_path", "/home/bharat/ros2_px4_ws/generalized_field_route.json")
        self.declare_parameter("navigation_mode", "ppo_reactive")  # "ppo_reactive" or "position_setpoint"
        self.declare_parameter("camera_topic", self.CAMERA_TOPIC)
        self.declare_parameter("landing_timeout_s", 25.0)  # Configurable landing timeout (default 180.0s, scale for RTF)
        self.declare_parameter("land_detector_timeout_s", 6.0) # Configurable wall-clock land detector freshness (default 6.0s)
        self.declare_parameter("status_timeout_s", 5.0) # Configurable wall-clock status freshness (default 5.0s)
        self.declare_parameter("touchdown_persistence_s", 1.0) # Configurable touchdown persistence duration
        self.declare_parameter("kinematic_fallback_landing_duration_s", 10.0) # Min landing duration for kinematic fallback
        self.declare_parameter("kinematic_fallback_rest_duration_s", 3.0) # Min continuous rest duration for kinematic fallback
        self.declare_parameter("native_disarm_grace_duration_s", 3.0) # Grace window for PX4 native disarm
        self.declare_parameter("max_standard_disarm_retries", 2) # Retries for standard disarm
        self.declare_parameter("cruise_altitude_m", 2.50)  # meters AGL fixed cruise altitude for hybrid 2.5D
        self.declare_parameter("enable_hybrid_25d", True)  # Decoupled Hybrid 2.5D altitude hold mode
        self.declare_parameter("finished_hold_duration_s", 0.5)  # Duration to record telemetry in FINISHED before shutdown
        # Configurable Landing Approach Point Outside Crop Rows
        self.declare_parameter("enable_landing_approach", True)  # Navigate to designated clear landing zone after route
        self.declare_parameter("landing_approach_x", 6.0)        # meters East (southern headland outside crop row 6)
        self.declare_parameter("landing_approach_y", -22.5)      # meters North (2.5m south of crop rows, centered in headland)
        self.declare_parameter("landing_approach_z", 2.50)       # meters AGL cruise altitude maintained during approach
        self.declare_parameter("landing_acceptance_radius_m", 0.80)  # meters horizontal acceptance radius
        self.declare_parameter("landing_hold_duration_s", 3.0)   # seconds to hold position stable before NAV_LAND
        self.declare_parameter("landing_approach_timeout_s", 60.0) # seconds timeout for approach transit

        self.model_path = str(self.get_parameter("model_path").value)
        self.use_coverage_planner = bool(self.get_parameter("use_coverage_planner").value)
        self.target_waypoint_limit = int(self.get_parameter("target_waypoint_limit").value)
        self.wp1_only = bool(self.get_parameter("wp1_only").value)
        self.max_waypoints = int(self.get_parameter("max_waypoints").value)
        self.takeoff_altitude = float(self.get_parameter("takeoff_altitude").value)
        self.action_step = float(self.get_parameter("action_step").value)
        self.goal_scale = float(self.get_parameter("goal_scale").value)
        self.wp_threshold = float(self.get_parameter("waypoint_threshold").value)
        self.FINISHED_HOLD_DURATION_S = float(self.get_parameter("finished_hold_duration_s").value)
        self.hold_duration_s = float(self.get_parameter("hold_duration_s").value)
        self.max_duration = float(self.get_parameter("max_test_duration").value)
        self.dry_run = bool(self.get_parameter("dry_run").value)
        self.supervisory_assist_enabled = bool(self.get_parameter("enable_supervisory_assist").value)
        if self.supervisory_assist_enabled:
            self.get_logger().info("[Supervisory] Lateral waypoint assist: ENABLED (stall_thresh=4, nudge=8 steps)")
        else:
            self.get_logger().info("[Supervisory] Lateral waypoint assist: DISABLED")
        self.log_file_path = str(self.get_parameter("log_file_path").value)
        self.plot_file_path = str(self.get_parameter("plot_file_path").value)
        self.mission_route = str(self.get_parameter("mission_route").value)
        self.route_json_path = str(self.get_parameter("route_json_path").value)
        self.navigation_mode = str(self.get_parameter("navigation_mode").value)
        self.camera_topic = str(self.get_parameter("camera_topic").value)
        self.landing_timeout_s = float(self.get_parameter("landing_timeout_s").value)
        self.land_detector_timeout_s = float(self.get_parameter("land_detector_timeout_s").value)
        self.status_timeout_s = float(self.get_parameter("status_timeout_s").value)
        self.touchdown_persistence_s = float(self.get_parameter("touchdown_persistence_s").value)
        self.kinematic_fallback_landing_duration_s = float(self.get_parameter("kinematic_fallback_landing_duration_s").value)
        self.kinematic_fallback_rest_duration_s = float(self.get_parameter("kinematic_fallback_rest_duration_s").value)
        self.native_disarm_grace_duration_s = float(self.get_parameter("native_disarm_grace_duration_s").value)
        self.max_standard_disarm_retries = int(self.get_parameter("max_standard_disarm_retries").value)
        self.cruise_altitude_m = float(self.get_parameter("cruise_altitude_m").value)
        self.enable_hybrid_25d = bool(self.get_parameter("enable_hybrid_25d").value)
        self.enable_landing_approach = bool(self.get_parameter("enable_landing_approach").value)
        self.landing_approach_x = float(self.get_parameter("landing_approach_x").value)
        self.landing_approach_y = float(self.get_parameter("landing_approach_y").value)
        self.landing_approach_z = float(self.get_parameter("landing_approach_z").value)
        self.landing_acceptance_radius_m = float(self.get_parameter("landing_acceptance_radius_m").value)
        self.landing_hold_duration_s = float(self.get_parameter("landing_hold_duration_s").value)
        self.landing_approach_timeout_s = float(self.get_parameter("landing_approach_timeout_s").value)
        if self.enable_hybrid_25d:
            self.get_logger().info(
                f"[Hybrid 2.5D] Decoupled Fixed-Altitude Hold ACTIVE (cruise_altitude={self.cruise_altitude_m:.2f}m). "
                f"PPO controls horizontal X/Y navigation; autopilot regulates fixed vertical setpoint."
            )

        # Select mode-appropriate waypoint acceptance threshold:
        # Default is 1.25m for deterministic position_setpoint mode.
        # If running PPO reactive navigation and threshold is at 1.25m default,
        # elevate to 1.50m to prevent discrete PPO action deadband stalls.
        if self.navigation_mode == "ppo_reactive" and self.wp_threshold == 1.25:
            self.wp_threshold = 1.50
            self.get_logger().info("[Threshold] Selected 1.50m acceptance radius for PPO reactive navigation.")
        else:
            self.get_logger().info(f"[Threshold] Active waypoint acceptance radius: {self.wp_threshold:.2f}m ({self.navigation_mode}).")

        # ------------------------------------------------------------------
        # Geofence Limits (Farm coordinates in meters)
        # ------------------------------------------------------------------
        self.GEOFENCE_X_MIN = -25.0
        self.GEOFENCE_X_MAX = 25.0
        self.GEOFENCE_Y_MIN = -25.0
        self.GEOFENCE_Y_MAX = 20.0
        self.ALTITUDE_MIN = 1.0
        self.ALTITUDE_MAX = 5.0

        # Spawn Position in Farm Frame (defaults to -20, -20 unless configured)
        self.SPAWN_X_FARM = float(self.get_parameter("spawn_x_farm").value)
        self.SPAWN_Y_FARM = float(self.get_parameter("spawn_y_farm").value)

        # ------------------------------------------------------------------
        # Waypoint Plan Generation (Tier 1: Mission Route / CoveragePlanner)
        # ------------------------------------------------------------------
        if self.mission_route == "westward_c":
            # Day 4 Candidate Route C: North Staging + Westward Survey (4 waypoints)
            self.waypoints = np.array([
                [-4.0, -16.0, self.takeoff_altitude],
                [-4.0, -12.0, self.takeoff_altitude],
                [-12.0, -12.0, self.takeoff_altitude],
                [-20.0, -12.0, self.takeoff_altitude],
            ], dtype=np.float32)
            if self.target_waypoint_limit > 0 and self.target_waypoint_limit < len(self.waypoints):
                self.waypoints = self.waypoints[: self.target_waypoint_limit]
            self.get_logger().info(
                f"[MissionRoute] Selected 'westward_c' with {len(self.waypoints)} waypoints "
                f"from spawn [{self.SPAWN_X_FARM:.1f}, {self.SPAWN_Y_FARM:.1f}]."
            )
        elif self.mission_route == "westward_a":
            # Day 4 Candidate Route A: L-Route North + West (3 waypoints)
            self.waypoints = np.array([
                [0.0, -12.0, self.takeoff_altitude],
                [-8.0, -12.0, self.takeoff_altitude],
                [-16.0, -12.0, self.takeoff_altitude],
            ], dtype=np.float32)
            if self.target_waypoint_limit > 0 and self.target_waypoint_limit < len(self.waypoints):
                self.waypoints = self.waypoints[: self.target_waypoint_limit]
            self.get_logger().info(
                f"[MissionRoute] Selected 'westward_a' with {len(self.waypoints)} waypoints "
                f"from spawn [{self.SPAWN_X_FARM:.1f}, {self.SPAWN_Y_FARM:.1f}]."
            )
        elif self.mission_route == "north_b":
            # Day 4 Candidate Route B: Pure North Corridor (3 waypoints)
            self.waypoints = np.array([
                [-20.0, -16.0, self.takeoff_altitude],
                [-20.0, -12.0, self.takeoff_altitude],
                [-20.0, -8.0, self.takeoff_altitude],
            ], dtype=np.float32)
            if self.target_waypoint_limit > 0 and self.target_waypoint_limit < len(self.waypoints):
                self.waypoints = self.waypoints[: self.target_waypoint_limit]
            self.get_logger().info(
                f"[MissionRoute] Selected 'north_b' with {len(self.waypoints)} waypoints "
                f"from spawn [{self.SPAWN_X_FARM:.1f}, {self.SPAWN_Y_FARM:.1f}]."
            )
        elif self.mission_route in ["generalized_route", "generalized_json"]:
            try:
                from generalized_route_adapter import GeneralizedRouteAdapter
            except ImportError:
                from uav_ppo_bridge.generalized_route_adapter import GeneralizedRouteAdapter
            self.route_adapter = GeneralizedRouteAdapter(
                geofence_x=(self.GEOFENCE_X_MIN, self.GEOFENCE_X_MAX),
                geofence_y=(self.GEOFENCE_Y_MIN, self.GEOFENCE_Y_MAX),
                geofence_z=(self.ALTITUDE_MIN, self.ALTITUDE_MAX),
            )
            load_info = self.route_adapter.load_from_json(self.route_json_path)
            self.waypoints = self.route_adapter.get_farm_waypoints()
            if self.target_waypoint_limit > 0 and self.target_waypoint_limit < len(self.waypoints):
                self.waypoints = self.waypoints[: self.target_waypoint_limit]
            self.get_logger().info(
                f"[MissionRoute] Selected 'generalized_route' ({load_info['selection_source']}) "
                f"with {len(self.waypoints)} waypoints from: {self.route_json_path}"
            )
            # Parse route-specified landing approach point if present in JSON
            if os.path.isfile(self.route_json_path):
                try:
                    with open(self.route_json_path, "r", encoding="utf-8") as r_f:
                        r_data = json.load(r_f)
                    if isinstance(r_data, dict) and "landing_approach_point" in r_data:
                        lap_cfg = r_data["landing_approach_point"]
                        if self.get_parameter("landing_approach_x").value == 6.0 and "x" in lap_cfg:
                            self.landing_approach_x = float(lap_cfg["x"])
                        if self.get_parameter("landing_approach_y").value == -22.5 and "y" in lap_cfg:
                            self.landing_approach_y = float(lap_cfg["y"])
                        if self.get_parameter("landing_approach_z").value == 2.50 and "z" in lap_cfg:
                            self.landing_approach_z = float(lap_cfg["z"])
                        if self.get_parameter("landing_acceptance_radius_m").value == 1.25 and "acceptance_radius_m" in lap_cfg:
                            self.landing_acceptance_radius_m = float(lap_cfg["acceptance_radius_m"])
                        if self.get_parameter("landing_hold_duration_s").value == 3.0 and "hold_duration_s" in lap_cfg:
                            self.landing_hold_duration_s = float(lap_cfg["hold_duration_s"])
                        self.get_logger().info(f"[LandingZone] Loaded landing approach config from route: {lap_cfg}")
                except Exception as e:
                    self.get_logger().warn(f"Failed to read landing_approach_point from route JSON: {e}")
        elif self.use_coverage_planner and CoveragePlanner is not None:
            self.planner = CoveragePlanner(
                origin=(-18.0, -16.0),
                width=36.0,
                height=32.0,
                coverage_angle_deg=0.0,
                line_spacing=4.0,
                margin=2.0,
                altitude=self.takeoff_altitude,
                spacing_mode="strict",
                detour_obstacles=True,
            )
            plan_result = self.planner.plan(detour_obstacles=True)
            cov_wps = plan_result["waypoints"]
            # Prepend survey staging entry corridor waypoints from spawn into survey field
            staging_wps = [
                np.array([self.SPAWN_X_FARM, -16.0, self.takeoff_altitude], dtype=np.float32),
                np.array([self.SPAWN_X_FARM, -12.0, self.takeoff_altitude], dtype=np.float32),
            ]
            full_wps = staging_wps + list(cov_wps)
            if self.target_waypoint_limit > 0:
                self.waypoints = np.array(full_wps[: self.target_waypoint_limit], dtype=np.float32)
            else:
                self.waypoints = np.array(full_wps, dtype=np.float32)
            self.get_logger().info(
                f"[CoveragePlanner] Generated {len(full_wps)} total route waypoints (including Staging Entry). "
                f"Selected {len(self.waypoints)} for current mission."
            )
        else:
            self.waypoints = self._build_spraying_waypoints()
            if self.target_waypoint_limit > 0 and self.target_waypoint_limit < len(self.waypoints):
                self.waypoints = self.waypoints[: self.target_waypoint_limit]
            elif self.wp1_only:
                self.waypoints = self.waypoints[:1]

        self.current_wp_index = 0
        self.waypoints_completed = 0

        self.get_logger().info(
            f"Configured {len(self.waypoints)} waypoints. "
            f"Mode: {'WP1-ONLY / DEMO' if self.wp1_only else 'FULL MISSION'} | "
            f"Hold: {self.hold_duration_s:.1f}s | Max Duration: {self.max_duration:.1f}s"
        )
        for idx, wp in enumerate(self.waypoints):
            self.get_logger().info(f"  WP{idx + 1:02d}: [{wp[0]:+6.1f}, {wp[1]:+6.1f}, {wp[2]:+4.1f}]")

        # ------------------------------------------------------------------
        # Load FarmPPO5 Model (Tier 2)
        # ------------------------------------------------------------------
        if self.navigation_mode == "position_setpoint":
            self.model = None
            self.get_logger().info(
                "[NavigationMode] Configured for 'position_setpoint' tracking. "
                "PPO neural inference bypassed; direct offboard position setpoints active."
            )
        else:
            if not os.path.isfile(self.model_path):
                self.get_logger().fatal(f"Model file NOT found at: {self.model_path}")
                raise FileNotFoundError(f"Model file not found: {self.model_path}")

            self.get_logger().info(f"Loading FarmPPO5 model from: {self.model_path}")
            try:
                self.model = PPO.load(self.model_path, device="cpu")
                self.get_logger().info(
                    f"Model loaded successfully! "
                    f"Obs: {self.model.observation_space} | "
                    f"Act: {self.model.action_space}"
                )
            except Exception as e:
                self.get_logger().fatal(f"Failed to load PPO model: {e}")
                raise

        # ------------------------------------------------------------------
        # ROS 2 Publishers & Subscribers
        # ------------------------------------------------------------------
        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.offboard_control_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10
        )
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10
        )
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", 10
        )

        self.camera_sub = self.create_subscription(
            Image, self.camera_topic, self.camera_callback, px4_qos
        )
        self.odom_sub = self.create_subscription(
            VehicleOdometry, self.ODOM_TOPIC, self.odometry_callback, px4_qos
        )
        self.status_sub = self.create_subscription(
            VehicleStatus, self.STATUS_TOPIC, self.status_callback, px4_qos
        )
        self.land_sub = self.create_subscription(
            VehicleLandDetected, self.LAND_DETECTED_TOPIC, self.land_detected_callback, px4_qos
        )
        self.command_ack_sub = self.create_subscription(
            VehicleCommandAck, self.COMMAND_ACK_TOPIC, self.command_ack_callback, px4_qos
        )

        # ------------------------------------------------------------------
        # State Tracking Variables
        # ------------------------------------------------------------------
        self.position_ned: Optional[np.ndarray] = None
        self.velocity_ned: Optional[np.ndarray] = None
        self.latest_image: Optional[np.ndarray] = None
        self.arming_state: Optional[int] = None
        self.nav_state: Optional[int] = None
        self.land_detected: bool = True
        self.ground_contact: bool = True

        # Watchdog Timestamps & Clocks
        self.last_camera_time = 0.0
        self.last_odom_time = 0.0
        self.last_odom_mono = 0.0
        self.last_status_mono = 0.0
        self.last_land_detected_mono = 0.0
        self.last_odom_sim_us = 0
        self.last_status_sim_us = 0
        self.last_land_detected_sim_us = 0
        self.camera_frame_count = 0
        self.camera_verified = False

        # Touchdown Persistence Gate & Disarm Tracking
        self.touchdown_conditions_met_since_mono: Optional[float] = None
        self.touchdown_confirmed_at_mono: Optional[float] = None
        self.last_touchdown_refusal_log_mono = 0.0
        self.touchdown_confirmed: bool = False
        self.last_disarm_command_mono = 0.0
        self.disarm_command_sent_count = 0
        self.standard_disarm_sent_count = 0
        self.force_disarm_sent_count = 0
        self.kinematic_rest_since_mono: Optional[float] = None
        self.kinematic_suspected_touchdown: bool = False
        self.touchdown_confirmation_type: str = "NONE"
        self.last_kinematic_fallback_warn_mono = 0.0
        self.last_disarm_ack_result: Optional[int] = None
        self.last_disarm_ack_mono = 0.0
        self.route_completed: bool = False

        # Landing Mode & Command Closed-Loop Verification
        self.landing_command_sent_count: int = 0
        self.last_landing_command_mono: float = 0.0
        self.last_landing_ack_result: Optional[int] = None
        self.last_landing_ack_mono: float = 0.0
        self.auto_land_confirmed: bool = False
        self.auto_land_confirmed_at_mono: Optional[float] = None
        self.landing_status_detail: str = "NOT_INITIATED"
        self.MAX_LANDING_CMD_RETRIES: int = 3
        self.LANDING_CMD_RETRY_INTERVAL_S: float = 1.5

        # Tiered Landing Failure Recovery Attributes
        self.mode_switch_command_sent_count: int = 0
        self.last_mode_switch_command_mono: float = 0.0
        self.last_mode_switch_ack_result: Optional[int] = None
        self.last_mode_switch_ack_mono: float = 0.0
        self.MAX_MODE_SWITCH_RETRIES: int = 2
        self.rtl_enabled: bool = False  # Bypassed by default for field safety (unconfigured corridor/home)
        self.home_position_valid: bool = False
        self.supervised_hold_active: bool = False
        self.supervised_hold_target: Optional[np.ndarray] = None
        # Landing Approach Tracking & Clear Zone Outside Crop Rows
        self.landing_approach_point = np.array(
            [self.landing_approach_x, self.landing_approach_y, self.landing_approach_z],
            dtype=np.float32,
        )
        self.coverage_completed: bool = False
        self.landing_approach_reached: bool = False
        self.landing_approach_held: bool = False
        self.landing_approach_reached_mono: float = 0.0

        # Validate configured landing approach point on startup
        lap_valid, lap_msg = self.validate_landing_goal(self.landing_approach_point)
        if lap_valid:
            self.get_logger().info(
                f"[LandingZone] Validated landing approach point [{self.landing_approach_point[0]:.2f}, "
                f"{self.landing_approach_point[1]:.2f}, {self.landing_approach_point[2]:.2f}] - {lap_msg}"
            )
        else:
            self.get_logger().error(f"[LandingZone Safety Violation] {lap_msg}")
            fallback_lap = np.array([6.0, -22.5, self.cruise_altitude_m], dtype=np.float32)
            self.get_logger().warn(f"[LandingZone] Reverting to safe headland default: {fallback_lap.tolist()}")
            self.landing_approach_point = fallback_lap
            self.landing_approach_x = float(fallback_lap[0])
            self.landing_approach_y = float(fallback_lap[1])
            self.landing_approach_z = float(fallback_lap[2])

        # Validate linear transit corridor from route final waypoint to landing approach point
        if len(self.waypoints) > 0 and self.enable_landing_approach:
            transit_valid, transit_msg = self.validate_approach_transit(self.waypoints[-1], self.landing_approach_point)
            if transit_valid:
                self.get_logger().info(f"[LandingTransit] {transit_msg}")
            else:
                self.get_logger().warn(f"[LandingTransit Warning] {transit_msg}")

        # Supervisory Lateral Assist State (matches offline evaluate_ppo_coverage.py logic)
        self.supervisory_assist_enabled: bool = True
        self.supervisory_stuck_counter: int = 0
        self.supervisory_assist_steps_remaining: int = 0
        self.supervisory_assist_total: int = 0
        self.supervisory_prev_dist_to_wp: float = float('inf')

        # Setpoint & Action Tracking
        self.setpoint_count = 0
        self.inference_count = 0
        self.action_history = deque(maxlen=100)
        self.all_actions_logged: list[int] = []
        self.current_farm_target: Optional[np.ndarray] = None
        self.raw_proposed_target: Optional[np.ndarray] = None
        self.last_action: Optional[int] = None
        self.last_action_name: str = "None"
        self.last_norm_goal = [0.0, 0.0, 0.0]
        self.last_dist_to_wp = 0.0
        self.last_safety_override = False
        self.trajectory_history: list[dict] = []

        # Flight Phase State Machine
        # PHASES: PRESTREAM -> WAIT_OFFBOARD -> WAIT_ARM -> TAKEOFF_CLIMB -> PPO_ACTIVE -> WAYPOINT_HOLD -> LANDING -> FINISHED
        self.phase = "PRESTREAM"
        self.phase_start_time = time.monotonic()
        self.mission_start_time = 0.0
        self.last_command_time = 0.0
        self.last_log_time = 0.0
        self.finished = False
        self.test_success = False
        self.abort_reason = ""

        # Timers: 10 Hz control/safety loop, 5 Hz PPO inference
        self.control_timer = self.create_timer(0.1, self.control_loop)
        self.inference_timer = self.create_timer(0.2, self.inference_loop)

        self.get_logger().info("FarmPPO5 PX4 Bridge initialized and ready.")

    # ----------------------------------------------------------------------
    # WAYPOINT SETUP (Fallback / Static Verification Compatible)
    # ----------------------------------------------------------------------
    def _build_spraying_waypoints(self) -> np.ndarray:
        row_y_values = [-14.0, -10.0, -6.0, -2.0, 2.0, 6.0, 10.0, 14.0]
        wps = []
        for row_index, y in enumerate(row_y_values):
            if row_index % 2 == 0:
                start_x, end_x = -20.0, 20.0
            else:
                start_x, end_x = 20.0, -20.0
            wps.append([start_x, y, self.takeoff_altitude])
            wps.append([end_x, y, self.takeoff_altitude])
        return np.array(wps, dtype=np.float32)

    # ----------------------------------------------------------------------
    # COORDINATE CONVERSIONS
    # ----------------------------------------------------------------------
    def farm_position(self) -> Optional[np.ndarray]:
        """Convert PX4 Local NED to Agricultural Farm coordinates."""
        if self.position_ned is None:
            return None
        # x_ned = North, y_ned = East, z_ned = Down (relative to spawn)
        # Farm X = East, Farm Y = North, Farm Z = Up
        x_farm = self.SPAWN_X_FARM + float(self.position_ned[1])
        y_farm = self.SPAWN_Y_FARM + float(self.position_ned[0])
        z_farm = -float(self.position_ned[2])
        return np.array([x_farm, y_farm, z_farm], dtype=np.float32)

    def farm_to_ned_setpoint(self, farm_target: np.ndarray) -> Tuple[float, float, float]:
        """Convert Farm target [X, Y, Z] to PX4 Local NED [North, East, Down]."""
        x_f, y_f, z_f = farm_target
        north_cmd = float(y_f - self.SPAWN_Y_FARM)
        east_cmd = float(x_f - self.SPAWN_X_FARM)
        down_cmd = -float(z_f)
        return north_cmd, east_cmd, down_cmd

    # ----------------------------------------------------------------------
    # TIME & UTILITIES
    # ----------------------------------------------------------------------
    def now_us(self) -> int:
        return self.get_clock().now().nanoseconds // 1000

    def phase_elapsed(self) -> float:
        # Fallback guard: If a test fixture sets phase_start_time with a Unix epoch timestamp (> 1e9),
        # calculate elapsed using time.time() to maintain test compatibility; otherwise use time.monotonic().
        if self.phase_start_time > 1e9:
            return time.time() - self.phase_start_time
        return time.monotonic() - self.phase_start_time

    def set_phase(self, new_phase: str):
        elapsed = self.phase_elapsed()
        self.get_logger().info(
            f"Phase Transition: [{self.phase}] -> [{new_phase}] after {elapsed:.2f}s"
        )
        self.phase = new_phase
        self.phase_start_time = time.monotonic()
        if new_phase == "LANDING":
            self.touchdown_confirmed = False
            self.touchdown_conditions_met_since_mono = None
            self.touchdown_confirmed_at_mono = None
            self.last_disarm_command_mono = 0.0
            self.mode_switch_command_sent_count = 0
            self.last_mode_switch_command_mono = 0.0
            self.last_mode_switch_ack_result = None
            self.last_mode_switch_ack_mono = 0.0
            self.supervised_hold_active = False
            self.supervised_hold_target = None
            self.auto_land_confirmed = (self.nav_state == 18)
            if self.auto_land_confirmed:
                self.auto_land_confirmed_at_mono = time.monotonic()
                self.landing_status_detail = "CONFIRMED_AUTO_LAND"
            else:
                self.landing_status_detail = "WAITING_AUTO_LAND"
            if self.current_farm_target is not None:
                self.current_farm_target[2] = 0.0  # Align trajectory setpoint with ground descent

    # ----------------------------------------------------------------------
    # ROS 2 CALLBACKS
    # ----------------------------------------------------------------------
    def camera_callback(self, msg: Image):
        self.last_camera_time = time.time()
        self.camera_frame_count += 1

        encoding = msg.encoding.lower() if msg.encoding else ""
        if encoding not in ["rgb8", "bgr8", "8uc3", "passthrough"]:
            self.get_logger().warning(f"Unexpected camera encoding: {msg.encoding}")
            return

        raw = np.frombuffer(msg.data, dtype=np.uint8)
        expected = msg.height * msg.width * 3
        if raw.size < expected:
            return

        # Handle row stride if step has padding
        if msg.step > 0 and msg.step != msg.width * 3 and raw.size >= msg.height * msg.step:
            grid = raw[:msg.height * msg.step].reshape((msg.height, msg.step))
            img_bytes = grid[:, :msg.width * 3].reshape((msg.height, msg.width, 3))
        else:
            img_bytes = raw[:expected].reshape((msg.height, msg.width, 3))

        if encoding == "bgr8":
            image = img_bytes[:, :, ::-1]  # Convert BGR to RGB
        else:
            image = img_bytes

        self.latest_image = image

        if not self.camera_verified and self.camera_frame_count >= 5:
            self.camera_verified = True
            self.get_logger().info(
                f"Camera verified: {msg.width}x{msg.height} ({msg.encoding}), "
                f"frames={self.camera_frame_count}"
            )

    def odometry_callback(self, msg: VehicleOdometry):
        self.last_odom_time = time.time()
        self.last_odom_mono = time.monotonic()
        self.last_odom_sim_us = int(msg.timestamp) if hasattr(msg, "timestamp") else 0
        self.position_ned = np.array(
            [msg.position[0], msg.position[1], msg.position[2]],
            dtype=np.float32,
        )
        self.velocity_ned = np.array(
            [msg.velocity[0], msg.velocity[1], msg.velocity[2]],
            dtype=np.float32,
        )

    def status_callback(self, msg: VehicleStatus):
        self.last_status_mono = time.monotonic()
        self.last_status_sim_us = int(msg.timestamp) if hasattr(msg, "timestamp") else 0
        self.arming_state = msg.arming_state
        self.nav_state = msg.nav_state

        if self.phase == "LANDING":
            if self.nav_state == 18:
                if not self.auto_land_confirmed:
                    self.auto_land_confirmed = True
                    self.auto_land_confirmed_at_mono = time.monotonic()
                    self.landing_status_detail = "CONFIRMED_AUTO_LAND"
                    self.get_logger().info("PX4 AUTO_LAND mode confirmed via telemetry (nav_state=18).")
            elif self.auto_land_confirmed and self.nav_state is not None:
                self.get_logger().error(
                    f"[SAFETY ALERT] Vehicle dropped out of AUTO_LAND (nav_state: 18 -> {self.nav_state})!"
                )
                self.landing_status_detail = f"DROPPED_OUT_TO_{self.nav_state}"

    def land_detected_callback(self, msg: VehicleLandDetected):
        self.last_land_detected_mono = time.monotonic()
        self.last_land_detected_sim_us = int(msg.timestamp) if hasattr(msg, "timestamp") else 0
        self.land_detected = bool(msg.landed)
        self.ground_contact = bool(msg.ground_contact)

    def command_ack_callback(self, msg: VehicleCommandAck):
        result_names = {
            0: "ACCEPTED",
            1: "TEMPORARILY_REJECTED",
            2: "DENIED",
            3: "UNSUPPORTED",
            4: "FAILED",
            5: "IN_PROGRESS",
            6: "CANCELLED",
        }
        res_str = result_names.get(int(msg.result), f"UNKNOWN({msg.result})")

        if msg.command == VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM:
            self.last_disarm_ack_result = int(msg.result)
            self.last_disarm_ack_mono = time.monotonic()
            if msg.result == 0:
                self.get_logger().info(f"PX4 ARM_DISARM ACK received: {res_str} (result=0).")
            else:
                self.get_logger().warn(
                    f"PX4 ARM_DISARM ACK rejected: {res_str} (result={msg.result}). Telemetry confirmation required."
                )
        elif msg.command == VehicleCommand.VEHICLE_CMD_NAV_LAND:
            self.last_landing_ack_result = int(msg.result)
            self.last_landing_ack_mono = time.monotonic()
            if msg.result == 0:
                self.get_logger().info(f"PX4 NAV_LAND ACK received: {res_str} (result=0). Awaiting nav_state=18 confirmation.")
                if not self.auto_land_confirmed and not self.supervised_hold_active:
                    self.landing_status_detail = "ACK_ACCEPTED_WAITING_NAV_STATE"
            else:
                self.get_logger().warn(
                    f"PX4 NAV_LAND ACK rejected: {res_str} (result={msg.result}). Retry policy active."
                )
                if not self.auto_land_confirmed and not self.supervised_hold_active:
                    self.landing_status_detail = f"CMD_REJECTED_{res_str}"
        elif msg.command == VehicleCommand.VEHICLE_CMD_DO_SET_MODE:
            self.last_mode_switch_ack_result = int(msg.result)
            self.last_mode_switch_ack_mono = time.monotonic()
            if msg.result == 0:
                self.get_logger().info(f"PX4 DO_SET_MODE ACK received: {res_str} (result=0). Awaiting nav_state confirmation.")
                if not self.auto_land_confirmed and not self.supervised_hold_active:
                    self.landing_status_detail = "MODE_SWITCH_ACK_ACCEPTED_WAITING_NAV"
            else:
                self.get_logger().warn(
                    f"PX4 DO_SET_MODE ACK rejected: {res_str} (result={msg.result})."
                )
                if not self.auto_land_confirmed and not self.supervised_hold_active:
                    self.landing_status_detail = f"MODE_SWITCH_REJECTED_{res_str}"

    def issue_landing_command(self, trigger_reason: str = "") -> bool:
        now_mono = time.monotonic()
        self.landing_command_sent_count += 1
        self.last_landing_command_mono = now_mono
        self.landing_status_detail = f"CMD_SENT_WAITING_ACK (#{self.landing_command_sent_count})"
        self.get_logger().info(
            f"Sending VEHICLE_CMD_NAV_LAND #{self.landing_command_sent_count} "
            f"(trigger='{trigger_reason}', current_nav_state={self.nav_state})."
        )
        self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        return True

    def issue_mode_switch_command(self, custom_main_mode: int, custom_sub_mode: int, trigger_reason: str = "") -> bool:
        now_mono = time.monotonic()
        self.mode_switch_command_sent_count += 1
        self.last_mode_switch_command_mono = now_mono
        self.get_logger().info(
            f"Sending VEHICLE_CMD_DO_SET_MODE #{self.mode_switch_command_sent_count} "
            f"(main={custom_main_mode}, sub={custom_sub_mode}, trigger='{trigger_reason}', current_nav_state={self.nav_state})."
        )
        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,  # Custom mode enabled
            param2=float(custom_main_mode),
            param3=float(custom_sub_mode),
        )
        return True

    def get_landing_mode_status(self) -> str:
        if self.auto_land_confirmed and self.nav_state != 18:
            return f"UNEXPECTED_NAV_STATE_DROPOUT_{self.nav_state}"
        if self.nav_state == 18:
            return "CONFIRMED_AUTO_LAND"
        if self.supervised_hold_active:
            return f"SUPERVISED_HOLD_ACTIVE_NAV_{self.nav_state}"
        if self.landing_command_sent_count == 0 and self.mode_switch_command_sent_count == 0:
            return "NOT_INITIATED"
        now_mono = time.monotonic()
        if self.mode_switch_command_sent_count > 0:
            ack_received = (self.last_mode_switch_ack_mono >= self.last_mode_switch_command_mono)
            if ack_received:
                if self.last_mode_switch_ack_result == 0:
                    return "MODE_SWITCH_ACCEPTED_WAITING_NAV"
                return f"MODE_SWITCH_REJECTED_{self.last_mode_switch_ack_result}"
            if (now_mono - self.last_mode_switch_command_mono) >= 1.0:
                return "MODE_SWITCH_NO_ACK"
            return "MODE_SWITCH_AWAITING_ACK"
        ack_received = (self.last_landing_ack_mono >= self.last_landing_command_mono)
        if ack_received:
            if self.last_landing_ack_result == 0:
                return "ACK_ACCEPTED_WAITING_NAV_STATE"
            return f"CMD_REJECTED_{self.last_landing_ack_result}"
        if (now_mono - self.last_landing_command_mono) >= 1.0:
            return "NO_ACK_RECEIVED"
        return "CMD_SENT_AWAITING_ACK"

    # ----------------------------------------------------------------------
    # PX4 COMMAND PUBLISHERS
    # ----------------------------------------------------------------------
    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_control_pub.publish(msg)

    def publish_farm_setpoint(self, farm_target: np.ndarray):
        north, east, down = self.farm_to_ned_setpoint(farm_target)
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        msg.position = [north, east, down]
        msg.velocity = [math.nan, math.nan, math.nan]
        msg.acceleration = [math.nan, math.nan, math.nan]
        msg.jerk = [math.nan, math.nan, math.nan]
        msg.yaw = math.nan
        msg.yawspeed = math.nan
        self.trajectory_pub.publish(msg)
        self.setpoint_count += 1

    def send_vehicle_command(self, command: int, param1: float = 0.0, param2: float = 0.0, param3: float = 0.0):
        msg = VehicleCommand()
        msg.timestamp = self.now_us()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.param3 = float(param3)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_pub.publish(msg)

    # ----------------------------------------------------------------------
    # SAFETY GUARDS & MONITORS
    # ----------------------------------------------------------------------
    def check_safety_watchdogs(self) -> Tuple[bool, str]:
        now = time.time()

        # 1. Odometry Watchdog
        if self.last_odom_time == 0.0 or (now - self.last_odom_time) > 1.0:
            return False, f"Odometry timeout (age: {now - self.last_odom_time:.2f}s)"

        # 2. Camera Watchdog (mandatory only for vision-driven PPO policy)
        if self.navigation_mode == "ppo_reactive":
            if self.last_camera_time == 0.0 or (now - self.last_camera_time) > 1.5:
                return False, f"Camera timeout (age: {now - self.last_camera_time:.2f}s)"

        # 3. Mission Duration Watchdog
        if self.mission_start_time > 0 and (now - self.mission_start_time) > self.max_duration:
            return False, f"Max test duration exceeded ({self.max_duration:.1f}s)"

        pos = self.farm_position()
        if pos is not None:
            # 4. Altitude Limits
            if pos[2] < self.ALTITUDE_MIN or pos[2] > self.ALTITUDE_MAX:
                return False, f"Altitude limit violation (z={pos[2]:.2f}m not in [{self.ALTITUDE_MIN}, {self.ALTITUDE_MAX}])"

            # 5. Geofence Limits
            if not (self.GEOFENCE_X_MIN <= pos[0] <= self.GEOFENCE_X_MAX and
                    self.GEOFENCE_Y_MIN <= pos[1] <= self.GEOFENCE_Y_MAX):
                return False, f"Geofence violation at [{pos[0]:.2f}, {pos[1]:.2f}]"

        return True, "OK"

    def validate_landing_goal(self, pt: np.ndarray) -> tuple[bool, str]:
        """Validate that landing approach coordinates are outside crop rows, in geofence, and clear of all farm obstacles."""
        if pt is None or len(pt) < 3:
            return False, "Landing point coordinates are invalid or missing."

        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])

        # 1. Geofence checks and boundary safety buffer
        if x < self.GEOFENCE_X_MIN or x > self.GEOFENCE_X_MAX or y < self.GEOFENCE_Y_MIN or y > self.GEOFENCE_Y_MAX:
            return False, f"Landing point [{x:.2f}, {y:.2f}] is outside field geofence ([{self.GEOFENCE_X_MIN}, {self.GEOFENCE_X_MAX}] x [{self.GEOFENCE_Y_MIN}, {self.GEOFENCE_Y_MAX}])."

        if (x - self.GEOFENCE_X_MIN < self.OBSTACLE_MIN_CLEARANCE or
            self.GEOFENCE_X_MAX - x < self.OBSTACLE_MIN_CLEARANCE or
            y - self.GEOFENCE_Y_MIN < self.OBSTACLE_MIN_CLEARANCE or
            self.GEOFENCE_Y_MAX - y < self.OBSTACLE_MIN_CLEARANCE):
            return False, f"Landing point [{x:.2f}, {y:.2f}] is too close to field boundary (< {self.OBSTACLE_MIN_CLEARANCE:.2f}m buffer)."

        # 2. Known physical obstacle checks (Tank, Trees, Poles, Shed)
        # Machinery tank check (farm.sdf: [5.8, 8.2] x [-15.2, -12.8])
        dx_tank = max(0.0, max(self.MACHINERY_TANK_MIN[0] - x, x - self.MACHINERY_TANK_MAX[0]))
        dy_tank = max(0.0, max(self.MACHINERY_TANK_MIN[1] - y, y - self.MACHINERY_TANK_MAX[1]))
        dist_tank = math.hypot(dx_tank, dy_tank)
        if dist_tank < self.OBSTACLE_MIN_CLEARANCE:
            return False, f"Landing point [{x:.2f}, {y:.2f}] is too close to farm machinery tank (clearance {dist_tank:.2f}m < {self.OBSTACLE_MIN_CLEARANCE:.2f}m)."

        # Trees and tree canopies check (farm.sdf: canopy box 3.0m x 3.0m, half-extent 1.50m)
        tree_canopy_half_extent = 1.50
        for tree in self.TREES_XY:
            dx_canopy = max(0.0, (tree[0] - tree_canopy_half_extent) - x, x - (tree[0] + tree_canopy_half_extent))
            dy_canopy = max(0.0, (tree[1] - tree_canopy_half_extent) - y, y - (tree[1] + tree_canopy_half_extent))
            dist_canopy = math.hypot(dx_canopy, dy_canopy)
            if dist_canopy < self.OBSTACLE_MIN_CLEARANCE:
                return False, f"Landing point [{x:.2f}, {y:.2f}] is too close to tree canopy at [{tree[0]}, {tree[1]}] (clearance {dist_canopy:.2f}m < {self.OBSTACLE_MIN_CLEARANCE:.2f}m)."

        # Irrigation poles check (farm.sdf: cylinder r=0.18m)
        for pole in self.IRRIGATION_POLES_XY:
            dist_hull = float(np.linalg.norm([x - pole[0], y - pole[1]])) - self.IRRIGATION_POLE_RADIUS
            if dist_hull < self.OBSTACLE_MIN_CLEARANCE:
                return False, f"Landing point [{x:.2f}, {y:.2f}] is too close to irrigation pole at [{pole[0]}, {pole[1]}] (clearance {dist_hull:.2f}m < {self.OBSTACLE_MIN_CLEARANCE:.2f}m)."

        # Farm shed check (farm.sdf: [15.0, 19.0] x [15.0, 19.0])
        dx_shed = max(0.0, max(self.FARM_SHED_MIN[0] - x, x - self.FARM_SHED_MAX[0]))
        dy_shed = max(0.0, max(self.FARM_SHED_MIN[1] - y, y - self.FARM_SHED_MAX[1]))
        dist_shed = math.hypot(dx_shed, dy_shed)
        if dist_shed < self.OBSTACLE_MIN_CLEARANCE:
            return False, f"Landing point [{x:.2f}, {y:.2f}] is too close to farm shed (clearance {dist_shed:.2f}m < {self.OBSTACLE_MIN_CLEARANCE:.2f}m)."

        # 3. Crop rows exclusion and proximity checks (farm.sdf ground truth)
        # 6 rows at x in {-14.0, -10.0, -6.0, -2.0, 2.0, 6.0}, length 40.0m (y in [-20.0, 20.0]), width 0.56m (half-w 0.28m)
        crop_field_x_min = -14.28
        crop_field_x_max = 6.28
        crop_field_y_min = -20.0
        crop_field_y_max = 20.0

        if (crop_field_x_min <= x <= crop_field_x_max) and (crop_field_y_min <= y <= crop_field_y_max):
            return False, f"Landing point [{x:.2f}, {y:.2f}] is inside active crop row field bounds (x: [{crop_field_x_min}, {crop_field_x_max}], y: [{crop_field_y_min}, {crop_field_y_max}]). Must be outside crop rows!"

        crop_row_centers_x = [-14.0, -10.0, -6.0, -2.0, 2.0, 6.0]
        crop_row_half_w = 0.28
        for rx in crop_row_centers_x:
            dx_row = max(0.0, (rx - crop_row_half_w) - x, x - (rx + crop_row_half_w))
            dy_row = max(0.0, crop_field_y_min - y, y - crop_field_y_max)
            dist_row = math.hypot(dx_row, dy_row)
            if dist_row < self.OBSTACLE_MIN_CLEARANCE:
                return False, f"Landing point [{x:.2f}, {y:.2f}] is too close to crop row at x={rx:.1f} (clearance {dist_row:.2f}m < {self.OBSTACLE_MIN_CLEARANCE:.2f}m)."

        return True, "Clear landing zone verified outside crop rows and obstacles."

    def validate_approach_transit(self, start_pt: np.ndarray, goal_pt: np.ndarray) -> tuple[bool, str]:
        """Verify the 3D linear transit corridor from route completion (e.g. WP99) to the landing approach point.
        Checks discrete step points along the trajectory for obstacle collisions, geofence, and altitude safety."""
        if start_pt is None or goal_pt is None:
            return False, "Transit points invalid."

        p0 = np.array(start_pt[:3], dtype=np.float32)
        p1 = np.array(goal_pt[:3], dtype=np.float32)
        dist_3d = float(np.linalg.norm(p1 - p0))
        steps = max(int(math.ceil(dist_3d / 0.20)), 5)

        for i in range(steps + 1):
            alpha = float(i) / float(steps)
            p = p0 + alpha * (p1 - p0)
            px, py, pz = float(p[0]), float(p[1]), float(p[2])

            # Geofence
            if px < self.GEOFENCE_X_MIN or px > self.GEOFENCE_X_MAX or py < self.GEOFENCE_Y_MIN or py > self.GEOFENCE_Y_MAX:
                return False, f"Transit corridor breaches geofence at [{px:.2f}, {py:.2f}]."

            # Altitude clearance: must stay within flight envelope
            if pz < self.ALTITUDE_MIN or pz > self.ALTITUDE_MAX:
                return False, f"Transit corridor altitude violation ({pz:.2f}m)."

            # Tank clearance: tank height is 3.0m in farm.sdf
            dx_tank = max(0.0, max(self.MACHINERY_TANK_MIN[0] - px, px - self.MACHINERY_TANK_MAX[0]))
            dy_tank = max(0.0, max(self.MACHINERY_TANK_MIN[1] - py, py - self.MACHINERY_TANK_MAX[1]))
            dist_tank = math.hypot(dx_tank, dy_tank)
            if dist_tank < self.OBSTACLE_MIN_CLEARANCE and pz <= 3.0:
                return False, f"Transit corridor conflicts with machinery tank at [{px:.2f}, {py:.2f}] (clearance {dist_tank:.2f}m)."

            # Tree canopies
            tree_canopy_half_extent = 1.50
            for tree in self.TREES_XY:
                dx_t = max(0.0, (tree[0] - tree_canopy_half_extent) - px, px - (tree[0] + tree_canopy_half_extent))
                dy_t = max(0.0, (tree[1] - tree_canopy_half_extent) - py, py - (tree[1] + tree_canopy_half_extent))
                dist_tree = math.hypot(dx_t, dy_t)
                if dist_tree < self.OBSTACLE_MIN_CLEARANCE:
                    return False, f"Transit corridor conflicts with tree at [{tree[0]}, {tree[1]}] (clearance {dist_tree:.2f}m)."

            # Irrigation poles
            for pole in self.IRRIGATION_POLES_XY:
                dist_pole = float(np.linalg.norm([px - pole[0], py - pole[1]])) - self.IRRIGATION_POLE_RADIUS
                if dist_pole < self.OBSTACLE_MIN_CLEARANCE:
                    return False, f"Transit corridor conflicts with irrigation pole at [{pole[0]}, {pole[1]}]."

            # Farm shed
            dx_s = max(0.0, max(self.FARM_SHED_MIN[0] - px, px - self.FARM_SHED_MAX[0]))
            dy_s = max(0.0, max(self.FARM_SHED_MIN[1] - py, py - self.FARM_SHED_MAX[1]))
            dist_s = math.hypot(dx_s, dy_s)
            if dist_s < self.OBSTACLE_MIN_CLEARANCE:
                return False, f"Transit corridor conflicts with farm shed at [{px:.2f}, {py:.2f}]."

            # If passing above crop rows, verify vertical canopy clearance (crops are 0.90m high)
            if -14.28 <= px <= 6.28 and -20.0 <= py <= 20.0:
                crop_canopy_height = 0.90
                vert_clearance = pz - crop_canopy_height
                if vert_clearance < 0.50:
                    return False, f"Transit corridor has insufficient vertical clearance over crop row ({vert_clearance:.2f}m < 0.50m at [{px:.2f}, {py:.2f}])."

        return True, f"Transit corridor verified clear (length {dist_3d:.2f}m, {steps + 1} samples)."

    def constrain_target(self, proposed_target: np.ndarray) -> np.ndarray:
        """Enforce geofence, altitude limits, and multi-obstacle clearance."""
        target = proposed_target.astype(np.float32).copy()
        overridden = False

        # Clip to Geofence
        orig_x, orig_y, orig_z = float(target[0]), float(target[1]), float(target[2])
        target[0] = np.clip(target[0], self.GEOFENCE_X_MIN, self.GEOFENCE_X_MAX)
        target[1] = np.clip(target[1], self.GEOFENCE_Y_MIN, self.GEOFENCE_Y_MAX)
        target[2] = np.clip(target[2], self.ALTITUDE_MIN, self.ALTITUDE_MAX)
        if target[0] != orig_x or target[1] != orig_y or target[2] != orig_z:
            overridden = True

        # Check Irrigation Poles (radius 0.18m + 0.80m buffer)
        for pole in self.IRRIGATION_POLES_XY:
            dist_center = float(np.linalg.norm(target[:2] - pole))
            dist_hull = dist_center - self.IRRIGATION_POLE_RADIUS
            if dist_hull < self.OBSTACLE_MIN_CLEARANCE:
                direction = (target[:2] - pole) / (dist_center + 1e-6)
                target[:2] = pole + direction * (self.IRRIGATION_POLE_RADIUS + self.OBSTACLE_MIN_CLEARANCE + 0.02)
                overridden = True

        # Check Trees (radius 0.35m + 0.80m buffer)
        for tree in self.TREES_XY:
            dist_center = float(np.linalg.norm(target[:2] - tree))
            dist_hull = dist_center - self.TREE_RADIUS
            if dist_hull < self.OBSTACLE_MIN_CLEARANCE:
                direction = (target[:2] - tree) / (dist_center + 1e-6)
                target[:2] = tree + direction * (self.TREE_RADIUS + self.OBSTACLE_MIN_CLEARANCE + 0.02)
                overridden = True

        # Check Machinery Tank: [5.8, 8.2] x [-15.2, -12.8]
        px, py = float(target[0]), float(target[1])
        dx = max(0.0, max(self.MACHINERY_TANK_MIN[0] - px, px - self.MACHINERY_TANK_MAX[0]))
        dy = max(0.0, max(self.MACHINERY_TANK_MIN[1] - py, py - self.MACHINERY_TANK_MAX[1]))
        dist_tank = math.hypot(dx, dy)
        if dist_tank < self.OBSTACLE_MIN_CLEARANCE:
            tank_center = (self.MACHINERY_TANK_MIN + self.MACHINERY_TANK_MAX) / 2.0
            vec = target[:2] - tank_center
            norm_v = np.linalg.norm(vec)
            dir_tank = vec / (norm_v + 1e-6)
            target[:2] = target[:2] + dir_tank * (self.OBSTACLE_MIN_CLEARANCE - dist_tank + 0.05)
            overridden = True

        # Check Farm Shed: [15.0, 19.0] x [15.0, 19.0]
        dx_s = max(0.0, max(self.FARM_SHED_MIN[0] - px, px - self.FARM_SHED_MAX[0]))
        dy_s = max(0.0, max(self.FARM_SHED_MIN[1] - py, py - self.FARM_SHED_MAX[1]))
        dist_shed = math.hypot(dx_s, dy_s)
        if dist_shed < self.OBSTACLE_MIN_CLEARANCE:
            shed_center = (self.FARM_SHED_MIN + self.FARM_SHED_MAX) / 2.0
            vec = target[:2] - shed_center
            norm_v = np.linalg.norm(vec)
            dir_shed = vec / (norm_v + 1e-6)
            target[:2] = target[:2] + dir_shed * (self.OBSTACLE_MIN_CLEARANCE - dist_shed + 0.05)
            overridden = True

        self.last_safety_override = overridden
        return target

    def trigger_abort(self, reason: str):
        self.abort_reason = reason
        self.get_logger().error(f"SAFETY ABORT TRIGGERED: {reason}")
        self.get_logger().warn("Commanding emergency landing and holding safe position.")
        self.issue_landing_command(f"SAFETY_ABORT: {reason}")
        self.set_phase("LANDING")

    def evaluate_touchdown_conditions(self, pos: Optional[np.ndarray], now_mono: float) -> Tuple[bool, str]:
        """Evaluates all mandatory conditions for ground touchdown with strict contact verification.

        Requirement 1: Normal touchdown confirmation requires fresh PX4 ground_contact or landed telemetry.
        Requirement 2: Kinematic fallback requires BOTH minimum landing-phase duration and continuous kinematic rest.
                       Resets the rest timer whenever any kinematic condition is violated.
        Requirement 3: Kinematic fallback is treated as suspected touchdown / land-detector failure.
        """
        def _reset_kinematic_rest():
            self.kinematic_rest_since_mono = None

        # 1. Odometry freshness (<= 0.5s)
        if self.last_odom_mono == 0.0 or (now_mono - self.last_odom_mono) > 0.5:
            _reset_kinematic_rest()
            elapsed = now_mono - self.last_odom_mono if self.last_odom_mono > 0.0 else 999.0
            return False, f"Stale odometry (elapsed={elapsed:.2f}s > 0.5s)"

        # 2. Status freshness (<= 2.0s sim-time or <= status_timeout_s wall-clock)
        status_timeout = getattr(self, "status_timeout_s", 5.0)
        status_elapsed_mono = now_mono - self.last_status_mono if self.last_status_mono > 0.0 else 999.0
        status_stale = False
        if hasattr(self, "last_odom_sim_us") and hasattr(self, "last_status_sim_us") and self.last_odom_sim_us > 0 and self.last_status_sim_us > 0:
            sim_status_dt = (self.last_odom_sim_us - self.last_status_sim_us) * 1e-6
            if sim_status_dt > 2.0 and status_elapsed_mono > status_timeout:
                status_stale = True
        elif status_elapsed_mono > status_timeout:
            status_stale = True

        if self.last_status_mono == 0.0 or status_stale:
            _reset_kinematic_rest()
            return False, f"Stale status (elapsed={status_elapsed_mono:.2f}s > {status_timeout:.1f}s)"

        # 3. Altitude check (pos[2] <= 0.35m)
        if pos is None:
            _reset_kinematic_rest()
            return False, "Position vector is None"
        if pos[2] > self.TOUCHDOWN_ALT_MAX:
            _reset_kinematic_rest()
            return False, f"Altitude too high ({pos[2]:.2f}m > {self.TOUCHDOWN_ALT_MAX:.2f}m)"

        # 4. Velocity check (horizontal and vertical speeds <= 0.15 m/s)
        if self.velocity_ned is None:
            _reset_kinematic_rest()
            return False, "Velocity vector is None"
        v_horiz = math.hypot(float(self.velocity_ned[0]), float(self.velocity_ned[1]))
        v_vert = abs(float(self.velocity_ned[2]))
        if v_horiz > self.TOUCHDOWN_VEL_MAX or v_vert > self.TOUCHDOWN_VEL_MAX:
            _reset_kinematic_rest()
            return False, f"Velocity too high (v_xy={v_horiz:.2f}m/s, v_z={v_vert:.2f}m/s > {self.TOUCHDOWN_VEL_MAX:.2f}m/s)"

        # 5. Land detector freshness (<= 1.5s sim-time or <= land_detector_timeout_s wall-clock)
        # In SITL at RTF ~ 0.22, PX4 LandDetector 1Hz messages arrive every ~4.5s wall-clock.
        land_timeout = getattr(self, "land_detector_timeout_s", 6.0)
        land_elapsed_mono = now_mono - self.last_land_detected_mono if self.last_land_detected_mono > 0.0 else 999.0
        land_stale = False
        if hasattr(self, "last_odom_sim_us") and hasattr(self, "last_land_detected_sim_us") and self.last_odom_sim_us > 0 and self.last_land_detected_sim_us > 0:
            sim_land_dt = (self.last_odom_sim_us - self.last_land_detected_sim_us) * 1e-6
            if sim_land_dt > 1.5 and land_elapsed_mono > land_timeout:
                land_stale = True
        elif land_elapsed_mono > land_timeout:
            land_stale = True

        if self.last_land_detected_mono == 0.0 or land_stale:
            _reset_kinematic_rest()
            return False, f"Land detector stale (elapsed={land_elapsed_mono:.2f}s > {land_timeout:.1f}s)"

        # Continuous Kinematic Rest Check:
        # Strict resting threshold: alt <= 0.15m and speeds <= 0.08 m/s
        kinematic_rest_conditions_met = (pos[2] <= 0.15 and v_horiz <= 0.08 and v_vert <= 0.08)
        if kinematic_rest_conditions_met:
            if self.kinematic_rest_since_mono is None:
                self.kinematic_rest_since_mono = now_mono
        else:
            # RESET immediately whenever any kinematic condition is violated (Requirement 2)
            _reset_kinematic_rest()

        # 6. Land detector state & contact verification
        # Normal pathway: fresh PX4 telemetry confirms ground contact or landed
        if self.land_detected or self.ground_contact:
            self.kinematic_suspected_touchdown = False
            self.touchdown_confirmation_type = "NOMINAL_PX4_TELEMETRY"
            return True, "OK"

        # PX4 LandDetector reports AIRBORNE:
        # Evaluate Bounded Kinematic Fallback (Requirements 2 & 3):
        min_landing_dur = getattr(self, "kinematic_fallback_landing_duration_s", self.KINEMATIC_FALLBACK_LANDING_DURATION_S)
        landing_elapsed = self.phase_elapsed()

        if landing_elapsed < min_landing_dur:
            self.touchdown_confirmation_type = "NONE"
            return False, (
                f"Land detector reports airborne (landed={self.land_detected}, contact={self.ground_contact}); "
                f"kinematic fallback inactive until T+{min_landing_dur:.1f}s (landing elapsed {landing_elapsed:.1f}s)"
            )

        if not kinematic_rest_conditions_met:
            self.touchdown_confirmation_type = "NONE"
            return False, (
                f"Land detector reports airborne (landed={self.land_detected}, contact={self.ground_contact}) "
                f"and vehicle not at kinematic rest (alt={pos[2]:.2f}m, v_xy={v_horiz:.2f}m/s, v_z={v_vert:.2f}m/s)"
            )

        min_rest_dur = getattr(self, "kinematic_fallback_rest_duration_s", self.KINEMATIC_FALLBACK_REST_DURATION_S)
        rest_elapsed = now_mono - self.kinematic_rest_since_mono if self.kinematic_rest_since_mono else 0.0

        if rest_elapsed < min_rest_dur:
            self.touchdown_confirmation_type = "NONE"
            return False, (
                f"Land detector reports airborne; accumulating continuous kinematic rest "
                f"({rest_elapsed:.2f}s/{min_rest_dur:.1f}s)"
            )

        # Both requirements satisfied: Suspected touchdown / land-detector failure (Requirement 3)
        self.kinematic_suspected_touchdown = True
        self.touchdown_confirmation_type = "KINEMATIC_FALLBACK_SUSPECTED"

        if now_mono - self.last_kinematic_fallback_warn_mono >= 3.0:
            self.get_logger().warn(
                f"[TOUCHDOWN FALLBACK] Suspected touchdown / LandDetector failure: PX4 reports airborne "
                f"(landed={self.land_detected}, contact={self.ground_contact}) but vehicle has been "
                f"at kinematic rest for {rest_elapsed:.2f}s (landing elapsed {landing_elapsed:.1f}s >= {min_landing_dur:.1f}s). "
                f"Treating as SUSPECTED touchdown under supervised observation."
            )
            self.last_kinematic_fallback_warn_mono = now_mono

        return True, "OK"

    # ----------------------------------------------------------------------
    # PPO OBSERVATION PIPELINE
    # ----------------------------------------------------------------------
    def prepare_observation(self) -> Optional[Tuple[dict, np.ndarray, float]]:
        if self.latest_image is None:
            return None
        pos = self.farm_position()
        if pos is None:
            return None

        # 1. Resize Image: 1280x960 -> 128x128 uint8
        try:
            image_128 = cv2.resize(
                self.latest_image, (128, 128), interpolation=cv2.INTER_AREA
            )
        except Exception:
            h, w = self.latest_image.shape[:2]
            y_idx = np.linspace(0, h - 1, 128).astype(np.int32)
            x_idx = np.linspace(0, w - 1, 128).astype(np.int32)
            image_128 = self.latest_image[y_idx][:, x_idx]

        # 2. Compute Relative Goal to active waypoint
        active_wp = self.waypoints[self.current_wp_index]
        relative_goal = active_wp - pos
        dist_to_wp = float(np.linalg.norm(relative_goal))

        # 3. Normalize Goal: divide by 40.0m, clip [-1.0, 1.0]
        normalized_goal = np.clip(relative_goal / self.goal_scale, -1.0, 1.0).astype(
            np.float32
        )

        obs_dict = {
            "image": image_128.astype(np.uint8),
            "goal": normalized_goal,
        }
        return obs_dict, relative_goal, dist_to_wp

    # ----------------------------------------------------------------------
    # PPO INFERENCE LOOP (5 Hz)
    # ----------------------------------------------------------------------
    def inference_loop(self):
        if self.finished or self.phase != "PPO_ACTIVE" or self.navigation_mode == "position_setpoint":
            return

        obs_data = self.prepare_observation()
        if obs_data is None:
            return

        obs_dict, rel_goal, dist_to_wp = obs_data
        self.last_norm_goal = [float(g) for g in obs_dict["goal"]]
        self.last_dist_to_wp = dist_to_wp

        # Run PPO Policy Prediction
        action, _ = self.model.predict(obs_dict, deterministic=True)
        action = int(np.asarray(action).item())
        self.last_action = action
        self.inference_count += 1
        self.action_history.append(action)
        self.all_actions_logged.append(action)

        pos = self.farm_position()
        if pos is None:
            return

        # FarmPPO5 Action Translation
        # 0: +X (East), 1: -X (West), 2: +Y (North), 3: -Y (South), 4: +Z (Up), 5: -Z (Down), 6: Hover
        delta = np.zeros(3, dtype=np.float32)
        action_names = {
            0: "+X (East)",
            1: "-X (West)",
            2: "+Y (North)",
            3: "-Y (South)",
            4: "+Z (Up)",
            5: "-Z (Down)",
            6: "Hover",
        }
        self.last_action_name = action_names.get(action, "Unknown")

        # ── Supervisory Lateral Assist (Hysteresis Window) ─────────────────────
        # Mirrors evaluate_ppo_coverage.py logic (11/11 multirow offline success):
        # If the UAV is not closing on the active waypoint for >= 4 consecutive
        # inference cycles, override PPO for 8 steps with the dominant-axis action.
        # Disabled entirely during single-row demo (enable_supervisory_assist=False).
        action_to_apply = action
        was_assisted = False

        if self.supervisory_assist_enabled:
            # Progress check
            if dist_to_wp >= self.supervisory_prev_dist_to_wp - 0.05:
                self.supervisory_stuck_counter += 1
            else:
                self.supervisory_stuck_counter = max(0, self.supervisory_stuck_counter - 1)
            self.supervisory_prev_dist_to_wp = dist_to_wp

            # Trigger assist window
            if self.supervisory_stuck_counter >= 4:
                self.supervisory_assist_steps_remaining = 8
                self.supervisory_stuck_counter = 0
                active_wp = self.waypoints[self.current_wp_index]
                self.get_logger().warn(
                    f"[Supervisory] WP{self.current_wp_index+1:02d} STALL detected "
                    f"(dist={dist_to_wp:.2f}m). Engaging 8-step directional nudge."
                )

            if self.supervisory_assist_steps_remaining > 0:
                self.supervisory_assist_steps_remaining -= 1
                was_assisted = True
                self.supervisory_assist_total += 1
                active_wp = self.waypoints[self.current_wp_index]
                dx = float(active_wp[0]) - pos[0]
                dy = float(active_wp[1]) - pos[1]
                # Dominant-axis action (altitude already handled by Hybrid 2.5D)
                if abs(dx) > abs(dy):
                    action_to_apply = 0 if dx > 0 else 1   # +X East or -X West
                else:
                    action_to_apply = 2 if dy > 0 else 3   # +Y North or -Y South

        # Replace action with supervised action for this step
        action = action_to_apply
        # Update logged action name for telemetry
        if was_assisted:
            self.last_action_name = "[SUP]" + action_names.get(action, "Unknown")
        else:
            self.last_action_name = action_names.get(action, "Unknown")
        # ── End Supervisory Assist ─────────────────────────────────────────────

        if action == 0:
            delta[0] = self.action_step
        elif action == 1:
            delta[0] = -self.action_step
        elif action == 2:
            delta[1] = self.action_step
        elif action == 3:
            delta[1] = -self.action_step
        elif action == 4:
            if not getattr(self, "enable_hybrid_25d", False):
                delta[2] = self.action_step
        elif action == 5:
            if not getattr(self, "enable_hybrid_25d", False):
                delta[2] = -self.action_step
        elif action == 6:
            pass

        proposed = pos + delta
        if getattr(self, "enable_hybrid_25d", False):
            # Fixed-Altitude Decoupled Hybrid 2.5D Architecture:
            # PPO lateral policy drives horizontal (X, Y) setpoint tracking.
            # Cruise altitude is strictly locked to self.cruise_altitude_m (2.50m AGL),
            # preventing Action 4 (+Z Up) climb ratcheting and ceiling safety aborts.
            proposed[2] = getattr(self, "cruise_altitude_m", 2.50)
        self.raw_proposed_target = proposed.copy()
        constrained = self.constrain_target(proposed)

        if not self.dry_run:
            self.current_farm_target = constrained.copy()

        # Periodic Diagnostic Log
        if self.inference_count % 5 == 0:
            active_wp = self.waypoints[self.current_wp_index]
            self.get_logger().info(
                f"PPO #{self.inference_count:04d} | Act={action} ({self.last_action_name}) | "
                f"WP{self.current_wp_index + 1:02d} Target=[{active_wp[0]:.1f}, {active_wp[1]:.1f}] | "
                f"Pos=[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}] | "
                f"DistWP={dist_to_wp:.2f}m | "
                f"GoalNorm=[{obs_dict['goal'][0]:.2f}, {obs_dict['goal'][1]:.2f}, {obs_dict['goal'][2]:.2f}]"
            )

    # ----------------------------------------------------------------------
    # MAIN CONTROL & SAFETY LOOP (10 Hz)
    # ----------------------------------------------------------------------
    def control_loop(self):
        if self.finished:
            return

        # Publish Offboard heartbeat while active mission or while armed in supervised hold during FINISHED
        if self.phase != "FINISHED" or (self.arming_state == 2 and self.supervised_hold_active):
            self.publish_offboard_control_mode()

        pos = self.farm_position()
        if pos is None:
            if self.phase_elapsed() % 2.0 < 0.1:
                self.get_logger().info("Waiting for VehicleOdometry telemetry...")
            return

        now_sec = time.time()
        now_mono = time.monotonic()

        # Record Telemetry History
        row = {
            "timestamp": now_sec,
            "x_enu": float(pos[0]),
            "y_enu": float(pos[1]),
            "z_enu": float(pos[2]),
            "vx_enu": float(self.velocity_ned[1]) if self.velocity_ned is not None else 0.0,
            "vy_enu": float(self.velocity_ned[0]) if self.velocity_ned is not None else 0.0,
            "vz_enu": -float(self.velocity_ned[2]) if self.velocity_ned is not None else 0.0,
            "phase": self.phase,
            "arming_state": self.arming_state if self.arming_state is not None else 0,
            "nav_state": self.nav_state if self.nav_state is not None else 0,
            "raw_target_x": float(self.raw_proposed_target[0]) if self.raw_proposed_target is not None else 0.0,
            "raw_target_y": float(self.raw_proposed_target[1]) if self.raw_proposed_target is not None else 0.0,
            "raw_target_z": float(self.raw_proposed_target[2]) if self.raw_proposed_target is not None else 0.0,
            "target_x": float(self.current_farm_target[0]) if self.current_farm_target is not None else 0.0,
            "target_y": float(self.current_farm_target[1]) if self.current_farm_target is not None else 0.0,
            "target_z": float(self.current_farm_target[2]) if self.current_farm_target is not None else 0.0,
            "ppo_action": -1 if self.navigation_mode == "position_setpoint" else (self.last_action if self.last_action is not None else -1),
            "ppo_action_name": "POSITION_SETPOINT_TRACKING" if self.navigation_mode == "position_setpoint" else self.last_action_name,
            "ppo_goal_x": self.last_norm_goal[0],
            "ppo_goal_y": self.last_norm_goal[1],
            "ppo_goal_z": self.last_norm_goal[2],
            "dist_to_wp": self.last_dist_to_wp,
            "active_wp_idx": self.current_wp_index,
            "safety_override": int(self.last_safety_override),
            "camera_frames": self.camera_frame_count,
            "land_detected": int(self.land_detected),
        }
        self.trajectory_history.append(row)

        # ------------------------------------------------------------------
        # 1. PRESTREAM: Stream initial hover setpoint to prime PX4 Offboard
        # ------------------------------------------------------------------
        if self.phase == "PRESTREAM":
            initial_target = np.array(
                [self.SPAWN_X_FARM, self.SPAWN_Y_FARM, self.takeoff_altitude],
                dtype=np.float32,
            )
            self.publish_farm_setpoint(initial_target)

            if self.setpoint_count >= 20:
                self.get_logger().info("20 setpoints streamed. Requesting OFFBOARD mode.")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0,  # Custom mode
                    param2=6.0,  # PX4 Offboard mode
                )
                self.last_command_time = now_sec
                self.set_phase("WAIT_OFFBOARD")

        # ------------------------------------------------------------------
        # 2. WAIT_OFFBOARD: Wait for nav_state == 14 (OFFBOARD confirmed)
        # ------------------------------------------------------------------
        elif self.phase == "WAIT_OFFBOARD":
            initial_target = np.array(
                [self.SPAWN_X_FARM, self.SPAWN_Y_FARM, self.takeoff_altitude],
                dtype=np.float32,
            )
            self.publish_farm_setpoint(initial_target)

            if self.nav_state == 14:
                self.get_logger().info("OFFBOARD mode confirmed (nav_state=14). Sending ARM command.")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    param1=1.0,  # Arm
                )
                self.last_command_time = now_sec
                self.set_phase("WAIT_ARM")
            elif now_sec - self.last_command_time >= 1.5:
                self.get_logger().info("Re-sending OFFBOARD mode request...")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0,
                    param2=6.0,
                )
                self.last_command_time = now_sec

        # ------------------------------------------------------------------
        # 3. WAIT_ARM: Wait for arming_state == 2 (ARMED confirmed)
        # ------------------------------------------------------------------
        elif self.phase == "WAIT_ARM":
            initial_target = np.array(
                [self.SPAWN_X_FARM, self.SPAWN_Y_FARM, self.takeoff_altitude],
                dtype=np.float32,
            )
            self.publish_farm_setpoint(initial_target)

            if self.arming_state == 2:
                self.get_logger().info("ARM confirmed (arming_state=2). Climbing to cruise altitude.")
                self.current_farm_target = initial_target.copy()
                self.set_phase("TAKEOFF_CLIMB")
            elif now_sec - self.last_command_time >= 1.5:
                self.get_logger().info("Re-sending ARM command...")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    param1=1.0,
                )
                self.last_command_time = now_sec
            elif self.phase_elapsed() >= 12.0:
                self.trigger_abort("ARM confirmation timed out.")

        # ------------------------------------------------------------------
        # 4. TAKEOFF_CLIMB: Ascend to cruise altitude (2.5 m AGL)
        # ------------------------------------------------------------------
        elif self.phase == "TAKEOFF_CLIMB":
            initial_target = np.array(
                [self.SPAWN_X_FARM, self.SPAWN_Y_FARM, self.takeoff_altitude],
                dtype=np.float32,
            )
            self.publish_farm_setpoint(initial_target)

            current_alt = pos[2]
            if current_alt >= (self.takeoff_altitude - 0.50):
                if self.navigation_mode == "ppo_reactive" and (not self.camera_verified or self.latest_image is None):
                    self.get_logger().warning("Takeoff altitude reached but waiting for camera feed...")
                    if self.phase_elapsed() >= 25.0:
                        self.trigger_abort("Camera feed missing after takeoff.")
                else:
                    mode_name = "Deterministic Offboard Position Control" if self.navigation_mode == "position_setpoint" else "FarmPPO5 Autonomous Policy Control"
                    cam_info = f"Camera active ({self.camera_frame_count} frames). " if self.camera_verified else ""
                    self.get_logger().info(
                        f"Takeoff verified at altitude {current_alt:.2f}m. "
                        f"{cam_info}Engaging {mode_name}!"
                    )
                    self.mission_start_time = time.time()
                    self.current_farm_target = initial_target.copy()
                    self.set_phase("PPO_ACTIVE")

            elif self.phase_elapsed() >= 20.0:
                self.trigger_abort(f"Takeoff climb timed out (alt={current_alt:.2f}m).")

        # ------------------------------------------------------------------
        # 5. PPO_ACTIVE: Autonomous Navigation
        # ------------------------------------------------------------------
        elif self.phase == "PPO_ACTIVE":
            # Safety Watchdogs Check
            safe, reason = self.check_safety_watchdogs()
            if not safe:
                self.trigger_abort(reason)
                return

            # Publish active target setpoint
            if self.navigation_mode == "position_setpoint":
                active_wp = self.waypoints[self.current_wp_index]
                self.current_farm_target = self.constrain_target(active_wp)

            if self.current_farm_target is not None and not self.dry_run:
                self.publish_farm_setpoint(self.current_farm_target)

            # Check Waypoint Reach Condition
            active_wp = self.waypoints[self.current_wp_index]
            dist_to_wp = float(np.linalg.norm(pos - active_wp))

            if dist_to_wp <= self.wp_threshold:
                self.waypoints_completed += 1
                self.get_logger().info("==========================================================")
                self.get_logger().info(
                    f"WAYPOINT WP{self.current_wp_index + 1:02d} REACHED! "
                    f"(Distance: {dist_to_wp:.2f}m <= {self.wp_threshold:.2f}m) | "
                    f"Position: [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]"
                )
                self.get_logger().info(
                    f"Entering WAYPOINT_HOLD phase for {self.hold_duration_s:.1f}s."
                )
                self.get_logger().info("==========================================================")
                self.set_phase("WAYPOINT_HOLD")
                return

        # ------------------------------------------------------------------
        # 6. WAYPOINT_HOLD: Hold position setpoint at target waypoint
        # ------------------------------------------------------------------
        elif self.phase == "WAYPOINT_HOLD":
            if self.current_farm_target is not None:
                self.publish_farm_setpoint(self.current_farm_target)

            if self.phase_elapsed() >= self.hold_duration_s:
                self.get_logger().info(
                    f"Waypoint hold duration completed ({self.hold_duration_s:.1f}s)."
                )
                if self.wp1_only or (self.current_wp_index + 1) >= len(self.waypoints):
                    self.coverage_completed = True
                    if getattr(self, "enable_landing_approach", True):
                        self.get_logger().info("==========================================================")
                        self.get_logger().info(
                            f"All {len(self.waypoints)} coverage waypoints achieved! "
                            f"Navigating horizontally to designated landing approach point: "
                            f"[{self.landing_approach_point[0]:.2f}, {self.landing_approach_point[1]:.2f}, {self.landing_approach_point[2]:.2f}] "
                            f"outside crop rows."
                        )
                        self.get_logger().info("==========================================================")
                        target_pt = self.landing_approach_point.copy()
                        if getattr(self, "enable_hybrid_25d", False):
                            target_pt[2] = getattr(self, "cruise_altitude_m", 2.50)
                        self.current_farm_target = self.constrain_target(target_pt)
                        self.set_phase("NAVIGATE_TO_LANDING_APPROACH")
                    else:
                        self.get_logger().info("Target waypoint mission achieved! Initiating direct safe landing.")
                        self.route_completed = True
                        self.issue_landing_command("ROUTE_COMPLETED")
                        self.set_phase("LANDING")
                else:
                    self.current_wp_index += 1
                    next_wp = self.waypoints[self.current_wp_index]
                    if getattr(self, "enable_hybrid_25d", False) and self.current_farm_target is not None:
                        self.current_farm_target[2] = getattr(self, "cruise_altitude_m", 2.50)
                    self.get_logger().info(
                        f"Sequencing to WP{self.current_wp_index + 1:02d}: "
                        f"[{next_wp[0]:.1f}, {next_wp[1]:.1f}, {next_wp[2]:.1f}]"
                    )
                    self.set_phase("PPO_ACTIVE")

        # ------------------------------------------------------------------
        # 6b. NAVIGATE_TO_LANDING_APPROACH: Horizontal transit to clear landing zone
        # ------------------------------------------------------------------
        elif self.phase == "NAVIGATE_TO_LANDING_APPROACH":
            # Safety Watchdogs Check
            safe, reason = self.check_safety_watchdogs()
            if not safe:
                self.trigger_abort(reason)
                return

            # Keep setpoint pinned to landing approach point at cruise altitude
            target_pt = self.landing_approach_point.copy()
            if getattr(self, "enable_hybrid_25d", False):
                target_pt[2] = getattr(self, "cruise_altitude_m", 2.50)
            self.current_farm_target = self.constrain_target(target_pt)

            if not self.dry_run:
                self.publish_farm_setpoint(self.current_farm_target)

            # Check arrival at landing approach point
            horiz_dist = float(np.linalg.norm(pos[:2] - self.landing_approach_point[:2]))
            alt_err = abs(pos[2] - self.landing_approach_point[2])
            self.last_dist_to_wp = horiz_dist

            if horiz_dist <= self.landing_acceptance_radius_m and alt_err <= 0.60:
                self.landing_approach_reached = True
                self.landing_approach_reached_mono = now_mono
                self.get_logger().info("==========================================================")
                self.get_logger().info(
                    f"LANDING APPROACH POINT REACHED! "
                    f"(Horizontal Dist: {horiz_dist:.2f}m <= {self.landing_acceptance_radius_m:.2f}m, "
                    f"Alt: {pos[2]:.2f}m) | "
                    f"Entering LANDING_HOLD phase for {self.landing_hold_duration_s:.1f}s."
                )
                self.get_logger().info("==========================================================")
                self.set_phase("LANDING_HOLD")
                return
            elif self.phase_elapsed() >= getattr(self, "landing_approach_timeout_s", 60.0):
                self.trigger_abort(
                    f"Transit to landing approach point timed out after {self.phase_elapsed():.1f}s "
                    f"(horiz_dist={horiz_dist:.2f}m > {self.landing_acceptance_radius_m:.2f}m)."
                )
                return

        # ------------------------------------------------------------------
        # 6c. LANDING_HOLD: Hold position stable at landing zone before initiating descent
        # ------------------------------------------------------------------
        elif self.phase == "LANDING_HOLD":
            safe, reason = self.check_safety_watchdogs()
            if not safe:
                self.trigger_abort(reason)
                return

            if self.current_farm_target is not None and not self.dry_run:
                self.publish_farm_setpoint(self.current_farm_target)

            if self.phase_elapsed() >= self.landing_hold_duration_s:
                self.landing_approach_held = True
                self.route_completed = True
                self.get_logger().info("==========================================================")
                self.get_logger().info(
                    f"Landing approach hold completed ({self.landing_hold_duration_s:.1f}s). "
                    f"Position stable outside crop rows at [{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]. "
                    f"Initiating safe PX4 landing."
                )
                self.get_logger().info("==========================================================")
                self.issue_landing_command("LANDING_APPROACH_COMPLETED")
                self.set_phase("LANDING")

        # ------------------------------------------------------------------
        # 7. LANDING: Controlled descent and 7-condition touchdown persistence
        # ------------------------------------------------------------------
        elif self.phase == "LANDING":
            # --------------------------------------------------------------
            # Closed-Loop Landing Verification & Multi-Tier Recovery
            # --------------------------------------------------------------
            if not self.auto_land_confirmed:
                if self.nav_state == 18:
                    self.auto_land_confirmed = True
                    self.auto_land_confirmed_at_mono = now_mono
                    self.landing_status_detail = "CONFIRMED_AUTO_LAND"
                    self.supervised_hold_active = False
                    self.get_logger().info("PX4 AUTO_LAND mode confirmed via telemetry (nav_state=18).")
                elif self.landing_command_sent_count <= self.MAX_LANDING_CMD_RETRIES:
                    # Tier 1: Direct VEHICLE_CMD_NAV_LAND Retries
                    time_since_last_cmd = now_mono - self.last_landing_command_mono
                    if time_since_last_cmd >= self.LANDING_CMD_RETRY_INTERVAL_S:
                        ack_grace = (self.last_landing_ack_result == 0 and (now_mono - self.last_landing_ack_mono) < 1.0)
                        if not ack_grace:
                            retry_trigger = f"RETRY_{self.landing_command_sent_count}_NAV_{self.nav_state}"
                            self.issue_landing_command(retry_trigger)
                elif self.mode_switch_command_sent_count < self.MAX_MODE_SWITCH_RETRIES:
                    # Tier 2: AUTO_LAND Mode-Switch Fallback (VEHICLE_CMD_DO_SET_MODE)
                    time_since_last_ms = now_mono - self.last_mode_switch_command_mono
                    if time_since_last_ms >= self.LANDING_CMD_RETRY_INTERVAL_S:
                        ack_grace = (self.last_mode_switch_ack_result == 0 and (now_mono - self.last_mode_switch_ack_mono) < 1.0)
                        if not ack_grace:
                            ms_trigger = f"DO_SET_MODE_AUTO_LAND_{self.mode_switch_command_sent_count + 1}"
                            self.issue_mode_switch_command(4, 6, ms_trigger)  # main=4 (AUTO), sub=6 (AUTO_LAND)
                            self.landing_status_detail = f"MODE_SWITCH_SENT (#{self.mode_switch_command_sent_count})"
                else:
                    # Tier 3 & Tier 4: Autonomous Land could not be engaged
                    if not self.supervised_hold_active:
                        self.supervised_hold_active = True
                        # Halt unverified descent: capture current horizontal position & safe altitude
                        if pos is not None:
                            self.supervised_hold_target = np.array([pos[0], pos[1], max(float(pos[2]), 1.5)], dtype=np.float32)
                        elif self.current_farm_target is not None:
                            self.supervised_hold_target = np.copy(self.current_farm_target)
                            self.supervised_hold_target[2] = float(getattr(self, "cruise_altitude_m", 2.5))

                        # Check Tier 3 RTL prerequisites
                        if self.rtl_enabled and self.home_position_valid:
                            self.get_logger().warn("[RECOVERY TIER 3] Attempting RTL failsafe fallback.")
                            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_RETURN_TO_LAUNCH)
                        else:
                            self.get_logger().error(
                                "[CRITICAL OPERATOR ALERT] Supervised Recovery Active! Autonomous landing unconfirmed "
                                f"(NAV_LAND sent={self.landing_command_sent_count}, DO_SET_MODE sent={self.mode_switch_command_sent_count}, nav_state={self.nav_state}). "
                                f"RTL bypassed (rtl_enabled={self.rtl_enabled}, home_valid={self.home_position_valid}). "
                                f"Halted descent setpoints; holding stationary safe hover. Operator takeover required via QGC/RC!"
                            )
                            # Command PX4 into AUTO_LOITER (Hold) mode
                            self.send_vehicle_command(
                                VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                                param1=1.0,
                                param2=4.0,  # PX4_CUSTOM_MAIN_MODE_AUTO
                                param3=3.0,  # PX4_CUSTOM_SUB_MODE_AUTO_LOITER
                            )
                        self.landing_status_detail = f"SUPERVISED_HOLD_ACTIVE_NAV_{self.nav_state}"
                        self.test_success = False
                        self.abort_reason = f"Supervised recovery active: autonomous landing unconfirmed ({self.landing_status_detail})"

            elif self.nav_state != 18 and not self.touchdown_confirmed:
                # Vehicle unexpectedly dropped out of AUTO_LAND prior to touchdown
                if (now_mono - self.last_landing_command_mono) >= self.LANDING_CMD_RETRY_INTERVAL_S:
                    if self.landing_command_sent_count <= (self.MAX_LANDING_CMD_RETRIES + 2):
                        self.get_logger().error(
                            f"[SAFETY ALERT] Vehicle dropped out of AUTO_LAND (nav_state={self.nav_state}). Re-commanding NAV_LAND!"
                        )
                        self.issue_landing_command(f"RE_ASSERT_DROPOUT_NAV_{self.nav_state}")

            # Publish setpoint:
            # If supervised hold is active, publish the stationary safe hold target (halt unverified descent)
            if self.supervised_hold_active and self.supervised_hold_target is not None:
                self.publish_farm_setpoint(self.supervised_hold_target)
            elif self.current_farm_target is not None:
                self.publish_farm_setpoint(self.current_farm_target)

            # Evaluate touchdown gate
            all_ok, reason = self.evaluate_touchdown_conditions(pos, now_mono)
            persistence_req = getattr(self, "touchdown_persistence_s", self.TOUCHDOWN_STABILITY_DURATION)

            if not all_ok:
                if self.touchdown_conditions_met_since_mono is not None:
                    stable_dur = now_mono - self.touchdown_conditions_met_since_mono
                    self.get_logger().warn(
                        f"Touchdown stability RESET: condition broken -> {reason} "
                        f"(was stable for {stable_dur:.2f}s < {persistence_req:.1f}s)"
                    )
                self.touchdown_conditions_met_since_mono = None
                self.touchdown_confirmed = False

                if now_mono - self.last_touchdown_refusal_log_mono >= 2.0:
                    v_h = math.hypot(float(self.velocity_ned[0]), float(self.velocity_ned[1])) if self.velocity_ned is not None else -1.0
                    v_z = abs(float(self.velocity_ned[2])) if self.velocity_ned is not None else -1.0
                    odom_age = now_mono - self.last_odom_mono if self.last_odom_mono > 0 else 999.0
                    status_age = now_mono - self.last_status_mono if self.last_status_mono > 0 else 999.0
                    land_age = now_mono - self.last_land_detected_mono if self.last_land_detected_mono > 0 else 999.0
                    self.get_logger().info(
                        f"[LANDING DIAG] Gate Hold: {reason} | Alt={pos[2]:.2f}m (max {self.TOUCHDOWN_ALT_MAX}m) | "
                        f"Vh={v_h:.2f}m/s, Vz={v_z:.2f}m/s (max {self.TOUCHDOWN_VEL_MAX}m/s) | "
                        f"Landed={self.land_detected}, GroundContact={self.ground_contact} | "
                        f"Ages: odom={odom_age:.2f}s, status={status_age:.2f}s, land={land_age:.2f}s | "
                        f"Elapsed={self.phase_elapsed():.1f}s/{getattr(self, 'landing_timeout_s', self.LANDING_TIMEOUT_S):.1f}s"
                    )
                    self.last_touchdown_refusal_log_mono = now_mono
            else:
                if self.touchdown_conditions_met_since_mono is None:
                    self.touchdown_conditions_met_since_mono = now_mono
                    self.get_logger().info(
                        f"[LANDING DIAG] Touchdown conditions ALL MET ({self.touchdown_confirmation_type}): Alt={pos[2]:.2f}m, "
                        f"Landed={self.land_detected}, Contact={self.ground_contact}. "
                        f"Accumulating stability timer ({persistence_req:.1f}s continuous required)..."
                    )
                else:
                    elapsed_stable = now_mono - self.touchdown_conditions_met_since_mono
                    if elapsed_stable >= persistence_req:
                        if not self.touchdown_confirmed:
                            self.touchdown_confirmed = True
                            self.touchdown_confirmed_at_mono = now_mono
                            self.get_logger().info(
                                f"Touchdown persistence confirmed ({elapsed_stable:.2f}s >= {persistence_req:.1f}s, "
                                f"type={self.touchdown_confirmation_type}). "
                                f"Awaiting PX4 native AUTO_LAND disarm (grace window {self.native_disarm_grace_duration_s:.1f}s)..."
                            )
                        elif self.touchdown_confirmed_at_mono is None:
                            self.touchdown_confirmed_at_mono = now_mono

                        # Grace Window for PX4 Native Disarm (Requirement 4):
                        time_since_touchdown = now_mono - self.touchdown_confirmed_at_mono if self.touchdown_confirmed_at_mono is not None else 0.0
                        native_grace = getattr(self, "native_disarm_grace_duration_s", self.NATIVE_DISARM_GRACE_DURATION_S)

                        if time_since_touchdown < native_grace:
                            # Allow PX4 AUTO_LAND to complete native debounce and disarm cleanly
                            pass
                        else:
                            # Grace window elapsed without telemetry arming_state == 1:
                            # Supervised disarm dispatch with safeguards (Requirements 4 & 7)
                            if now_mono - self.last_disarm_command_mono >= 1.0:
                                max_std_retries = getattr(self, "max_standard_disarm_retries", 2)

                                if self.kinematic_suspected_touchdown:
                                    # SUSPECTED touchdown: Do NOT automatically force-disarm! (Requirement 4)
                                    self.get_logger().warn(
                                        f"Sending standard DISARM #{self.disarm_command_sent_count + 1} for suspected touchdown "
                                        f"(param1=0.0, param2=0.0). Force-disarm REFUSED for unconfirmed contact."
                                    )
                                    self.send_vehicle_command(
                                        VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                                        param1=0.0,
                                        param2=0.0,
                                    )
                                    self.standard_disarm_sent_count += 1
                                else:
                                    # NOMINAL touchdown confirmed via PX4 LandDetector:
                                    if self.standard_disarm_sent_count < max_std_retries and self.last_disarm_ack_result != 1 and self.last_disarm_ack_result != 2:
                                        self.get_logger().info(
                                            f"Sending standard DISARM #{self.disarm_command_sent_count + 1} (param1=0.0, param2=0.0)."
                                        )
                                        self.send_vehicle_command(
                                            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                                            param1=0.0,
                                            param2=0.0,
                                        )
                                        self.standard_disarm_sent_count += 1
                                    else:
                                        self.get_logger().warn(
                                            f"Standard disarm exhausted/rejected (sent {self.standard_disarm_sent_count}, ack={self.last_disarm_ack_result}). "
                                            f"Escalating to force-DISARM #{self.force_disarm_sent_count + 1} (param1=0.0, param2=21196.0) under confirmed contact."
                                        )
                                        self.send_vehicle_command(
                                            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                                            param1=0.0,
                                            param2=21196.0,
                                        )
                                        self.force_disarm_sent_count += 1

                                self.last_disarm_command_mono = now_mono
                                self.disarm_command_sent_count += 1

            # Confirm disarmed or timeout
            if self.arming_state == 1:
                self.get_logger().info("Disarm confirmed by telemetry (arming_state=1). Mission finished!")
                if self.route_completed and self.touchdown_confirmed and not self.abort_reason:
                    self.test_success = True
                else:
                    self.test_success = False
                self.set_phase("FINISHED")
            elif self.touchdown_confirmed:
                # Touchdown is confirmed, wait up to POST_TOUCHDOWN_DISARM_TIMEOUT_S for telemetry arming_state == 1
                time_since_touchdown = now_mono - self.touchdown_confirmed_at_mono if self.touchdown_confirmed_at_mono else 0.0
                if time_since_touchdown >= self.POST_TOUCHDOWN_DISARM_TIMEOUT_S or self.phase_elapsed() >= (self.LANDING_TIMEOUT_S + self.POST_TOUCHDOWN_DISARM_TIMEOUT_S):
                    self.get_logger().error(
                        f"[CRITICAL SAFETY ALERT] Touchdown confirmed but telemetry disarm confirmation timed out "
                        f"({time_since_touchdown:.1f}s >= {self.POST_TOUCHDOWN_DISARM_TIMEOUT_S:.1f}s)! "
                        f"Vehicle physically on ground but arming_state={self.arming_state}. "
                        f"Forced disarm commands sent: {self.disarm_command_sent_count}, last ACK: {self.last_disarm_ack_result}. "
                        "Recovery: PX4 internal AUTO_LAND ground contact / manual RC disarm switch required!"
                    )
                    self.test_success = False
                    self.abort_reason = f"Disarm confirmation timed out after confirmed touchdown (arming_state={self.arming_state})"
                    self.set_phase("FINISHED")
            elif self.phase_elapsed() >= getattr(self, "landing_timeout_s", self.LANDING_TIMEOUT_S):
                # Touchdown NOT confirmed within landing timeout
                landing_status = self.get_landing_mode_status()
                self.get_logger().error(
                    f"Landing timeout ({self.LANDING_TIMEOUT_S:.1f}s): Touchdown persistence UNCONFIRMED ({reason}). "
                    f"Landing Mode Status: {landing_status} (nav_state={self.nav_state}, cmds_sent={self.landing_command_sent_count}). "
                    "FORCED DISARM REFUSED for flight safety! Maintaining vehicle in AUTO_LAND recovery."
                )
                self.test_success = False
                self.abort_reason = f"Landing failed: touchdown persistence unconfirmed ({reason}), landing_mode={landing_status}"
                # If nav_state is still not 18, issue one final landing command before FINISHED
                if self.nav_state != 18 and self.landing_command_sent_count <= (self.MAX_LANDING_CMD_RETRIES + 2):
                    self.get_logger().warn(
                        f"Final safety attempt: Re-issuing VEHICLE_CMD_NAV_LAND (nav_state={self.nav_state})."
                    )
                    self.issue_landing_command("FINAL_TIMEOUT_REASSERT")
                self.set_phase("FINISHED")

        # ------------------------------------------------------------------
        # 8. FINISHED: Output comprehensive mission diagnostics
        # ------------------------------------------------------------------
        elif self.phase == "FINISHED":
            # Safety Check: Alert if vehicle transitions back to ARMED in FINISHED
            if self.arming_state == 2:
                self.get_logger().error(
                    "[CRITICAL SAFETY ALERT] Vehicle transitioned to ARMED (arming_state=2) while in FINISHED phase!"
                )
                self.test_success = False
                self.abort_reason = "Vehicle re-armed unexpectedly in FINISHED phase"

            # Continue recording fresh telemetry without sending motion commands
            # until FINISHED_HOLD_DURATION_S has elapsed to ensure launcher audit receives >= 3 sustained samples
            hold_duration = getattr(self, "FINISHED_HOLD_DURATION_S", 0.5)
            if self.phase_elapsed() < hold_duration:
                if self.arming_state == 2 and self.supervised_hold_active and self.supervised_hold_target is not None:
                    self.publish_farm_setpoint(self.supervised_hold_target)
                return

            self.finished = True
            if hasattr(self, "control_timer") and self.control_timer is not None:
                self.control_timer.cancel()
            if hasattr(self, "inference_timer") and self.inference_timer is not None:
                self.inference_timer.cancel()
            self.save_csv_log()
            self.generate_trajectory_plot()
            self.print_mission_summary()
            if rclpy.ok():
                rclpy.shutdown()

    # ----------------------------------------------------------------------
    # DIAGNOSTICS & SUMMARY
    # ----------------------------------------------------------------------
    def save_csv_log(self):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_file_path)), exist_ok=True)
            fieldnames = [
                "timestamp", "x_enu", "y_enu", "z_enu",
                "vx_enu", "vy_enu", "vz_enu", "phase",
                "arming_state", "nav_state",
                "raw_target_x", "raw_target_y", "raw_target_z",
                "target_x", "target_y", "target_z",
                "ppo_action", "ppo_action_name",
                "ppo_goal_x", "ppo_goal_y", "ppo_goal_z",
                "dist_to_wp", "active_wp_idx", "safety_override",
                "camera_frames", "land_detected",
            ]
            with open(self.log_file_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in self.trajectory_history:
                    writer.writerow(row)
            self.get_logger().info(
                f"Flight trajectory log written to: {self.log_file_path} ({len(self.trajectory_history)} rows)"
            )
        except Exception as e:
            self.get_logger().error(f"Failed to save CSV log: {e}")

    def generate_trajectory_plot(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches

            if len(self.trajectory_history) == 0:
                return

            t = [r["timestamp"] - self.trajectory_history[0]["timestamp"] for r in self.trajectory_history]
            x = [r["x_enu"] for r in self.trajectory_history]
            y = [r["y_enu"] for r in self.trajectory_history]
            z = [r["z_enu"] for r in self.trajectory_history]
            sp_x = [r["target_x"] for r in self.trajectory_history]
            sp_y = [r["target_y"] for r in self.trajectory_history]
            sp_z = [r["target_z"] for r in self.trajectory_history]
            v_xy = [math.hypot(r["vx_enu"], r["vy_enu"]) for r in self.trajectory_history]
            dist_wp = [r["dist_to_wp"] for r in self.trajectory_history]

            plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle(
                "FarmPPO5 Vision-Based Multi-Waypoint Navigation & Coverage Demonstration\n"
                f"Mission Waypoints: {self.waypoints_completed}/{len(self.waypoints)} Reached | "
                f"PPO Inferences: {self.inference_count} | Result: {'SUCCESS' if self.test_success else 'ABORTED'}",
                fontsize=15,
                fontweight="bold",
            )

            # Panel 1: Top-down Horizontal Trajectory
            ax1 = axes[0, 0]
            ax1.plot(x, y, "b-", linewidth=2.4, label="PPO Flight Trajectory")
            ax1.plot(sp_x, sp_y, "r--", linewidth=1.2, alpha=0.7, label="PPO Commanded Setpoint")
            ax1.scatter([self.SPAWN_X_FARM], [self.SPAWN_Y_FARM], color="green", s=130, zorder=5, label=f"Spawn ({self.SPAWN_X_FARM:.1f}, {self.SPAWN_Y_FARM:.1f})")
            ax1.scatter([x[-1]], [y[-1]], color="purple", marker="x", s=130, zorder=5, label=f"Touchdown ({x[-1]:.2f}, {y[-1]:.2f})")
            if hasattr(self, "landing_approach_point") and self.landing_approach_point is not None:
                lap = self.landing_approach_point
                ax1.scatter([lap[0]], [lap[1]], color="darkviolet", marker="D", s=160, zorder=6, label=f"Landing Goal ({lap[0]:.1f}, {lap[1]:.1f})")
                lap_circle = plt.Circle((lap[0], lap[1]), getattr(self, "landing_acceptance_radius_m", 1.25), color="purple", fill=False, linestyle="--", linewidth=1.5, alpha=0.6)
                ax1.add_patch(lap_circle)

            # Plot all Waypoints and Acceptance Circles
            for idx_w, wp in enumerate(self.waypoints):
                ax1.scatter([wp[0]], [wp[1]], color="red", marker="*", s=220, zorder=5, label=f"WP{idx_w:02d} ({wp[0]:.1f}, {wp[1]:.1f})")
                circle = plt.Circle((wp[0], wp[1]), self.wp_threshold, color="orange", fill=True, alpha=0.20)
                ax1.add_patch(circle)

            # Irrigation Poles
            for i, obs in enumerate(self.IRRIGATION_POLES_XY):
                pole_patch = plt.Circle((obs[0], obs[1]), self.IRRIGATION_POLE_RADIUS + self.OBSTACLE_MIN_CLEARANCE, color="black", alpha=0.15)
                ax1.add_patch(pole_patch)
                if i == 0:
                    ax1.scatter([obs[0]], [obs[1]], color="black", s=50, label="Irrigation Poles (0.80m buffer)")
                else:
                    ax1.scatter([obs[0]], [obs[1]], color="black", s=50)

            # Trees
            for i, obs in enumerate(self.TREES_XY):
                tree_patch = plt.Circle((obs[0], obs[1]), self.TREE_RADIUS + self.OBSTACLE_MIN_CLEARANCE, color="darkgreen", alpha=0.15)
                ax1.add_patch(tree_patch)
                if i == 0:
                    ax1.scatter([obs[0]], [obs[1]], color="darkgreen", s=50, label="Trees (0.80m buffer)")
                else:
                    ax1.scatter([obs[0]], [obs[1]], color="darkgreen", s=50)

            # Machinery Tank
            tank_w = self.MACHINERY_TANK_MAX[0] - self.MACHINERY_TANK_MIN[0]
            tank_h = self.MACHINERY_TANK_MAX[1] - self.MACHINERY_TANK_MIN[1]
            tank_rect = patches.Rectangle(
                (self.MACHINERY_TANK_MIN[0], self.MACHINERY_TANK_MIN[1]),
                tank_w, tank_h,
                linewidth=1.5, edgecolor="darkred", facecolor="red", alpha=0.3, label="Machinery Tank"
            )
            ax1.add_patch(tank_rect)

            all_pts_x = x + [w[0] for w in self.waypoints] + [self.SPAWN_X_FARM]
            all_pts_y = y + [w[1] for w in self.waypoints] + [self.SPAWN_Y_FARM]
            ax1.set_xlim(min(all_pts_x) - 2.0, max(all_pts_x) + 2.0)
            ax1.set_ylim(min(all_pts_y) - 2.0, max(all_pts_y) + 2.0)
            ax1.set_xlabel("East Position (m)", fontsize=11)
            ax1.set_ylabel("North Position (m)", fontsize=11)
            ax1.set_title("1. Top-Down PPO Trajectory (Gazebo Farm ENU)", fontsize=12, fontweight="bold")
            ax1.legend(loc="lower right", fontsize=8)
            ax1.grid(True)

            # Panel 2: Altitude vs Time Profile
            ax2 = axes[0, 1]
            ax2.plot(t, z, "b-", linewidth=2.2, label="Actual Altitude Z (m)")
            ax2.plot(t, sp_z, "r--", linewidth=1.3, alpha=0.8, label="Setpoint Z (m)")
            ax2.axhline(self.takeoff_altitude, color="green", linestyle=":", linewidth=1.5, label=f"Cruise Altitude ({self.takeoff_altitude:.1f}m)")
            ax2.axhline(self.ALTITUDE_MAX, color="darkred", linestyle="--", linewidth=1.2, label=f"Ceiling Guard ({self.ALTITUDE_MAX:.1f}m)")
            ax2.axhline(self.ALTITUDE_MIN, color="orange", linestyle="--", linewidth=1.2, label=f"Floor Guard ({self.ALTITUDE_MIN:.1f}m)")
            ax2.axhline(self.TOUCHDOWN_ALT_MAX, color="purple", linestyle=":", linewidth=1.2, label=f"Touchdown Threshold ({self.TOUCHDOWN_ALT_MAX:.2f}m)")
            ax2.set_xlabel("Mission Elapsed Time (s)", fontsize=11)
            ax2.set_ylabel("Altitude Up (m)", fontsize=11)
            ax2.set_title("2. Altitude Profile & Safety Guards vs Time", fontsize=12, fontweight="bold")
            ax2.set_ylim(-0.5, 4.2)
            ax2.legend(loc="upper right", fontsize=8)
            ax2.grid(True)

            # Panel 3: Distance to Target & Ground Speed vs Time
            ax3 = axes[1, 0]
            ax3.plot(t, dist_wp, "m-", linewidth=2.2, label="3D Distance to Target WP (m)")
            ax3.plot(t, v_xy, "c-", linewidth=1.5, label="Horizontal Ground Speed (m/s)")
            ax3.axhline(self.wp_threshold, color="darkorange", linestyle="--", linewidth=1.5, label=f"Acceptance Radius ({self.wp_threshold:.2f}m)")
            ax3.set_xlabel("Mission Elapsed Time (s)", fontsize=11)
            ax3.set_ylabel("Distance (m) / Speed (m/s)", fontsize=11)
            ax3.set_title("3. Waypoint Proximity & Ground Speed vs Time", fontsize=12, fontweight="bold")
            ax3.set_ylim(0.0, 9.0)
            ax3.legend(loc="upper right", fontsize=8)
            ax3.grid(True)

            # Panel 4: PPO Discrete Action Distribution
            ax4 = axes[1, 1]
            act_counts = Counter(self.all_actions_logged)
            action_labels = ["0: +X East", "1: -X West", "2: +Y North", "3: -Y South", "4: +Z Up", "5: -Z Down", "6: Hover"]
            bars = [act_counts.get(i, 0) for i in range(7)]
            bar_colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]
            ax4.bar(range(7), bars, color=bar_colors, edgecolor="black", alpha=0.85)
            ax4.set_xticks(range(7))
            ax4.set_xticklabels(action_labels, rotation=25, ha="right", fontsize=9)
            ax4.set_ylabel("Action Inference Count", fontsize=11)
            ax4.set_title(f"4. FarmPPO5 Action Distribution ({len(self.all_actions_logged)} Inferences)", fontsize=12, fontweight="bold")
            for idx, count in enumerate(bars):
                if count > 0:
                    pct = (count / len(self.all_actions_logged)) * 100.0 if len(self.all_actions_logged) > 0 else 0
                    ax4.text(idx, count + max(1, max(bars)*0.02), f"{count}\n({pct:.1f}%)", ha="center", fontsize=8)
            ax4.grid(axis="y")

            plt.tight_layout()
            plt.savefig(self.plot_file_path, dpi=160)
            plt.close()
            self.get_logger().info(f"Trajectory plot written to: {self.plot_file_path}")

            # Copy to artifact directory if available
            artifact_dir = "/mnt/c/Users/choud/.gemini/antigravity/brain/3a10a586-56eb-4815-a3cf-b2cecb52acd8"
            if os.path.isdir(artifact_dir):
                shutil.copy2(self.plot_file_path, os.path.join(artifact_dir, "stage_ppo_trajectory_plot.png"))
                shutil.copy2(self.log_file_path, os.path.join(artifact_dir, "stage_ppo_flight_log.csv"))
                self.get_logger().info(f"Artifacts successfully synced to {artifact_dir}")
        except Exception as e:
            self.get_logger().error(f"Failed to generate trajectory plot: {e}")

    def print_mission_summary(self):
        pos = self.farm_position()
        pos_str = (
            f"[{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}]"
            if pos is not None
            else "Unknown"
        )
        total_time = (
            time.time() - self.mission_start_time
            if self.mission_start_time > 0
            else 0.0
        )

        self.get_logger().info("==================================================")
        self.get_logger().info("       FARMPPO5 PX4 SITL MISSION REPORT           ")
        self.get_logger().info("==================================================")
        is_success = bool(
            self.route_completed
            and self.touchdown_confirmed
            and self.arming_state == 1
            and not self.abort_reason
        )
        self.test_success = is_success

        if is_success:
            status_str = "SUCCESS"
        elif not self.route_completed:
            status_str = "ABORTED / FAILED (INCOMPLETE ROUTE)"
        elif not self.touchdown_confirmed:
            status_str = "FAILED (UNCONFIRMED TOUCHDOWN)"
        elif self.arming_state != 1:
            status_str = f"FAILED (UNCONFIRMED DISARM, arming_state={self.arming_state})"
        else:
            status_str = f"ABORTED / FAILED ({self.abort_reason or 'UNKNOWN'})"

        self.get_logger().info(f"Final Status:       {status_str}")
        if self.abort_reason:
            self.get_logger().info(f"Abort Reason:       {self.abort_reason}")
        self.get_logger().info(f"Coverage Complete:  {getattr(self, 'coverage_completed', False)}")
        self.get_logger().info(f"Route Completed:    {self.route_completed}")
        if hasattr(self, "landing_approach_point") and self.landing_approach_point is not None:
            lap = self.landing_approach_point
            self.get_logger().info(
                f"Landing Approach:   [{lap[0]:.2f}, {lap[1]:.2f}, {lap[2]:.2f}] "
                f"(Reached={getattr(self, 'landing_approach_reached', False)}, "
                f"Held={getattr(self, 'landing_approach_held', False)})"
            )
        self.get_logger().info(f"Landing Mode:       {self.get_landing_mode_status()} (nav_state={self.nav_state})")
        self.get_logger().info(f"Landing Cmds Sent:  {self.landing_command_sent_count}")
        if self.last_landing_ack_result is not None:
            self.get_logger().info(f"Last Landing ACK:   result={self.last_landing_ack_result}")
        self.get_logger().info(f"Touchdown Status:   {'CONFIRMED' if self.touchdown_confirmed else 'UNCONFIRMED'}")
        disarm_str = "CONFIRMED (arming_state=1)" if self.arming_state == 1 else f"UNCONFIRMED (arming_state={self.arming_state})"
        self.get_logger().info(f"Disarm Status:      {disarm_str}")
        self.get_logger().info(f"Disarm Cmds Sent:   {self.disarm_command_sent_count}")
        if self.last_disarm_ack_result is not None:
            self.get_logger().info(f"Last Disarm ACK:    result={self.last_disarm_ack_result}")
        self.get_logger().info(f"Waypoints Complete: {self.waypoints_completed} / {len(self.waypoints)}")
        self.get_logger().info(f"Final Farm Pos:     {pos_str}")
        self.get_logger().info(f"Mission Duration:   {total_time:.2f}s")
        self.get_logger().info(f"Total Inferences:   {self.inference_count}")
        self.get_logger().info(f"Total Camera Frames:{self.camera_frame_count}")
        self.get_logger().info(f"Total Setpoints:    {self.setpoint_count}")
        self.get_logger().info(f"Last Action:        {self.last_action} ({self.last_action_name})")
        if self.all_actions_logged:
            counts = Counter(self.all_actions_logged)
            summary_actions = ", ".join(f"Act{k}:{v}" for k, v in sorted(counts.items()))
            self.get_logger().info(f"Action Breakdown:   {summary_actions}")
        self.get_logger().info(f"Log File:           {self.log_file_path}")
        self.get_logger().info(f"Plot File:          {self.plot_file_path}")
        self.get_logger().info("==================================================")


def main(args=None):
    rclpy.init(args=args)
    try:
        node = FarmPPOPX4BridgeNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception as e:
        print(f"[ERROR] Node exception: {e}", file=sys.stderr)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
