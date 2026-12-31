#!/usr/bin/env python3
"""
farm_flight_test_node.py

Autonomous Stage 2 Verification Node for PX4 SITL in Gazebo Agricultural Farm world.

Safety Architecture & Hardened Controls:
1. Explicit PX4 Message Enums:
   - VehicleStatus.ARMING_STATE_DISARMED (1)
   - VehicleStatus.ARMING_STATE_ARMED (2)
   - VehicleStatus.NAVIGATION_STATE_OFFBOARD (14)
   - VehicleStatus.NAVIGATION_STATE_AUTO_LAND (18)
2. Multi-Criteria Touchdown Stability Gate:
   - Direct motor disarm permitted ONLY when ALL 7 conditions are continuously valid
     for at least TOUCHDOWN_STABILITY_DURATION (1.0s):
     * Fresh VehicleOdometry (<= 0.5s)
     * Fresh VehicleStatus (<= 0.5s)
     * Altitude in project frame <= TOUCHDOWN_ALT_MAX (0.35m)
     * Horizontal speed v_xy <= TOUCHDOWN_VEL_MAX (0.15 m/s)
     * Vertical speed |v_z| <= TOUCHDOWN_VEL_MAX (0.15 m/s)
     * Fresh VehicleLandDetected (<= 1.0s)
     * Positive ground contact: land_detected == True or ground_contact == True
   - Immediate reset of stability timer if any condition fluctuates or breaks.
   - Immediate re-check right before sending disarm.
   - State confirmation: Actual arming_state == DISARMED required; command ACK alone
     never treated as proof of disarm.
3. Stale Land-Detector Handling:
   - Telemetry from VehicleLandDetected is NEVER bypassed.
   - If land-detector is stale (> 1.0s) or uninitialized, direct disarm is refused,
     the refusal reason is logged, and the node continues controlled NAV_LAND recovery.
4. Monotonic Timing:
   - All elapsed durations, phase timeouts, command retry intervals, telemetry freshness,
     and stability timers exclusively use time.monotonic() to eliminate clock jump risks.
5. Closed-Loop Command Acknowledgment & State Confirmation:
   - Subscribes to /fmu/out/vehicle_command_ack_v1.
   - Matches command ID and rejects stale acknowledgments (> 2.0s).
   - State progression gates on ground-truth telemetry (nav_state, arming_state).
6. Process Interruption (Ctrl+C / SIGINT) Safety:
   - When armed: halts movement setpoints, commands NAV_LAND, spins up to 30s to verify
     explicit disarm, and enters persistent EMERGENCY_STANDBY if vehicle remains armed.
   - When disarmed: permits immediate clean shutdown.
   - Limitation: SIGKILL (kill -9) and physical comms severance rely on PX4 internal
     COM_OBL_ACT failsafe.
7. Forward Flight & Geofence Protection:
   - Forward movement (+3m North) strictly prohibited below TAKEOFF_MIN_ALT (1.70m).
   - Hard lateral geofence (|delta East| <= 4.0m) and ceiling guard (alt <= 3.5m).
"""

import math
import sys
import time
from typing import Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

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


class FarmFlightTestNode(Node):

    CAMERA_TOPIC = (
        "/world/farm/model/x500_mono_cam_0/"
        "link/camera_link/sensor/camera/image"
    )
    ODOM_TOPIC = "/fmu/out/vehicle_odometry"
    STATUS_TOPIC = "/fmu/out/vehicle_status_v4"
    LAND_DETECTED_TOPIC = "/fmu/out/vehicle_land_detected"
    COMMAND_ACK_TOPIC = "/fmu/out/vehicle_command_ack_v1"

    # Reconciled Safety Timings & Physical Thresholds
    MAX_FLIGHT_DURATION = 42.0   # seconds max for pre-landing flight
    TAKEOFF_TARGET_ALT = 2.0     # meters AGL target
    TAKEOFF_MIN_ALT = 1.70       # meters AGL minimum for takeoff completion
    GEOFENCE_MAX_DRIFT = 4.0     # meters max lateral drift
    GEOFENCE_MAX_ALT = 3.5       # meters max altitude ceiling
    TOUCHDOWN_ALT_MAX = 0.35     # meters max altitude for ground contact
    TOUCHDOWN_VEL_MAX = 0.15     # m/s max velocity for ground contact
    TOUCHDOWN_STABILITY_DURATION = 1.0  # seconds required continuous persistence (0.5 - 1.0s)

    def __init__(self):
        super().__init__("farm_flight_test_node")

        self.get_logger().info("==============================================")
        self.get_logger().info("Starting Hardened Farm Flight Test Node (Stage 2)")
        self.get_logger().info(f"Target Camera Topic: {self.CAMERA_TOPIC}")
        self.get_logger().info(f"Target Takeoff Alt:  {self.TAKEOFF_TARGET_ALT:.1f} m")
        self.get_logger().info(f"Touchdown Stability: {self.TOUCHDOWN_STABILITY_DURATION:.1f} s continuous")
        self.get_logger().info("==============================================")

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Publishers
        self.offboard_control_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10
        )
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10
        )
        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", 10
        )

        # Subscribers
        self.camera_sub = self.create_subscription(
            Image, self.CAMERA_TOPIC, self.camera_callback, px4_qos
        )
        self.odom_sub = self.create_subscription(
            VehicleOdometry, self.ODOM_TOPIC, self.odometry_callback, px4_qos
        )
        self.status_sub = self.create_subscription(
            VehicleStatus, self.STATUS_TOPIC, self.status_callback, px4_qos
        )
        self.land_detected_sub = self.create_subscription(
            VehicleLandDetected, self.LAND_DETECTED_TOPIC, self.land_detected_callback, px4_qos
        )
        self.command_ack_sub = self.create_subscription(
            VehicleCommandAck, self.COMMAND_ACK_TOPIC, self.command_ack_callback, px4_qos
        )

        # Telemetry State
        self.position_ned: Optional[np.ndarray] = None
        self.velocity_ned: Optional[np.ndarray] = None
        self.arming_state: Optional[int] = None
        self.nav_state: Optional[int] = None
        self.land_detected: Optional[bool] = None
        self.ground_contact: Optional[bool] = None

        # Monotonic Timestamps for Telemetry Freshness
        self.last_odom_mono = 0.0
        self.last_status_mono = 0.0
        self.last_land_detected_mono = 0.0

        # Command Acknowledgment Tracking
        self.last_command_sent: Optional[int] = None
        self.last_command_sent_mono = 0.0
        self.last_command_phase: Optional[str] = None
        self.last_command_ack_result: Optional[int] = None

        # Touchdown Stability Persistence Tracking
        self.touchdown_conditions_met_since_mono: Optional[float] = None
        self.last_touchdown_refusal_reason: str = "Uninitialized"
        self.last_touchdown_refusal_log_mono = 0.0

        # Setpoints & Targets
        self.takeoff_altitude_up = self.TAKEOFF_TARGET_ALT
        self.start_project: Optional[np.ndarray] = None
        self.setpoint_count = 0

        # Camera monitoring
        self.camera_frame_count = 0
        self.camera_last_dims = None
        self.camera_last_encoding = None
        self.camera_verified = False

        # Flight State Machine
        # PHASES: PRESTREAM -> WAIT_OFFBOARD -> WAIT_ARM -> TAKEOFF -> MOVE_NORTH -> HOLD_FARM -> LANDING -> LANDING_RECOVERY -> FINISHED / EMERGENCY_STANDBY
        self.phase = "PRESTREAM"
        self.phase_start_mono = time.monotonic()
        self.flight_start_mono = time.monotonic()
        self.last_command_time_mono = 0.0
        self.last_hover_log_mono = 0.0
        self.last_standby_log_mono = 0.0

        self.test_success = False
        self.terminal_state = "UNKNOWN"
        self.finished = False
        self.abort_reason = ""

        # Control loop at 10 Hz
        self.timer = self.create_timer(0.1, self.control_loop)

    def now_us(self) -> int:
        return self.get_clock().now().nanoseconds // 1000

    def phase_elapsed(self) -> float:
        return time.monotonic() - self.phase_start_mono

    def flight_elapsed(self) -> float:
        return time.monotonic() - self.flight_start_mono

    def set_phase(self, new_phase: str):
        elapsed = self.phase_elapsed()
        self.get_logger().info(
            f"Phase transition: [{self.phase}] -> [{new_phase}] after {elapsed:.2f}s"
        )
        self.phase = new_phase
        self.phase_start_mono = time.monotonic()
        # Reset stability timer on any phase transition
        self.touchdown_conditions_met_since_mono = None

    def project_position(self) -> Optional[np.ndarray]:
        if self.position_ned is None:
            return None
        return np.array(
            [
                float(self.position_ned[0]),
                float(self.position_ned[1]),
                -float(self.position_ned[2]),
            ],
            dtype=np.float32,
        )

    # ----------------------------------------------------------------------
    # SUBSCRIPTION CALLBACKS
    # ----------------------------------------------------------------------
    def camera_callback(self, msg: Image):
        self.camera_frame_count += 1
        self.camera_last_dims = (msg.width, msg.height)
        self.camera_last_encoding = msg.encoding

        if not self.camera_verified and self.camera_frame_count >= 5:
            self.camera_verified = True
            self.get_logger().info(
                f"Camera feed verified: {msg.width}x{msg.height} ({msg.encoding}) "
                f"frames received={self.camera_frame_count}"
            )

    def odometry_callback(self, msg: VehicleOdometry):
        self.last_odom_mono = time.monotonic()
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
        self.arming_state = msg.arming_state
        self.nav_state = msg.nav_state

    def land_detected_callback(self, msg: VehicleLandDetected):
        self.last_land_detected_mono = time.monotonic()
        self.land_detected = bool(msg.landed)
        self.ground_contact = bool(msg.ground_contact)

    def command_ack_callback(self, msg: VehicleCommandAck):
        now_mono = time.monotonic()
        result_map = {
            VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED: "ACCEPTED (0)",
            VehicleCommandAck.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED: "TEMPORARILY_REJECTED (1)",
            VehicleCommandAck.VEHICLE_CMD_RESULT_DENIED: "DENIED (2)",
            VehicleCommandAck.VEHICLE_CMD_RESULT_UNSUPPORTED: "UNSUPPORTED (3)",
            VehicleCommandAck.VEHICLE_CMD_RESULT_FAILED: "FAILED (4)",
            VehicleCommandAck.VEHICLE_CMD_RESULT_IN_PROGRESS: "IN_PROGRESS (5)",
            VehicleCommandAck.VEHICLE_CMD_RESULT_CANCELLED: "CANCELLED (6)",
        }
        res_str = result_map.get(msg.result, f"RESULT_{msg.result}")

        # 1. Command ID correlation
        if self.last_command_sent is None or msg.command != self.last_command_sent:
            return

        # 2. Stale acknowledgment rejection (> 2.0s)
        ack_latency = now_mono - self.last_command_sent_mono
        if ack_latency > 2.0:
            self.get_logger().warn(
                f"Discarding stale CommandAck for cmd={msg.command}: latency {ack_latency:.2f}s > 2.0s: {res_str}"
            )
            return

        self.last_command_ack_result = msg.result
        phase_info = (
            f"[Phase: {self.phase}, SentIn: {self.last_command_phase}]"
            if self.last_command_phase
            else f"[Phase: {self.phase}]"
        )

        if msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
            self.get_logger().info(
                f"CommandAck ACCEPTED for cmd={msg.command} in {ack_latency * 1000.0:.1f}ms "
                f"{phase_info}. Note: Telemetry state confirmation required."
            )
        elif msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED:
            self.get_logger().warn(
                f"CommandAck TEMPORARILY_REJECTED for cmd={msg.command} {phase_info}. Will retry per phase policy."
            )
        elif msg.result == VehicleCommandAck.VEHICLE_CMD_RESULT_IN_PROGRESS:
            self.get_logger().info(
                f"CommandAck IN_PROGRESS for cmd={msg.command} {phase_info}."
            )
        else:
            self.get_logger().error(
                f"CommandAck REJECTED ({res_str}) for cmd={msg.command} {phase_info}."
            )

    # ----------------------------------------------------------------------
    # COMMAND PUBLISHERS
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

    def publish_setpoint_project(self, north: float, east: float, up: float):
        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        # Project [North, East, Up] -> PX4 NED [North, East, Down=-Up]
        msg.position = [float(north), float(east), -float(up)]
        msg.velocity = [math.nan, math.nan, math.nan]
        msg.acceleration = [math.nan, math.nan, math.nan]
        msg.jerk = [math.nan, math.nan, math.nan]
        msg.yaw = math.nan
        msg.yawspeed = math.nan
        self.trajectory_pub.publish(msg)
        self.setpoint_count += 1

    def send_vehicle_command(self, command: int, param1: float = 0.0, param2: float = 0.0):
        now_mono = time.monotonic()
        self.last_command_sent = command
        self.last_command_sent_mono = now_mono
        self.last_command_phase = self.phase
        self.last_command_ack_result = None

        msg = VehicleCommand()
        msg.timestamp = self.now_us()
        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_pub.publish(msg)

    def trigger_abort(self, reason: str):
        self.abort_reason = reason
        self.get_logger().error(f"STAGE 2 SAFETY ABORT: {reason}")
        self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.set_phase("LANDING")

    # ----------------------------------------------------------------------
    # TOUCHDOWN VERIFICATION & PERSISTENCE
    # ----------------------------------------------------------------------
    def evaluate_touchdown_conditions(
        self, pos: Optional[np.ndarray], now_mono: float
    ) -> Tuple[bool, str]:
        """
        Evaluates all mandatory instantaneous conditions for ground touchdown.
        Returns (True, "OK") if all conditions pass, or (False, <reason>) if any fail.
        """
        # 1. Odometry freshness check (<= 0.5s)
        if self.last_odom_mono == 0.0 or (now_mono - self.last_odom_mono) > 0.5:
            elapsed = now_mono - self.last_odom_mono if self.last_odom_mono > 0.0 else 999.0
            return (False, f"Stale odometry telemetry (elapsed={elapsed:.2f}s > 0.5s)")

        # 2. VehicleStatus freshness check (<= 0.5s)
        if self.last_status_mono == 0.0 or (now_mono - self.last_status_mono) > 0.5:
            elapsed = now_mono - self.last_status_mono if self.last_status_mono > 0.0 else 999.0
            return (False, f"Stale status telemetry (elapsed={elapsed:.2f}s > 0.5s)")

        # 3. Altitude check (project pos[2] <= 0.35m)
        if pos is None:
            return (False, "Position vector is None")
        if pos[2] > self.TOUCHDOWN_ALT_MAX:
            return (False, f"Altitude too high (alt={pos[2]:.2f}m > {self.TOUCHDOWN_ALT_MAX:.2f}m)")

        # 4. Velocity check (horizontal and vertical speeds near zero)
        if self.velocity_ned is None:
            return (False, "Velocity vector is None")
        v_horiz = math.sqrt(self.velocity_ned[0]**2 + self.velocity_ned[1]**2)
        v_vert = abs(self.velocity_ned[2])
        if v_horiz > self.TOUCHDOWN_VEL_MAX or v_vert > self.TOUCHDOWN_VEL_MAX:
            return (
                False,
                f"Velocity too high (v_xy={v_horiz:.2f}m/s, v_z={v_vert:.2f}m/s > {self.TOUCHDOWN_VEL_MAX:.2f}m/s)"
            )

        # 5. Land detector freshness check (<= 1.0s)
        # Mandatory: NEVER bypassed if stale or uninitialized
        if self.last_land_detected_mono == 0.0 or (now_mono - self.last_land_detected_mono) > 1.0:
            elapsed = now_mono - self.last_land_detected_mono if self.last_land_detected_mono > 0.0 else 999.0
            return (False, f"Land-detector telemetry stale/unavailable (elapsed={elapsed:.2f}s > 1.0s)")

        # 6. Land detector state check (land_detected or ground_contact must be True)
        if not (self.land_detected is True or self.ground_contact is True):
            return (
                False,
                f"Land-detector reports airborne (landed={self.land_detected}, contact={self.ground_contact})"
            )

        return (True, "OK")

    def is_touchdown_verified(self, pos: Optional[np.ndarray], now_mono: float) -> bool:
        """
        Evaluates multi-criteria touchdown conditions and verifies continuous
        persistence over TOUCHDOWN_STABILITY_DURATION.
        Resets the persistence timer immediately if any condition fails.
        """
        all_ok, reason = self.evaluate_touchdown_conditions(pos, now_mono)

        if not all_ok:
            if self.touchdown_conditions_met_since_mono is not None:
                stable_duration = now_mono - self.touchdown_conditions_met_since_mono
                self.get_logger().warn(
                    f"Touchdown stability RESET: condition broken -> {reason} "
                    f"(was stable for {stable_duration:.2f}s < {self.TOUCHDOWN_STABILITY_DURATION:.1f}s)"
                )
            self.touchdown_conditions_met_since_mono = None
            self.last_touchdown_refusal_reason = reason

            # Rate-limited logging of refusal reason (once every 2.0s)
            if now_mono - self.last_touchdown_refusal_log_mono >= 2.0:
                self.get_logger().info(f"Touchdown gate hold: {reason}")
                self.last_touchdown_refusal_log_mono = now_mono
            return False

        # All conditions currently satisfied
        if self.touchdown_conditions_met_since_mono is None:
            self.touchdown_conditions_met_since_mono = now_mono
            self.get_logger().info(
                f"Touchdown conditions met (alt={pos[2]:.2f}m, low vel, land detected). "
                f"Accumulating stability timer ({self.TOUCHDOWN_STABILITY_DURATION:.1f}s continuous required)..."
            )
            return False

        elapsed_stable = now_mono - self.touchdown_conditions_met_since_mono
        if elapsed_stable >= self.TOUCHDOWN_STABILITY_DURATION:
            return True

        return False

    # ----------------------------------------------------------------------
    # MAIN CONTROL LOOP (10 Hz)
    # ----------------------------------------------------------------------
    def control_loop(self):
        if self.finished:
            return

        now_mono = time.monotonic()

        # Telemetry staleness check
        if self.last_odom_mono > 0.0 and (now_mono - self.last_odom_mono) > 1.5:
            if self.phase not in [
                "LANDING",
                "LANDING_RECOVERY",
                "EMERGENCY_STANDBY",
                "FINISHED",
                "EMERGENCY_LAND_INTERRUPT",
            ]:
                self.trigger_abort("Odometry message timeout (> 1.5s). Forcing land.")
                return

        pos = self.project_position()
        if pos is None:
            if self.phase_elapsed() % 2.0 < 0.1:
                self.get_logger().info("Waiting for VehicleOdometry telemetry...")
            return

        # -------------------------------------------------------------
        # GLOBAL FLIGHT DURATION WATCHDOG (Active Pre-Landing Phases Only)
        # -------------------------------------------------------------
        if self.phase in ["PRESTREAM", "WAIT_OFFBOARD", "WAIT_ARM", "TAKEOFF", "MOVE_NORTH", "HOLD_FARM"]:
            if self.flight_elapsed() > self.MAX_FLIGHT_DURATION:
                self.trigger_abort(f"Global flight duration exceeded {self.MAX_FLIGHT_DURATION:.1f}s")
                return

        # -------------------------------------------------------------
        # OFFBOARD LOSS & GEOFENCE WATCHDOGS (Airborne Phases)
        # -------------------------------------------------------------
        if self.phase in ["TAKEOFF", "MOVE_NORTH", "HOLD_FARM"]:
            if self.nav_state is not None and self.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                self.trigger_abort(f"Unexpected PX4 nav_state change: {self.nav_state} != OFFBOARD (14)")
                return

            if self.start_project is not None:
                east_drift = abs(pos[1] - self.start_project[1])
                if east_drift > self.GEOFENCE_MAX_DRIFT:
                    self.trigger_abort(f"Geofence lateral drift: {east_drift:.2f}m > {self.GEOFENCE_MAX_DRIFT}m")
                    return
                if pos[2] > self.GEOFENCE_MAX_ALT:
                    self.trigger_abort(f"Altitude ceiling exceeded: {pos[2]:.2f}m > {self.GEOFENCE_MAX_ALT}m")
                    return

        # -------------------------------------------------------------
        # 1. PRESTREAM: Stream setpoints at target altitude (Timeout: 4s)
        # -------------------------------------------------------------
        if self.phase == "PRESTREAM":
            self.publish_offboard_control_mode()
            self.publish_setpoint_project(pos[0], pos[1], self.takeoff_altitude_up)

            if self.setpoint_count >= 20:
                self.get_logger().info("20 setpoints streamed. Requesting OFFBOARD mode.")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0,  # Custom mode
                    param2=6.0,  # PX4 Offboard mode
                )
                self.last_command_time_mono = now_mono
                self.set_phase("WAIT_OFFBOARD")
            elif self.phase_elapsed() >= 4.0:
                self.get_logger().error("PRESTREAM setpoint stream timed out (<20 setpoints in 4s).")
                self.terminal_state = "PRESTREAM_TIMEOUT"
                self.set_phase("FINISHED")

        # -------------------------------------------------------------
        # 2. WAIT_OFFBOARD: Wait for nav_state == 14 (Timeout: 5s)
        # -------------------------------------------------------------
        elif self.phase == "WAIT_OFFBOARD":
            self.publish_offboard_control_mode()
            self.publish_setpoint_project(pos[0], pos[1], self.takeoff_altitude_up)

            if self.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD:
                self.get_logger().info("OFFBOARD mode confirmed (nav_state=14). Sending ARM command.")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    param1=1.0,  # Arm
                )
                self.last_command_time_mono = now_mono
                self.set_phase("WAIT_ARM")
            elif self.phase_elapsed() >= 5.0:
                self.get_logger().error("OFFBOARD mode request timed out (>5s). Aborting.")
                self.terminal_state = "OFFBOARD_REJECTED"
                self.set_phase("FINISHED")
            elif now_mono - self.last_command_time_mono >= 1.5:
                self.get_logger().info("Re-sending OFFBOARD mode request...")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    param1=1.0,
                    param2=6.0,
                )
                self.last_command_time_mono = now_mono

        # -------------------------------------------------------------
        # 3. WAIT_ARM: Wait for arming_state == 2 (Timeout: 5s)
        # -------------------------------------------------------------
        elif self.phase == "WAIT_ARM":
            self.publish_offboard_control_mode()
            self.publish_setpoint_project(pos[0], pos[1], self.takeoff_altitude_up)

            if self.arming_state == VehicleStatus.ARMING_STATE_ARMED:
                self.get_logger().info("ARM confirmed (arming_state=2)! Initiating Takeoff climb.")
                self.start_project = pos.copy()
                self.start_project[2] = self.takeoff_altitude_up
                self.set_phase("TAKEOFF")
            elif self.phase_elapsed() >= 5.0:
                self.get_logger().error(f"Arm confirmation timed out (arming_state={self.arming_state}).")
                self.terminal_state = "ARM_TIMEOUT"
                self.set_phase("FINISHED")
            elif now_mono - self.last_command_time_mono >= 1.5:
                self.get_logger().info("Re-sending ARM command...")
                self.send_vehicle_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    param1=1.0,
                )
                self.last_command_time_mono = now_mono

        # -------------------------------------------------------------
        # 4. TAKEOFF: Climb to 2.0 m altitude (Timeout: 10s)
        # -------------------------------------------------------------
        elif self.phase == "TAKEOFF":
            self.publish_offboard_control_mode()
            self.publish_setpoint_project(
                self.start_project[0],
                self.start_project[1],
                self.takeoff_altitude_up,
            )

            current_alt = pos[2]
            if current_alt >= self.TAKEOFF_MIN_ALT:
                self.get_logger().info(
                    f"Takeoff target reached! Altitude={current_alt:.2f}m >= {self.TAKEOFF_MIN_ALT:.2f}m. "
                    f"Commanding +3.0 m North translation toward Waypoint 1."
                )
                self.set_phase("MOVE_NORTH")
            elif self.phase_elapsed() >= 10.0:
                self.trigger_abort(
                    f"Takeoff climb timed out: alt={current_alt:.2f}m < {self.TAKEOFF_MIN_ALT:.2f}m after 10s"
                )

        # -------------------------------------------------------------
        # 5. MOVE_NORTH: Translate +3.0m North (Timeout: 10s)
        # -------------------------------------------------------------
        elif self.phase == "MOVE_NORTH":
            self.publish_offboard_control_mode()
            target_north = self.start_project[0] + 3.0
            self.publish_setpoint_project(
                target_north,
                self.start_project[1],
                self.takeoff_altitude_up,
            )

            delta_n = pos[0] - self.start_project[0]
            if delta_n >= 2.50:
                self.get_logger().info(
                    f"North movement target reached: North displacement={delta_n:.2f}m. Holding position."
                )
                self.set_phase("HOLD_FARM")
            elif self.phase_elapsed() >= 10.0:
                self.get_logger().warning(
                    f"North translation 10s window elapsed (displacement={delta_n:.2f}m). Transitioning to hold."
                )
                self.set_phase("HOLD_FARM")

        # -------------------------------------------------------------
        # 6. HOLD_FARM: Hold for 4s, checking camera and stability
        # -------------------------------------------------------------
        elif self.phase == "HOLD_FARM":
            self.publish_offboard_control_mode()
            target_north = self.start_project[0] + 3.0
            self.publish_setpoint_project(
                target_north,
                self.start_project[1],
                self.takeoff_altitude_up,
            )

            if now_mono - self.last_hover_log_mono >= 1.0:
                vel_mag = float(np.linalg.norm(self.velocity_ned)) if self.velocity_ned is not None else 0.0
                self.get_logger().info(
                    f"HOVER TELEMETRY: Pos=[N={pos[0]:.2f}m, E={pos[1]:.2f}m, Up={pos[2]:.2f}m] | "
                    f"Speed={vel_mag:.2f}m/s | NavState={self.nav_state} | Frames={self.camera_frame_count}"
                )
                self.last_hover_log_mono = now_mono

            if self.phase_elapsed() >= 4.0:
                self.get_logger().info(
                    f"Hold complete (4.0s). Camera frames received={self.camera_frame_count}. Initiating LAND."
                )
                self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                self.set_phase("LANDING")

        # -------------------------------------------------------------
        # 7. LANDING: Autonomous PX4 Land Descent (0 - 15s)
        # -------------------------------------------------------------
        elif self.phase == "LANDING":
            # Suppress high-altitude setpoints; allow PX4 AUTO_LAND descent
            current_alt = pos[2]

            # Check explicit disarm
            if self.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
                self.test_success = (self.abort_reason == "")
                self.terminal_state = "CONFIRMED_DISARMED"
                self.get_logger().info(
                    f"Landing confirmed: Vehicle EXPLICITLY DISARMED (arming_state=1) at alt={current_alt:.2f}m."
                )
                self.set_phase("FINISHED")
                return

            # Check if 15s elapsed while still armed -> transition to active recovery
            if self.phase_elapsed() >= 15.0:
                self.get_logger().warn(
                    f"Landing window elapsed (15s) but vehicle STILL ARMED (arming_state={self.arming_state}, alt={current_alt:.2f}m). "
                    "Entering active LANDING_RECOVERY."
                )
                self.set_phase("LANDING_RECOVERY")

        # -------------------------------------------------------------
        # 8. LANDING_RECOVERY: Active Recovery (15 - 30s)
        # -------------------------------------------------------------
        elif self.phase == "LANDING_RECOVERY":
            current_alt = pos[2]

            # Check explicit disarm
            if self.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
                self.test_success = (self.abort_reason == "")
                self.terminal_state = "CONFIRMED_DISARMED_VIA_RECOVERY"
                self.get_logger().info(
                    f"Recovery successful: Vehicle EXPLICITLY DISARMED (arming_state=1) at alt={current_alt:.2f}m."
                )
                self.set_phase("FINISHED")
                return

            # Multi-criteria persistent touchdown check
            if self.is_touchdown_verified(pos, now_mono):
                # Immediate recheck before dispatching disarm command
                recheck_ok, recheck_reason = self.evaluate_touchdown_conditions(pos, now_mono)
                if recheck_ok:
                    if now_mono - self.last_command_time_mono >= 1.5:
                        self.get_logger().info(
                            f"Touchdown verified continuously for >= {self.TOUCHDOWN_STABILITY_DURATION:.1f}s "
                            f"(alt={current_alt:.2f}m, low vel, land detected). Sending explicit DISARM."
                        )
                        self.send_vehicle_command(
                            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                            param1=0.0, # Disarm
                        )
                        self.last_command_time_mono = now_mono
                else:
                    self.touchdown_conditions_met_since_mono = None
                    self.get_logger().warn(
                        f"Immediate pre-disarm recheck FAILED: {recheck_reason}. Resetting stability timer."
                    )
            else:
                # Touchdown not persistently verified:
                # Continue controlled landing procedure without sending direct disarm.
                # Re-issue NAV_LAND at rate-limited interval (every 2.0s)
                if now_mono - self.last_command_time_mono >= 2.0:
                    self.get_logger().warn(
                        f"Vehicle recovery active (alt={current_alt:.2f}m, status: {self.last_touchdown_refusal_reason}). "
                        "Re-issuing NAV_LAND."
                    )
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                    self.last_command_time_mono = now_mono

            # Terminal recovery deadline (15s in recovery = 30s total land window)
            if self.phase_elapsed() >= 15.0:
                self.get_logger().fatal(
                    f"CRITICAL: Landing recovery deadline reached! Vehicle STILL ARMED (arming_state={self.arming_state}, alt={current_alt:.2f}m). "
                    "ENTERING EMERGENCY_STANDBY (PROCESS WILL NOT TERMINATE)."
                )
                self.test_success = False
                self.terminal_state = "RECOVERY_TIMEOUT_VEHICLE_STILL_ARMED"
                self.set_phase("EMERGENCY_STANDBY")

        # -------------------------------------------------------------
        # 9. EMERGENCY_STANDBY: Never-Abandon Holding State
        # -------------------------------------------------------------
        elif self.phase == "EMERGENCY_STANDBY":
            current_alt = pos[2] if pos is not None else -999.0
            if self.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
                self.get_logger().info("Vehicle finally DISARMED while in EMERGENCY_STANDBY!")
                self.terminal_state = "CONFIRMED_DISARMED_AFTER_STANDBY"
                self.set_phase("FINISHED")
                return

            if now_mono - self.last_standby_log_mono >= 1.0:
                self.get_logger().error(
                    f"EMERGENCY STANDBY ACTIVE: Arming={self.arming_state} | Alt={current_alt:.2f}m | "
                    f"NavState={self.nav_state} | OPERATOR MANUAL INTERVENTION REQUIRED."
                )
                self.last_standby_log_mono = now_mono

        # -------------------------------------------------------------
        # 10. FINISHED: Clean summary and shutdown
        # -------------------------------------------------------------
        elif self.phase == "FINISHED":
            self.finished = True
            self.timer.cancel()
            self.print_summary()
            rclpy.shutdown()

    def print_summary(self):
        start_n = self.start_project[0] if self.start_project is not None else 0.0
        start_e = self.start_project[1] if self.start_project is not None else 0.0

        pos = self.project_position()
        pos_n = pos[0] if pos is not None else 0.0
        pos_e = pos[1] if pos is not None else 0.0
        pos_up = pos[2] if pos is not None else 0.0

        self.get_logger().info("==============================================")
        self.get_logger().info("      AGRICULTURAL FARM TEST REPORT          ")
        self.get_logger().info("==============================================")
        self.get_logger().info(f"Test Status:           {'SUCCESS' if self.test_success else 'FAILED'}")
        self.get_logger().info(f"Terminal State:        {self.terminal_state}")
        if self.abort_reason:
            self.get_logger().info(f"Abort Reason:          {self.abort_reason}")
        self.get_logger().info(f"Final Arming State:    {self.arming_state} (1=DISARMED, 2=ARMED)")
        self.get_logger().info(f"Spawn / Start Project: [North={start_n:.2f}, East={start_e:.2f}]")
        self.get_logger().info(f"Final Project Position:[North={pos_n:.2f}, East={pos_e:.2f}, Up={pos_up:.2f}]")
        self.get_logger().info(f"Net Displacement:      North={pos_n - start_n:+.2f}m, East={pos_e - start_e:+.2f}m")
        self.get_logger().info(f"Total Camera Frames:   {self.camera_frame_count}")
        self.get_logger().info(f"Camera Dimensions:     {self.camera_last_dims}")
        self.get_logger().info(f"Camera Encoding:       {self.camera_last_encoding}")
        self.get_logger().info("==============================================")

    def handle_keyboard_interrupt(self):
        """
        Safety-critical handler for KeyboardInterrupt / SIGINT.

        Behavior:
        - If vehicle is DISARMED: Clean immediate shutdown.
        - If vehicle is ARMED:
          * Silences all movement setpoints immediately.
          * Commands EMERGENCY NAV_LAND.
          * Continues spinning to monitor descent, touchdown, and arming state.
          * Waits up to 30s for confirmed DISARMED state before allowing shutdown.
          * If 30s elapses while still armed, enters persistent EMERGENCY_STANDBY loop
            logging telemetry at 1Hz until manual operator intervention.

        LIMITATION NOTICE:
        - Forceful process termination (e.g. SIGKILL / 'kill -9') cannot be intercepted
          by Python. In such events, PX4's internal offboard loss failsafe (COM_OBL_ACT)
          is the sole remaining safety protection.
        - Complete hardware/DDS communication failure prevents delivery of NAV_LAND.
        """
        self.get_logger().warn("============================================================")
        self.get_logger().warn("KEYBOARD INTERRUPT (Ctrl+C) DETECTED BY OPERATOR")
        self.get_logger().warn("============================================================")

        # If already disarmed, permit clean shutdown immediately
        if self.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
            self.get_logger().info("Vehicle is already DISARMED (arming_state=1). Safe to shut down immediately.")
            self.terminal_state = "INTERRUPTED_WHILE_DISARMED"
            self.test_success = False
            self.print_summary()
            return

        # Vehicle is ARMED or arming state unknown: NEVER ABANDON IN FLIGHT
        self.get_logger().fatal(
            f"VEHICLE IS CURRENTLY ARMED (arming_state={self.arming_state})! "
            "HALTING ALL MOVEMENT SETPOINTS AND COMMANDING EMERGENCY NAV_LAND..."
        )
        self.phase = "EMERGENCY_LAND_INTERRUPT"
        self.test_success = False

        # Issue emergency NAV_LAND
        try:
            self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
        except Exception as e:
            self.get_logger().error(f"Failed to transmit NAV_LAND on abort: {e}")

        # Dedicated post-interrupt monitoring spin loop (up to 30.0s)
        interrupt_start_mono = time.monotonic()
        last_warn_log_mono = 0.0

        while rclpy.ok() and self.arming_state != VehicleStatus.ARMING_STATE_DISARMED and (time.monotonic() - interrupt_start_mono) < 30.0:
            # Process callbacks to receive odometry, status, and land detection
            rclpy.spin_once(self, timeout_sec=0.1)
            current_mono = time.monotonic()

            # Telemetry logging at 1.0 Hz
            if current_mono - last_warn_log_mono >= 1.0:
                pos = self.project_position()
                alt_str = f"{pos[2]:.2f}m" if pos is not None else "UNKNOWN"
                elapsed = current_mono - interrupt_start_mono
                self.get_logger().warn(
                    f"ABORT DESCENT MONITOR ({elapsed:.1f}s / 30.0s): "
                    f"Arming={self.arming_state} | Alt={alt_str} | NavState={self.nav_state}"
                )
                last_warn_log_mono = current_mono

                # Re-issue NAV_LAND every 3.0s if still airborne and armed
                if pos is not None and pos[2] > self.TOUCHDOWN_ALT_MAX and (current_mono - self.last_command_sent_mono) >= 3.0:
                    self.get_logger().info("Re-issuing NAV_LAND command during interrupt descent...")
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)

        # Check outcome after loop
        if self.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
            self.terminal_state = "INTERRUPTED_CONFIRMED_DISARMED"
            self.get_logger().info("============================================================")
            self.get_logger().info("LANDING & DISARM CONFIRMED FOLLOWING USER INTERRUPT.")
            self.get_logger().info("============================================================")
            self.print_summary()
        else:
            # 30s elapsed and vehicle is STILL ARMED: Enter persistent Emergency Standby
            self.terminal_state = "INTERRUPTED_TIMEOUT_VEHICLE_STILL_ARMED"
            self.get_logger().fatal("************************************************************")
            self.get_logger().fatal(
                f"CRITICAL WARNING: 30s INTERRUPT TIMEOUT REACHED! VEHICLE STILL ARMED (state={self.arming_state})."
            )
            self.get_logger().fatal("THE PROCESS WILL REMAIN ALIVE TO MONITOR TELEMETRY.")
            self.get_logger().fatal("OPERATOR MANUAL DISARM VIA PX4 CONSOLE REQUIRED")
            self.get_logger().fatal("************************************************************")
            while rclpy.ok() and self.arming_state != VehicleStatus.ARMING_STATE_DISARMED:
                rclpy.spin_once(self, timeout_sec=0.5)
                current_mono = time.monotonic()
                if current_mono - last_warn_log_mono >= 1.0:
                    pos = self.project_position()
                    alt_str = f"{pos[2]:.2f}m" if pos is not None else "UNKNOWN"
                    self.get_logger().error(
                        f"INTERRUPT STANDBY HOLD: Arming={self.arming_state} | Alt={alt_str} | "
                        f"NavState={self.nav_state} | MANUAL DISARM REQUIRED"
                    )
                    last_warn_log_mono = current_mono

            if self.arming_state == VehicleStatus.ARMING_STATE_DISARMED:
                self.terminal_state = "INTERRUPTED_CONFIRMED_DISARMED_AFTER_STANDBY"
                self.get_logger().info("Vehicle DISARMED during post-interrupt standby. Safe to terminate.")
                self.print_summary()


def main(args=None):
    rclpy.init(args=args)
    node = FarmFlightTestNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.handle_keyboard_interrupt()
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
