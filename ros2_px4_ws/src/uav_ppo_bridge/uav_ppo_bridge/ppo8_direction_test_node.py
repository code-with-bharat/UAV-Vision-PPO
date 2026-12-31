#!/usr/bin/env python3

import math
from collections import Counter

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    HistoryPolicy,
)

from sensor_msgs.msg import Image

from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleOdometry,
    VehicleStatus,
)

from stable_baselines3 import PPO


class PPO8DirectionTest(Node):

    # ------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------

    MODEL_PATH = "/mnt/d/UAV_VISION_PPO/models/PPO8/ppo_uav_rgb.zip"

    CAMERA_TOPIC = (
        "/world/default/model/x500_mono_cam_0/"
        "link/camera_link/sensor/camera/image"
    )

    ODOM_TOPIC = "/fmu/out/vehicle_odometry"
    STATUS_TOPIC = "/fmu/out/vehicle_status_v4"

    # Phase 10D - TEST A
    GOAL = np.array([3.0, 0.0, 2.0], dtype=np.float32)

    ACTION_STEP = 0.30

    # Same normalization used during PPO8 training
    GOAL_SCALE = 16.0

    # Safety limits
    MIN_ALTITUDE = 0.5
    MAX_ALTITUDE = 3.0
    MAX_HORIZONTAL_RADIUS = 5.0

    # Timing
    TAKEOFF_TIMEOUT = 20.0
    PPO_TEST_DURATION = 20.0
    LAND_TIMEOUT = 12.0

    # ------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------

    def __init__(self):
        super().__init__("ppo8_direction_test_node")

        # --------------------------------------------------------
        # PPO
        # --------------------------------------------------------

        self.model = PPO.load(
            self.MODEL_PATH,
            custom_objects={
                "clip_range": 0.2,
                "lr_schedule": lambda _: 3e-4,
            },
        )

        self.get_logger().info(
            f"Loaded PPO8: {self.MODEL_PATH}"
        )

        # --------------------------------------------------------
        # PX4 QoS
        # --------------------------------------------------------

        self.px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # --------------------------------------------------------
        # State
        # --------------------------------------------------------

        self.position_ned = None
        self.position_project = None

        self.armed = False
        self.nav_state = None

        self.latest_image = None
        self.camera_ready = False

        # --------------------------------------------------------
        # Mission state
        # --------------------------------------------------------

        self.phase = "PRESTREAM"

        self.phase_start_time = self.get_clock().now()

        self.takeoff_reference = None
        self.ppo_start_time = None

        self.last_inference_time = 0.0
        self.inference_interval = 0.20  # 5 Hz

        self.inference_count = 0
        self.last_action = None

        self.action_history = []

        self.initial_ppo_position = None
        self.final_ppo_position = None

        # --------------------------------------------------------
        # ROS publishers
        # --------------------------------------------------------

        self.offboard_control_pub = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            10,
        )

        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            10,
        )

        self.vehicle_command_pub = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            10,
        )

        # --------------------------------------------------------
        # ROS subscribers
        # --------------------------------------------------------

        self.camera_sub = self.create_subscription(
            Image,
            self.CAMERA_TOPIC,
            self.camera_callback,
            10,
        )

        self.odom_sub = self.create_subscription(
            VehicleOdometry,
            self.ODOM_TOPIC,
            self.odometry_callback,
            self.px4_qos,
        )

        self.status_sub = self.create_subscription(
            VehicleStatus,
            self.STATUS_TOPIC,
            self.status_callback,
            self.px4_qos,
        )

        # --------------------------------------------------------
        # Timers
        # --------------------------------------------------------

        self.main_timer = self.create_timer(
            0.1,
            self.main_loop,
        )

        self.inference_timer = self.create_timer(
            0.05,
            self.inference_loop,
        )

        self.get_logger().info(
            "PPO8 Direction Test started."
        )

        self.get_logger().info(
            "TEST A goal: [North=+3.0, East=0.0, Up=2.0]"
        )

    # ============================================================
    # Camera
    # ============================================================

    def camera_callback(self, msg):

        try:

            if msg.encoding != "rgb8":
                self.get_logger().warning(
                    f"Unexpected camera encoding: {msg.encoding}"
                )
                return

            image = np.frombuffer(
                msg.data,
                dtype=np.uint8,
            )

            image = image.reshape(
                (msg.height, msg.width, 3)
            )

            self.latest_image = image
            self.camera_ready = True

        except Exception as e:

            self.get_logger().error(
                f"Camera processing error: {e}"
            )

    # ============================================================
    # Odometry
    # ============================================================

    def odometry_callback(self, msg):

        self.position_ned = np.array(
            [
                msg.position[0],
                msg.position[1],
                msg.position[2],
            ],
            dtype=np.float32,
        )

        # Project frame:
        #
        # PPO X = North
        # PPO Y = East
        # PPO Z = Up
        #
        # PX4:
        # X = North
        # Y = East
        # Z = Down
        #
        self.position_project = np.array(
            [
                msg.position[0],
                msg.position[1],
                -msg.position[2],
            ],
            dtype=np.float32,
        )

    # ============================================================
    # PX4 status
    # ============================================================

    def status_callback(self, msg):

        self.armed = (
            msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
        )

        self.nav_state = msg.nav_state

    # ============================================================
    # Offboard control mode
    # ============================================================

    def publish_offboard_control_mode(self):

        msg = OffboardControlMode()

        msg.timestamp = self.get_clock().now().nanoseconds // 1000

        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False

        self.offboard_control_pub.publish(msg)

    # ============================================================
    # Position setpoint
    # ============================================================

    def publish_position_setpoint(
        self,
        north,
        east,
        up,
    ):

        msg = TrajectorySetpoint()

        msg.timestamp = self.get_clock().now().nanoseconds // 1000

        # PX4 NED
        msg.position[0] = float(north)
        msg.position[1] = float(east)
        msg.position[2] = float(-up)

        msg.velocity[0] = math.nan
        msg.velocity[1] = math.nan
        msg.velocity[2] = math.nan

        msg.acceleration[0] = math.nan
        msg.acceleration[1] = math.nan
        msg.acceleration[2] = math.nan

        msg.jerk[0] = math.nan
        msg.jerk[1] = math.nan
        msg.jerk[2] = math.nan

        msg.yaw = math.nan
        msg.yawspeed = math.nan

        self.trajectory_pub.publish(msg)

    # ============================================================
    # Vehicle command
    # ============================================================

    def send_vehicle_command(
        self,
        command,
        param1=0.0,
        param2=0.0,
    ):

        msg = VehicleCommand()

        msg.timestamp = self.get_clock().now().nanoseconds // 1000

        msg.command = command
        msg.param1 = float(param1)
        msg.param2 = float(param2)

        msg.target_system = 1
        msg.target_component = 1

        msg.source_system = 1
        msg.source_component = 1

        msg.from_external = True

        self.vehicle_command_pub.publish(msg)

    # ============================================================
    # Request Offboard
    # ============================================================

    def request_offboard(self):

        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            1.0,
            6.0,
        )

    # ============================================================
    # Arm
    # ============================================================

    def arm(self):

        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            1.0,
        )

    # ============================================================
    # Land
    # ============================================================

    def land(self):

        self.send_vehicle_command(
            VehicleCommand.VEHICLE_CMD_NAV_LAND
        )

    # ============================================================
    # Project relative goal
    # ============================================================

    def get_goal_relative(self):

        if self.position_project is None:
            return None

        relative = (
            self.GOAL - self.position_project
        )

        return relative.astype(np.float32)

    # ============================================================
    # Resize image to PPO8 input
    # ============================================================

    def resize_to_128(self, image):

        h, w, _ = image.shape

        y_idx = np.linspace(
            0,
            h - 1,
            128,
        ).astype(np.int32)

        x_idx = np.linspace(
            0,
            w - 1,
            128,
        ).astype(np.int32)

        return image[
            np.ix_(y_idx, x_idx)
        ]

    # ============================================================
    # PPO inference
    # ============================================================

    def run_ppo(self):

        if not self.camera_ready:
            return

        if self.position_project is None:
            return

        image = self.resize_to_128(
            self.latest_image
        )

        goal_relative = self.get_goal_relative()

        if goal_relative is None:
            return

        goal_normalized = np.clip(
            goal_relative / self.GOAL_SCALE,
            -1.0,
            1.0,
        ).astype(np.float32)

        observation = {
            "image": image.astype(np.uint8),
            "goal": goal_normalized,
        }

        try:

            action, _ = self.model.predict(
                observation,
                deterministic=True,
            )

            action = int(np.asarray(action).item())

        except Exception as e:

            self.get_logger().error(
                f"PPO inference error: {e}"
            )
            return

        self.last_action = action
        self.action_history.append(action)
        self.inference_count += 1

        # --------------------------------------------------------
        # Action mapping
        # --------------------------------------------------------

        target = self.position_project.copy()

        if action == 0:
            target[0] += self.ACTION_STEP

        elif action == 1:
            target[0] -= self.ACTION_STEP

        elif action == 2:
            target[1] += self.ACTION_STEP

        elif action == 3:
            target[1] -= self.ACTION_STEP

        elif action == 4:
            target[2] += self.ACTION_STEP

        elif action == 5:
            target[2] -= self.ACTION_STEP

        elif action == 6:
            pass

        # --------------------------------------------------------
        # Safety limits
        # --------------------------------------------------------

        horizontal_radius = math.sqrt(
            target[0] ** 2 +
            target[1] ** 2
        )

        if horizontal_radius > self.MAX_HORIZONTAL_RADIUS:

            scale = (
                self.MAX_HORIZONTAL_RADIUS
                / horizontal_radius
            )

            target[0] *= scale
            target[1] *= scale

        target[2] = np.clip(
            target[2],
            self.MIN_ALTITUDE,
            self.MAX_ALTITUDE,
        )

        self.publish_position_setpoint(
            target[0],
            target[1],
            target[2],
        )

        self.get_logger().info(
            f"PPO #{self.inference_count} | "
            f"action={action} | "
            f"pos=["
            f"{self.position_project[0]:.2f},"
            f"{self.position_project[1]:.2f},"
            f"{self.position_project[2]:.2f}"
            f"] | "
            f"goal_rel=["
            f"{goal_relative[0]:.2f},"
            f"{goal_relative[1]:.2f},"
            f"{goal_relative[2]:.2f}"
            f"] | "
            f"target=["
            f"{target[0]:.2f},"
            f"{target[1]:.2f},"
            f"{target[2]:.2f}"
            f"]"
        )

    # ============================================================
    # Main loop
    # ============================================================

    def main_loop(self):

        self.publish_offboard_control_mode()

        now = self.get_clock().now()

        elapsed = (
            now - self.phase_start_time
        ).nanoseconds / 1e9

        # --------------------------------------------------------
        # PRESTREAM
        # --------------------------------------------------------

        if self.phase == "PRESTREAM":

            self.publish_position_setpoint(
                0.0,
                0.0,
                2.0,
            )

            if elapsed >= 2.0:

                self.phase = "WAIT_OFFBOARD"

                self.phase_start_time = now

                self.get_logger().info(
                    "Phase: WAIT_OFFBOARD"
                )

                self.request_offboard()

        # --------------------------------------------------------
        # WAIT OFFBOARD
        # --------------------------------------------------------

        elif self.phase == "WAIT_OFFBOARD":

            self.publish_position_setpoint(
                0.0,
                0.0,
                2.0,
            )

            # PX4 OFFBOARD nav state = 14
            if self.nav_state == 14:

                self.phase = "WAIT_ARM"

                self.phase_start_time = now

                self.get_logger().info(
                    "Phase: WAIT_ARM"
                )

                self.arm()

        # --------------------------------------------------------
        # WAIT ARM
        # --------------------------------------------------------

        elif self.phase == "WAIT_ARM":

            self.publish_position_setpoint(
                0.0,
                0.0,
                2.0,
            )

            if self.armed:

                self.phase = "TAKEOFF_HOLD"

                self.phase_start_time = now

                if self.position_project is not None:

                    self.takeoff_reference = (
                        self.position_project.copy()
                    )

                    self.get_logger().info(
                        "Captured takeoff reference: "
                        f"[North={self.takeoff_reference[0]:.2f}, "
                        f"East={self.takeoff_reference[1]:.2f}, "
                        f"Up={self.takeoff_reference[2]:.2f}]"
                    )

                self.get_logger().info(
                    "Phase: TAKEOFF_HOLD"
                )

        # --------------------------------------------------------
        # TAKEOFF
        # --------------------------------------------------------

        elif self.phase == "TAKEOFF_HOLD":

            self.publish_position_setpoint(
                0.0,
                0.0,
                2.0,
            )

            if self.position_project is None:
                return

            altitude = self.position_project[2]

            if altitude >= 1.80:

                if not self.camera_ready:

                    self.get_logger().warning(
                        "Altitude reached but camera "
                        "is not ready yet."
                    )

                    return

                self.phase = "PPO_ACTIVE"

                self.ppo_start_time = now
                self.phase_start_time = now

                self.initial_ppo_position = (
                    self.position_project.copy()
                )

                self.get_logger().info(
                    f"Takeoff verified at "
                    f"{altitude:.2f} m. "
                    f"Camera active. "
                    f"Starting PPO control."
                )

                self.get_logger().info(
                    "Phase: PPO_ACTIVE"
                )

            elif elapsed > self.TAKEOFF_TIMEOUT:

                self.get_logger().error(
                    f"Takeoff failed: altitude="
                    f"{altitude:.2f} m"
                )

                self.phase = "LANDING"
                self.phase_start_time = now

                self.land()

                self.get_logger().info(
                    "Phase: LANDING"
                )

        # --------------------------------------------------------
        # PPO ACTIVE
        # --------------------------------------------------------

        elif self.phase == "PPO_ACTIVE":

            # PPO inference is handled by inference_loop().
            #
            # Keep a valid setpoint alive between inference
            # updates by publishing current position.

            if self.position_project is not None:

                self.publish_position_setpoint(
                    self.position_project[0],
                    self.position_project[1],
                    np.clip(
                        self.position_project[2],
                        self.MIN_ALTITUDE,
                        self.MAX_ALTITUDE,
                    ),
                )

            if elapsed >= self.PPO_TEST_DURATION:

                self.final_ppo_position = (
                    self.position_project.copy()
                )

                self.get_logger().info(
                    "20 s PPO direction test complete."
                )

                self.get_logger().info(
                    "Landing."
                )

                self.phase = "LANDING"

                self.phase_start_time = now

                self.land()

                self.print_results()

        # --------------------------------------------------------
        # LANDING
        # --------------------------------------------------------

        elif self.phase == "LANDING":

            if elapsed >= self.LAND_TIMEOUT:

                self.get_logger().info(
                    "Phase 10D Test A finished."
                )

                self.destroy_node()

                rclpy.shutdown()

    # ============================================================
    # Inference timer
    # ============================================================

    def inference_loop(self):

        if self.phase != "PPO_ACTIVE":
            return

        now = self.get_clock().now()

        current_time = now.nanoseconds / 1e9

        if (
            current_time - self.last_inference_time
            < self.inference_interval
        ):
            return

        self.last_inference_time = current_time

        self.run_ppo()

    # ============================================================
    # Results
    # ============================================================

    def print_results(self):

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            "PHASE 10D — TEST A RESULTS"
        )

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            "Goal: "
            "[North=+3.00, East=0.00, Up=2.00]"
        )

        self.get_logger().info(
            f"PPO inferences: {self.inference_count}"
        )

        if self.initial_ppo_position is not None:

            self.get_logger().info(
                "Initial PPO position: "
                f"["
                f"{self.initial_ppo_position[0]:.2f}, "
                f"{self.initial_ppo_position[1]:.2f}, "
                f"{self.initial_ppo_position[2]:.2f}"
                f"]"
            )

        if self.final_ppo_position is not None:

            self.get_logger().info(
                "Final PPO position: "
                f"["
                f"{self.final_ppo_position[0]:.2f}, "
                f"{self.final_ppo_position[1]:.2f}, "
                f"{self.final_ppo_position[2]:.2f}"
                f"]"
            )

        if (
            self.initial_ppo_position is not None
            and self.final_ppo_position is not None
        ):

            displacement = (
                self.final_ppo_position
                - self.initial_ppo_position
            )

            self.get_logger().info(
                "PPO displacement: "
                f"["
                f"North={displacement[0]:+.2f}, "
                f"East={displacement[1]:+.2f}, "
                f"Up={displacement[2]:+.2f}"
                f"]"
            )

        if self.action_history:

            counts = Counter(
                self.action_history
            )

            self.get_logger().info(
                f"Action counts: {dict(counts)}"
            )

            self.get_logger().info(
                "Action mapping: "
                "0=N+, 1=N-, 2=E+, 3=E-, "
                "4=Up, 5=Down, 6=Hover"
            )

        self.get_logger().info(
            "=========================================="
        )


def main(args=None):

    rclpy.init(args=args)

    node = PPO8DirectionTest()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:

        node.get_logger().info(
            "Interrupted by user."
        )

    finally:

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":
    main()
