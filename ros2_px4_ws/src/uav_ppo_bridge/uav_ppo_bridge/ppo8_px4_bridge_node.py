import math
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand
from px4_msgs.msg import VehicleOdometry, VehicleStatus
from stable_baselines3 import PPO


class PPO8PX4BridgeNode(Node):
    """Phase 10C: PPO8 RGB+goal inference with constrained PX4 Offboard output."""

    def __init__(self):
        super().__init__("ppo8_px4_bridge_node")

        self.model_path = "/mnt/d/UAV_VISION_PPO/models/PPO8/ppo_uav_rgb.zip"
        self.model = PPO.load(
            self.model_path,
            device="cpu",
            custom_objects={
                "clip_range": 0.2,
                "lr_schedule": lambda _: 3e-4,
            },
        )

        self.get_logger().info(f"Loaded PPO8: {self.model_path}")

        self.offboard_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10
        )
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10
        )
        self.command_pub = self.create_publisher(
            VehicleCommand, "/fmu/in/vehicle_command", 10
        )

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(
            Image,
            "/world/default/model/x500_mono_cam_0/link/camera_link/sensor/camera/image",
            self.image_callback,
            px4_qos,
        )
        self.create_subscription(
            VehicleOdometry,
            "/fmu/out/vehicle_odometry",
            self.odometry_callback,
            px4_qos,
        )
        self.create_subscription(
            VehicleStatus,
            "/fmu/out/vehicle_status_v4",
            self.status_callback,
            px4_qos,
        )

        self.latest_image = None
        self.position_ned = None
        self.arming_state = None
        self.nav_state = None
        self.last_action = None
        self.image_count = 0
        self.inference_count = 0
        self.setpoint_count = 0

        # Test goal in project coordinates: [North, East, Up].
        self.goal_project = np.array([5.0, 0.0, 2.0], dtype=np.float32)

        # Actual project-frame position captured after the vehicle reaches
        # the commanded takeoff altitude.
        self.start_project = None
        self.current_target = None

        self.takeoff_altitude_up = 2.0
        self.takeoff_tolerance = 0.20
        self.action_step = 0.30
        self.goal_scale = 16.0

        # Safety constraints for the first integration test.
        self.max_horizontal_radius = 6.0
        self.max_altitude_up = 3.0
        self.min_altitude_up = 0.5

        self.phase = "PRESTREAM"
        self.phase_start = self.get_clock().now()
        self.last_log_time = self.get_clock().now()
        self.finished = False

        self.timer = self.create_timer(0.1, self.timer_callback)
        self.inference_timer = self.create_timer(0.2, self.inference_callback)

        self.get_logger().info("PPO8 PX4 bridge started.")
        self.get_logger().info(
            "First integration goal (project frame): [North=5, East=0, Up=2]."
        )

    def now_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def image_callback(self, msg):
        if msg.encoding != "rgb8":
            self.get_logger().warn(
                f"Expected rgb8 camera image, received {msg.encoding}."
            )
            return

        raw = np.frombuffer(msg.data, dtype=np.uint8)
        expected = msg.height * msg.width * 3
        if raw.size < expected:
            return

        image = raw[:expected].reshape((msg.height, msg.width, 3))
        self.latest_image = image
        self.image_count += 1

    def odometry_callback(self, msg):
        # PX4 pose_frame=1: NED.
        self.position_ned = np.array(
            [
                float(msg.position[0]),
                float(msg.position[1]),
                float(msg.position[2]),
            ],
            dtype=np.float32,
        )

    def status_callback(self, msg):
        self.arming_state = msg.arming_state
        self.nav_state = msg.nav_state

    def publish_offboard_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = self.now_us()
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_pub.publish(msg)

    def publish_setpoint_project(self, project_xyz):
        # Project [North, East, Up] -> PX4 NED [x, y, down].
        north, east, up = [float(v) for v in project_xyz]

        msg = TrajectorySetpoint()
        msg.timestamp = self.now_us()
        msg.position = [north, east, -up]
        msg.velocity = [math.nan, math.nan, math.nan]
        msg.acceleration = [math.nan, math.nan, math.nan]
        msg.jerk = [math.nan, math.nan, math.nan]
        msg.yaw = math.nan
        msg.yawspeed = math.nan

        self.setpoint_pub.publish(msg)
        self.setpoint_count += 1

    def publish_command(self, command, param1=0.0, param2=0.0):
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
        self.command_pub.publish(msg)

    def set_phase(self, phase):
        self.phase = phase
        self.phase_start = self.get_clock().now()
        self.get_logger().info(f"Phase: {phase}")

    def elapsed(self):
        return (self.get_clock().now() - self.phase_start).nanoseconds / 1e9

    def project_position(self):
        if self.position_ned is None:
            return None

        return np.array(
            [
                self.position_ned[0],
                self.position_ned[1],
                -self.position_ned[2],
            ],
            dtype=np.float32,
        )

    def constrain_target(self, target):
        target = target.astype(np.float32).copy()

        if self.start_project is not None:
            delta_xy = target[:2] - self.start_project[:2]
            radius = float(np.linalg.norm(delta_xy))

            if radius > self.max_horizontal_radius:
                target[:2] = (
                    self.start_project[:2]
                    + delta_xy * (self.max_horizontal_radius / radius)
                )

        target[2] = float(
            np.clip(
                target[2],
                self.min_altitude_up,
                self.max_altitude_up,
            )
        )

        return target

    def make_observation(self):
        if self.latest_image is None or self.position_ned is None:
            return None

        # Resize 1280x960 -> 128x128 using nearest-neighbour sampling.
        image = self.latest_image
        h, w = image.shape[:2]

        y_idx = np.linspace(0, h - 1, 128).astype(np.int32)
        x_idx = np.linspace(0, w - 1, 128).astype(np.int32)
        image_128 = image[y_idx][:, x_idx]

        pos = self.project_position()

        # PPO observation remains exactly RGB + relative goal.
        relative_goal = self.goal_project - pos
        goal = np.clip(
            relative_goal / self.goal_scale,
            -1.0,
            1.0,
        ).astype(np.float32)

        return {
            "image": image_128.astype(np.uint8),
            "goal": goal,
        }, relative_goal

    def inference_callback(self):
        if self.finished or self.phase != "PPO_ACTIVE":
            return

        observation = self.make_observation()
        if observation is None:
            return

        obs, relative_goal = observation

        action, _ = self.model.predict(
            obs,
            deterministic=True,
        )
        action = int(np.asarray(action).item())

        self.last_action = action
        self.inference_count += 1

        pos = self.project_position()
        if pos is None:
            return

        # Same action convention used during PyBullet PPO training.
        delta = np.zeros(3, dtype=np.float32)

        if action == 0:
            delta[0] = self.action_step       # +North / +X
        elif action == 1:
            delta[0] = -self.action_step      # -North / -X
        elif action == 2:
            delta[1] = self.action_step       # +East / +Y
        elif action == 3:
            delta[1] = -self.action_step      # -East / -Y
        elif action == 4:
            delta[2] = self.action_step       # +Up
        elif action == 5:
            delta[2] = -self.action_step      # -Up
        elif action == 6:
            pass                              # hover

        proposed = pos + delta
        self.current_target = self.constrain_target(proposed)

        self.get_logger().info(
            f"PPO #{self.inference_count} | action={action} | "
            f"pos=[{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}] | "
            f"goal_rel=[{relative_goal[0]:.2f},{relative_goal[1]:.2f},{relative_goal[2]:.2f}] | "
            f"target=[{self.current_target[0]:.2f},"
            f"{self.current_target[1]:.2f},"
            f"{self.current_target[2]:.2f}]"
        )

    def timer_callback(self):
        if self.finished:
            return

        self.publish_offboard_mode()

        # ---------------------------------------------------------
        # PRESTREAM
        # ---------------------------------------------------------
        if self.phase == "PRESTREAM":
            # Before takeoff, hold the current PX4 horizontal position if
            # available. This avoids assuming the vehicle starts at (0, 0).
            pos = self.project_position()

            if pos is None:
                return

            takeoff_target = np.array(
                [
                    pos[0],
                    pos[1],
                    self.takeoff_altitude_up,
                ],
                dtype=np.float32,
            )

            self.publish_setpoint_project(takeoff_target)

            if self.setpoint_count >= 20:
                self.publish_command(
                    VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
                    1.0,
                    6.0,
                )
                self.set_phase("WAIT_OFFBOARD")

        # ---------------------------------------------------------
        # WAIT OFFBOARD
        # ---------------------------------------------------------
        elif self.phase == "WAIT_OFFBOARD":
            pos = self.project_position()

            if pos is None:
                return

            takeoff_target = np.array(
                [
                    pos[0],
                    pos[1],
                    self.takeoff_altitude_up,
                ],
                dtype=np.float32,
            )

            self.publish_setpoint_project(takeoff_target)

            if self.nav_state == 14:
                self.publish_command(
                    VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
                    1.0,
                )
                self.set_phase("WAIT_ARM")

        # ---------------------------------------------------------
        # WAIT ARM
        # ---------------------------------------------------------
        elif self.phase == "WAIT_ARM":
            pos = self.project_position()

            if pos is None:
                return

            takeoff_target = np.array(
                [
                    pos[0],
                    pos[1],
                    self.takeoff_altitude_up,
                ],
                dtype=np.float32,
            )

            self.publish_setpoint_project(takeoff_target)

            if self.arming_state == 2:
                self.set_phase("TAKEOFF_HOLD")

            elif self.elapsed() > 5.0:
                self.get_logger().error(
                    "ARM timeout. Landing safely."
                )
                self.publish_command(
                    VehicleCommand.VEHICLE_CMD_NAV_LAND
                )
                self.set_phase("LANDING")

        # ---------------------------------------------------------
        # TAKEOFF HOLD
        # ---------------------------------------------------------
        elif self.phase == "TAKEOFF_HOLD":
            pos = self.project_position()

            if pos is None:
                return

            # Hold the horizontal position where the vehicle actually was
            # when the takeoff phase began, while commanding 2 m altitude.
            if self.start_project is None:
                self.start_project = pos.copy()
                self.start_project[2] = self.takeoff_altitude_up

                self.current_target = self.start_project.copy()

                self.get_logger().info(
                    "Captured actual takeoff reference: "
                    f"[North={self.start_project[0]:.2f}, "
                    f"East={self.start_project[1]:.2f}, "
                    f"Up={self.start_project[2]:.2f}]"
                )

            takeoff_target = np.array(
                [
                    self.start_project[0],
                    self.start_project[1],
                    self.takeoff_altitude_up,
                ],
                dtype=np.float32,
            )

            self.publish_setpoint_project(takeoff_target)

            actual_altitude = float(pos[2])

            # Periodic takeoff diagnostic. This helps verify that PX4 is
            # actually climbing toward the 2 m position setpoint.
            now = self.get_clock().now()
            since_last_log = (
                now - self.last_log_time
            ).nanoseconds / 1e9
            if since_last_log >= 1.0:
                self.get_logger().info(
                    f"Takeoff altitude: actual={actual_altitude:.2f} m | "
                    f"target={self.takeoff_altitude_up:.2f} m"
                )
                self.last_log_time = now

            # Start PPO only after the aircraft is actually near 2 m altitude
            # and the camera is producing frames.
            if (
                actual_altitude >=
                self.takeoff_altitude_up - self.takeoff_tolerance
            ):
                if self.latest_image is None:
                    self.get_logger().error(
                        "Takeoff altitude reached but no camera image "
                        "received. Landing safely."
                    )
                    self.publish_command(
                        VehicleCommand.VEHICLE_CMD_NAV_LAND
                    )
                    self.set_phase("LANDING")
                else:
                    self.get_logger().info(
                        f"Takeoff verified at altitude "
                        f"{actual_altitude:.2f} m. "
                        "Camera active. Starting PPO control."
                    )
                    self.set_phase("PPO_ACTIVE")

            elif self.elapsed() >= 20.0:
                self.get_logger().error(
                    f"Takeoff altitude not reached within 20 s "
                    f"(actual={actual_altitude:.2f} m). "
                    "Landing safely."
                )
                self.publish_command(
                    VehicleCommand.VEHICLE_CMD_NAV_LAND
                )
                self.set_phase("LANDING")

        # ---------------------------------------------------------
        # PPO ACTIVE
        # ---------------------------------------------------------
        elif self.phase == "PPO_ACTIVE":
            if self.current_target is None:
                self.current_target = (
                    self.start_project.copy()
                    if self.start_project is not None
                    else np.array(
                        [0.0, 0.0, self.takeoff_altitude_up],
                        dtype=np.float32,
                    )
                )

            self.publish_setpoint_project(self.current_target)

            pos = self.project_position()

            if pos is not None:
                distance = float(
                    np.linalg.norm(self.goal_project - pos)
                )

                if distance < 0.75:
                    self.get_logger().info(
                        f"Goal reached within 0.75 m "
                        f"(distance={distance:.2f} m). Landing."
                    )
                    self.publish_command(
                        VehicleCommand.VEHICLE_CMD_NAV_LAND
                    )
                    self.set_phase("LANDING")
                    return

            if self.elapsed() >= 45.0:
                self.get_logger().info(
                    "45 s PPO test window complete. Landing."
                )
                self.publish_command(
                    VehicleCommand.VEHICLE_CMD_NAV_LAND
                )
                self.set_phase("LANDING")

        # ---------------------------------------------------------
        # LANDING
        # ---------------------------------------------------------
        elif self.phase == "LANDING":
            if self.current_target is None:
                self.current_target = np.array(
                    [
                        0.0,
                        0.0,
                        self.takeoff_altitude_up,
                    ],
                    dtype=np.float32,
                )

            self.publish_setpoint_project(self.current_target)

            if self.elapsed() >= 10.0:
                self.get_logger().info(
                    f"Phase 10C finished | "
                    f"camera_frames={self.image_count} | "
                    f"ppo_inferences={self.inference_count} | "
                    f"last_action={self.last_action}"
                )

                self.finished = True
                self.timer.cancel()
                self.inference_timer.cancel()


def main(args=None):
    rclpy.init(args=args)
    node = PPO8PX4BridgeNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
