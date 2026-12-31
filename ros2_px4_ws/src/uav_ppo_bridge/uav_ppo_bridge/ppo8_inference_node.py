#!/usr/bin/env python3
"""
PPO8 ROS 2 inference node.

Phase 10A:
- Reads Gazebo RGB camera images.
- Reads PX4 VehicleOdometry.
- Builds the same PPO observation structure used by PPO8:
    image: uint8 RGB, 128x128x3
    goal:  float32 relative goal, normalized/clipped
- Runs PPO8 inference only.
- DOES NOT arm PX4.
- DOES NOT publish OffboardControlMode.
- DOES NOT publish TrajectorySetpoint.
- Only prints the selected action.

PX4 world convention:
VehicleOdometry pose_frame=1 is NED.
For this initial yaw-aligned integration:
    PPO X = North
    PPO Y = East
    PPO Z = -Down
"""

import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from px4_msgs.msg import VehicleOdometry

from stable_baselines3 import PPO


class PPO8InferenceNode(Node):
    def __init__(self):
        super().__init__("ppo8_inference_node")

        self.declare_parameter(
            "model_path",
            "/mnt/d/UAV_VISION_PPO/models/PPO8/ppo_uav_rgb.zip",
        )
        self.declare_parameter("goal_x", 5.0)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("goal_z", 2.0)
        self.declare_parameter("normalize_scale", 16.0)
        self.declare_parameter("print_every", 10)

        self.model_path = self.get_parameter("model_path").value
        self.goal = np.array(
            [
                float(self.get_parameter("goal_x").value),
                float(self.get_parameter("goal_y").value),
                float(self.get_parameter("goal_z").value),
            ],
            dtype=np.float32,
        )
        self.normalize_scale = float(
            self.get_parameter("normalize_scale").value
        )
        self.print_every = int(self.get_parameter("print_every").value)

        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"PPO8 model not found: {self.model_path}"
            )

        self.get_logger().info(
            f"Loading PPO8 model: {self.model_path}"
        )
        self.model = PPO.load(self.model_path, device="cpu")
        self.get_logger().info("PPO8 model loaded successfully.")

        self.latest_image = None
        self.latest_position = None
        self.image_count = 0
        self.odom_count = 0
        self.inference_count = 0
        self.last_log_time = 0.0

        image_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        odom_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.image_sub = self.create_subscription(
            Image,
            "/world/default/model/x500_mono_cam_0/link/camera_link/"
            "sensor/camera/image",
            self.image_callback,
            image_qos,
        )

        self.odom_sub = self.create_subscription(
            VehicleOdometry,
            "/fmu/out/vehicle_odometry",
            self.odom_callback,
            odom_qos,
        )

        self.timer = self.create_timer(0.1, self.run_inference)

        self.get_logger().info(
            "Waiting for Gazebo camera + PX4 VehicleOdometry..."
        )
        self.get_logger().info(
            "SAFETY: inference only; no PX4 control commands are published."
        )

    def image_callback(self, msg: Image):
        try:
            if msg.encoding.lower() != "rgb8":
                self.get_logger().warning(
                    f"Expected rgb8, received {msg.encoding}"
                )
                return

            height = int(msg.height)
            width = int(msg.width)
            channels = 3

            expected = height * width * channels
            raw = np.frombuffer(msg.data, dtype=np.uint8)

            if raw.size < expected:
                self.get_logger().warning(
                    f"Image buffer too small: {raw.size} < {expected}"
                )
                return

            image = raw[:expected].reshape(height, width, channels)

            # Temporary deterministic NumPy resize for Phase 10A.
            # PPO8 was trained with 128x128 RGB observations.
            y_idx = np.linspace(0, height - 1, 128).astype(np.int32)
            x_idx = np.linspace(0, width - 1, 128).astype(np.int32)
            image_128 = image[y_idx][:, x_idx]

            self.latest_image = np.ascontiguousarray(image_128)
            self.image_count += 1

        except Exception as exc:
            self.get_logger().error(f"Image processing error: {exc}")

    def odom_callback(self, msg: VehicleOdometry):
        try:
            # PX4 VehicleOdometry pose_frame=1 => NED.
            # Initial project convention:
            # [North, East, Up]
            north = float(msg.position[0])
            east = float(msg.position[1])
            up = -float(msg.position[2])

            self.latest_position = np.array(
                [north, east, up],
                dtype=np.float32,
            )
            self.odom_count += 1

        except Exception as exc:
            self.get_logger().error(f"Odometry processing error: {exc}")

    def build_observation(self):
        if self.latest_image is None or self.latest_position is None:
            return None

        relative_goal = self.goal - self.latest_position
        normalized_goal = np.clip(
            relative_goal / self.normalize_scale,
            -1.0,
            1.0,
        ).astype(np.float32)

        observation = {
            "image": self.latest_image,
            "goal": normalized_goal,
        }

        return observation, relative_goal

    def run_inference(self):
        result = self.build_observation()

        if result is None:
            now = time.time()
            if now - self.last_log_time > 2.0:
                self.get_logger().info(
                    f"Waiting... camera={self.image_count}, "
                    f"odometry={self.odom_count}"
                )
                self.last_log_time = now
            return

        observation, relative_goal = result

        try:
            action, _ = self.model.predict(
                observation,
                deterministic=True,
            )

            action_int = int(np.asarray(action).item())
            self.inference_count += 1

            if (
                self.inference_count == 1
                or self.inference_count % self.print_every == 0
            ):
                self.get_logger().info(
                    f"PPO8 inference #{self.inference_count} | "
                    f"camera={observation['image'].shape} "
                    f"{observation['image'].dtype} | "
                    f"position={np.round(self.latest_position, 3)} | "
                    f"relative_goal={np.round(relative_goal, 3)} | "
                    f"normalized_goal={np.round(observation['goal'], 3)} | "
                    f"action={action_int} "
                    f"({self.action_name(action_int)})"
                )

        except Exception as exc:
            self.get_logger().error(f"PPO inference error: {exc}")

    @staticmethod
    def action_name(action):
        names = {
            0: "+X / forward",
            1: "-X / backward",
            2: "+Y / left",
            3: "-Y / right",
            4: "+Z / up",
            5: "-Z / down",
            6: "hover",
        }
        return names.get(int(action), "unknown")


def main(args=None):
    rclpy.init(args=args)

    try:
        node = PPO8InferenceNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    except Exception as exc:
        print(f"PPO8 inference node failed: {exc}")
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
