#!/usr/bin/env python3

import time
from collections import Counter

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from px4_msgs.msg import VehicleOdometry

from stable_baselines3 import PPO


class PPO8ObservationDiagnostic(Node):

    MODEL_PATH = (
        "/mnt/d/UAV_VISION_PPO/models/PPO8/"
        "ppo_uav_rgb.zip"
    )

    CAMERA_TOPIC = (
        "/world/default/model/x500_mono_cam_0/"
        "link/camera_link/sensor/camera/image"
    )

    ODOM_TOPIC = "/fmu/out/vehicle_odometry"

    HORIZONTAL_GOAL_DISTANCE = 3.0
    GOAL_SCALE = 16.0

    TEST_DURATION = 20.0
    INFERENCE_INTERVAL = 0.20

    def __init__(self):

        super().__init__(
            "ppo8_observation_diagnostic_node"
        )

        # --------------------------------------------------------
        # Load PPO8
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
        # Sensor state
        # --------------------------------------------------------

        self.latest_image = None
        self.camera_ready = False

        self.position_project = None
        self.odometry_ready = False

        # --------------------------------------------------------
        # Test state
        # --------------------------------------------------------

        self.test_started = False
        self.test_start_time = None

        self.last_inference_time = 0.0

        self.inference_count = 0
        self.action_history = []

        self.initial_position = None
        self.final_position = None

        self.goal = None

        # --------------------------------------------------------
        # Subscribers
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

        # --------------------------------------------------------
        # Timer
        # --------------------------------------------------------

        self.timer = self.create_timer(
            0.05,
            self.main_loop,
        )

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            "PPO8 OBSERVATION DIAGNOSTIC"
        )

        self.get_logger().info(
            "NO PX4 COMMANDS WILL BE PUBLISHED."
        )

        self.get_logger().info(
            "The UAV will NOT be moved by this node."
        )

        self.get_logger().info(
            "=========================================="
        )

    # ============================================================
    # Camera
    # ============================================================

    def camera_callback(self, msg):

        try:

            if msg.encoding != "rgb8":

                self.get_logger().warning(
                    f"Unexpected camera encoding: "
                    f"{msg.encoding}"
                )

                return

            image = np.frombuffer(
                msg.data,
                dtype=np.uint8,
            )

            expected_size = (
                msg.height *
                msg.width *
                3
            )

            if image.size != expected_size:

                self.get_logger().warning(
                    "Camera image size mismatch."
                )

                return

            image = image.reshape(
                (
                    msg.height,
                    msg.width,
                    3,
                )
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

        # PX4 NED:
        # X = North
        # Y = East
        # Z = Down
        #
        # Project frame:
        # X = North
        # Y = East
        # Z = Up

        self.position_project = np.array(
            [
                msg.position[0],
                msg.position[1],
                -msg.position[2],
            ],
            dtype=np.float32,
        )

        self.odometry_ready = True

    # ============================================================
    # Resize image
    # ============================================================

    def resize_to_128(self, image):

        height, width, _ = image.shape

        y_indices = np.linspace(
            0,
            height - 1,
            128,
        ).astype(np.int32)

        x_indices = np.linspace(
            0,
            width - 1,
            128,
        ).astype(np.int32)

        return image[
            np.ix_(
                y_indices,
                x_indices,
            )
        ]

    # ============================================================
    # Start diagnostic
    # ============================================================

    def start_test(self):

        if not self.camera_ready:
            return

        if not self.odometry_ready:
            return

        if self.position_project is None:
            return

        self.initial_position = (
            self.position_project.copy()
        )

        # +3 m North.
        # Same East.
        # Same altitude.
        self.goal = np.array(
            [
                self.initial_position[0] + 3.0,
                self.initial_position[1],
                self.initial_position[2],
            ],
            dtype=np.float32,
        )

        self.test_started = True
        self.test_start_time = time.monotonic()

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            "DIAGNOSTIC TEST STARTED"
        )

        self.get_logger().info(
            f"Initial position: "
            f"["
            f"{self.initial_position[0]:.2f}, "
            f"{self.initial_position[1]:.2f}, "
            f"{self.initial_position[2]:.2f}"
            f"]"
        )

        self.get_logger().info(
            f"Diagnostic goal: "
            f"["
            f"{self.goal[0]:.2f}, "
            f"{self.goal[1]:.2f}, "
            f"{self.goal[2]:.2f}"
            f"]"
        )

        self.get_logger().info(
            "Expected initial relative goal: "
            "[+3.00, 0.00, 0.00]"
        )

        self.get_logger().info(
            "=========================================="
        )

    # ============================================================
    # PPO inference
    # ============================================================

    def run_inference(self):

        if not self.camera_ready:
            return

        if not self.odometry_ready:
            return

        if self.position_project is None:
            return

        if self.goal is None:
            return

        # --------------------------------------------------------
        # Prepare image
        # --------------------------------------------------------

        image_128 = self.resize_to_128(
            self.latest_image
        )

        # --------------------------------------------------------
        # Relative goal
        # --------------------------------------------------------

        relative_goal = (
            self.goal -
            self.position_project
        )

        normalized_goal = np.clip(
            relative_goal / self.GOAL_SCALE,
            -1.0,
            1.0,
        ).astype(np.float32)

        # --------------------------------------------------------
        # PPO8 observation
        # --------------------------------------------------------

        observation = {
            "image": image_128.astype(np.uint8),
            "goal": normalized_goal,
        }

        # --------------------------------------------------------
        # Inference
        # --------------------------------------------------------

        try:

            action, _ = self.model.predict(
                observation,
                deterministic=True,
            )

            action = int(
                np.asarray(action).item()
            )

        except Exception as e:

            self.get_logger().error(
                f"PPO inference error: {e}"
            )

            return

        self.action_history.append(action)
        self.inference_count += 1

        # --------------------------------------------------------
        # Action names
        # --------------------------------------------------------

        action_names = {
            0: "North+",
            1: "North-",
            2: "East+",
            3: "East-",
            4: "Up",
            5: "Down",
            6: "Hover",
        }

        self.get_logger().info(
            f"PPO #{self.inference_count} | "
            f"action={action} "
            f"({action_names.get(action, 'Unknown')}) | "
            f"pos=["
            f"{self.position_project[0]:.2f}, "
            f"{self.position_project[1]:.2f}, "
            f"{self.position_project[2]:.2f}"
            f"] | "
            f"goal_rel=["
            f"{relative_goal[0]:.2f}, "
            f"{relative_goal[1]:.2f}, "
            f"{relative_goal[2]:.2f}"
            f"] | "
            f"goal_norm=["
            f"{normalized_goal[0]:.3f}, "
            f"{normalized_goal[1]:.3f}, "
            f"{normalized_goal[2]:.3f}"
            f"]"
        )

    # ============================================================
    # Main loop
    # ============================================================

    def main_loop(self):

        if not self.test_started:

            self.start_test()

            return

        current_time = time.monotonic()

        # --------------------------------------------------------
        # 5 Hz PPO inference
        # --------------------------------------------------------

        if (
            current_time -
            self.last_inference_time
            >= self.INFERENCE_INTERVAL
        ):

            self.last_inference_time = current_time

            self.run_inference()

        # --------------------------------------------------------
        # End test
        # --------------------------------------------------------

        elapsed = (
            current_time -
            self.test_start_time
        )

        if elapsed >= self.TEST_DURATION:

            self.finish_test()

    # ============================================================
    # Finish
    # ============================================================

    def finish_test(self):

        if self.position_project is not None:

            self.final_position = (
                self.position_project.copy()
            )

        self.print_results()

        self.get_logger().info(
            "Diagnostic complete."
        )

        self.destroy_node()

        rclpy.shutdown()

    # ============================================================
    # Results
    # ============================================================

    def print_results(self):

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            "PHASE 10E — OBSERVATION DIAGNOSTIC"
        )

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            f"PPO inferences: "
            f"{self.inference_count}"
        )

        if self.initial_position is not None:

            self.get_logger().info(
                "Initial position: "
                f"["
                f"{self.initial_position[0]:.2f}, "
                f"{self.initial_position[1]:.2f}, "
                f"{self.initial_position[2]:.2f}"
                f"]"
            )

        if self.final_position is not None:

            self.get_logger().info(
                "Final position: "
                f"["
                f"{self.final_position[0]:.2f}, "
                f"{self.final_position[1]:.2f}, "
                f"{self.final_position[2]:.2f}"
                f"]"
            )

        if (
            self.initial_position is not None
            and self.final_position is not None
        ):

            displacement = (
                self.final_position -
                self.initial_position
            )

            self.get_logger().info(
                "Position change during diagnostic: "
                f"["
                f"North={displacement[0]:+.2f}, "
                f"East={displacement[1]:+.2f}, "
                f"Up={displacement[2]:+.2f}"
                f"]"
            )

        # --------------------------------------------------------
        # Action distribution
        # --------------------------------------------------------

        if self.action_history:

            counts = Counter(
                self.action_history
            )

            total = len(
                self.action_history
            )

            self.get_logger().info(
                f"Action counts: {dict(counts)}"
            )

            action_names = {
                0: "North+",
                1: "North-",
                2: "East+",
                3: "East-",
                4: "Up",
                5: "Down",
                6: "Hover",
            }

            self.get_logger().info(
                "Action percentages:"
            )

            for action in range(7):

                count = counts.get(
                    action,
                    0,
                )

                percentage = (
                    100.0 *
                    count /
                    total
                )

                self.get_logger().info(
                    f"  Action {action} "
                    f"({action_names[action]}): "
                    f"{count} "
                    f"({percentage:.1f}%)"
                )

        self.get_logger().info(
            "=========================================="
        )

        self.get_logger().info(
            "NO PX4 COMMANDS WERE SENT."
        )

        self.get_logger().info(
            "=========================================="
        )


def main(args=None):

    rclpy.init(args=args)

    node = PPO8ObservationDiagnostic()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        node.get_logger().info(
            "Diagnostic interrupted."

        )

    finally:

        if rclpy.ok():

            rclpy.shutdown()


if __name__ == "__main__":
    main()
