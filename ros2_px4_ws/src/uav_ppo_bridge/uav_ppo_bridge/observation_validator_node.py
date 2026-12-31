import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import numpy as np

from sensor_msgs.msg import Image
from px4_msgs.msg import VehicleOdometry


CAMERA_TOPIC = (
    "/world/default/model/x500_mono_cam_0/"
    "link/camera_link/sensor/camera/image"
)

ODOMETRY_TOPIC = "/fmu/out/vehicle_odometry"

TARGET_IMAGE_WIDTH = 128
TARGET_IMAGE_HEIGHT = 128

GOAL_POSITION_PPO = np.array(
    [5.0, 0.0, 2.0],
    dtype=np.float32,
)

GOAL_NORMALIZATION = 16.0


class ObservationValidatorNode(Node):

    def __init__(self):
        super().__init__("observation_validator_node")

        self.image_count = 0
        self.odom_count = 0

        self.latest_image = None
        self.latest_position_ppo = None
        self.latest_goal_vector = None

        odometry_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.image_subscription = self.create_subscription(
            Image,
            CAMERA_TOPIC,
            self.image_callback,
            10,
        )

        self.odom_subscription = self.create_subscription(
            VehicleOdometry,
            ODOMETRY_TOPIC,
            self.odometry_callback,
            odometry_qos,
        )

        self.status_timer = self.create_timer(
            2.0,
            self.status_callback,
        )

        self.get_logger().info(
            "PPO observation validator started."
        )

        self.get_logger().info(
            f"Test goal: {GOAL_POSITION_PPO}"
        )

    def image_callback(self, msg):
        self.image_count += 1

        if msg.encoding != "rgb8":
            self.get_logger().warn(
                f"Expected rgb8, received {msg.encoding}"
            )
            return

        image = np.frombuffer(
            msg.data,
            dtype=np.uint8,
        )

        expected_size = msg.height * msg.width * 3

        if image.size != expected_size:
            self.get_logger().warn(
                f"Invalid image size: {image.size}, "
                f"expected {expected_size}"
            )
            return

        image = image.reshape(
            (msg.height, msg.width, 3)
        )

        # Resize 1280x960 -> 128x128.
        #
        # This is intentionally simple for validation.
        # We will use the final preprocessing method
        # when connecting PPO8.
        y_indices = np.linspace(
            0,
            msg.height - 1,
            TARGET_IMAGE_HEIGHT,
        ).astype(np.int32)

        x_indices = np.linspace(
            0,
            msg.width - 1,
            TARGET_IMAGE_WIDTH,
        ).astype(np.int32)

        resized_image = image[
            y_indices[:, None],
            x_indices[None, :],
        ]

        self.latest_image = resized_image

    def odometry_callback(self, msg):

        self.odom_count += 1

        position_ned = np.array(
            msg.position,
            dtype=np.float32,
        )

        # PX4 pose_frame = 1:
        #
        # X = North
        # Y = East
        # Z = Down
        #
        # PPO/PyBullet convention:
        #
        # X = North/forward-aligned horizontal axis
        # Y = East/lateral horizontal axis
        # Z = Up
        #
        # Therefore only Z changes sign.
        position_ppo = np.array(
            [
                position_ned[0],
                position_ned[1],
                -position_ned[2],
            ],
            dtype=np.float32,
        )

        self.latest_position_ppo = position_ppo

        # Relative goal vector.
        goal_vector = (
            GOAL_POSITION_PPO
            - position_ppo
        )

        # Same normalization used by PPO8.
        normalized_goal = (
            goal_vector / GOAL_NORMALIZATION
        )

        normalized_goal = np.clip(
            normalized_goal,
            -1.0,
            1.0,
        ).astype(np.float32)

        self.latest_goal_vector = normalized_goal

    def status_callback(self):

        if self.latest_image is None:
            image_status = "waiting"
        else:
            image_status = (
                f"shape={self.latest_image.shape}, "
                f"dtype={self.latest_image.dtype}"
            )

        if self.latest_position_ppo is None:
            position_status = "waiting"
        else:
            position_status = (
                f"["
                f"{self.latest_position_ppo[0]:.3f}, "
                f"{self.latest_position_ppo[1]:.3f}, "
                f"{self.latest_position_ppo[2]:.3f}"
                f"]"
            )

        if self.latest_goal_vector is None:
            goal_status = "waiting"
        else:
            goal_status = (
                f"["
                f"{self.latest_goal_vector[0]:.4f}, "
                f"{self.latest_goal_vector[1]:.4f}, "
                f"{self.latest_goal_vector[2]:.4f}"
                f"]"
            )

        self.get_logger().info(
            f"Camera frames: {self.image_count} | "
            f"Odometry messages: {self.odom_count}"
        )

        self.get_logger().info(
            f"PPO image: {image_status}"
        )

        self.get_logger().info(
            f"PPO position: {position_status}"
        )

        self.get_logger().info(
            f"Normalized goal vector: {goal_status}"
        )

        if (
            self.latest_image is not None
            and self.latest_goal_vector is not None
        ):
            self.get_logger().info(
                "COMPLETE PPO8 OBSERVATION AVAILABLE"
            )


def main(args=None):
    rclpy.init(args=args)

    node = ObservationValidatorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
