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


class SensorTestNode(Node):

    def __init__(self):
        super().__init__("sensor_test_node")

        self.image_count = 0
        self.odom_count = 0

        self.latest_position = None

        # PX4 publishes VehicleOdometry using Best Effort QoS.
        # The subscriber must use a compatible reliability policy.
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

        self.get_logger().info("Sensor test node started.")
        self.get_logger().info(
            f"Camera topic: {CAMERA_TOPIC}"
        )
        self.get_logger().info(
            f"Odometry topic: {ODOMETRY_TOPIC}"
        )

    def image_callback(self, msg):
        self.image_count += 1

        if msg.encoding != "rgb8":
            self.get_logger().warn(
                f"Unexpected image encoding: {msg.encoding}"
            )
            return

        image = np.frombuffer(
            msg.data,
            dtype=np.uint8,
        )

        expected_size = msg.height * msg.width * 3

        if image.size != expected_size:
            self.get_logger().warn(
                f"Unexpected image size: {image.size}, "
                f"expected {expected_size}"
            )
            return

        image = image.reshape(
            (msg.height, msg.width, 3)
        )

        # PPO8 expects 128x128 RGB uint8.
        # Actual resizing will be added later.
        if self.image_count == 1:
            self.get_logger().info(
                f"Camera received: "
                f"{msg.width}x{msg.height}, "
                f"encoding={msg.encoding}, "
                f"dtype={image.dtype}"
            )

    def odometry_callback(self, msg):
        self.odom_count += 1

        self.latest_position = np.array(
            msg.position,
            dtype=np.float32,
        )

    def status_callback(self):
        position_text = "waiting"

        if self.latest_position is not None:
            position_text = (
                f"[{self.latest_position[0]:.3f}, "
                f"{self.latest_position[1]:.3f}, "
                f"{self.latest_position[2]:.3f}]"
            )

        self.get_logger().info(
            f"Camera frames: {self.image_count} | "
            f"Odometry messages: {self.odom_count} | "
            f"Position: {position_text}"
        )


def main(args=None):
    rclpy.init(args=args)

    node = SensorTestNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
