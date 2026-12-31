import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from px4_msgs.msg import VehicleOdometry

from stable_baselines3 import PPO


MODEL_PATH = "/mnt/d/UAV_VISION_PPO/models/PPO8/ppo_uav_rgb.zip"

IMAGE_TOPIC = (
    "/world/default/model/x500_mono_cam_0/"
    "link/camera_link/sensor/camera/image"
)

ODOMETRY_TOPIC = "/fmu/out/vehicle_odometry"

# Temporary test goal.
# We will later replace this with the actual experiment goal.
TEST_GOAL = np.array([5.0, 0.0, 2.0], dtype=np.float32)

GOAL_NORMALIZATION = 16.0


class LivePPO8Inference(Node):

    def __init__(self):
        super().__init__("live_ppo8_inference")

        self.get_logger().info("Loading PPO8 model...")

        self.model = PPO.load(MODEL_PATH)

        self.get_logger().info("PPO8 model loaded successfully.")

        self.latest_image = None
        self.latest_position = None

        self.camera_frames = 0
        self.odom_messages = 0
        self.predictions = 0

        # PX4 VehicleOdometry uses BEST_EFFORT QoS.
        odometry_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.image_subscription = self.create_subscription(
            Image,
            IMAGE_TOPIC,
            self.image_callback,
            10,
        )

        self.odom_subscription = self.create_subscription(
            VehicleOdometry,
            ODOMETRY_TOPIC,
            self.odometry_callback,
            odometry_qos,
        )

        # Run inference at approximately 10 Hz.
        self.timer = self.create_timer(
            0.1,
            self.inference_callback,
        )

        self.get_logger().info("Waiting for camera and odometry...")

    def image_callback(self, msg):

        if msg.encoding != "rgb8":
            self.get_logger().warning(
                f"Unexpected image encoding: {msg.encoding}"
            )
            return

        width = msg.width
        height = msg.height

        image = np.frombuffer(
            msg.data,
            dtype=np.uint8,
        )

        expected_size = height * width * 3

        if image.size < expected_size:
            self.get_logger().warning(
                "Received image data is smaller than expected."
            )
            return

        image = image[:expected_size]

        image = image.reshape(
            (height, width, 3)
        )

        # Resize 1280x960 -> 128x128.
        #
        # This is intentionally kept simple for the first
        # integration test. We will validate the preprocessing
        # against the training pipeline before flight control.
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

        resized = image[
            y_indices[:, None],
            x_indices[None, :],
        ]

        self.latest_image = resized.astype(
            np.uint8,
            copy=False,
        )

        self.camera_frames += 1

    def odometry_callback(self, msg):

        # PX4 pose_frame = NED:
        #
        # X = North
        # Y = East
        # Z = Down
        #
        # Our PPO convention:
        #
        # X = North
        # Y = East
        # Z = Up
        #
        # Therefore:
        #
        # PPO position = [NED_X, NED_Y, -NED_Z]

        ned_position = np.array(
            [
                msg.position[0],
                msg.position[1],
                msg.position[2],
            ],
            dtype=np.float32,
        )

        self.latest_position = np.array(
            [
                ned_position[0],
                ned_position[1],
                -ned_position[2],
            ],
            dtype=np.float32,
        )

        self.odom_messages += 1

    def inference_callback(self):

        if self.latest_image is None:
            return

        if self.latest_position is None:
            return

        # Calculate relative goal vector.
        relative_goal = (
            TEST_GOAL - self.latest_position
        )

        # Match PPO8 environment preprocessing.
        normalized_goal = (
            relative_goal / GOAL_NORMALIZATION
        )

        normalized_goal = np.clip(
            normalized_goal,
            -1.0,
            1.0,
        ).astype(np.float32)

        observation = {
            "image": self.latest_image,
            "goal": normalized_goal,
        }

        action, _ = self.model.predict(
            observation,
            deterministic=True,
        )

        action = int(np.asarray(action).item())

        self.predictions += 1

        action_names = {
            0: "+X / Forward",
            1: "-X / Backward",
            2: "+Y / Left",
            3: "-Y / Right",
            4: "+Z / Up",
            5: "-Z / Down",
            6: "Hover",
        }

        if self.predictions % 10 == 0:

            self.get_logger().info(
                f"PPO8 prediction #{self.predictions} | "
                f"Position={np.round(self.latest_position, 3)} | "
                f"Goal={np.round(normalized_goal, 3)} | "
                f"Action={action} "
                f"({action_names[action]}) | "
                f"Camera={self.camera_frames} | "
                f"Odom={self.odom_messages}"
            )


def main(args=None):

    rclpy.init(args=args)

    node = LivePPO8Inference()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
