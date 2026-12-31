#!/usr/bin/env python3
import os
from datetime import datetime
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

CAMERA_TOPIC = "/world/default/model/x500_mono_cam_0/link/camera_link/sensor/camera/image"
OUTPUT_DIR = os.path.expanduser("~/ppo8_camera_diagnostic")

class CameraPreprocessingTest(Node):
    def __init__(self):
        super().__init__("camera_preprocessing_test")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self.saved = False
        self.subscription = self.create_subscription(
            Image, CAMERA_TOPIC, self.image_callback, 10
        )
        self.get_logger().info("Waiting for Gazebo camera image...")
        self.get_logger().info(f"Output directory: {OUTPUT_DIR}")

    def image_callback(self, msg):
        if self.saved:
            return

        if msg.encoding.lower() != "rgb8":
            self.get_logger().error(f"Expected rgb8, received: {msg.encoding}")
            return

        image = np.frombuffer(msg.data, dtype=np.uint8)
        expected = msg.height * msg.width * 3
        if image.size != expected:
            self.get_logger().error(
                f"Unexpected data size: {image.size}; expected {expected}"
            )
            return

        image = image.reshape((msg.height, msg.width, 3))

        # EXACTLY the current PPO8 bridge preprocessing:
        # 1280x960 RGB -> 128x128 RGB, nearest-neighbor.
        y = np.linspace(0, msg.height - 1, 128).astype(np.int32)
        x = np.linspace(0, msg.width - 1, 128).astype(np.int32)
        resized = image[y[:, None], x[None, :]]

        print("\n" + "=" * 60)
        print("PPO8 CAMERA PREPROCESSING DIAGNOSTIC")
        print("=" * 60)
        print(f"Original shape : {image.shape}")
        print(f"Processed shape: {resized.shape}")
        print(f"Processed dtype: {resized.dtype}")
        print(f"Min pixel      : {resized.min()}")
        print(f"Max pixel      : {resized.max()}")
        print(f"Mean pixel     : {resized.mean():.2f}")
        print(f"Std pixel      : {resized.std():.2f}")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        npy_path = os.path.join(OUTPUT_DIR, f"ppo8_input_{stamp}.npy")
        np.save(npy_path, resized)

        try:
            import cv2
            png_path = os.path.join(OUTPUT_DIR, f"ppo8_input_{stamp}.png")
            cv2.imwrite(png_path, cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
            print(f"PNG saved       : {png_path}")
        except ImportError:
            print("OpenCV unavailable; PNG not saved.")

        print(f"NPY saved       : {npy_path}")
        print("Diagnostic capture complete.")
        print("=" * 60)

        self.saved = True
        rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    node = CameraPreprocessingTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == "__main__":
    main()
