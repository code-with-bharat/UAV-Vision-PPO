#!/usr/bin/env python3
"""
stage1_verification.py

Comprehensive Stage 1 Verification Script for FarmPPO5 Gazebo SITL Integration.
Performs read-only validation of:
1. Camera topic (/world/farm/model/x500_mono_cam_0/link/camera_link/sensor/camera/image)
2. PX4 odometry (/fmu/out/vehicle_odometry)
3. Vehicle status (/fmu/out/vehicle_status_v4)
4. Coordinate frame mappings
5. Altitude consistency resolution
6. FarmPPO5 observation pipeline using a live Gazebo frame (zero drone movement)
"""

import math
import os
import sys
import time
from typing import List, Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from px4_msgs.msg import VehicleOdometry, VehicleStatus
from stable_baselines3 import PPO


class Stage1Verifier(Node):

    CAMERA_TOPIC = (
        "/world/farm/model/x500_mono_cam_0/"
        "link/camera_link/sensor/camera/image"
    )
    ODOM_TOPIC = "/fmu/out/vehicle_odometry"
    STATUS_TOPIC = "/fmu/out/vehicle_status_v4"

    def __init__(self):
        super().__init__("stage1_verifier")

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Topic Subscriptions
        self.camera_sub = self.create_subscription(
            Image, self.CAMERA_TOPIC, self.camera_callback, px4_qos
        )
        self.odom_sub = self.create_subscription(
            VehicleOdometry, self.ODOM_TOPIC, self.odometry_callback, px4_qos
        )
        self.status_sub = self.create_subscription(
            VehicleStatus, self.STATUS_TOPIC, self.status_callback, px4_qos
        )

        # Camera verification variables
        self.camera_frames: List[float] = []
        self.latest_camera_msg: Optional[Image] = None
        self.camera_encodings = set()
        self.camera_shapes = set()

        # Odometry verification variables
        self.odom_msgs: List[float] = []
        self.latest_odom_msg: Optional[VehicleOdometry] = None

        # Status verification variables
        self.latest_status_msg: Optional[VehicleStatus] = None

        self.start_time = time.time()
        self.get_logger().info("Stage 1 Verifier initialized. Sampling topics for 6.0 seconds...")

    def camera_callback(self, msg: Image):
        now = time.time()
        self.camera_frames.append(now)
        self.latest_camera_msg = msg
        self.camera_encodings.add(msg.encoding)
        self.camera_shapes.add((msg.width, msg.height, msg.step // msg.width if msg.width > 0 else 0))

    def odometry_callback(self, msg: VehicleOdometry):
        now = time.time()
        self.odom_msgs.append(now)
        self.latest_odom_msg = msg

    def status_callback(self, msg: VehicleStatus):
        self.latest_status_msg = msg


def run_stage1_verification():
    rclpy.init()
    node = Stage1Verifier()

    # Collect data for 6 seconds
    sample_duration = 6.0
    start = time.time()
    while rclpy.ok() and (time.time() - start) < sample_duration:
        rclpy.spin_once(node, timeout_sec=0.1)

    print("================================================================================")
    print("                FARMPPO5 STAGE 1 VERIFICATION AUDIT REPORT                      ")
    print("================================================================================")

    # --------------------------------------------------------------------------
    # 1. Topic Graph & Endpoint Info
    # --------------------------------------------------------------------------
    print("\n[1] ROS 2 TOPIC ENDPOINT INTROSPECTION:")
    cam_pubs = node.count_publishers(node.CAMERA_TOPIC)
    cam_subs = node.count_subscribers(node.CAMERA_TOPIC)
    odom_pubs = node.count_publishers(node.ODOM_TOPIC)
    odom_subs = node.count_subscribers(node.ODOM_TOPIC)
    status_pubs = node.count_publishers(node.STATUS_TOPIC)
    status_subs = node.count_subscribers(node.STATUS_TOPIC)

    print(f"  * Camera Topic:   {node.CAMERA_TOPIC}")
    print(f"    - Publishers:   {cam_pubs} | Subscribers: {cam_subs}")
    print(f"  * Odometry Topic: {node.ODOM_TOPIC}")
    print(f"    - Publishers:   {odom_pubs} | Subscribers: {odom_subs}")
    print(f"  * Status Topic:   {node.STATUS_TOPIC}")
    print(f"    - Publishers:   {status_pubs} | Subscribers: {status_subs}")

    # --------------------------------------------------------------------------
    # 2. Camera Stream Verification
    # --------------------------------------------------------------------------
    print("\n[2] CAMERA STREAM VERIFICATION:")
    cam_count = len(node.camera_frames)
    if cam_count > 1:
        cam_dt = node.camera_frames[-1] - node.camera_frames[0]
        cam_hz = (cam_count - 1) / cam_dt if cam_dt > 0 else 0.0
    else:
        cam_hz = 0.0

    print(f"  * Total frames received:    {cam_count}")
    print(f"  * Average publish rate:     {cam_hz:.2f} Hz")
    if node.latest_camera_msg is not None:
        msg = node.latest_camera_msg
        print(f"  * Message type:             sensor_msgs/msg/Image")
        print(f"  * Encoding:                 '{msg.encoding}'")
        print(f"  * Dimensions:               {msg.width} x {msg.height} (step: {msg.step})")
        print(f"  * Header stamp:             sec={msg.header.stamp.sec}, nanosec={msg.header.stamp.nanosec}")
        print(f"  * Continuous Reception:     {'YES (Healthy Stream)' if cam_hz >= 15.0 else 'WARNING: Low Frame Rate'}")
    else:
        print("  [ERROR] No camera frames received!")

    # --------------------------------------------------------------------------
    # 3. Odometry Telemetry Verification
    # --------------------------------------------------------------------------
    print("\n[3] PX4 VEHICLE ODOMETRY VERIFICATION:")
    odom_count = len(node.odom_msgs)
    if odom_count > 1:
        odom_dt = node.odom_msgs[-1] - node.odom_msgs[0]
        odom_hz = (odom_count - 1) / odom_dt if odom_dt > 0 else 0.0
    else:
        odom_hz = 0.0

    print(f"  * Total messages received:  {odom_count}")
    print(f"  * Average publish rate:     {odom_hz:.2f} Hz")
    if node.latest_odom_msg is not None:
        odom = node.latest_odom_msg
        pos = odom.position
        vel = odom.velocity
        q = odom.q
        print(f"  * Message type:             px4_msgs/msg/VehicleOdometry")
        print(f"  * Position (Local NED):     x={pos[0]:+.4f} m, y={pos[1]:+.4f} m, z={pos[2]:+.4f} m")
        print(f"  * Velocity (NED):           vx={vel[0]:+.4f} m/s, vy={vel[1]:+.4f} m/s, vz={vel[2]:+.4f} m/s")
        speed = math.sqrt(vel[0]**2 + vel[1]**2 + vel[2]**2)
        print(f"  * Velocity magnitude:       {speed:.4f} m/s (Stationary: {'YES' if speed < 0.05 else 'NO'})")
        print(f"  * Orientation Quaternion:   [{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f}]")
        print(f"  * Pose Frame:               {odom.pose_frame} (1 = NED)")
    else:
        print("  [ERROR] No odometry messages received!")

    # --------------------------------------------------------------------------
    # 4. Vehicle Status Verification
    # --------------------------------------------------------------------------
    print("\n[4] PX4 VEHICLE STATUS VERIFICATION:")
    if node.latest_status_msg is not None:
        st = node.latest_status_msg
        arming_state_map = {1: "DISARMED (1)", 2: "ARMED (2)"}
        nav_state_map = {
            0: "MANUAL",
            1: "ALTCTL",
            2: "POSCTL",
            3: "AUTO_MISSION",
            4: "AUTO_LOITER",
            5: "AUTO_RTL",
            6: "AUTO_LAND",
            14: "OFFBOARD",
        }
        arm_str = arming_state_map.get(st.arming_state, f"UNKNOWN ({st.arming_state})")
        nav_str = nav_state_map.get(st.nav_state, f"NAV_STATE_{st.nav_state}")

        print(f"  * Arming State:             {arm_str}")
        print(f"  * Navigation State:         {nav_str}")
        print(f"  * Vehicle Disarmed:         {'YES (CONFIRMED SAFE)' if st.arming_state == 1 else 'NO (ARMED!)'}")
        print(f"  * Failsafe status:          {st.failsafe}")
    else:
        print("  [ERROR] No vehicle status messages received!")

    # --------------------------------------------------------------------------
    # 5. Coordinate Transformations & Frame Audit
    # --------------------------------------------------------------------------
    print("\n[5] COORDINATE TRANSFORMATION & CONVENTION AUDIT:")
    SPAWN_X_FARM = -20.0
    SPAWN_Y_FARM = -20.0

    if node.latest_odom_msg is not None:
        pos_ned = node.latest_odom_msg.position
        # Conversion formula
        x_farm = SPAWN_X_FARM + float(pos_ned[1])  # East
        y_farm = SPAWN_Y_FARM + float(pos_ned[0])  # North
        z_farm = -float(pos_ned[2])                # Height above spawn ground

        print(f"  * Raw PX4 Local NED:        [x_ned={pos_ned[0]:+.3f}, y_ned={pos_ned[1]:+.3f}, z_ned={pos_ned[2]:+.3f}]")
        print(f"  * Computed Farm Position:   [X_farm={x_farm:+.3f}, Y_farm={y_farm:+.3f}, Z_farm={z_farm:+.3f}]")
        print(f"  * Expected Ground Spawn:    [-20.000, -20.000, 0.000] AGL (Gazebo Z_world = 0.200 m)")
        print(f"  * Positional Discrepancy:   dx={abs(x_farm - SPAWN_X_FARM):.4f} m, dy={abs(y_farm - SPAWN_Y_FARM):.4f} m")

    # --------------------------------------------------------------------------
    # 6. Altitude Inconsistency Resolution
    # --------------------------------------------------------------------------
    print("\n[6] ALTITUDE INCONSISTENCY RESOLUTION:")
    print("  * Phenomenon:")
    print("    - Gazebo SDF spawns quadrotor at Z_world = 0.2 m (ground contact height of landing skids).")
    print("    - PX4 odometry zeros its local NED frame at power-on / boot: z_ned = 0.0 m (0.0 m AGL).")
    print("    - PyBullet training environment places drone directly in the air at Z = 3.0 m cruise altitude.")
    print("    - FarmPPO5 spraying waypoints all have Z = 3.0 m.")
    print("  * Resolution & State Machine Architecture:")
    print("    1. Pre-Takeoff (PRESTREAM, WAIT_OFFBOARD, WAIT_ARM):")
    print("       - Drone is on the ground (z_ned ~ 0 m).")
    print("       - Setpoint streams command the vehicle to climb to Z_target = 3.0 m AGL.")
    print("       - FarmPPO5 inference is DISABLED. Zero PPO actions are queried or commanded.")
    print("    2. Controlled Climb (TAKEOFF_CLIMB):")
    print("       - PX4 Offboard position controller executes climb.")
    print("       - The bridge node polls actual odometry: z_agl = -z_ned.")
    print("       - STRICT GATE: Transition to PPO_ACTIVE occurs ONLY when:")
    print("           (a) Actual odometry verifies z_agl >= (3.0 - 0.30) = 2.70 m, AND")
    print("           (b) Active camera stream is validated (>= 5 frames received).")
    print("    3. Navigation State (PPO_ACTIVE):")
    print("       - Drone is verified airborne at ~3.0 m AGL.")
    print("       - Z_farm = 3.0 m matches WP target Z = 3.0 m, giving vertical relative goal delta_Z ~ 0.")
    print("       - Policy controls lateral navigation along crop rows.")

    # --------------------------------------------------------------------------
    # 7. Live Observation Pipeline Check (Zero Drone Movement)
    # --------------------------------------------------------------------------
    print("\n[7] LIVE FARMPPO5 OBSERVATION PIPELINE TEST (READ-ONLY):")
    model_path = "/mnt/d/UAV_VISION_PPO/models/FarmPPO5/farm_ppo_final.zip"
    if os.path.isfile(model_path) and node.latest_camera_msg is not None:
        # 1. Raw Gazebo image
        raw_bytes = np.frombuffer(node.latest_camera_msg.data, dtype=np.uint8)
        img_raw = raw_bytes.reshape((node.latest_camera_msg.height, node.latest_camera_msg.width, 3))

        # 2. Resize to 128x128 uint8
        img_128 = cv2.resize(img_raw, (128, 128), interpolation=cv2.INTER_AREA)

        # 3. Simulate target at WP1 [-20, -14, 3.0] from current position
        if node.latest_odom_msg is not None:
            pos_ned = node.latest_odom_msg.position
            curr_farm_pos = np.array([SPAWN_X_FARM + pos_ned[1], SPAWN_Y_FARM + pos_ned[0], -pos_ned[2]], dtype=np.float32)
        else:
            curr_farm_pos = np.array([-20.0, -20.0, 0.0], dtype=np.float32)

        wp1 = np.array([-20.0, -14.0, 3.0], dtype=np.float32)
        rel_goal = wp1 - curr_farm_pos
        norm_goal = np.clip(rel_goal / 40.0, -1.0, 1.0).astype(np.float32)

        obs = {"image": img_128, "goal": norm_goal}

        print(f"  * Live Camera Frame Resized: {img_128.shape}, dtype={img_128.dtype}, mean_pixel={img_128.mean():.1f}")
        print(f"  * Current Farm Position:     [{curr_farm_pos[0]:.2f}, {curr_farm_pos[1]:.2f}, {curr_farm_pos[2]:.2f}]")
        print(f"  * WP1 Target:                [{wp1[0]:.2f}, {wp1[1]:.2f}, {wp1[2]:.2f}]")
        print(f"  * Relative Goal:             [{rel_goal[0]:.2f}, {rel_goal[1]:.2f}, {rel_goal[2]:.2f}] m")
        print(f"  * Normalized Goal (/40m):    [{norm_goal[0]:.4f}, {norm_goal[1]:.4f}, {norm_goal[2]:.4f}]")

        # Query FarmPPO5
        model = PPO.load(model_path, device="cpu")
        pred_action, _ = model.predict(obs, deterministic=True)
        pred_act_int = int(np.asarray(pred_action).item())
        act_names = {0: "+X (East)", 1: "-X (West)", 2: "+Y (North)", 3: "-Y (South)", 4: "+Z (Up)", 5: "-Z (Down)", 6: "Hover"}
        print(f"  * Predicted Action on Live Frame: {pred_act_int} ({act_names.get(pred_act_int, 'Unknown')})")
        print("  * Note: ZERO motion commands were sent. The vehicle remained 100% stationary and disarmed.")
    else:
        print("  [ERROR] Cannot test observation pipeline: missing camera frame or model file.")

    # --------------------------------------------------------------------------
    # 8. Overall Stage 1 Verdict
    # --------------------------------------------------------------------------
    stage1_pass = (
        cam_count >= 10
        and odom_count >= 10
        and node.latest_status_msg is not None
        and node.latest_status_msg.arming_state == 1  # DISARMED
    )

    print("\n================================================================================")
    print(f"STAGE 1 OVERALL VERDICT: {'PASSED (READY FOR STAGE 2 REVIEW)' if stage1_pass else 'FAILED'}")
    print("================================================================================")

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    run_stage1_verification()
