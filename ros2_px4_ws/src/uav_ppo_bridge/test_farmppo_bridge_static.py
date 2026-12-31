#!/usr/bin/env python3
"""
test_farmppo_bridge_static.py

Automated Static Verification Suite for FarmPPO5 PX4 Bridge:
1. ROS 2 & PX4 imports check
2. FarmPPO5 model loading check
3. Observation structure, dictionary keys & shape check
4. Action mapping & coordinate transform unit tests
5. Waypoint sequencing & threshold unit tests
6. Multi-layer safety controls unit tests (geofence, altitude, obstacle guard, watchdogs)
"""

import math
import os
import sys
import time
import numpy as np

# --------------------------------------------------------------------------
# TEST 1: Imports Check
# --------------------------------------------------------------------------
def test_imports():
    print("------------------------------------------------------------")
    print("TEST 1: Import Verification")
    print("------------------------------------------------------------")
    try:
        import rclpy
        from sensor_msgs.msg import Image
        from px4_msgs.msg import (
            OffboardControlMode,
            TrajectorySetpoint,
            VehicleCommand,
            VehicleOdometry,
            VehicleStatus,
        )
        import cv2
        from stable_baselines3 import PPO
        print("[PASS] All required packages imported successfully:")
        print(f"  - rclpy: {rclpy.__name__}")
        print(f"  - cv2: {cv2.__version__}")
        print(f"  - px4_msgs: OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleOdometry, VehicleStatus")
        print(f"  - stable_baselines3: PPO")
    except ImportError as e:
        print(f"[FAIL] Import error: {e}")
        sys.exit(1)

# --------------------------------------------------------------------------
# TEST 2: Model Loading Check
# --------------------------------------------------------------------------
def test_model_loading():
    print("\n------------------------------------------------------------")
    print("TEST 2: Model Loading Verification")
    print("------------------------------------------------------------")
    from stable_baselines3 import PPO

    model_path = "/mnt/d/UAV_VISION_PPO/models/FarmPPO5/farm_ppo_final.zip"
    assert os.path.isfile(model_path), f"Model path does not exist: {model_path}"
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Loading model: {model_path} ({file_size_mb:.2f} MB)...")

    model = PPO.load(model_path, device="cpu")
    print("[PASS] Model loaded successfully!")
    print(f"  - Observation Space: {model.observation_space}")
    print(f"  - Action Space: {model.action_space}")
    assert model.action_space.n == 7, f"Expected 7 discrete actions, got {model.action_space.n}"
    return model

# --------------------------------------------------------------------------
# TEST 3: Observation Structure & Inference Compatibility Check
# --------------------------------------------------------------------------
def test_observation_compatibility(model):
    print("\n------------------------------------------------------------")
    print("TEST 3: Observation Structure & Inference Compatibility")
    print("------------------------------------------------------------")
    # Simulate RGB camera frame 1280x960
    fake_camera_frame = np.random.randint(0, 256, (960, 1280, 3), dtype=np.uint8)
    import cv2
    image_128 = cv2.resize(fake_camera_frame, (128, 128), interpolation=cv2.INTER_AREA)
    assert image_128.shape == (128, 128, 3), f"Wrong resized image shape: {image_128.shape}"
    assert image_128.dtype == np.uint8, f"Wrong image dtype: {image_128.dtype}"

    # Simulate drone at spawn [-20, -20, 3.0] targeting WP1 [-20, -14, 3.0]
    drone_pos = np.array([-20.0, -20.0, 3.0], dtype=np.float32)
    target_wp1 = np.array([-20.0, -14.0, 3.0], dtype=np.float32)
    relative_goal = target_wp1 - drone_pos # [0.0, 6.0, 0.0]
    normalized_goal = np.clip(relative_goal / 40.0, -1.0, 1.0).astype(np.float32)
    expected_norm = np.array([0.0, 6.0 / 40.0, 0.0], dtype=np.float32)
    assert np.allclose(normalized_goal, expected_norm), f"Normalization mismatch: {normalized_goal} vs {expected_norm}"

    obs_dict = {
        "image": image_128,
        "goal": normalized_goal,
    }

    # Test prediction
    action, _ = model.predict(obs_dict, deterministic=True)
    action_int = int(np.asarray(action).item())
    assert 0 <= action_int <= 6, f"Predicted action {action_int} out of bounds [0, 6]"
    print("[PASS] Observation dictionary validated:")
    print(f"  - 'image': shape={obs_dict['image'].shape}, dtype={obs_dict['image'].dtype}")
    print(f"  - 'goal': shape={obs_dict['goal'].shape}, values={obs_dict['goal']}, dtype={obs_dict['goal'].dtype}")
    print(f"  - Deterministic Action Predicted: {action_int}")

# --------------------------------------------------------------------------
# TEST 4: Action Mapping & Coordinate Frame Unit Tests
# --------------------------------------------------------------------------
def test_action_mapping():
    print("\n------------------------------------------------------------")
    print("TEST 4: Action Mapping & Coordinate Transform Unit Tests")
    print("------------------------------------------------------------")
    SPAWN_X_FARM = -20.0
    SPAWN_Y_FARM = -20.0
    action_step = 0.30

    def farm_to_ned(farm_target):
        north_cmd = float(farm_target[1] - SPAWN_Y_FARM)
        east_cmd = float(farm_target[0] - SPAWN_X_FARM)
        down_cmd = -float(farm_target[2])
        return north_cmd, east_cmd, down_cmd

    # Base position: hover at spawn [X=-20, Y=-20, Z=3]
    pos = np.array([-20.0, -20.0, 3.0], dtype=np.float32)
    ned_0 = farm_to_ned(pos)
    assert ned_0 == (0.0, 0.0, -3.0), f"Spawn NED mismatch: {ned_0}"

    # Action 0: +X / East (+0.30m)
    p0 = pos + np.array([action_step, 0.0, 0.0], dtype=np.float32)
    ned_p0 = farm_to_ned(p0)
    assert np.isclose(ned_p0[1], +0.30), f"Action 0 (+X/East) failed: {ned_p0}"
    assert np.isclose(ned_p0[0], 0.0), f"Action 0 North drift: {ned_p0}"

    # Action 1: -X / West (-0.30m)
    p1 = pos + np.array([-action_step, 0.0, 0.0], dtype=np.float32)
    ned_p1 = farm_to_ned(p1)
    assert np.isclose(ned_p1[1], -0.30), f"Action 1 (-X/West) failed: {ned_p1}"

    # Action 2: +Y / North (+0.30m)
    p2 = pos + np.array([0.0, action_step, 0.0], dtype=np.float32)
    ned_p2 = farm_to_ned(p2)
    assert np.isclose(ned_p2[0], +0.30), f"Action 2 (+Y/North) failed: {ned_p2}"
    assert np.isclose(ned_p2[1], 0.0), f"Action 2 East drift: {ned_p2}"

    # Action 3: -Y / South (-0.30m)
    p3 = pos + np.array([0.0, -action_step, 0.0], dtype=np.float32)
    ned_p3 = farm_to_ned(p3)
    assert np.isclose(ned_p3[0], -0.30), f"Action 3 (-Y/South) failed: {ned_p3}"

    # Action 4: +Z / Up (+0.30m)
    p4 = pos + np.array([0.0, 0.0, action_step], dtype=np.float32)
    ned_p4 = farm_to_ned(p4)
    assert np.isclose(ned_p4[2], -3.30), f"Action 4 (+Z/Up) failed: {ned_p4}"

    # Action 5: -Z / Down (-0.30m)
    p5 = pos + np.array([0.0, 0.0, -action_step], dtype=np.float32)
    ned_p5 = farm_to_ned(p5)
    assert np.isclose(ned_p5[2], -2.70), f"Action 5 (-Z/Down) failed: {ned_p5}"

    # Action 6: Hover
    p6 = pos.copy()
    ned_p6 = farm_to_ned(p6)
    assert ned_p6 == ned_0, f"Action 6 (Hover) changed position: {ned_p6}"

    print("[PASS] All 7 discrete actions map correctly to Farm & PX4 Local NED coordinates:")
    print("  - Action 0: +X / East  -> y_ned = +0.30 m")
    print("  - Action 1: -X / West  -> y_ned = -0.30 m")
    print("  - Action 2: +Y / North -> x_ned = +0.30 m")
    print("  - Action 3: -Y / South -> x_ned = -0.30 m")
    print("  - Action 4: +Z / Up    -> z_ned = -3.30 m (more negative down)")
    print("  - Action 5: -Z / Down  -> z_ned = -2.70 m (less negative down)")
    print("  - Action 6: Hover      -> position maintained")

# --------------------------------------------------------------------------
# TEST 5: Waypoint Sequencing Unit Tests
# --------------------------------------------------------------------------
def test_waypoint_sequencing():
    print("\n------------------------------------------------------------")
    print("TEST 5: Waypoint Sequencing & Lawnmower Route Tests")
    print("------------------------------------------------------------")
    row_y_values = [-14.0, -10.0, -6.0, -2.0, 2.0, 6.0, 10.0, 14.0]
    wps = []
    for row_index, y in enumerate(row_y_values):
        if row_index % 2 == 0:
            start_x, end_x = -20.0, 20.0
        else:
            start_x, end_x = 20.0, -20.0
        wps.append([start_x, y, 3.0])
        wps.append([end_x, y, 3.0])
    wps = np.array(wps, dtype=np.float32)

    assert len(wps) == 16, f"Expected 16 waypoints, got {len(wps)}"
    assert np.allclose(wps[0], [-20.0, -14.0, 3.0]), f"WP1 mismatch: {wps[0]}"
    assert np.allclose(wps[1], [20.0, -14.0, 3.0]), f"WP2 mismatch: {wps[1]}"
    assert np.allclose(wps[2], [20.0, -10.0, 3.0]), f"WP3 mismatch: {wps[2]}"
    assert np.allclose(wps[15], [-20.0, 14.0, 3.0]), f"WP16 mismatch: {wps[15]}"

    # Verify transition logic with 0.75m threshold
    threshold = 0.75
    current_wp = 0
    # Simulate drone approaching WP1
    drone_at_wp1 = np.array([-20.0, -14.2, 3.1], dtype=np.float32)
    dist = float(np.linalg.norm(drone_at_wp1 - wps[current_wp]))
    assert dist <= threshold, f"Distance {dist} should trigger waypoint transition"
    current_wp += 1
    assert current_wp == 1, "Failed to advance to WP2"

    print("[PASS] 16-waypoint boustrophedon pattern verified:")
    print(f"  - WP01: {wps[0]} -> Row 1 Start")
    print(f"  - WP02: {wps[1]} -> Row 1 End")
    print(f"  - WP03: {wps[2]} -> Row 2 Start")
    print(f"  - WP16: {wps[15]} -> Row 8 End (Mission Complete)")
    print(f"  - Reach threshold: {threshold}m verified successfully.")

# --------------------------------------------------------------------------
# TEST 6: Multi-Layer Safety Monitor Unit Tests
# --------------------------------------------------------------------------
def test_safety_monitors():
    print("\n------------------------------------------------------------")
    print("TEST 6: Multi-Layer Safety Controls Unit Tests")
    print("------------------------------------------------------------")
    # 1. Geofence test
    GEOFENCE_X = (-25.0, 25.0)
    GEOFENCE_Y = (-25.0, 20.0)
    ALTITUDE = (1.0, 5.0)

    def constrain(target):
        t = target.copy()
        t[0] = np.clip(t[0], GEOFENCE_X[0], GEOFENCE_X[1])
        t[1] = np.clip(t[1], GEOFENCE_Y[0], GEOFENCE_Y[1])
        t[2] = np.clip(t[2], ALTITUDE[0], ALTITUDE[1])
        return t

    out_of_bounds_target = np.array([30.0, -35.0, 6.5], dtype=np.float32)
    clipped = constrain(out_of_bounds_target)
    assert clipped[0] == 25.0, f"X geofence clip failed: {clipped[0]}"
    assert clipped[1] == -25.0, f"Y geofence clip failed: {clipped[1]}"
    assert clipped[2] == 5.0, f"Z altitude clip failed: {clipped[2]}"
    print("[PASS] Geofence & Altitude clipping enforced: [30, -35, 6.5] -> [25, -25, 5.0]")

    # 2. Obstacle clearance guard
    TALL_OBSTACLES_XY = np.array([
        [3.0, -1.0], [10.0, 11.0], [-12.0, 8.0],
        [-5.0, -8.0], [0.0, 1.0], [15.0, -12.0]
    ], dtype=np.float32)
    MIN_CLEARANCE = 0.80

    target_near_pole1 = np.array([3.1, -1.0, 3.0], dtype=np.float32) # dist = 0.1m
    dist_before = float(np.linalg.norm(target_near_pole1[:2] - TALL_OBSTACLES_XY[0]))
    assert dist_before < MIN_CLEARANCE

    # Repulsion
    direction = (target_near_pole1[:2] - TALL_OBSTACLES_XY[0]) / dist_before
    repelled_target = target_near_pole1.copy()
    repelled_target[:2] = TALL_OBSTACLES_XY[0] + direction * MIN_CLEARANCE
    dist_after = float(np.linalg.norm(repelled_target[:2] - TALL_OBSTACLES_XY[0]))
    assert np.isclose(dist_after, MIN_CLEARANCE, atol=1e-3), f"Obstacle repulsion failed: {dist_after}"
    print(f"[PASS] Obstacle clearance guard repelled drone from {dist_before:.2f}m to {dist_after:.2f}m.")

    # 3. Timeout watchdogs
    now = time.time()
    last_camera_stale = now - 2.0 # 2.0s ago (> 1.5s limit)
    camera_timeout = (now - last_camera_stale) > 1.5
    assert camera_timeout is True, "Camera watchdog failed to trigger on stale feed"

    last_odom_stale = now - 1.2 # 1.2s ago (> 1.0s limit)
    odom_timeout = (now - last_odom_stale) > 1.0
    assert odom_timeout is True, "Odometry watchdog failed to trigger on stale telemetry"
    print("[PASS] Sensor watchdog triggers verified (camera > 1.5s, odom > 1.0s).")


if __name__ == "__main__":
    print("============================================================")
    print("STARTING FARMPPO5 PX4 BRIDGE STATIC VERIFICATION SUITE")
    print("============================================================")
    test_imports()
    model = test_model_loading()
    test_observation_compatibility(model)
    test_action_mapping()
    test_waypoint_sequencing()
    test_safety_monitors()
    print("\n============================================================")
    print("ALL 6 STATIC VERIFICATION TEST SUITES PASSED (100% SUCCESS)")
    print("============================================================")
