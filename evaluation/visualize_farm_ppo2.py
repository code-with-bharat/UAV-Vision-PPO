"""
Live PyBullet GUI demonstration for FarmPPO2.

This is intentionally separate from quantitative evaluation.

Run after FarmPPO2 training:
    python -m evaluation.visualize_farm_ppo2

The PyBullet farm window remains visible while the trained UAV
executes the crop-row lawnmower mission.
"""

import time
from pathlib import Path

import numpy as np
import pybullet as p
from stable_baselines3 import PPO

from env.uav_navigation_env_P9D import UAVNavigationEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "FarmPPO2" / "farm_ppo_final.zip"

SEED = 42
STEP_DELAY = 0.04


def draw_mission(env):
    """Draw waypoint path and waypoint markers in the PyBullet GUI."""
    client = env.world.client
    waypoints = env.waypoint_mission._waypoints

    for i in range(len(waypoints) - 1):
        a = waypoints[i]
        b = waypoints[i + 1]

        p.addUserDebugLine(
            a,
            b,
            lineColorRGB=[1.0, 0.6, 0.0],
            lineWidth=3.0,
            lifeTime=0,
            physicsClientId=client,
        )

    for i, waypoint in enumerate(waypoints):
        p.addUserDebugText(
            f"WP{i + 1}",
            waypoint,
            textColorRGB=[1.0, 0.8, 0.0],
            textSize=1.2,
            lifeTime=0,
            physicsClientId=client,
        )


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"FarmPPO2 model not found:\n{MODEL_PATH}\n"
            "Train FarmPPO2 first."
        )

    print("=" * 72)
    print("FarmPPO2 LIVE PYBULLET VISUAL EVALUATION")
    print("=" * 72)
    print(f"Model: {MODEL_PATH}")
    print("GUI: ON")
    print("Mission: 8-row lawnmower / boustrophedon")
    print("Press Ctrl+C in the terminal to stop.")
    print("=" * 72)

    env = UAVNavigationEnv(
        gui=True,
        image_width=128,
        image_height=128,
        seed=SEED,
        max_steps=1500,
    )

    model = PPO.load(
        str(MODEL_PATH),
        env=env,
        device="auto",
    )

    observation, info = env.reset(seed=SEED)

    draw_mission(env)

    # Set a useful top/oblique farm view.
    try:
        p.resetDebugVisualizerCamera(
            cameraDistance=48,
            cameraYaw=0,
            cameraPitch=-82,
            cameraTargetPosition=[0, 0, 2],
            physicsClientId=env.world.client,
        )
    except Exception:
        pass

    previous_waypoint = info.get("waypoint_number", 1)

    print("\nLive mission started.\n")

    try:
        while True:
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = env.step(
                int(action)
            )

            current_waypoint = info.get(
                "waypoint_number",
                previous_waypoint,
            )

            if current_waypoint != previous_waypoint:
                print(
                    f"Reached waypoint {previous_waypoint}. "
                    f"Now targeting waypoint {current_waypoint}."
                )
                previous_waypoint = current_waypoint

            if info.get("mission_complete", False):
                print("\n========================================")
                print("MISSION COMPLETE")
                print("========================================")
                print(
                    f"Waypoints: "
                    f"{env.waypoint_mission.total_waypoints}/"
                    f"{env.waypoint_mission.total_waypoints}"
                )
                print(f"Steps: {info['step']}")
                print(f"Collision: {info['collision']}")
                break

            if info.get("collision", False):
                print("\n========================================")
                print("COLLISION")
                print("========================================")
                print(f"Steps: {info['step']}")
                break

            if truncated:
                print("\n========================================")
                print("MAXIMUM STEPS REACHED")
                print("========================================")
                print(
                    f"Waypoints reached: "
                    f"{current_waypoint - 1}/"
                    f"{env.waypoint_mission.total_waypoints}"
                )
                break

            time.sleep(STEP_DELAY)

    except KeyboardInterrupt:
        print("\nVisualization stopped by user.")

    finally:
        print("\nClose the PyBullet window to finish.")
        time.sleep(2.0)
        env.close()


if __name__ == "__main__":
    main()
