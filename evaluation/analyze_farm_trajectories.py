"""
FarmPPO trajectory analysis.

Filename: evaluation/analyze_farm_trajectories.py
Required packages: numpy, matplotlib
No new package.

Reads saved .npy trajectories and per-episode JSON files. It does not run PPO
again and does not require the simulator.
"""

import json
import re
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATHS_DIR = PROJECT_ROOT / "paths"

EPISODE_RE = re.compile(r"^episode_(\d+)\.npy$")


def load_results(directory):
    records = []
    for trajectory_file in sorted(directory.glob("episode_*.npy")):
        match = EPISODE_RE.match(trajectory_file.name)
        if not match:
            continue

        episode = int(match.group(1))
        result_file = directory / f"episode_{episode:03d}_result.json"
        # Backward-compatible fallback for non-zero-padded names.
        if not result_file.exists():
            result_file = directory / f"episode_{episode}_result.json"

        if not result_file.exists():
            continue

        trajectory = np.load(trajectory_file)
        result = json.loads(result_file.read_text())
        result["trajectory_file"] = str(trajectory_file)
        result["trajectory_points"] = int(len(trajectory))
        records.append((episode, trajectory, result))

    return records


def analyze(directory):
    records = load_results(directory)
    if not records:
        raise FileNotFoundError(f"No FarmPPO evaluation records found in {directory}")

    paths = np.asarray([r[2]["path_length"] for r in records], dtype=float)
    steps = np.asarray([r[2]["episode_steps"] for r in records], dtype=float)
    final_dist = np.asarray(
        [r[2]["final_distance_to_goal"] for r in records], dtype=float
    )
    clearances = np.asarray(
        [r[2]["minimum_obstacle_clearance"] for r in records], dtype=float
    )
    success = np.asarray(
        [r[2]["mission_complete"] for r in records], dtype=bool
    )
    waypoints = np.asarray(
        [r[2]["waypoints_completed"] for r in records], dtype=float
    )

    finite_clearances = clearances[np.isfinite(clearances)]

    summary = {
        "episodes_analyzed": len(records),
        "success_rate_percent": float(success.mean() * 100),
        "average_path_length_m": float(paths.mean()),
        "shortest_path_length_m": float(paths.min()),
        "longest_path_length_m": float(paths.max()),
        "average_steps": float(steps.mean()),
        "minimum_steps": float(steps.min()),
        "maximum_steps": float(steps.max()),
        "average_final_distance_m": float(final_dist.mean()),
        "best_final_distance_m": float(final_dist.min()),
        "average_waypoints_completed": float(waypoints.mean()),
        "maximum_waypoints_completed": float(waypoints.max()),
        "average_minimum_obstacle_clearance_m": (
            float(finite_clearances.mean()) if len(finite_clearances) else None
        ),
    }

    print("=" * 72)
    print(f"FARM TRAJECTORY ANALYSIS: {directory}")
    print("=" * 72)
    for key, value in summary.items():
        print(f"{key}: {value}")

    (directory / "trajectory_analysis.json").write_text(
        json.dumps(summary, indent=2)
    )

    # Print the most path-efficient episodes. This is descriptive, not a
    # model ranking; it is useful for inspecting individual trajectories.
    efficiencies = []
    for episode, trajectory, result in records:
        initial = float(result.get("initial_distance_to_goal", 0.0))
        path = float(result.get("path_length", 0.0))
        if path > 0:
            efficiencies.append((initial / path, episode))
    efficiencies.sort(reverse=True)

    print("\nEpisodes with highest initial-distance/path-length ratio:")
    for value, episode in efficiencies[:10]:
        print(f"  Episode {episode:03d}: {value:.4f}")

    return summary


def main():
    farm_dirs = sorted(PATHS_DIR.glob("FarmPPO*/evaluation/*"))
    farm_dirs = [p for p in farm_dirs if p.is_dir()]

    if not farm_dirs:
        raise FileNotFoundError(
            "No FarmPPO evaluation directory exists yet. "
            "Run evaluate_farm_ppo.py first."
        )

    for directory in farm_dirs:
        analyze(directory)


if __name__ == "__main__":
    main()
