"""
FarmPPO goal/waypoint behavior analysis.

Filename: evaluation/analyze_farm_goal_behavior.py
Required packages: numpy
No new package.

Analyzes how the trained policy progresses through the fixed agricultural
waypoint mission using only saved evaluation outputs.
"""

import json
import re
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATHS_DIR = PROJECT_ROOT / "paths"
EPISODE_RE = re.compile(r"^episode_(\d+)_result\.json$")


def analyze_directory(directory):
    files = sorted(directory.glob("episode_*_result.json"))
    if not files:
        return None

    records = []
    for path in files:
        match = EPISODE_RE.match(path.name)
        if not match:
            continue
        records.append(json.loads(path.read_text()))

    if not records:
        return None

    total_wp = sum(int(r.get("waypoints_total", 0)) for r in records)
    completed_wp = sum(int(r.get("waypoints_completed", 0)) for r in records)
    successes = sum(bool(r.get("mission_complete", False)) for r in records)

    result = {
        "directory": str(directory),
        "episodes": len(records),
        "missions_completed": successes,
        "mission_success_rate_percent": (
            100.0 * successes / len(records)
        ),
        "total_waypoints": total_wp,
        "completed_waypoints": completed_wp,
        "waypoint_completion_rate_percent": (
            100.0 * completed_wp / total_wp if total_wp else 0.0
        ),
        "average_waypoints_completed": float(np.mean([
            r.get("waypoints_completed", 0) for r in records
        ])),
        "average_final_distance_m": float(np.mean([
            r.get("final_distance_to_goal", 0.0) for r in records
        ])),
        "average_minimum_distance_m": float(np.mean([
            r.get("minimum_distance_to_goal", 0.0) for r in records
        ])),
    }

    print("\n" + "=" * 72)
    print(f"FARM GOAL/WAYPOINT ANALYSIS: {directory}")
    print("=" * 72)
    for key, value in result.items():
        if key != "directory":
            print(f"{key}: {value}")

    (directory / "goal_behavior_analysis.json").write_text(
        json.dumps(result, indent=2)
    )
    return result


def main():
    directories = sorted(PATHS_DIR.glob("FarmPPO*/evaluation/*"))
    directories = [p for p in directories if p.is_dir()]

    if not directories:
        raise FileNotFoundError(
            "No FarmPPO evaluation folders found. Run the evaluation first."
        )

    for directory in directories:
        analyze_directory(directory)


if __name__ == "__main__":
    main()
