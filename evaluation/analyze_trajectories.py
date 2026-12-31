from pathlib import Path
import re

import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PPO_RUN = "PPO6"

TRAJECTORY_DIR = (
    PROJECT_ROOT
    / "paths"
    / PPO_RUN
    / "evaluation"
)


# ============================================================
# CONFIGURATION
# ============================================================

# A movement smaller than this is considered almost stationary.

STATIONARY_THRESHOLD = 0.03


# Minimum movement magnitude required when checking
# directional reversals.

MOVEMENT_THRESHOLD = 0.05


# If the direction of consecutive active movement vectors
# changes strongly toward the opposite direction,
# count it as a reversal.

REVERSAL_DOT_THRESHOLD = -0.50


# ============================================================
# TRAJECTORY FILE FILTER
# ============================================================

# IMPORTANT:
#
# We ONLY want:
#
#     episode_1.npy
#     episode_2.npy
#     ...
#     episode_50.npy
#
# We must NOT include:
#
#     episode_1_goal.npy
#     episode_1_obstacles8.npy
#
# The regular expression below matches ONLY the plain
# episode_N.npy format.

EPISODE_PATTERN = re.compile(
    r"^episode_(\d+)\.npy$"
)


# ============================================================
# LOAD ONLY REAL UAV TRAJECTORIES
# ============================================================

trajectory_files = []

for file_path in TRAJECTORY_DIR.glob("*.npy"):

    match = EPISODE_PATTERN.fullmatch(
        file_path.name
    )

    if match:

        episode_number = int(
            match.group(1)
        )

        trajectory_files.append(
            (
                episode_number,
                file_path,
            )
        )


# Sort numerically:
#
# episode_1.npy
# episode_2.npy
# ...
# episode_10.npy
#
# instead of alphabetical ordering.

trajectory_files.sort(
    key=lambda item: item[0]
)


# ============================================================
# FILE VALIDATION
# ============================================================

if not trajectory_files:

    raise FileNotFoundError(
        f"No valid UAV trajectory files found in:\n"
        f"{TRAJECTORY_DIR}\n\n"
        f"Expected files such as:\n"
        f"episode_1.npy"
    )


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 75)
print("PPO6 TRAJECTORY BEHAVIOR ANALYSIS")
print("=" * 75)

print()
print("Trajectory directory:")
print(TRAJECTORY_DIR)

print()
print("Valid UAV trajectory files found:")
print(len(trajectory_files))

print()
print("Files included in analysis:")

for episode_number, file_path in trajectory_files:

    print(
        f"  Episode {episode_number}: "
        f"{file_path.name}"
    )


# ============================================================
# STORAGE
# ============================================================

all_results = []


# ============================================================
# ANALYZE EACH EPISODE
# ============================================================

for episode_number, trajectory_file in trajectory_files:

    trajectory = np.load(
        trajectory_file
    )

    trajectory = np.asarray(
        trajectory,
        dtype=np.float32,
    )


    # --------------------------------------------------------
    # VALIDATE TRAJECTORY SHAPE
    # --------------------------------------------------------

    if trajectory.ndim != 2:

        print()
        print(
            f"WARNING: Skipping "
            f"{trajectory_file.name}"
        )

        print(
            f"Unexpected shape: "
            f"{trajectory.shape}"
        )

        continue


    if trajectory.shape[1] != 3:

        print()
        print(
            f"WARNING: Skipping "
            f"{trajectory_file.name}"
        )

        print(
            f"Expected XYZ coordinates "
            f"(N, 3), got {trajectory.shape}"
        )

        continue


    if trajectory.shape[0] < 2:

        print()
        print(
            f"WARNING: Skipping "
            f"{trajectory_file.name}"
        )

        print(
            "Not enough trajectory points."
        )

        continue


    # --------------------------------------------------------
    # MOVEMENT VECTORS
    # --------------------------------------------------------

    movements = (
        trajectory[1:]
        - trajectory[:-1]
    )


    # Distance moved during each step.

    movement_distances = np.linalg.norm(
        movements,
        axis=1,
    )


    # --------------------------------------------------------
    # TOTAL PATH LENGTH
    # --------------------------------------------------------

    path_length = float(
        np.sum(
            movement_distances
        )
    )


    # --------------------------------------------------------
    # NET DISPLACEMENT
    # --------------------------------------------------------

    net_displacement = float(
        np.linalg.norm(
            trajectory[-1]
            - trajectory[0]
        )
    )


    # --------------------------------------------------------
    # PATH EFFICIENCY
    # --------------------------------------------------------

    if path_length > 1e-8:

        path_efficiency = (
            net_displacement
            / path_length
        )

    else:

        path_efficiency = 0.0


    # --------------------------------------------------------
    # STATIONARY STEPS
    # --------------------------------------------------------

    stationary_steps = int(
        np.sum(
            movement_distances
            < STATIONARY_THRESHOLD
        )
    )


    total_movement_steps = len(
        movement_distances
    )


    if total_movement_steps > 0:

        stationary_ratio = (
            stationary_steps
            / total_movement_steps
        )

    else:

        stationary_ratio = 0.0


    # --------------------------------------------------------
    # ACTIVE MOVEMENT VECTORS
    # --------------------------------------------------------

    active_vectors = []

    for vector, distance in zip(
        movements,
        movement_distances,
    ):

        if distance >= MOVEMENT_THRESHOLD:

            active_vectors.append(
                vector
            )


    active_vectors = np.asarray(
        active_vectors,
        dtype=np.float32,
    )


    # --------------------------------------------------------
    # DIRECTION REVERSALS
    # --------------------------------------------------------

    reversal_count = 0


    if len(active_vectors) >= 2:

        for i in range(
            1,
            len(active_vectors),
        ):

            previous = (
                active_vectors[i - 1]
            )

            current = (
                active_vectors[i]
            )


            previous_norm = np.linalg.norm(
                previous
            )

            current_norm = np.linalg.norm(
                current
            )


            if (
                previous_norm < 1e-8
                or current_norm < 1e-8
            ):

                continue


            cosine_similarity = (
                np.dot(
                    previous,
                    current,
                )
                /
                (
                    previous_norm
                    * current_norm
                )
            )


            if (
                cosine_similarity
                <= REVERSAL_DOT_THRESHOLD
            ):

                reversal_count += 1


    # --------------------------------------------------------
    # MAXIMUM DISTANCE FROM START
    # --------------------------------------------------------

    distance_from_start = np.linalg.norm(
        trajectory
        - trajectory[0],
        axis=1,
    )


    max_distance_from_start = float(
        np.max(
            distance_from_start
        )
    )


    # --------------------------------------------------------
    # AVERAGE STEP MOVEMENT
    # --------------------------------------------------------

    average_step_movement = float(
        np.mean(
            movement_distances
        )
    )


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    result = {

        "episode":
            episode_number,

        "steps":
            len(trajectory),

        "path_length":
            path_length,

        "net_displacement":
            net_displacement,

        "path_efficiency":
            path_efficiency,

        "stationary_ratio":
            stationary_ratio,

        "reversals":
            reversal_count,

        "max_distance_from_start":
            max_distance_from_start,

        "average_step_movement":
            average_step_movement,
    }


    all_results.append(
        result
    )


# ============================================================
# PRINT EPISODE RESULTS
# ============================================================

print()
print("=" * 75)
print("EPISODE-BY-EPISODE RESULTS")
print("=" * 75)

print()

print(
    f"{'Episode':<10}"
    f"{'Steps':<8}"
    f"{'Path(m)':<12}"
    f"{'Net(m)':<12}"
    f"{'Efficiency':<13}"
    f"{'Stationary':<13}"
    f"{'Reversals':<10}"
)

print("-" * 75)


for result in all_results:

    print(
        f"{result['episode']:<10}"
        f"{result['steps']:<8}"
        f"{result['path_length']:<12.2f}"
        f"{result['net_displacement']:<12.2f}"
        f"{result['path_efficiency']:<13.3f}"
        f"{result['stationary_ratio']:<13.2%}"
        f"{result['reversals']:<10}"
    )


# ============================================================
# AGGREGATE RESULTS
# ============================================================

if all_results:

    path_lengths = np.asarray(
        [
            result["path_length"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    net_displacements = np.asarray(
        [
            result["net_displacement"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    efficiencies = np.asarray(
        [
            result["path_efficiency"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    stationary_ratios = np.asarray(
        [
            result["stationary_ratio"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    reversals = np.asarray(
        [
            result["reversals"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    max_distances = np.asarray(
        [
            result["max_distance_from_start"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    average_movements = np.asarray(
        [
            result["average_step_movement"]
            for result in all_results
        ],
        dtype=np.float32,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 75)
    print("PPO6 BEHAVIOR SUMMARY")
    print("=" * 75)

    print()

    print(
        "Episodes analyzed:"
        f" {len(all_results)}"
    )

    print()

    print(
        "Average path length:"
        f" {np.mean(path_lengths):.3f} m"
    )


    print(
        "Average net displacement:"
        f" {np.mean(net_displacements):.3f} m"
    )


    print(
        "Average path efficiency:"
        f" {np.mean(efficiencies):.3f}"
    )


    print(
        "Average stationary ratio:"
        f" {np.mean(stationary_ratios):.2%}"
    )


    print(
        "Average direction reversals:"
        f" {np.mean(reversals):.2f}"
    )


    print(
        "Average maximum distance from start:"
        f" {np.mean(max_distances):.3f} m"
    )


    print(
        "Average movement per step:"
        f" {np.mean(average_movements):.4f} m"
    )


    # ========================================================
    # MOST OSCILLATORY EPISODES
    # ========================================================

    print()
    print("=" * 75)
    print("MOST OSCILLATORY EPISODES")
    print("=" * 75)

    print()

    sorted_by_reversals = sorted(
        all_results,
        key=lambda result:
            result["reversals"],
        reverse=True,
    )


    for result in sorted_by_reversals[:10]:

        print(
            f"Episode {result['episode']}: "
            f"{result['reversals']} reversals | "
            f"efficiency="
            f"{result['path_efficiency']:.3f} | "
            f"stationary="
            f"{result['stationary_ratio']:.2%}"
        )


    # ========================================================
    # MOST INEFFICIENT EPISODES
    # ========================================================

    print()
    print("=" * 75)
    print("MOST INEFFICIENT EPISODES")
    print("=" * 75)

    print()

    sorted_by_efficiency = sorted(
        all_results,
        key=lambda result:
            result["path_efficiency"],
    )


    for result in sorted_by_efficiency[:10]:

        print(
            f"Episode {result['episode']}: "
            f"efficiency="
            f"{result['path_efficiency']:.3f} | "
            f"path="
            f"{result['path_length']:.2f} m | "
            f"net="
            f"{result['net_displacement']:.2f} m"
        )


    # ========================================================
    # MOST STATIONARY / STUCK EPISODES
    # ========================================================

    print()
    print("=" * 75)
    print("MOST STATIONARY / STUCK EPISODES")
    print("=" * 75)

    print()

    sorted_by_stationary = sorted(
        all_results,
        key=lambda result:
            result["stationary_ratio"],
        reverse=True,
    )


    for result in sorted_by_stationary[:10]:

        print(
            f"Episode {result['episode']}: "
            f"stationary="
            f"{result['stationary_ratio']:.2%} | "
            f"steps="
            f"{result['steps']} | "
            f"reversals="
            f"{result['reversals']}"
        )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 75)
print("TRAJECTORY ANALYSIS COMPLETE")
print("=" * 75)