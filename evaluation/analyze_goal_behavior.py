from pathlib import Path
import re

import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PPO_RUN = "PPO6"

EVALUATION_DIR = (
    PROJECT_ROOT
    / "paths"
    / PPO_RUN
    / "evaluation"
)


# ============================================================
# CONFIGURATION
# ============================================================

# Episode files must have exactly this format:
#
# episode_1.npy
# episode_2.npy
# ...
#
# This prevents loading:
#
# episode_1_goal.npy
# episode_1_obstacles8.npy

EPISODE_PATTERN = re.compile(
    r"^episode_(\d+)\.npy$"
)


# A movement smaller than this is considered stationary.

STATIONARY_THRESHOLD = 0.03


# Minimum movement required for directional analysis.

MOVEMENT_THRESHOLD = 0.05


# Cosine similarity below this value means that
# the movement direction has strongly reversed.

REVERSAL_DOT_THRESHOLD = -0.50


# A step is considered meaningful goal progress when
# the UAV gets at least this much closer to the goal.

PROGRESS_THRESHOLD = 0.01


# ============================================================
# FIND UAV TRAJECTORIES
# ============================================================

trajectory_files = []

for file_path in EVALUATION_DIR.glob("*.npy"):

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


trajectory_files.sort(
    key=lambda item: item[0]
)


if not trajectory_files:

    raise FileNotFoundError(
        f"No UAV trajectory files found in:\n"
        f"{EVALUATION_DIR}"
    )


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 80)
print("PPO6 GOAL-AWARE TRAJECTORY ANALYSIS")
print("=" * 80)

print()
print("Evaluation directory:")
print(EVALUATION_DIR)

print()
print("UAV trajectories found:")
print(len(trajectory_files))


# ============================================================
# RESULTS STORAGE
# ============================================================

results = []


# ============================================================
# EPISODE ANALYSIS
# ============================================================

for episode_number, trajectory_file in trajectory_files:

    # --------------------------------------------------------
    # LOAD UAV TRAJECTORY
    # --------------------------------------------------------

    trajectory = np.load(
        trajectory_file
    )

    trajectory = np.asarray(
        trajectory,
        dtype=np.float32,
    )


    if trajectory.ndim != 2:

        print(
            f"WARNING: invalid trajectory shape "
            f"for episode {episode_number}: "
            f"{trajectory.shape}"
        )

        continue


    if trajectory.shape[1] != 3:

        print(
            f"WARNING: invalid XYZ shape "
            f"for episode {episode_number}: "
            f"{trajectory.shape}"
        )

        continue


    if trajectory.shape[0] < 2:

        continue


    # --------------------------------------------------------
    # LOAD GOAL
    # --------------------------------------------------------

    goal_file = (
        EVALUATION_DIR
        / f"episode_{episode_number}_goal.npy"
    )


    if not goal_file.exists():

        print(
            f"WARNING: goal file missing for "
            f"episode {episode_number}"
        )

        continue


    goal = np.load(
        goal_file
    )

    goal = np.asarray(
        goal,
        dtype=np.float32,
    ).reshape(-1)


    if goal.shape[0] != 3:

        print(
            f"WARNING: invalid goal shape for "
            f"episode {episode_number}: "
            f"{goal.shape}"
        )

        continue


    # ========================================================
    # DISTANCE TO GOAL AT EVERY STEP
    # ========================================================

    goal_vectors = (
        goal
        - trajectory
    )


    distances_to_goal = np.linalg.norm(
        goal_vectors,
        axis=1,
    )


    initial_goal_distance = float(
        distances_to_goal[0]
    )


    final_goal_distance = float(
        distances_to_goal[-1]
    )


    minimum_goal_distance = float(
        np.min(
            distances_to_goal
        )
    )


    minimum_goal_step = int(
        np.argmin(
            distances_to_goal
        )
    )


    # ========================================================
    # TOTAL PATH LENGTH
    # ========================================================

    movements = (
        trajectory[1:]
        - trajectory[:-1]
    )


    movement_distances = np.linalg.norm(
        movements,
        axis=1,
    )


    path_length = float(
        np.sum(
            movement_distances
        )
    )


    # ========================================================
    # NET DISPLACEMENT
    # ========================================================

    net_displacement = float(
        np.linalg.norm(
            trajectory[-1]
            - trajectory[0]
        )
    )


    # ========================================================
    # PATH EFFICIENCY
    # ========================================================

    if path_length > 1e-8:

        path_efficiency = (
            net_displacement
            / path_length
        )

    else:

        path_efficiency = 0.0


    # ========================================================
    # GOAL PROGRESS
    # ========================================================

    # Positive value means the UAV ended closer to the goal.
    #
    # Example:
    #
    # initial = 8 m
    # final   = 3 m
    #
    # progress = 5 m

    total_goal_progress = (
        initial_goal_distance
        - final_goal_distance
    )


    # --------------------------------------------------------
    # BEST GOAL PROGRESS
    # --------------------------------------------------------

    best_goal_progress = (
        initial_goal_distance
        - minimum_goal_distance
    )


    # --------------------------------------------------------
    # PERCENTAGE OF INITIAL DISTANCE REDUCED
    # --------------------------------------------------------

    if initial_goal_distance > 1e-8:

        goal_progress_ratio = (
            total_goal_progress
            / initial_goal_distance
        )

        best_goal_progress_ratio = (
            best_goal_progress
            / initial_goal_distance
        )

    else:

        goal_progress_ratio = 0.0
        best_goal_progress_ratio = 0.0


    # ========================================================
    # STEP-BY-STEP GOAL PROGRESS
    # ========================================================

    distance_changes = (
        distances_to_goal[:-1]
        - distances_to_goal[1:]
    )


    # Positive:
    # UAV moved closer to goal.
    #
    # Negative:
    # UAV moved farther from goal.

    progress_steps = int(
        np.sum(
            distance_changes
            > PROGRESS_THRESHOLD
        )
    )


    regression_steps = int(
        np.sum(
            distance_changes
            < -PROGRESS_THRESHOLD
        )
    )


    neutral_steps = int(
        len(distance_changes)
        - progress_steps
        - regression_steps
    )


    total_steps_for_goal_analysis = len(
        distance_changes
    )


    if total_steps_for_goal_analysis > 0:

        progress_ratio = (
            progress_steps
            / total_steps_for_goal_analysis
        )

        regression_ratio = (
            regression_steps
            / total_steps_for_goal_analysis
        )

        neutral_ratio = (
            neutral_steps
            / total_steps_for_goal_analysis
        )

    else:

        progress_ratio = 0.0
        regression_ratio = 0.0
        neutral_ratio = 0.0


    # ========================================================
    # STATIONARY ANALYSIS
    # ========================================================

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


    # ========================================================
    # ACTIVE MOVEMENT VECTORS
    # ========================================================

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


    # ========================================================
    # DIRECTION REVERSALS
    # ========================================================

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


    # ========================================================
    # DISTANCE FROM START
    # ========================================================

    distance_from_start = np.linalg.norm(
        trajectory
        - trajectory[0],
        axis=1,
    )


    maximum_distance_from_start = float(
        np.max(
            distance_from_start
        )
    )


    # ========================================================
    # AVERAGE MOVEMENT
    # ========================================================

    average_movement = float(
        np.mean(
            movement_distances
        )
    )


    # ========================================================
    # RESULT
    # ========================================================

    result = {

        "episode":
            episode_number,

        "steps":
            len(trajectory),

        "initial_goal_distance":
            initial_goal_distance,

        "final_goal_distance":
            final_goal_distance,

        "minimum_goal_distance":
            minimum_goal_distance,

        "minimum_goal_step":
            minimum_goal_step,

        "total_goal_progress":
            total_goal_progress,

        "best_goal_progress":
            best_goal_progress,

        "goal_progress_ratio":
            goal_progress_ratio,

        "best_goal_progress_ratio":
            best_goal_progress_ratio,

        "progress_steps":
            progress_steps,

        "regression_steps":
            regression_steps,

        "neutral_steps":
            neutral_steps,

        "progress_ratio":
            progress_ratio,

        "regression_ratio":
            regression_ratio,

        "neutral_ratio":
            neutral_ratio,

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

        "maximum_distance_from_start":
            maximum_distance_from_start,

        "average_movement":
            average_movement,
    }


    results.append(
        result
    )


# ============================================================
# EPISODE-BY-EPISODE RESULTS
# ============================================================

print()
print("=" * 80)
print("GOAL-DIRECTION BEHAVIOR BY EPISODE")
print("=" * 80)

print()

print(
    f"{'Ep':<5}"
    f"{'Steps':<8}"
    f"{'Initial':<10}"
    f"{'Final':<10}"
    f"{'Min':<10}"
    f"{'Progress':<11}"
    f"{'Prog%':<9}"
    f"{'Regr%':<9}"
    f"{'Station':<10}"
    f"{'Reversals':<10}"
)

print("-" * 80)


for result in results:

    print(
        f"{result['episode']:<5}"
        f"{result['steps']:<8}"
        f"{result['initial_goal_distance']:<10.2f}"
        f"{result['final_goal_distance']:<10.2f}"
        f"{result['minimum_goal_distance']:<10.2f}"
        f"{result['total_goal_progress']:<11.2f}"
        f"{result['progress_ratio']:<9.2%}"
        f"{result['regression_ratio']:<9.2%}"
        f"{result['stationary_ratio']:<10.2%}"
        f"{result['reversals']:<10}"
    )


# ============================================================
# ARRAYS FOR SUMMARY
# ============================================================

if results:

    initial_distances = np.asarray(
        [
            r["initial_goal_distance"]
            for r in results
        ],
        dtype=np.float32,
    )


    final_distances = np.asarray(
        [
            r["final_goal_distance"]
            for r in results
        ],
        dtype=np.float32,
    )


    minimum_distances = np.asarray(
        [
            r["minimum_goal_distance"]
            for r in results
        ],
        dtype=np.float32,
    )


    goal_progress = np.asarray(
        [
            r["total_goal_progress"]
            for r in results
        ],
        dtype=np.float32,
    )


    best_progress = np.asarray(
        [
            r["best_goal_progress"]
            for r in results
        ],
        dtype=np.float32,
    )


    progress_ratios = np.asarray(
        [
            r["progress_ratio"]
            for r in results
        ],
        dtype=np.float32,
    )


    regression_ratios = np.asarray(
        [
            r["regression_ratio"]
            for r in results
        ],
        dtype=np.float32,
    )


    stationary_ratios = np.asarray(
        [
            r["stationary_ratio"]
            for r in results
        ],
        dtype=np.float32,
    )


    reversals = np.asarray(
        [
            r["reversals"]
            for r in results
        ],
        dtype=np.float32,
    )


    efficiencies = np.asarray(
        [
            r["path_efficiency"]
            for r in results
        ],
        dtype=np.float32,
    )


    path_lengths = np.asarray(
        [
            r["path_length"]
            for r in results
        ],
        dtype=np.float32,
    )


# ============================================================
# OVERALL SUMMARY
# ============================================================

print()
print("=" * 80)
print("PPO6 GOAL-AWARE BEHAVIOR SUMMARY")
print("=" * 80)

print()

print(
    f"Episodes analyzed:"
    f" {len(results)}"
)

print()

print(
    f"Average initial goal distance:"
    f" {np.mean(initial_distances):.3f} m"
)

print(
    f"Average final goal distance:"
    f" {np.mean(final_distances):.3f} m"
)

print(
    f"Average minimum goal distance:"
    f" {np.mean(minimum_distances):.3f} m"
)

print(
    f"Average total goal progress:"
    f" {np.mean(goal_progress):.3f} m"
)

print(
    f"Average best goal progress:"
    f" {np.mean(best_progress):.3f} m"
)

print(
    f"Average goal-progress step ratio:"
    f" {np.mean(progress_ratios):.2%}"
)

print(
    f"Average goal-regression step ratio:"
    f" {np.mean(regression_ratios):.2%}"
)

print(
    f"Average stationary ratio:"
    f" {np.mean(stationary_ratios):.2%}"
)

print(
    f"Average direction reversals:"
    f" {np.mean(reversals):.2f}"
)

print(
    f"Average path efficiency:"
    f" {np.mean(efficiencies):.3f}"
)

print(
    f"Average path length:"
    f" {np.mean(path_lengths):.3f} m"
)


# ============================================================
# MOST GOAL-DIRECTED EPISODES
# ============================================================

print()
print("=" * 80)
print("MOST GOAL-DIRECTED EPISODES")
print("=" * 80)

print()

sorted_goal_progress = sorted(
    results,
    key=lambda r:
        r["goal_progress_ratio"],
    reverse=True,
)


for result in sorted_goal_progress[:10]:

    print(
        f"Episode {result['episode']}: "
        f"goal reduction="
        f"{result['goal_progress_ratio']:.2%} | "
        f"initial="
        f"{result['initial_goal_distance']:.2f} m | "
        f"final="
        f"{result['final_goal_distance']:.2f} m | "
        f"minimum="
        f"{result['minimum_goal_distance']:.2f} m"
    )


# ============================================================
# MOST OSCILLATORY EPISODES
# ============================================================

print()
print("=" * 80)
print("MOST OSCILLATORY EPISODES")
print("=" * 80)

print()

sorted_reversals = sorted(
    results,
    key=lambda r:
        r["reversals"],
    reverse=True,
)


for result in sorted_reversals[:10]:

    print(
        f"Episode {result['episode']}: "
        f"reversals="
        f"{result['reversals']} | "
        f"goal progress="
        f"{result['goal_progress_ratio']:.2%} | "
        f"efficiency="
        f"{result['path_efficiency']:.3f} | "
        f"final distance="
        f"{result['final_goal_distance']:.2f} m"
    )


# ============================================================
# MOST STATIONARY EPISODES
# ============================================================

print()
print("=" * 80)
print("MOST STATIONARY / STUCK EPISODES")
print("=" * 80)

print()

sorted_stationary = sorted(
    results,
    key=lambda r:
        r["stationary_ratio"],
    reverse=True,
)


for result in sorted_stationary[:10]:

    print(
        f"Episode {result['episode']}: "
        f"stationary="
        f"{result['stationary_ratio']:.2%} | "
        f"goal progress="
        f"{result['goal_progress_ratio']:.2%} | "
        f"final distance="
        f"{result['final_goal_distance']:.2f} m | "
        f"reversals="
        f"{result['reversals']}"
    )


# ============================================================
# OSCILLATION + GOAL PROGRESS
# ============================================================

print()
print("=" * 80)
print("HIGH OSCILLATION WITH POOR GOAL PROGRESS")
print("=" * 80)

print()

# These are especially interesting because they may represent
# the exact failure mode we observed visually:
#
#     lots of movement
#     lots of reversals
#     little actual goal progress

poor_progress_oscillation = sorted(
    results,
    key=lambda r: (
        r["goal_progress_ratio"],
        -r["reversals"],
    )
)


for result in poor_progress_oscillation[:10]:

    print(
        f"Episode {result['episode']}: "
        f"goal progress="
        f"{result['goal_progress_ratio']:.2%} | "
        f"reversals="
        f"{result['reversals']} | "
        f"path="
        f"{result['path_length']:.2f} m | "
        f"final distance="
        f"{result['final_goal_distance']:.2f} m"
    )


# ============================================================
# GOOD PROGRESS BUT HIGH OSCILLATION
# ============================================================

print()
print("=" * 80)
print("HIGH OSCILLATION BUT STILL MAKING GOAL PROGRESS")
print("=" * 80)

print()

high_progress_high_oscillation = [
    result
    for result in results
    if result["reversals"] >= 100
    and result["goal_progress_ratio"] > 0.20
]


high_progress_high_oscillation.sort(
    key=lambda r:
        r["goal_progress_ratio"],
    reverse=True,
)


if high_progress_high_oscillation:

    for result in high_progress_high_oscillation:

        print(
            f"Episode {result['episode']}: "
            f"goal progress="
            f"{result['goal_progress_ratio']:.2%} | "
            f"reversals="
            f"{result['reversals']} | "
            f"minimum goal distance="
            f"{result['minimum_goal_distance']:.2f} m"
        )

else:

    print(
        "No episodes matched this condition."
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 80)
print("GOAL-AWARE TRAJECTORY ANALYSIS COMPLETE")
print("=" * 80)