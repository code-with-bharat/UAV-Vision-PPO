import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# LOAD TRAJECTORY
# ============================================================

def load_trajectory(
    trajectory_file,
):

    trajectory_file = Path(
        trajectory_file
    )

    if not trajectory_file.exists():

        raise FileNotFoundError(
            f"Trajectory file does not exist:\n"
            f"{trajectory_file}"
        )

    trajectory = np.load(
        trajectory_file
    )

    trajectory = np.asarray(
        trajectory,
        dtype=np.float32,
    )

    if trajectory.ndim != 2:

        raise ValueError(
            "Trajectory must be a 2D NumPy array."
        )

    if trajectory.shape[1] != 3:

        raise ValueError(
            "Trajectory must have shape (N, 3) "
            "containing X, Y and Z coordinates."
        )

    return trajectory


# ============================================================
# LOAD OBSTACLES
# ============================================================

def load_obstacles(
    obstacle_file,
):

    obstacle_file = Path(
        obstacle_file
    )

    if not obstacle_file.exists():

        raise FileNotFoundError(
            f"Obstacle file does not exist:\n"
            f"{obstacle_file}\n\n"
            f"Run the updated evaluate_ppo.py first."
        )

    obstacles = np.load(
        obstacle_file
    )

    obstacles = np.asarray(
        obstacles,
        dtype=np.float32,
    )

    if obstacles.ndim != 2:

        raise ValueError(
            "Obstacle data must be a 2D NumPy array."
        )

    if obstacles.shape[1] != 6:

        raise ValueError(
            "Obstacle data must have shape (N, 6):\n"
            "[x, y, z, half_x, half_y, half_z]"
        )

    return obstacles


# ============================================================
# LOAD GOAL
# ============================================================

def load_goal(
    trajectory_file,
    goal_file=None,
):

    trajectory_file = Path(
        trajectory_file
    )

    # --------------------------------------------------------
    # Automatically determine goal file
    # --------------------------------------------------------

    if goal_file is None:

        goal_file = (
            trajectory_file.parent
            / f"{trajectory_file.stem}_goal.npy"
        )

    else:

        goal_file = Path(
            goal_file
        )

    # --------------------------------------------------------
    # Check file
    # --------------------------------------------------------

    if not goal_file.exists():

        raise FileNotFoundError(
            f"Goal file does not exist:\n"
            f"{goal_file}\n\n"
            f"Run the updated evaluate_ppo.py first.\n\n"
            f"Expected file name:\n"
            f"{trajectory_file.stem}_goal.npy"
        )

    # --------------------------------------------------------
    # Load goal
    # --------------------------------------------------------

    goal_position = np.load(
        goal_file
    )

    goal_position = np.asarray(
        goal_position,
        dtype=np.float32,
    ).reshape(-1)

    if goal_position.shape != (3,):

        raise ValueError(
            "Goal position must have shape (3,):\n"
            "[goal_x, goal_y, goal_z]"
        )

    return goal_position


# ============================================================
# CREATE BOX VERTICES
# ============================================================

def create_box_vertices(
    center,
    half_extents,
):

    x, y, z = center

    hx, hy, hz = half_extents

    vertices = np.array(
        [
            [x - hx, y - hy, z - hz],
            [x + hx, y - hy, z - hz],
            [x + hx, y + hy, z - hz],
            [x - hx, y + hy, z - hz],

            [x - hx, y - hy, z + hz],
            [x + hx, y - hy, z + hz],
            [x + hx, y + hy, z + hz],
            [x - hx, y + hy, z + hz],
        ],
        dtype=np.float32,
    )

    return vertices


# ============================================================
# DRAW OBSTACLE BOX
# ============================================================

def draw_obstacle(
    ax,
    center,
    half_extents,
):

    vertices = create_box_vertices(
        center,
        half_extents,
    )

    faces = [

        [
            vertices[0],
            vertices[1],
            vertices[2],
            vertices[3],
        ],

        [
            vertices[4],
            vertices[5],
            vertices[6],
            vertices[7],
        ],

        [
            vertices[0],
            vertices[1],
            vertices[5],
            vertices[4],
        ],

        [
            vertices[2],
            vertices[3],
            vertices[7],
            vertices[6],
        ],

        [
            vertices[1],
            vertices[2],
            vertices[6],
            vertices[5],
        ],

        [
            vertices[0],
            vertices[3],
            vertices[7],
            vertices[4],
        ],

    ]

    collection = Poly3DCollection(
        faces,
        alpha=0.25,
        linewidths=1.0,
    )

    ax.add_collection3d(
        collection
    )


# ============================================================
# SET AXIS LIMITS
# ============================================================

def set_axis_limits(
    ax,
    trajectory,
    obstacles,
    goal_position=None,
):

    points = [
        trajectory
    ]

    # --------------------------------------------------------
    # Goal
    # --------------------------------------------------------

    if goal_position is not None:

        points.append(
            np.asarray(
                goal_position,
                dtype=np.float32,
            ).reshape(1, 3)
        )

    # --------------------------------------------------------
    # Obstacles
    # --------------------------------------------------------

    if len(obstacles) > 0:

        obstacle_centers = (
            obstacles[:, 0:3]
        )

        obstacle_half_extents = (
            obstacles[:, 3:6]
        )

        obstacle_min = (
            obstacle_centers
            - obstacle_half_extents
        )

        obstacle_max = (
            obstacle_centers
            + obstacle_half_extents
        )

        points.append(
            obstacle_min
        )

        points.append(
            obstacle_max
        )

    # --------------------------------------------------------
    # All points
    # --------------------------------------------------------

    all_points = np.concatenate(
        points,
        axis=0,
    )

    minimum = np.min(
        all_points,
        axis=0,
    )

    maximum = np.max(
        all_points,
        axis=0,
    )

    center = (
        minimum
        + maximum
    ) / 2.0

    span = (
        maximum
        - minimum
    )

    max_span = max(
        float(np.max(span)),
        1.0,
    )

    margin = (
        max_span
        * 0.10
    )

    ax.set_xlim(
        center[0]
        - max_span / 2.0
        - margin,

        center[0]
        + max_span / 2.0
        + margin,
    )

    ax.set_ylim(
        center[1]
        - max_span / 2.0
        - margin,

        center[1]
        + max_span / 2.0
        + margin,
    )

    ax.set_zlim(
        center[2]
        - max_span / 2.0
        - margin,

        center[2]
        + max_span / 2.0
        + margin,
    )


# ============================================================
# PLOT 3D TRAJECTORY
# ============================================================

def plot_trajectory_3d(
    trajectory_file,
    obstacle_file=None,
    goal_file=None,
    output_file=None,
):

    # ========================================================
    # LOAD DATA
    # ========================================================

    trajectory = load_trajectory(
        trajectory_file
    )

    # --------------------------------------------------------
    # Automatic obstacle path
    # --------------------------------------------------------

    trajectory_file = Path(
        trajectory_file
    )

    if obstacle_file is None:

        obstacle_file = (
            trajectory_file.parent
            / (
                f"{trajectory_file.stem}"
                f"_obstacles.npy"
            )
        )

    obstacles = load_obstacles(
        obstacle_file
    )

    # --------------------------------------------------------
    # Automatically load goal
    # --------------------------------------------------------

    goal_position = load_goal(
        trajectory_file,
        goal_file,
    )

    # ========================================================
    # FIGURE
    # ========================================================

    fig = plt.figure(
        figsize=(12, 9)
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    # ========================================================
    # OBSTACLES
    # ========================================================

    for obstacle in obstacles:

        center = obstacle[
            0:3
        ]

        half_extents = obstacle[
            3:6
        ]

        draw_obstacle(
            ax,
            center,
            half_extents,
        )

    # ========================================================
    # DRONE TRAJECTORY
    # ========================================================

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        trajectory[:, 2],
        linewidth=2,
        label="Drone trajectory",
    )

    # ========================================================
    # START
    # ========================================================

    ax.scatter(
        trajectory[0, 0],
        trajectory[0, 1],
        trajectory[0, 2],
        marker="o",
        s=100,
        label="Start",
    )

    # ========================================================
    # FINAL POSITION
    # ========================================================

    ax.scatter(
        trajectory[-1, 0],
        trajectory[-1, 1],
        trajectory[-1, 2],
        marker="x",
        s=100,
        label="Final position",
    )

    # ========================================================
    # GOAL
    # ========================================================

    ax.scatter(
        goal_position[0],
        goal_position[1],
        goal_position[2],
        marker="*",
        s=250,
        label="Goal",
    )

    # ========================================================
    # GOAL CONNECTION LINE
    # ========================================================
    #
    # This is useful because in 3D the goal may otherwise
    # appear visually disconnected from the trajectory.
    #
    # ========================================================

    ax.plot(
        [
            trajectory[-1, 0],
            goal_position[0],
        ],

        [
            trajectory[-1, 1],
            goal_position[1],
        ],

        [
            trajectory[-1, 2],
            goal_position[2],
        ],

        linestyle="--",
        linewidth=1,
        label="Final → Goal",
    )

    # ========================================================
    # AXES
    # ========================================================

    ax.set_xlabel(
        "X position (m)"
    )

    ax.set_ylabel(
        "Y position (m)"
    )

    ax.set_zlabel(
        "Z position (m)"
    )

    ax.set_title(
        "PPO UAV Navigation - 3D Trajectory"
    )

    # ========================================================
    # LIMITS
    # ========================================================

    set_axis_limits(
        ax,
        trajectory,
        obstacles,
        goal_position,
    )

    # ========================================================
    # VIEW
    # ========================================================

    ax.view_init(
        elev=25,
        azim=-60,
    )

    # ========================================================
    # GRID
    # ========================================================

    ax.grid(True)

    # ========================================================
    # LEGEND
    # ========================================================

    ax.legend()

    # ========================================================
    # OUTPUT FILE
    # ========================================================

    if output_file is None:

        output_file = (
            trajectory_file.parent
            / (
                f"{trajectory_file.stem}"
                f"_3d.png"
            )
        )

    output_file = Path(
        output_file
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # SAVE
    # ========================================================

    plt.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight",
    )

    # ========================================================
    # INFORMATION
    # ========================================================

    print()
    print("=" * 70)
    print(
        "3D TRAJECTORY PLOT GENERATED"
    )
    print("=" * 70)

    print()
    print(
        "Trajectory:"
    )
    print(
        trajectory_file
    )

    print()
    print(
        "Obstacles:"
    )
    print(
        obstacle_file
    )

    print()
    print(
        "Goal:"
    )
    print(
        trajectory_file.parent
        / (
            f"{trajectory_file.stem}"
            f"_goal.npy"
        )
    )

    print()
    print(
        "Goal position:"
    )
    print(
        goal_position
    )

    print()
    print(
        "Trajectory points:"
    )
    print(
        len(trajectory)
    )

    print()
    print(
        "Obstacles:"
    )
    print(
        len(obstacles)
    )

    print()
    print(
        "3D plot:"
    )
    print(
        output_file
    )

    print()
    print("=" * 70)

    plt.show()

    plt.close()


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate a 3D UAV trajectory plot "
            "with obstacles and the episode-specific goal."
        )
    )

    # --------------------------------------------------------
    # Trajectory
    # --------------------------------------------------------

    parser.add_argument(
        "trajectory",
        type=str,
        help=(
            "Path to trajectory .npy file"
        ),
    )

    # --------------------------------------------------------
    # Obstacles
    # --------------------------------------------------------

    parser.add_argument(
        "--obstacles",
        type=str,
        default=None,
        help=(
            "Optional path to obstacle .npy file. "
            "If omitted, it is automatically searched "
            "next to the trajectory file."
        ),
    )

    # --------------------------------------------------------
    # Goal
    # --------------------------------------------------------

    parser.add_argument(
        "--goal",
        type=str,
        default=None,
        help=(
            "Optional path to goal .npy file. "
            "If omitted, it is automatically searched "
            "next to the trajectory file."
        ),
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Optional output PNG path."
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # PLOT
    # ========================================================

    plot_trajectory_3d(
        trajectory_file=args.trajectory,
        obstacle_file=args.obstacles,
        goal_file=args.goal,
        output_file=args.output,
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()

#Run the script from the command line with the following command:
# python -m visualization.plot_trajectory_3d "paths\PPO2\evaluation\episode_4.npy"