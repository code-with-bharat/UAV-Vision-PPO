import time
from pathlib import Path

import pybullet as p
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from stable_baselines3 import PPO

from env.uav_navigation_env import UAVNavigationEnv


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
PATHS_DIR = PROJECT_ROOT / "paths"


# ============================================================
# EVALUATION CONFIGURATION
# ============================================================

NUM_EPISODES = 50

IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128

NUMBER_OF_OBSTACLES = 8

MAX_STEPS = 500


# ============================================================
# FIND LATEST PPO MODEL
# ============================================================

def find_latest_model():
    """
    Find the highest-numbered PPO run containing
    ppo_uav_rgb.zip.
    """

    model_runs = []

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            "Models directory does not exist."
        )

    for directory in MODEL_DIR.iterdir():

        if (
            directory.is_dir()
            and directory.name.startswith("PPO")
        ):

            number = directory.name[3:]

            if number.isdigit():

                model_file = (
                    directory
                    / "ppo_uav_rgb.zip"
                )

                if model_file.exists():

                    model_runs.append(
                        (
                            int(number),
                            model_file,
                        )
                    )

    if not model_runs:

        raise FileNotFoundError(
            "No trained PPO model was found "
            "in the models directory."
        )

    model_runs.sort(
        key=lambda item: item[0]
    )

    return model_runs[-1]


# ============================================================
# EXTRACT OBSTACLE DATA
# ============================================================

def get_obstacle_data(env):
    """
    Extract exact obstacle information from VisionWorld.

    IMPORTANT:
    This information is used ONLY for:
        - evaluation
        - visualization
        - debugging

    It is NEVER passed to PPO.
    """

    world = env.world

    # --------------------------------------------------------
    # Preferred method
    # --------------------------------------------------------

    if hasattr(
        world,
        "get_obstacle_data",
    ):

        obstacles = (
            world.get_obstacle_data()
        )

        cleaned_obstacles = []

        for obstacle in obstacles:

            cleaned_obstacles.append(
                {
                    "position": np.asarray(
                        obstacle["position"],
                        dtype=np.float32,
                    ),

                    "half_extents": np.asarray(
                        obstacle["half_extents"],
                        dtype=np.float32,
                    ),

                    "orientation": np.asarray(
                        obstacle.get(
                            "orientation",
                            [0.0, 0.0, 0.0, 1.0],
                        ),
                        dtype=np.float32,
                    ),
                }
            )

        return cleaned_obstacles

    # --------------------------------------------------------
    # Fallback method
    # --------------------------------------------------------

    obstacles = []

    for obstacle_id in world.obstacle_ids:

        position, orientation = (
            p.getBasePositionAndOrientation(
                obstacle_id,
                physicsClientId=world.client,
            )
        )

        visual_data = (
            p.getVisualShapeData(
                obstacle_id,
                physicsClientId=world.client,
            )
        )

        if not visual_data:
            continue

        dimensions = np.asarray(
            visual_data[0][3],
            dtype=np.float32,
        )

        # PyBullet reports full dimensions.
        # Convert to half-extents.

        half_extents = (
            dimensions / 2.0
        )

        obstacles.append(
            {
                "position": np.asarray(
                    position,
                    dtype=np.float32,
                ),

                "half_extents": (
                    half_extents
                ),

                "orientation": np.asarray(
                    orientation,
                    dtype=np.float32,
                ),
            }
        )

    return obstacles


# ============================================================
# SAVE OBSTACLE DATA
# ============================================================

def save_obstacle_data(
    obstacles,
    obstacle_file,
):
    """
    Save obstacle information as:

        [x, y, z, half_x, half_y, half_z]
    """

    obstacle_array = []

    for obstacle in obstacles:

        obstacle_array.append(
            np.concatenate(
                [
                    obstacle["position"],
                    obstacle["half_extents"],
                ]
            )
        )

    obstacle_array = np.asarray(
        obstacle_array,
        dtype=np.float32,
    )

    np.save(
        obstacle_file,
        obstacle_array,
    )


# ============================================================
# SAVE GOAL DATA
# ============================================================

def save_goal_data(
    goal_position,
    goal_file,
):
    """
    Save the goal position for this episode.

    Format:

        [goal_x, goal_y, goal_z]
    """

    goal_array = np.asarray(
        goal_position,
        dtype=np.float32,
    )

    np.save(
        goal_file,
        goal_array,
    )


# ============================================================
# EVALUATE ONE EPISODE
# ============================================================

def evaluate_episode(
    model,
    episode_number,
    evaluation_path_dir,
):

    env = UAVNavigationEnv(
        gui=True,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        number_of_obstacles=NUMBER_OF_OBSTACLES,
        seed=1000 + episode_number,
        max_steps=MAX_STEPS,
    )

    observation, info = env.reset()

    # ========================================================
    # VERIFY PHASE 5 OBSERVATION
    # ========================================================

    if not isinstance(
        observation,
        dict,
    ):

        env.close()

        raise TypeError(
            "Phase 5 evaluation expected "
            "a dictionary observation."
        )

    if (
        "image" not in observation
        or "goal" not in observation
    ):

        env.close()

        raise KeyError(
            "Phase 5 observation must contain "
            "the 'image' and 'goal' components."
        )

    if observation["image"].shape != (
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
        3,
    ):

        env.close()

        raise ValueError(
            "Unexpected image shape: "
            f"{observation['image'].shape}"
        )

    if observation["goal"].shape != (3,):

        env.close()

        raise ValueError(
            "Unexpected goal-vector shape: "
            f"{observation['goal'].shape}"
        )

    # ========================================================
    # EXTRACT OBSTACLES
    # ========================================================

    obstacles = get_obstacle_data(
        env
    )

    print()
    print("Obstacles detected:")
    print(len(obstacles))

    if len(obstacles) != NUMBER_OF_OBSTACLES:

        env.close()

        raise RuntimeError(
            f"Expected "
            f"{NUMBER_OF_OBSTACLES} obstacles, "
            f"but found {len(obstacles)}."
        )

    for index, obstacle in enumerate(
        obstacles,
        start=1,
    ):

        position = obstacle[
            "position"
        ]

        half_extents = obstacle[
            "half_extents"
        ]

        print(
            f"  Obstacle {index}: "
            f"position=("
            f"{position[0]:.2f}, "
            f"{position[1]:.2f}, "
            f"{position[2]:.2f}) | "
            f"half_extents=("
            f"{half_extents[0]:.2f}, "
            f"{half_extents[1]:.2f}, "
            f"{half_extents[2]:.2f})"
        )

    # ========================================================
    # TRAJECTORY
    # ========================================================

    trajectory = []

    start_position = info[
        "drone_position"
    ]

    goal_position = info[
        "goal_position"
    ]

    trajectory.append(
        start_position
    )

    # ========================================================
    # INITIAL DISTANCE
    # ========================================================

    initial_distance = float(
        info["distance_to_goal"]
    )

    minimum_distance_to_goal = (
        initial_distance
    )

    # ========================================================
    # EPISODE INFORMATION
    # ========================================================

    print()
    print("=" * 70)
    print(
        f"EPISODE {episode_number}"
    )
    print("=" * 70)

    print()
    print("Start position:")
    print(start_position)

    print()
    print("Goal position:")
    print(goal_position)

    print()
    print("Initial distance:")
    print(
        info["distance_to_goal"]
    )

    print()
    print("Initial relative goal vector:")
    print(
        observation["goal"]
    )

    print()
    print("Observation:")
    print(
        "  Image:",
        observation["image"].shape,
    )

    print(
        "  Goal:",
        observation["goal"].shape,
    )

    # ========================================================
    # TERMINATION FLAGS
    # ========================================================

    terminated = False
    truncated = False

    try:

        # ====================================================
        # RUN EPISODE
        # ====================================================

        for step in range(
            MAX_STEPS
        ):

            # ------------------------------------------------
            # PPO INPUT
            # ------------------------------------------------

            action, _ = (
                model.predict(
                    observation,
                    deterministic=True,
                )
            )

            action = int(action)

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(
                action
            )

            position = info[
                "drone_position"
            ]

            trajectory.append(
                position
            )

            # ------------------------------------------------
            # Track minimum distance
            # ------------------------------------------------

            current_distance = float(
                info["distance_to_goal"]
            )

            if (
                current_distance
                < minimum_distance_to_goal
            ):
                minimum_distance_to_goal = (
                    current_distance
                )

            # ------------------------------------------------
            # Print every 10 steps
            # ------------------------------------------------

            if step % 10 == 0:

                print(
                    f"Step: {step:03d} | "
                    f"Action: {action} | "
                    f"Position: "
                    f"({position[0]:.2f}, "
                    f"{position[1]:.2f}, "
                    f"{position[2]:.2f}) | "
                    f"Distance: "
                    f"{current_distance:.2f} | "
                    f"Reward: "
                    f"{reward:.3f} | "
                    f"Collision: "
                    f"{info['collision']} | "
                    f"Goal: "
                    f"{info['goal_reached']}"
                )

            # ------------------------------------------------
            # Stop episode
            # ------------------------------------------------

            if (
                terminated
                or truncated
            ):

                break

            time.sleep(
                0.02
            )

        # ====================================================
        # CONVERT TRAJECTORY
        # ====================================================

        trajectory = np.asarray(
            trajectory,
            dtype=np.float32,
        )

        # ====================================================
        # SAVE TRAJECTORY
        # ====================================================

        trajectory_file = (
            evaluation_path_dir
            / f"episode_{episode_number}.npy"
        )

        np.save(
            trajectory_file,
            trajectory,
        )

        print()
        print(
            "Trajectory saved to:"
        )
        print(
            trajectory_file
        )

        # ====================================================
        # SAVE OBSTACLE DATA
        # ====================================================

        obstacle_file = (
            evaluation_path_dir
            / (
                f"episode_{episode_number}"
                f"_obstacles.npy"
            )
        )

        save_obstacle_data(
            obstacles,
            obstacle_file,
        )

        print()
        print(
            "Obstacle data saved to:"
        )
        print(
            obstacle_file
        )

        # ====================================================
        # SAVE GOAL DATA
        # ====================================================

        goal_file = (
            evaluation_path_dir
            / (
                f"episode_{episode_number}"
                f"_goal.npy"
            )
        )

        save_goal_data(
            goal_position,
            goal_file,
        )

        print()
        print(
            "Goal data saved to:"
        )
        print(
            goal_file
        )

        # ====================================================
        # RESULT
        # ====================================================

        print()
        print(
            "Episode finished."
        )

        if info["collision"]:

            print(
                "Result: COLLISION"
            )

        elif info["goal_reached"]:

            print(
                "Result: GOAL REACHED"
            )

        elif truncated:

            print(
                "Result: MAXIMUM STEPS"
            )

        else:

            print(
                "Result: TERMINATED"
            )

        print()
        print(
            "Final position:"
        )

        print(
            info["drone_position"]
        )

        print()
        print(
            "Final distance:"
        )

        print(
            info["distance_to_goal"]
        )

        print()
        print(
            "Minimum distance to goal:"
        )

        print(
            f"{minimum_distance_to_goal:.3f} m"
        )

        # ====================================================
        # COPY TERMINATION INFORMATION
        # ====================================================

        result_info = dict(
            info
        )

        result_info[
            "truncated"
        ] = bool(
            truncated
        )

        result_info[
            "terminated"
        ] = bool(
            terminated
        )

        result_info[
            "episode_steps"
        ] = (
            len(trajectory) - 1
        )

        # ====================================================
        # PATH LENGTH
        # ====================================================

        if len(trajectory) > 1:

            step_distances = (
                np.linalg.norm(
                    np.diff(
                        trajectory,
                        axis=0,
                    ),
                    axis=1,
                )
            )

            path_length = float(
                np.sum(
                    step_distances
                )
            )

        else:

            path_length = 0.0

        result_info[
            "path_length"
        ] = path_length

        # ====================================================
        # MINIMUM DISTANCE
        # ====================================================

        result_info[
            "minimum_distance_to_goal"
        ] = float(
            minimum_distance_to_goal
        )

        return (
            trajectory,
            np.asarray(
                goal_position,
                dtype=np.float32,
            ),
            obstacles,
            result_info,
        )

    finally:

        env.close()


# ============================================================
# DRAW 2D OBSTACLES
# ============================================================

def draw_obstacles_2d(
    ax,
    obstacles,
):
    """
    Draw the real XY footprint of every obstacle.
    """

    for index, obstacle in enumerate(
        obstacles,
        start=1,
    ):

        position = obstacle[
            "position"
        ]

        half_extents = obstacle[
            "half_extents"
        ]

        x = (
            position[0]
            - half_extents[0]
        )

        y = (
            position[1]
            - half_extents[1]
        )

        width = (
            2.0
            * half_extents[0]
        )

        height = (
            2.0
            * half_extents[1]
        )

        rectangle = Rectangle(
            (x, y),
            width,
            height,
            fill=False,
            linewidth=1.5,
            label=(
                "Obstacle"
                if index == 1
                else None
            ),
        )

        ax.add_patch(
            rectangle
        )


# ============================================================
# PLOT 2D TRAJECTORY
# ============================================================

def plot_trajectory(
    trajectory,
    goal_position,
    obstacles,
    episode_number,
    plot_directory,
):
    """
    Create and SAVE the 2D XY trajectory plot.

    IMPORTANT:
    The plot is NOT displayed.

    Evaluation continues automatically
    to the next episode.
    """

    trajectory = np.asarray(
        trajectory
    )

    figure = plt.figure(
        figsize=(10, 8)
    )

    ax = figure.gca()

    # ========================================================
    # OBSTACLES
    # ========================================================

    draw_obstacles_2d(
        ax,
        obstacles,
    )

    # ========================================================
    # DRONE TRAJECTORY
    # ========================================================

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        linewidth=2,
        label="Drone trajectory",
    )

    # ========================================================
    # START
    # ========================================================

    ax.scatter(
        trajectory[0, 0],
        trajectory[0, 1],
        marker="o",
        s=100,
        label="Start",
        zorder=5,
    )

    # ========================================================
    # GOAL
    # ========================================================

    ax.scatter(
        goal_position[0],
        goal_position[1],
        marker="*",
        s=200,
        label="Goal",
        zorder=5,
    )

    # ========================================================
    # LABELS
    # ========================================================

    ax.set_xlabel(
        "X position (m)"
    )

    ax.set_ylabel(
        "Y position (m)"
    )

    ax.set_title(
        f"PPO UAV Navigation - "
        f"Episode {episode_number}"
    )

    ax.legend()

    ax.grid(True)

    ax.axis("equal")

    # ========================================================
    # SAVE ONLY
    # ========================================================

    plot_file = (
        plot_directory
        / f"episode_{episode_number}.png"
    )

    figure.savefig(
        plot_file,
        dpi=150,
        bbox_inches="tight",
    )

    print()
    print(
        "Trajectory plot saved to:"
    )

    print(
        plot_file
    )

    # IMPORTANT:
    # Do NOT use plt.show().
    #
    # Close the figure immediately so
    # evaluation continues automatically.

    plt.close(
        figure
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print(
        "PHASE 5 - "
        "PPO RGB + RELATIVE GOAL EVALUATION"
    )
    print("=" * 70)

    # ========================================================
    # FIND LATEST MODEL
    # ========================================================

    run_number, model_path = (
        find_latest_model()
    )

    run_name = (
        f"PPO{run_number}"
    )

    # ========================================================
    # EVALUATION DIRECTORIES
    # ========================================================

    run_path_dir = (
        PATHS_DIR
        / run_name
    )

    evaluation_path_dir = (
        run_path_dir
        / "evaluation"
    )

    plot_directory = (
        evaluation_path_dir
        / "plots"
    )

    evaluation_path_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # PRINT INFORMATION
    # ========================================================

    print()
    print(
        "Model run:"
    )

    print(
        run_name
    )

    print()
    print(
        "Loading trained PPO model..."
    )

    print()
    print(
        "Model:"
    )

    print(
        model_path
    )

    model = PPO.load(
        str(model_path)
    )

    print()
    print(
        "Model loaded successfully."
    )

    print()
    print(
        "Policy:"
    )

    print(
        model.policy
    )

    print()
    print(
        "Evaluation trajectories "
        "will be saved to:"
    )

    print(
        evaluation_path_dir
    )

    print()
    print(
        "Trajectory plots "
        "will be saved to:"
    )

    print(
        plot_directory
    )

    # ========================================================
    # RUN EVALUATION
    # ========================================================

    results = []

    for episode in range(
        1,
        NUM_EPISODES + 1,
    ):

        (
            trajectory,
            goal_position,
            obstacles,
            info,
        ) = evaluate_episode(
            model=model,
            episode_number=episode,
            evaluation_path_dir=(
                evaluation_path_dir
            ),
        )

        # ----------------------------------------------------
        # SAVE 2D PLOT
        # ----------------------------------------------------

        plot_trajectory(
            trajectory=trajectory,
            goal_position=goal_position,
            obstacles=obstacles,
            episode_number=episode,
            plot_directory=plot_directory,
        )

        results.append(
            info
        )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    successful = sum(
        1
        for result in results
        if result["goal_reached"]
    )

    collisions = sum(
        1
        for result in results
        if result["collision"]
    )

    maximum_steps = sum(
        1
        for result in results
        if result["truncated"]
        and not result["goal_reached"]
        and not result["collision"]
    )

    terminated_other = sum(
        1
        for result in results
        if result["terminated"]
        and not result["goal_reached"]
        and not result["collision"]
        and not result["truncated"]
    )

    # ========================================================
    # AVERAGE FINAL DISTANCE
    # ========================================================

    average_final_distance = float(
        np.mean(
            [
                result[
                    "distance_to_goal"
                ]
                for result in results
            ]
        )
    )

    # ========================================================
    # AVERAGE MINIMUM DISTANCE
    # ========================================================

    average_minimum_distance = float(
        np.mean(
            [
                result[
                    "minimum_distance_to_goal"
                ]
                for result in results
            ]
        )
    )

    # ========================================================
    # AVERAGE PATH LENGTH
    # ========================================================

    average_path_length = float(
        np.mean(
            [
                result[
                    "path_length"
                ]
                for result in results
            ]
        )
    )

    # ========================================================
    # AVERAGE EPISODE STEPS
    # ========================================================

    average_episode_steps = float(
        np.mean(
            [
                result[
                    "episode_steps"
                ]
                for result in results
            ]
        )
    )

    # ========================================================
    # PRINT SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print(
        "EVALUATION SUMMARY"
    )
    print("=" * 70)

    print()
    print(
        "Model evaluated:"
    )

    print(
        run_name
    )

    print()
    print(
        "Episodes:"
    )

    print(
        NUM_EPISODES
    )

    print()
    print(
        "Goals reached:"
    )

    print(
        successful
    )

    print()
    print(
        "Collisions:"
    )

    print(
        collisions
    )

    print()
    print(
        "Maximum-step terminations:"
    )

    print(
        maximum_steps
    )

    print()
    print(
        "Other terminations:"
    )

    print(
        terminated_other
    )

    print()
    print(
        "Success rate:"
    )

    print(
        f"{(successful / NUM_EPISODES) * 100:.2f}%"
    )

    print()
    print(
        "Collision rate:"
    )

    print(
        f"{(collisions / NUM_EPISODES) * 100:.2f}%"
    )

    print()
    print(
        "Average final distance:"
    )

    print(
        f"{average_final_distance:.3f} m"
    )

    print()
    print(
        "Average minimum distance:"
    )

    print(
        f"{average_minimum_distance:.3f} m"
    )

    print()
    print(
        "Average path length:"
    )

    print(
        f"{average_path_length:.3f} m"
    )

    print()
    print(
        "Average episode steps:"
    )

    print(
        f"{average_episode_steps:.1f}"
    )

    print()
    print(
        "Evaluation paths:"
    )

    print(
        evaluation_path_dir
    )

    print()
    print(
        "Evaluation plots:"
    )

    print(
        plot_directory
    )

    print()
    print("=" * 70)
    print(
        "PHASE 5 EVALUATION FINISHED"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()