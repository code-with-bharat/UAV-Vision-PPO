import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from stable_baselines3 import PPO

from env.uav_navigation_env import UAVNavigationEnv


# ============================================================
# UNSEEN / RANDOMIZED ENVIRONMENT EVALUATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PPO8_MODEL = PROJECT_ROOT / "models" / "PPO8" / "ppo_uav_rgb.zip"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "paths"
    / "PPO8"
    / "unseen_evaluation"
)

PLOT_DIR = OUTPUT_DIR / "plots"

NUM_EPISODES = 50
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
NUMBER_OF_OBSTACLES = 8
MAX_STEPS = 500

# PPO8 was trained using seed 42.
# These seeds are deliberately separate from the normal evaluation
# seeds and are used to generate new randomized environments.
UNSEEN_SEEDS = [2000 + episode for episode in range(1, NUM_EPISODES + 1)]


def get_obstacle_data(env):
    """Read simulator obstacle geometry for visualization only."""
    return env.world.get_obstacle_data()


def draw_obstacles(ax, obstacles):
    """Draw obstacle footprints on the XY trajectory plot."""
    for index, obstacle in enumerate(obstacles, start=1):
        position = obstacle["position"]
        half_extents = obstacle["half_extents"]

        x = position[0] - half_extents[0]
        y = position[1] - half_extents[1]

        rectangle = Rectangle(
            (x, y),
            2.0 * half_extents[0],
            2.0 * half_extents[1],
            fill=False,
            linewidth=1.5,
            label="Obstacle" if index == 1 else None,
        )

        ax.add_patch(rectangle)


def plot_trajectory(
    trajectory,
    goal_position,
    obstacles,
    episode_number,
):
    """Save a 2D XY trajectory plot."""
    figure = plt.figure(figsize=(10, 8))
    ax = figure.gca()

    draw_obstacles(ax, obstacles)

    ax.plot(
        trajectory[:, 0],
        trajectory[:, 1],
        linewidth=2,
        label="Drone trajectory",
    )

    ax.scatter(
        trajectory[0, 0],
        trajectory[0, 1],
        marker="o",
        s=100,
        label="Start",
        zorder=5,
    )

    ax.scatter(
        goal_position[0],
        goal_position[1],
        marker="*",
        s=200,
        label="Goal",
        zorder=5,
    )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title(
        f"PPO8 Unseen Environment - Episode {episode_number}"
    )

    ax.legend()
    ax.grid(True)
    ax.axis("equal")

    plot_file = PLOT_DIR / f"episode_{episode_number}.png"

    figure.savefig(
        plot_file,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_episode_data(
    episode_number,
    trajectory,
    goal_position,
    obstacles,
):
    """Save trajectory, goal and simulator obstacle data."""
    np.save(
        OUTPUT_DIR / f"episode_{episode_number}.npy",
        np.asarray(trajectory, dtype=np.float32),
    )

    np.save(
        OUTPUT_DIR / f"episode_{episode_number}_goal.npy",
        np.asarray(goal_position, dtype=np.float32),
    )

    obstacle_array = []

    for obstacle in obstacles:
        obstacle_array.append(
            np.concatenate(
                [
                    np.asarray(
                        obstacle["position"],
                        dtype=np.float32,
                    ),
                    np.asarray(
                        obstacle["half_extents"],
                        dtype=np.float32,
                    ),
                ]
            )
        )

    np.save(
        OUTPUT_DIR / f"episode_{episode_number}_obstacles.npy",
        np.asarray(obstacle_array, dtype=np.float32),
    )


def evaluate_episode(model, episode_number, seed):
    """
    Evaluate PPO8 on one newly randomized environment.

    IMPORTANT:
    Obstacle coordinates are collected only after creating the
    environment and are used for visualization/evaluation.
    They are NEVER passed to model.predict().
    """

    env = UAVNavigationEnv(
        gui=True,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        number_of_obstacles=NUMBER_OF_OBSTACLES,
        seed=seed,
        max_steps=MAX_STEPS,
    )

    try:
        observation, info = env.reset()

        if not isinstance(observation, dict):
            raise TypeError(
                "Expected dictionary observation."
            )

        if set(observation.keys()) != {"image", "goal"}:
            raise KeyError(
                "PPO8 observation must contain only "
                "'image' and 'goal'."
            )

        if observation["image"].shape != (
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
            3,
        ):
            raise ValueError(
                f"Unexpected image shape: "
                f"{observation['image'].shape}"
            )

        if observation["goal"].shape != (3,):
            raise ValueError(
                f"Unexpected goal shape: "
                f"{observation['goal'].shape}"
            )

        obstacles = get_obstacle_data(env)

        if len(obstacles) != NUMBER_OF_OBSTACLES:
            raise RuntimeError(
                f"Expected {NUMBER_OF_OBSTACLES} obstacles, "
                f"found {len(obstacles)}."
            )

        start_position = np.asarray(
            info["drone_position"],
            dtype=np.float32,
        )

        goal_position = np.asarray(
            info["goal_position"],
            dtype=np.float32,
        )

        trajectory = [start_position]

        minimum_distance = float(
            info["distance_to_goal"]
        )

        terminated = False
        truncated = False

        for step in range(MAX_STEPS):
            # PPO receives ONLY:
            #   observation["image"]
            #   observation["goal"]
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            action = int(action)

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(action)

            position = np.asarray(
                info["drone_position"],
                dtype=np.float32,
            )

            trajectory.append(position)

            current_distance = float(
                info["distance_to_goal"]
            )

            minimum_distance = min(
                minimum_distance,
                current_distance,
            )

            if terminated or truncated:
                break

            time.sleep(0.01)

        trajectory = np.asarray(
            trajectory,
            dtype=np.float32,
        )

        if len(trajectory) > 1:
            path_length = float(
                np.sum(
                    np.linalg.norm(
                        np.diff(
                            trajectory,
                            axis=0,
                        ),
                        axis=1,
                    )
                )
            )
        else:
            path_length = 0.0

        result = {
            "goal_reached": bool(info["goal_reached"]),
            "collision": bool(info["collision"]),
            "truncated": bool(truncated),
            "terminated": bool(terminated),
            "distance_to_goal": float(
                info["distance_to_goal"]
            ),
            "minimum_distance_to_goal": float(
                minimum_distance
            ),
            "episode_steps": len(trajectory) - 1,
            "path_length": path_length,
        }

        save_episode_data(
            episode_number,
            trajectory,
            goal_position,
            obstacles,
        )

        plot_trajectory(
            trajectory,
            goal_position,
            obstacles,
            episode_number,
        )

        return result

    finally:
        env.close()


def main():
    print()
    print("=" * 70)
    print("PPO8 - UNSEEN RANDOMIZED ENVIRONMENT EVALUATION")
    print("=" * 70)

    if not PPO8_MODEL.exists():
        raise FileNotFoundError(
            f"PPO8 model not found:\n{PPO8_MODEL}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Model:")
    print(PPO8_MODEL)

    print()
    print("Training/reference seed:")
    print("42")

    print()
    print("Unseen evaluation seeds:")
    print(
        f"{UNSEEN_SEEDS[0]} to {UNSEEN_SEEDS[-1]}"
    )

    print()
    print("Episodes:")
    print(NUM_EPISODES)

    print()
    print("Loading PPO8...")
    model = PPO.load(str(PPO8_MODEL))
    print("PPO8 loaded successfully.")

    results = []

    for episode_number, seed in enumerate(
        UNSEEN_SEEDS,
        start=1,
    ):
        print()
        print("=" * 70)
        print(
            f"UNSEEN EPISODE {episode_number}"
            f" | seed={seed}"
        )
        print("=" * 70)

        result = evaluate_episode(
            model,
            episode_number,
            seed,
        )

        results.append(result)

        if result["goal_reached"]:
            outcome = "GOAL REACHED"
        elif result["collision"]:
            outcome = "COLLISION"
        elif result["truncated"]:
            outcome = "MAXIMUM STEPS"
        else:
            outcome = "OTHER"

        print(f"Result: {outcome}")
        print(
            f"Final distance: "
            f"{result['distance_to_goal']:.3f} m"
        )
        print(
            f"Minimum distance: "
            f"{result['minimum_distance_to_goal']:.3f} m"
        )
        print(
            f"Path length: "
            f"{result['path_length']:.3f} m"
        )
        print(
            f"Steps: "
            f"{result['episode_steps']}"
        )

    successful = sum(
        result["goal_reached"]
        for result in results
    )

    collisions = sum(
        result["collision"]
        for result in results
    )

    maximum_steps = sum(
        result["truncated"]
        and not result["goal_reached"]
        and not result["collision"]
        for result in results
    )

    other = sum(
        result["terminated"]
        and not result["goal_reached"]
        and not result["collision"]
        and not result["truncated"]
        for result in results
    )

    average_final_distance = float(
        np.mean(
            [
                result["distance_to_goal"]
                for result in results
            ]
        )
    )

    average_minimum_distance = float(
        np.mean(
            [
                result["minimum_distance_to_goal"]
                for result in results
            ]
        )
    )

    average_path_length = float(
        np.mean(
            [
                result["path_length"]
                for result in results
            ]
        )
    )

    average_steps = float(
        np.mean(
            [
                result["episode_steps"]
                for result in results
            ]
        )
    )

    print()
    print("=" * 70)
    print("UNSEEN ENVIRONMENT EVALUATION SUMMARY")
    print("=" * 70)

    print()
    print("Model evaluated:")
    print(" PPO8")

    print()
    print("Episodes:")
    print(NUM_EPISODES)

    print()
    print("Goals reached:")
    print(successful)

    print()
    print("Collisions:")
    print(collisions)

    print()
    print("Maximum-step terminations:")
    print(maximum_steps)

    print()
    print("Other terminations:")
    print(other)

    print()
    print("Success rate:")
    print(
        f"{(successful / NUM_EPISODES) * 100:.2f}%"
    )

    print()
    print("Collision rate:")
    print(
        f"{(collisions / NUM_EPISODES) * 100:.2f}%"
    )

    print()
    print("Average final distance:")
    print(
        f"{average_final_distance:.3f} m"
    )

    print()
    print("Average minimum distance:")
    print(
        f"{average_minimum_distance:.3f} m"
    )

    print()
    print("Average path length:")
    print(
        f"{average_path_length:.3f} m"
    )

    print()
    print("Average episode steps:")
    print(
        f"{average_steps:.1f}"
    )

    print()
    print("Unseen evaluation paths:")
    print(OUTPUT_DIR)

    print()
    print("Unseen evaluation plots:")
    print(PLOT_DIR)

    print()
    print("=" * 70)
    print("UNSEEN ENVIRONMENT EVALUATION FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
