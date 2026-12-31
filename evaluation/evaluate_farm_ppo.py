from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from training.run_utils import (
    find_latest_completed_model,
    get_environment_class,
    parse_run_number,
    resolve_checkpoint_path,
)

NUM_EPISODES = 50
SEEN_SEEDS = range(1001, 1051)
UNSEEN_SEEDS = range(2001, 2051)
IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128
DEFAULT_MAX_STEPS = 1800

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PATHS_DIR = PROJECT_ROOT / "paths"


def get_waypoints(env) -> np.ndarray:
    return np.asarray(env.waypoint_mission._waypoints, dtype=np.float32).copy()


def get_obstacle_array(env) -> np.ndarray:
    rows = []
    for obstacle in env.world.get_obstacle_data():
        p = np.asarray(obstacle["position"], dtype=np.float32)
        h = np.asarray(obstacle["half_extents"], dtype=np.float32)
        if p.shape == (3,) and h.shape == (3,):
            rows.append(np.concatenate([p, h]))
    return np.asarray(rows, dtype=np.float32) if rows else np.empty((0, 6), dtype=np.float32)


def path_length(trajectory: np.ndarray) -> float:
    if len(trajectory) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(trajectory, axis=0), axis=1).sum())


def plot_trajectory(trajectory, waypoints, obstacles, episode, model_name, output_file, complete, collision):
    fig, ax = plt.subplots(figsize=(11, 9))
    for x, y, _, hx, hy, _ in obstacles:
        ax.add_patch(plt.Rectangle((x - hx, y - hy), 2 * hx, 2 * hy, fill=False, linewidth=1.0))
    if len(trajectory):
        ax.plot(trajectory[:, 0], trajectory[:, 1], linewidth=2, label=f"{model_name} trajectory")
        ax.scatter(trajectory[0, 0], trajectory[0, 1], s=100, marker="o", label="Start", zorder=5)
    if len(waypoints):
        ax.plot(waypoints[:, 0], waypoints[:, 1], "--", linewidth=1.2, label="Mission waypoints")
        ax.scatter(waypoints[:, 0], waypoints[:, 1], marker="*", s=130, label="Waypoints", zorder=5)
        for i, wp in enumerate(waypoints, 1):
            ax.annotate(str(i), (wp[0], wp[1]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_title(f"{model_name} Episode {episode:03d} | Mission={'COMPLETE' if complete else 'INCOMPLETE'} | Collision={collision}")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.grid(True)
    ax.axis("equal")
    ax.legend()
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_episode(model, env_class, episode_number, seed, output_dir, model_name, max_steps):
    env = env_class(
        gui=False,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        seed=seed,
        max_steps=max_steps,
    )
    try:
        obs, info = env.reset()
        if set(obs.keys()) != {"image", "goal"}:
            raise ValueError(f"Unexpected observation keys: {obs.keys()}")
        if obs["image"].shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
            raise ValueError(f"Unexpected image shape: {obs['image'].shape}")
        if obs["goal"].shape != (3,):
            raise ValueError(f"Unexpected goal shape: {obs['goal'].shape}")

        waypoints = get_waypoints(env)
        obstacles = get_obstacle_array(env)
        trajectory = [np.asarray(info["drone_position"], dtype=np.float32).copy()]
        rewards = []
        min_goal = float("inf")
        min_clearance = float("inf")
        collision = False
        complete = False
        waypoint_count = 0

        while True:
            # Policy receives only obs (RGB image + relative goal); NO obstacle coordinates
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            rewards.append(float(reward))
            trajectory.append(np.asarray(info["drone_position"], dtype=np.float32).copy())
            min_goal = min(min_goal, float(info["distance_to_goal"]))
            min_clearance = min(min_clearance, float(info["nearest_obstacle_clearance"]))
            if info["waypoint_reached"]:
                waypoint_count += 1
            collision = collision or bool(info["collision"])
            complete = complete or bool(info["mission_complete"])
            if terminated or truncated:
                break

        trajectory = np.asarray(trajectory, dtype=np.float32)
        steps = int(info["step"])
        result = {
            "episode": episode_number,
            "seed": seed,
            "mission_complete": complete,
            "collision": collision,
            "maximum_step_failure": bool(truncated and not complete and not collision),
            "waypoints_completed": int(min(waypoint_count, len(waypoints))),
            "waypoints_total": int(len(waypoints)),
            "episode_steps": steps,
            "final_distance_m": float(info["distance_to_goal"]),
            "minimum_distance_to_goal_m": float(min_goal),
            "path_length_m": path_length(trajectory),
            "minimum_obstacle_clearance_m": float(min_clearance),
            "total_reward": float(np.sum(rewards)),
        }

        stem = f"episode_{episode_number:03d}"
        np.save(output_dir / f"{stem}.npy", trajectory)
        np.save(output_dir / f"{stem}_obstacles.npy", obstacles)
        np.save(output_dir / f"{stem}_waypoints.npy", waypoints)
        plot_trajectory(
            trajectory,
            waypoints,
            obstacles,
            episode_number,
            model_name,
            output_dir / f"{stem}.png",
            complete,
            collision,
        )
        return result
    finally:
        env.close()


def evaluate_set(
    model,
    env_class,
    model_name: str,
    evaluation_type: str,
    seeds,
    max_steps: int,
    base_output_dir: Path,
    model_file_path: Path,
):
    output_dir = base_output_dir / evaluation_type
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds)
    print("\n" + "=" * 72)
    print(f"FARM {evaluation_type.upper()}-ENVIRONMENT EVALUATION")
    print("=" * 72)
    print(f"Model: {model_name}")
    print(f"File:  {model_file_path.name}")
    print(f"Output: {output_dir}")
    print(f"Episodes: {len(seeds)}\n")

    results = []
    for i, seed in enumerate(seeds, 1):
        print(f"[{i}/{len(seeds)}] seed={seed}", flush=True)
        r = evaluate_episode(
            model=model,
            env_class=env_class,
            episode_number=i,
            seed=seed,
            output_dir=output_dir,
            model_name=model_name,
            max_steps=max_steps,
        )
        results.append(r)
        print(
            f"Mission={r['mission_complete']} | "
            f"Waypoints={r['waypoints_completed']}/{r['waypoints_total']} | "
            f"Collision={r['collision']} | Steps={r['episode_steps']} | "
            f"Path={r['path_length_m']:.2f} m"
        )

    n = len(results)
    completed = sum(r["mission_complete"] for r in results)
    collisions = sum(r["collision"] for r in results)
    max_step_fails = sum(r["maximum_step_failure"] for r in results)
    wp_done = sum(r["waypoints_completed"] for r in results)
    wp_total = sum(r["waypoints_total"] for r in results)
    summary = {
        "model": model_name,
        "checkpoint_file": model_file_path.name,
        "checkpoint_path": str(model_file_path),
        "evaluation_type": evaluation_type,
        "missions_tested": n,
        "missions_completed": completed,
        "mission_success_rate_percent": completed / n * 100.0,
        "collisions": collisions,
        "collision_rate_percent": collisions / n * 100.0,
        "maximum_step_failures": max_step_fails,
        "maximum_step_failure_rate_percent": max_step_fails / n * 100.0,
        "waypoints_completed_total": wp_done,
        "waypoints_total": wp_total,
        "waypoint_completion_rate_percent": wp_done / wp_total * 100.0 if wp_total else 0.0,
        "average_final_distance_m": float(np.mean([r["final_distance_m"] for r in results])),
        "average_minimum_distance_to_goal_m": float(np.mean([r["minimum_distance_to_goal_m"] for r in results])),
        "average_path_length_m": float(np.mean([r["path_length_m"] for r in results])),
        "average_steps": float(np.mean([r["episode_steps"] for r in results])),
        "average_minimum_obstacle_clearance_m": float(np.mean([r["minimum_obstacle_clearance_m"] for r in results])),
        "average_total_reward": float(np.mean([r["total_reward"] for r in results])),
        "seed_range": [min(seeds), max(seeds)],
        "episodes": results,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print(f"FARM {evaluation_type.upper()} EVALUATION SUMMARY")
    print("=" * 72)
    for key in [
        "model",
        "checkpoint_file",
        "evaluation_type",
        "missions_tested",
        "missions_completed",
        "mission_success_rate_percent",
        "collisions",
        "collision_rate_percent",
        "maximum_step_failures",
        "waypoints_completed_total",
        "waypoints_total",
        "waypoint_completion_rate_percent",
        "average_final_distance_m",
        "average_minimum_distance_to_goal_m",
        "average_path_length_m",
        "average_steps",
        "average_minimum_obstacle_clearance_m",
        "average_total_reward",
    ]:
        print(f"{key}: {summary[key]}")
    print(f"\nResults saved to: {output_dir}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Unified Farm PPO Evaluator")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to evaluate (e.g., FarmPPO2, FarmPPO3). If omitted, automatically selects the latest valid completed model.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Explicit path to a checkpoint .zip file to evaluate (e.g., models/FarmPPO4/checkpoints/farmppo4_2250000_steps.zip).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Custom base output directory. For checkpoints, defaults to paths/<model_name>/checkpoints_evaluation/<checkpoint_stem>.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"Maximum steps per episode. Defaults to {DEFAULT_MAX_STEPS} (or 1500 for FarmPPO2).",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=NUM_EPISODES,
        help=f"Number of episodes for seen and unseen sets (default: {NUM_EPISODES}).",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("UNIFIED FARM PPO EVALUATION")
    print("=" * 72)

    if args.checkpoint:
        model_path, model_name = resolve_checkpoint_path(
            args.checkpoint,
            models_dir=MODELS_DIR,
            project_root=PROJECT_ROOT,
        )
        print(f"User-specified checkpoint: {model_path}")
        print(f"Associated model run:     {model_name}")
        if args.output_dir:
            base_output_dir = Path(args.output_dir)
        else:
            base_output_dir = PATHS_DIR / model_name / "checkpoints_evaluation" / model_path.stem
    elif args.model:
        model_name = args.model
        model_dir = MODELS_DIR / model_name
        model_path = model_dir / "farm_ppo_final.zip"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Requested model not found: {model_path}. "
                "Ensure training completed and farm_ppo_final.zip was saved."
            )
        print(f"User-specified model: {model_name}")
        base_output_dir = Path(args.output_dir) if args.output_dir else PATHS_DIR / model_name / "evaluation"
    else:
        run_num, model_path, model_name = find_latest_completed_model(MODELS_DIR, prefix="FarmPPO")
        print(f"Automatically selected latest completed model: {model_name}")
        base_output_dir = Path(args.output_dir) if args.output_dir else PATHS_DIR / model_name / "evaluation"

    env_class, env_version = get_environment_class(model_name)
    print(f"Model path          : {model_path}")
    print(f"Environment version : {env_version}")
    print(f"Output directory    : {base_output_dir}")
    print("PyBullet GUI        : OFF")
    print("Matplotlib          : Agg")

    max_steps = args.max_steps
    if max_steps is None:
        num = parse_run_number(model_name, "FarmPPO")
        max_steps = 1500 if (num is not None and num <= 2) else DEFAULT_MAX_STEPS

    print(f"Episode max steps   : {max_steps}")
    print("=" * 72)

    model = PPO.load(str(model_path), device="auto")

    seen_seeds = list(SEEN_SEEDS)[: args.num_episodes]
    unseen_seeds = list(UNSEEN_SEEDS)[: args.num_episodes]

    seen = evaluate_set(
        model=model,
        env_class=env_class,
        model_name=model_name,
        evaluation_type="seen",
        seeds=seen_seeds,
        max_steps=max_steps,
        base_output_dir=base_output_dir,
        model_file_path=model_path,
    )
    unseen = evaluate_set(
        model=model,
        env_class=env_class,
        model_name=model_name,
        evaluation_type="unseen",
        seeds=unseen_seeds,
        max_steps=max_steps,
        base_output_dir=base_output_dir,
        model_file_path=model_path,
    )

    combined_file = base_output_dir / "combined_summary.json"
    combined_file.parent.mkdir(parents=True, exist_ok=True)
    with combined_file.open("w", encoding="utf-8") as f:
        json.dump({
            "model": model_name,
            "checkpoint_file": model_path.name,
            "checkpoint_path": str(model_path),
            "seen": seen,
            "unseen": unseen,
        }, f, indent=2)

    print("\n" + "=" * 72)
    print("FARM PPO EVALUATION COMPLETE")
    print("=" * 72)
    print(f"Seen:     {base_output_dir / 'seen' / 'summary.json'}")
    print(f"Unseen:   {base_output_dir / 'unseen' / 'summary.json'}")
    print(f"Combined: {combined_file}")


if __name__ == "__main__":
    main()
