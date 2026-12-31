"""
FarmPPO unseen/randomized-farm evaluation.

Filename: evaluation/evaluate_farm_unseen.py
Required packages: same as evaluate_farm_ppo.py; no new package.

Uses a disjoint seed range from the seen evaluation:
    2001 ... 2050

The farm environment remains the same architecture. Only the deterministic
random seed is changed so the evaluator tests layouts not used by the seen set.
"""

import json
from pathlib import Path

from stable_baselines3 import PPO

from evaluation.evaluate_farm_ppo import (
    NUM_EPISODES,
    PATHS_DIR,
    find_farm_model,
    evaluate_episode,
    aggregate,
)


UNSEEN_SEED_START = 2001


def main():
    run_number, model_path = find_farm_model()
    run_name = f"FarmPPO{run_number}"

    evaluation_dir = PATHS_DIR / run_name / "evaluation" / "unseen"
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("FarmPPO UNSEEN/RANDOMIZED FARM EVALUATION")
    print("=" * 72)
    print(f"Model: {model_path}")
    print(f"Output: {evaluation_dir}")
    print(f"Episodes: {NUM_EPISODES}")
    print(f"Seeds: {UNSEEN_SEED_START} - {UNSEEN_SEED_START + NUM_EPISODES - 1}")

    model = PPO.load(str(model_path))

    results = []
    for episode in range(1, NUM_EPISODES + 1):
        seed = UNSEEN_SEED_START + episode - 1
        print(f"\n[{episode}/{NUM_EPISODES}] unseen seed={seed}")

        result = evaluate_episode(
            model=model,
            episode_number=episode,
            seed=seed,
            out_dir=evaluation_dir,
            gui=False,
        )
        result["evaluation_type"] = "unseen"
        results.append(result)

        print(
            f"Mission={result['mission_complete']} | "
            f"Waypoints={result['waypoints_completed']}/{result['waypoints_total']} | "
            f"Collision={result['collision']} | "
            f"Steps={result['episode_steps']} | "
            f"Path={result['path_length']:.2f} m"
        )

    summary = aggregate(results)
    summary["evaluation_type"] = "unseen"
    summary["seed_range"] = [
        UNSEEN_SEED_START,
        UNSEEN_SEED_START + NUM_EPISODES - 1,
    ]

    (evaluation_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 72)
    print("FARM UNSEEN EVALUATION SUMMARY")
    print("=" * 72)
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nResults saved to: {evaluation_dir}")


if __name__ == "__main__":
    main()
