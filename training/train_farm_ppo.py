"""
FarmPPO3 dedicated training script.

Trains a fresh PPO policy on the P9E agricultural environment.
Uses automatic run detection (targeting FarmPPO3, or the next available run if FarmPPO3 exists).

Observations:
  - image: 128x128x3 uint8
  - goal: normalized relative waypoint vector [dx, dy, dz]
  - Obstacle coordinates are completely hidden from PPO

Rewards:
  - Progress toward current waypoint
  - Intermediate milestone rewards (+15.0 per waypoint)
  - Mission completion bonus (+100.0)
  - Anti-oscillation transition reset (fixes distance-jump penalty bug)
  - Bounded internal obstacle-clearance shaping (<1.2m)
  - Controlled hover penalty
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn

from env.uav_navigation_env_P9E import UAVNavigationEnv
from training.run_utils import (
    get_next_run,
    setup_run_directory,
    resolve_checkpoint_path,
)


TOTAL_TIMESTEPS = 3_000_000

LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
N_EPOCHS = 10

GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5

SEED = 42
CHECKPOINT_FREQUENCY = 50_000

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PATHS_DIR = PROJECT_ROOT / "paths"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
PATHS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_FINETUNE_CHECKPOINT = MODELS_DIR / "FarmPPO4" / "checkpoints" / "farmppo4_2250000_steps.zip"


class FarmTrainingStatsCallback(BaseCallback):
    def __init__(self, run_name: str, verbose: int = 1):
        super().__init__(verbose)
        self.run_name = run_name
        self.episode_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_count += 1
                start_cat = info.get("start_category", "default")
                start_wp = info.get("start_waypoint", 1)
                target_wp = info.get("waypoint_number", "N/A")
                coll = info.get("collision", False)
                complete = info.get("mission_complete", False)
                reward = info["episode"]["r"]
                length = info["episode"]["l"]
                timesteps = self.num_timesteps
                last_ckpt = (timesteps // CHECKPOINT_FREQUENCY) * CHECKPOINT_FREQUENCY
                ckpt_str = f"{self.run_name.lower()}_{last_ckpt}_steps.zip" if last_ckpt > 0 else "None yet"

                if self.episode_count % 5 == 0 or complete or coll:
                    print(
                        f"[{self.run_name}] Ep: {self.episode_count:4d} | "
                        f"Step: {timesteps:6d} | "
                        f"Rew: {reward:7.2f} | "
                        f"Len: {length:4d} | "
                        f"Start: {start_cat} (WP{start_wp}) | "
                        f"Target WP: {target_wp}/16 | "
                        f"Coll: {coll} | "
                        f"Done: {complete} | "
                        f"Latest Ckpt: {ckpt_str}"
                    )

        return True


def make_environment(
    seed: int = SEED,
    max_steps: int = 1800,
    num_waypoints: int = 16,
    mixed_curriculum: bool = False,
    p_full: float = 0.40,
    p_mid: float = 0.30,
    p_late: float = 0.30,
    curriculum_seed: int | None = None,
):
    env = UAVNavigationEnv(
        gui=False,
        image_width=128,
        image_height=128,
        seed=seed,
        max_steps=max_steps,
        num_waypoints=num_waypoints,
        mixed_curriculum=mixed_curriculum,
        p_full=p_full,
        p_mid=p_mid,
        p_late=p_late,
        curriculum_seed=curriculum_seed,
    )
    return Monitor(env)


def train_farm_ppo(
    total_timesteps: int = TOTAL_TIMESTEPS,
    use_curriculum: bool = False,
    resume_from_checkpoint: str | Path | None = None,
    learning_rate: float | None = None,
    run_name_override: str | None = None,
    mixed_curriculum: bool = False,
    fine_tune: bool = False,
    p_full: float = 0.40,
    p_mid: float = 0.30,
    p_late: float = 0.30,
    curriculum_seed: int | None = None,
):
    # Determine the run directory
    if run_name_override:
        run_name = str(run_name_override)
        model_dir = MODELS_DIR / run_name
        print(f"User-specified run name: {run_name}")
        print(f"Output directory:        {model_dir}")
    else:
        run_num, run_name, model_dir = get_next_run(
            MODELS_DIR,
            PATHS_DIR,
            prefix="FarmPPO",
            target_run_number=None,
        )

    dirs = setup_run_directory(model_dir)
    checkpoint_dir = dirs["checkpoint_dir"]
    tensorboard_dir = dirs["tensorboard_dir"]
    evaluation_dir = dirs["evaluation_dir"]

    # Resolve resume checkpoint if provided or if in fine-tuning mode
    checkpoint_path = None
    if resume_from_checkpoint:
        checkpoint_path, source_run = resolve_checkpoint_path(
            resume_from_checkpoint,
            models_dir=MODELS_DIR,
            project_root=PROJECT_ROOT,
        )
    elif fine_tune:
        default_ckpt = DEFAULT_FINETUNE_CHECKPOINT
        if not default_ckpt.exists() or not default_ckpt.is_file():
            raise FileNotFoundError(
                f"Default fine-tuning checkpoint not found: {default_ckpt}. "
                "Refusing to silently start fresh training in fine-tuning mode."
            )
        checkpoint_path = default_ckpt

    effective_lr = learning_rate if learning_rate is not None else LEARNING_RATE

    print("=" * 72)
    print(f"{run_name.upper()} TRAINING")
    print("=" * 72)
    print(f"Project root         : {PROJECT_ROOT}")
    print(f"Output directory     : {model_dir}")
    print(f"Fine-tuning mode     : {'ENABLED' if fine_tune else 'DISABLED'}")
    print(f"Resume checkpoint    : {checkpoint_path if checkpoint_path else 'NONE'}")
    print(f"Mixed curriculum     : {'ENABLED' if mixed_curriculum else 'DISABLED'}")
    if mixed_curriculum:
        p_tot = float(p_full) + float(p_mid) + float(p_late)
        if p_tot > 0:
            print(f"  Curriculum Probs   : Full={p_full/p_tot:.2f} (WP1), Mid={p_mid/p_tot:.2f} (WP7/9), Late={p_late/p_tot:.2f} (WP11/12)")
        print(f"  Curriculum Seed    : {curriculum_seed if curriculum_seed is not None else 'Derived'}")
    print(f"Learning rate        : {effective_lr}")
    print(f"Total timesteps      : {total_timesteps:,}")
    print(f"Checkpoint frequency : {CHECKPOINT_FREQUENCY:,}")
    print(f"Seed                 : {SEED}")
    print("GUI during training  : OFF")
    print("Staged curriculum    : " + ("ENABLED" if use_curriculum else "DISABLED"))
    print("Environment          : P9E (env.uav_navigation_env_P9E)")
    print()
    print("Observation:")
    print("  RGB image           : 128 x 128 x 3 uint8")
    print("  Relative goal       : 3 normalized values")
    print("  Obstacle coordinates: NOT provided to PPO")
    print()
    print("PPO Hyperparameters:")
    print(f"  Learning rate       : {effective_lr}")
    print(f"  Rollout steps       : {N_STEPS}")
    print(f"  Batch size          : {BATCH_SIZE}")
    print(f"  Update epochs       : {N_EPOCHS}")
    print(f"  Gamma               : {GAMMA}")
    print(f"  GAE lambda          : {GAE_LAMBDA}")
    print(f"  Clip range          : {CLIP_RANGE}")
    print(f"  Entropy coefficient : {ENT_COEF}")
    print(f"  Value coefficient   : {VF_COEF}")
    print("  Device              : AUTO")
    print("=" * 72)

    if not use_curriculum:
        env = make_environment(
            seed=SEED,
            num_waypoints=16,
            max_steps=1800,
            mixed_curriculum=mixed_curriculum,
            p_full=p_full,
            p_mid=p_mid,
            p_late=p_late,
            curriculum_seed=curriculum_seed,
        )
        try:
            print("\nEnvironment created (16 waypoints).")

            if checkpoint_path is not None:
                print(f"Loading weights from checkpoint: {checkpoint_path}")
                model = PPO.load(
                    str(checkpoint_path),
                    env=env,
                    device="auto",
                    tensorboard_log=str(tensorboard_dir),
                )
                print("Model successfully loaded from checkpoint.")

                if learning_rate is not None:
                    print(f"Overriding learning rate: {learning_rate}")
                    model.learning_rate = float(learning_rate)
                    model.lr_schedule = get_schedule_fn(float(learning_rate))
                    for param_group in model.policy.optimizer.param_groups:
                        param_group["lr"] = float(learning_rate)

                # Verification of loaded state
                print("-" * 50)
                print("VERIFICATION OF RESUMED MODEL STATE:")
                print(f"  Policy class        : {type(model.policy).__name__}")
                print(f"  Observation Space   : {model.observation_space}")
                print(f"  Action Space        : {model.action_space}")
                print(f"  Optimizer loaded    : {hasattr(model.policy, 'optimizer') and model.policy.optimizer is not None}")
                if hasattr(model.policy, 'optimizer') and model.policy.optimizer is not None:
                    print(f"  Optimizer param grps: {len(model.policy.optimizer.param_groups)}")
                    print(f"  Active LR           : {model.policy.optimizer.param_groups[0]['lr']}")
                print("-" * 50)
            else:
                model = PPO(
                    policy="MultiInputPolicy",
                    env=env,
                    learning_rate=effective_lr,
                    n_steps=N_STEPS,
                    batch_size=BATCH_SIZE,
                    n_epochs=N_EPOCHS,
                    gamma=GAMMA,
                    gae_lambda=GAE_LAMBDA,
                    clip_range=CLIP_RANGE,
                    ent_coef=ENT_COEF,
                    vf_coef=VF_COEF,
                    seed=SEED,
                    tensorboard_log=str(tensorboard_dir),
                    verbose=1,
                    device="auto",
                )

            checkpoint_callback = CheckpointCallback(
                save_freq=CHECKPOINT_FREQUENCY,
                save_path=str(checkpoint_dir),
                name_prefix=run_name.lower(),
            )
            stats_callback = FarmTrainingStatsCallback(run_name=run_name)

            print(f"\nStarting {run_name} training...")
            model.learn(
                total_timesteps=total_timesteps,
                callback=[checkpoint_callback, stats_callback],
                tb_log_name=run_name,
                reset_num_timesteps=True,
                progress_bar=True,
            )

            final_path = model_dir / "farm_ppo_final"
            model.save(str(final_path))

            print("\n" + "=" * 72)
            print(f"{run_name.upper()} TRAINING COMPLETE")
            print("=" * 72)
            print(f"Final model : {final_path}.zip")
            print(f"Checkpoints: {checkpoint_dir}")
            print(f"TensorBoard: {tensorboard_dir}")
            print(f"Evaluation : {evaluation_dir}")
            print("=" * 72)
            return model, model_dir

        except KeyboardInterrupt:
            interrupted_path = model_dir / "farm_ppo_interrupted"
            model.save(str(interrupted_path))
            print(f"\nTraining interrupted. Saved: {interrupted_path}.zip")
            raise
        finally:
            env.close()

    else:
        # Curriculum staged progression
        curriculum_stages = [
            {"stage": 1, "waypoints": 2, "max_steps": 500, "steps": int(total_timesteps * 0.10)},
            {"stage": 2, "waypoints": 4, "max_steps": 800, "steps": int(total_timesteps * 0.20)},
            {"stage": 3, "waypoints": 8, "max_steps": 1200, "steps": int(total_timesteps * 0.30)},
            {"stage": 4, "waypoints": 16, "max_steps": 1800, "steps": int(total_timesteps * 0.40)},
        ]

        model = None
        checkpoint_callback = CheckpointCallback(
            save_freq=CHECKPOINT_FREQUENCY,
            save_path=str(checkpoint_dir),
            name_prefix=run_name.lower(),
        )
        stats_callback = FarmTrainingStatsCallback(run_name=run_name)

        try:
            for s in curriculum_stages:
                print(f"\n>>> CURRICULUM STAGE {s['stage']}: {s['waypoints']} Waypoints, {s['steps']:,} Steps <<<")
                stage_env = make_environment(num_waypoints=s["waypoints"], max_steps=s["max_steps"])

                if model is None:
                    if checkpoint_path is not None:
                        print(f"Loading weights from checkpoint: {checkpoint_path}")
                        model = PPO.load(
                            str(checkpoint_path),
                            env=stage_env,
                            device="auto",
                            tensorboard_log=str(tensorboard_dir),
                        )
                        if learning_rate is not None:
                            model.learning_rate = float(learning_rate)
                            model.lr_schedule = get_schedule_fn(float(learning_rate))
                            for param_group in model.policy.optimizer.param_groups:
                                param_group["lr"] = float(learning_rate)
                    else:
                        model = PPO(
                            policy="MultiInputPolicy",
                            env=stage_env,
                            learning_rate=effective_lr,
                            n_steps=N_STEPS,
                            batch_size=BATCH_SIZE,
                            n_epochs=N_EPOCHS,
                            gamma=GAMMA,
                            gae_lambda=GAE_LAMBDA,
                            clip_range=CLIP_RANGE,
                            ent_coef=ENT_COEF,
                            vf_coef=VF_COEF,
                            seed=SEED,
                            tensorboard_log=str(tensorboard_dir),
                            verbose=1,
                            device="auto",
                        )
                else:
                    model.set_env(stage_env)

                model.learn(
                    total_timesteps=s["steps"],
                    callback=[checkpoint_callback, stats_callback],
                    tb_log_name=run_name,
                    reset_num_timesteps=False,
                    progress_bar=True,
                )
                stage_env.close()

            final_path = model_dir / "farm_ppo_final"
            model.save(str(final_path))

            print("\n" + "=" * 72)
            print(f"{run_name.upper()} CURRICULUM TRAINING COMPLETE")
            print("=" * 72)
            print(f"Final model : {final_path}.zip")
            return model, model_dir

        except KeyboardInterrupt:
            if model is not None:
                interrupted_path = model_dir / "farm_ppo_interrupted"
                model.save(str(interrupted_path))
                print(f"\nTraining interrupted. Saved: {interrupted_path}.zip")
            raise


# Backward compatibility alias
train_farm_ppo3 = train_farm_ppo


def main():
    parser = argparse.ArgumentParser(description="FarmPPO Training Pipeline")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint .zip to resume/fine-tune from (e.g. models/FarmPPO4/checkpoints/farmppo4_2250000_steps.zip).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=TOTAL_TIMESTEPS,
        help="Total training timesteps (default: 3,000,000)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate override when resuming (e.g. 1e-4).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Custom run name/directory. If omitted, automatically selects next available FarmPPO<N> run.",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Enable legacy 4-stage curriculum progression (2 -> 4 -> 8 -> 16 waypoints)",
    )
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Enable fine-tuning mode (activates mixed-start curriculum).",
    )
    parser.add_argument(
        "--mixed-curriculum",
        action="store_true",
        help="Enable mixed-start curriculum training (WP1 full mission + mid/late starts).",
    )
    parser.add_argument(
        "--p-full",
        type=float,
        default=0.40,
        help="Probability of full mission start at WP1 (default: 0.40).",
    )
    parser.add_argument(
        "--p-mid",
        type=float,
        default=0.30,
        help="Probability of mid-route start at WP7 or WP9 (default: 0.30).",
    )
    parser.add_argument(
        "--p-late",
        type=float,
        default=0.30,
        help="Probability of late-route start at WP11 or WP12 (default: 0.30).",
    )
    parser.add_argument(
        "--curriculum-seed",
        type=int,
        default=None,
        help="Random seed for curriculum starting waypoint selection (default: derived from env seed).",
    )
    args = parser.parse_args()

    use_mixed = bool(args.fine_tune or args.mixed_curriculum)

    train_farm_ppo(
        total_timesteps=args.timesteps,
        use_curriculum=args.curriculum,
        resume_from_checkpoint=args.resume_from_checkpoint,
        learning_rate=args.lr,
        run_name_override=args.run_name,
        mixed_curriculum=use_mixed,
        fine_tune=bool(args.fine_tune),
        p_full=args.p_full,
        p_mid=args.p_mid,
        p_late=args.p_late,
        curriculum_seed=args.curriculum_seed,
    )


if __name__ == "__main__":
    main()
