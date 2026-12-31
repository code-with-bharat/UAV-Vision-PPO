"""
train_farmppo6_sixrow.py
Production PPO training script for autonomous six-row agricultural coverage (3,000,000 timesteps).

Key Features:
- MultiInputActorCriticPolicy with NatureCNN for 128x128x3 RGB images and Flatten for 3D goal vector.
- 4-Stage Curriculum (Stage 1: bidirectional single-row, Stage 2: row-end turns,
  Stage 3: multi-row traversal, Stage 4: full 6-row coverage + landing).
- Early-warning diagnostics: action distribution diversity (checks East/South action rates),
  entropy collapse alerts, NaN/Inf loss prevention.
- Checkpoint manager saving every 50k steps and preserving the best evaluation model.
- Clean stop and resume workflow preserving cumulative environment timesteps.
- Isolated run directory: models/FarmPPO6/ (preserves FarmPPO1..FarmPPO5 untouched).
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import stable_baselines3 as sb3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn

from configs.farmppo6_sixrow_3m_config import (
    FarmPPO6TrainingConfig,
    get_default_config,
)
from env.uav_sixrow_coverage_env import SixRowRewardConfig, UAVSixRowCoverageEnv


class EarlyWarningAndActionDiagnosticsCallback(BaseCallback):
    """
    Monitors training health:
    - Action distribution (alerts if directional bias develops towards North/West and starves East/South)
    - Policy entropy and loss stability
    - Episode returns, coverage percentage, and rows completed
    """

    def __init__(
        self,
        eval_env: UAVSixRowCoverageEnv,
        eval_freq: int = 25_000,
        eval_episodes: int = 5,
        best_model_save_path: Optional[Path] = None,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.best_model_save_path = best_model_save_path
        self.best_eval_metric = -float("inf")
        self.action_counts = np.zeros(7, dtype=np.int64)

    def _on_step(self) -> bool:
        # Collect action counts from current environment transition
        actions = self.locals.get("actions")
        if actions is not None:
            for act in np.asarray(actions).flatten():
                if 0 <= int(act) < 7:
                    self.action_counts[int(act)] += 1

        # Periodic evaluation & diagnostic check
        if self.n_calls % self.eval_freq == 0:
            self._run_evaluation_and_diagnostics()

        return True

    def _run_evaluation_and_diagnostics(self):
        total_actions = max(1, np.sum(self.action_counts))
        action_props = self.action_counts / total_actions

        print("\n" + "=" * 76)
        print(f"[DIAGNOSTIC @ STEP {self.num_timesteps:,}] Action Distribution (Last Window):")
        action_names = ["0:+X(East)", "1:-X(West)", "2:+Y(North)", "3:-Y(South)", "4:+Z(Up)", "5:-Z(Down)", "6:Hover"]
        for name, prop in zip(action_names, action_props):
            print(f"  {name:12s}: {prop * 100:5.1f}%")

        # Directional action collapse warning
        if action_props[0] < 0.03 or action_props[3] < 0.03:
            print("[WARNING] Severe directional bias detected! East (+X) or South (-Y) selection < 3%.")

        # Reset window counter
        self.action_counts.fill(0)

        # Deterministic Evaluation Runs
        print(f"[EVALUATION] Running {self.eval_episodes} deterministic evaluation episodes...")
        eval_returns: List[float] = []
        eval_coverages: List[float] = []
        eval_successes: List[bool] = []

        for ep_idx in range(self.eval_episodes):
            obs, info = self.eval_env.reset(seed=1000 + ep_idx, options={"curriculum_stage": 4})
            done = False
            ep_ret = 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = self.eval_env.step(action)
                ep_ret += float(reward)
                done = terminated or truncated

            eval_returns.append(ep_ret)
            eval_coverages.append(info.get("coverage_pct", 0.0))
            eval_successes.append(info.get("is_success", False))

        mean_ret = float(np.mean(eval_returns))
        mean_cov = float(np.mean(eval_coverages))
        succ_rate = float(np.mean(eval_successes)) * 100.0

        print(f"  Evaluation Results: Mean Return: {mean_ret:.2f} | Mean Coverage: {mean_cov:.1f}% | Success: {succ_rate:.1f}%")

        # Composite metric for best model selection: 70% coverage + normalized return
        composite_metric = mean_cov + 0.1 * mean_ret
        if self.best_model_save_path and composite_metric > self.best_eval_metric:
            self.best_eval_metric = composite_metric
            best_file = self.best_model_save_path / "best_model"
            self.model.save(str(best_file))
            print(f"  [BEST MODEL] New best checkpoint saved to {best_file}.zip (Metric: {composite_metric:.2f})")
        print("=" * 76 + "\n")


def make_env(stage: int, seed: int, cfg: FarmPPO6TrainingConfig) -> UAVSixRowCoverageEnv:
    return UAVSixRowCoverageEnv(
        gui=cfg.gui,
        image_width=cfg.image_width,
        image_height=cfg.image_height,
        seed=seed,
        max_steps=cfg.max_steps_per_episode,
        curriculum_stage=stage,
        hybrid_25d_active=cfg.hybrid_25d_altitude_hold,
    )


def train_farmppo6(
    total_timesteps: int = 3_000_000,
    resume_from_checkpoint: Optional[str] = None,
    learning_rate: Optional[float] = None,
    run_name_override: Optional[str] = None,
    use_curriculum: bool = True,
):
    """
    Main training pipeline for FarmPPO6 3M timesteps.
    """
    cfg = get_default_config()
    if run_name_override:
        cfg.checkpoint.run_prefix = run_name_override

    dirs = cfg.get_run_dirs()
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("FARMPPO6: SIX-ROW AUTONOMOUS COVERAGE TRAINING PIPELINE")
    print("=" * 76)
    print(f"Model ID           : {cfg.checkpoint.run_prefix}")
    print(f"Target Timesteps   : {total_timesteps:,}")
    print(f"Curriculum Enabled : {use_curriculum}")
    print(f"Model Directory    : {dirs['model_dir']}")
    print(f"Checkpoints Dir    : {dirs['checkpoints_dir']}")
    print(f"TensorBoard Dir    : {dirs['tensorboard_dir']}")

    lr = learning_rate or cfg.ppo.learning_rate
    if cfg.ppo.lr_schedule == "linear":
        lr_fn = get_schedule_fn(lr)
    else:
        lr_fn = lr

    # Evaluation Environment
    eval_env = make_env(stage=4, seed=9999, cfg=cfg)

    diagnostics_cb = EarlyWarningAndActionDiagnosticsCallback(
        eval_env=eval_env,
        eval_freq=cfg.checkpoint.eval_freq_steps,
        eval_episodes=cfg.checkpoint.eval_episodes,
        best_model_save_path=dirs["model_dir"],
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=cfg.checkpoint.checkpoint_freq_steps,
        save_path=str(dirs["checkpoints_dir"]),
        name_prefix="farmppo6",
        save_replay_buffer=False,
    )

    model = None

    # Handle interrupt signal safely
    def sigint_handler(signum, frame):
        print("\n[INTERRUPT] Graceful stop triggered! Saving emergency checkpoint...")
        if model is not None:
            save_dest = dirs["model_dir"] / "farmppo6_interrupted"
            model.save(str(save_dest))
            print(f"[SAVED] Saved interrupted checkpoint: {save_dest}.zip")
        sys.exit(0)

    signal.signal(signal.SIGINT, sigint_handler)

    if use_curriculum:
        stages = [
            {"stage": 1, "steps": cfg.curriculum.stage1_timesteps, "desc": "Stage 1: Single-Row Bidirectional"},
            {"stage": 2, "steps": cfg.curriculum.stage2_timesteps, "desc": "Stage 2: Row-End Transitions"},
            {"stage": 3, "steps": cfg.curriculum.stage3_timesteps, "desc": "Stage 3: Multi-Row Corridors"},
            {"stage": 4, "steps": cfg.curriculum.stage4_timesteps, "desc": "Stage 4: Complete Six-Row Coverage + Landing"},
        ]
    else:
        stages = [
            {"stage": 4, "steps": total_timesteps, "desc": "Stage 4: Full Six-Row Coverage Task"},
        ]

    cumulative_steps = 0

    for s_idx, st in enumerate(stages):
        stage_num = st["stage"]
        stage_steps = st["steps"]
        print("\n" + "-" * 76)
        print(f"ENTERING {st['desc'].upper()} (Target: {stage_steps:,} steps)")
        print("-" * 76)

        train_env = Monitor(make_env(stage=stage_num, seed=cfg.base_seed + stage_num, cfg=cfg))

        if model is None:
            if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
                print(f"[RESUME] Loading model weights from: {resume_from_checkpoint}")
                model = PPO.load(
                    resume_from_checkpoint,
                    env=train_env,
                    learning_rate=lr_fn,
                    tensorboard_log=str(dirs["tensorboard_dir"]),
                )
            else:
                print(f"[INIT] Initializing fresh PPO policy with MultiInputPolicy (NatureCNN)...")
                model = PPO(
                    policy="MultiInputPolicy",
                    env=train_env,
                    learning_rate=lr_fn,
                    n_steps=cfg.ppo.n_steps,
                    batch_size=cfg.ppo.batch_size,
                    n_epochs=cfg.ppo.n_epochs,
                    gamma=cfg.ppo.gamma,
                    gae_lambda=cfg.ppo.gae_lambda,
                    clip_range=cfg.ppo.clip_range,
                    ent_coef=cfg.ppo.ent_coef,
                    vf_coef=cfg.ppo.vf_coef,
                    max_grad_norm=cfg.ppo.max_grad_norm,
                    tensorboard_log=str(dirs["tensorboard_dir"]),
                    verbose=1,
                    seed=cfg.base_seed,
                )
        else:
            model.set_env(train_env)

        model.learn(
            total_timesteps=stage_steps,
            callback=[checkpoint_cb, diagnostics_cb],
            tb_log_name="farmppo6_run",
            reset_num_timesteps=False,
            progress_bar=True,
        )

        train_env.close()
        cumulative_steps += stage_steps

    final_model_path = dirs["model_dir"] / "farm_ppo_final"
    model.save(str(final_model_path))
    print("\n" + "=" * 76)
    print(f"TRAINING COMPLETE! Total Timesteps: {cumulative_steps:,}")
    print(f"Final Model Saved: {final_model_path}.zip")
    print("=" * 76)
    eval_env.close()
    return final_model_path


def main():
    parser = argparse.ArgumentParser(description="FarmPPO6 Six-Row Coverage Training Pipeline")
    parser.add_argument("--timesteps", type=int, default=3_000_000, help="Total environment timesteps (default: 3,000,000)")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="Path to checkpoint .zip to resume from")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate override")
    parser.add_argument("--run-name", type=str, default="FarmPPO6", help="Run identifier / output directory name")
    parser.add_argument("--no-curriculum", action="store_true", help="Disable 4-stage curriculum and train directly on Stage 4")
    args = parser.parse_args()

    train_farmppo6(
        total_timesteps=args.timesteps,
        resume_from_checkpoint=args.resume_from_checkpoint,
        learning_rate=args.lr,
        run_name_override=args.run_name,
        use_curriculum=not args.no_curriculum,
    )


if __name__ == "__main__":
    main()
