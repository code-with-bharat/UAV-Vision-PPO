"""
farmppo6_sixrow_3m_config.py
PPO Hyperparameter and Environment Configuration for Autonomous Six-Row Coverage.

Target: 3,000,000 Environment Timesteps.
Model Identifier: FarmPPO6 (Preserving FarmPPO1..FarmPPO5 unchanged).
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path("/mnt/d/UAV_VISION_PPO")
MODELS_DIR = PROJECT_ROOT / "models"
CONFIGS_DIR = PROJECT_ROOT / "configs"
LOGS_DIR = PROJECT_ROOT / "logs"


@dataclass
class PPOHyperparameters:
    """Stable-Baselines3 PPO algorithm hyperparameters tuned for vision-based agricultural navigation."""
    total_timesteps: int = 3_000_000
    n_steps: int = 2048                # Rollout buffer steps per environment
    batch_size: int = 64               # Minibatch size for SGD updates
    n_epochs: int = 10                 # Policy update epochs per rollout
    learning_rate: float = 3e-4        # Initial learning rate
    lr_schedule: str = "linear"        # "linear" decay to 3e-5 or "constant"
    min_learning_rate: float = 3e-5
    gamma: float = 0.99                # Discount factor
    gae_lambda: float = 0.95           # GAE lambda for bias-variance tradeoff
    clip_range: float = 0.20           # PPO policy clipping threshold
    ent_coef: float = 0.01             # Entropy coefficient to avoid action collapse
    vf_coef: float = 0.50              # Value function loss coefficient
    max_grad_norm: float = 0.50        # Maximum gradient clipping norm
    normalize_advantage: bool = True   # Standardize advantage estimates


@dataclass
class CurriculumSchedule:
    """
    Curriculum progression for six-row agricultural coverage across 3M steps.
    Stage 1: Single-row bidirectional traversal (equal North/South sampling to eliminate directional bias)
    Stage 2: Row-end turns and inter-row transitions (+X Eastward shifts)
    Stage 3: Multi-row zig-zag traversal (2 to 4 rows with obstacle encounters)
    Stage 4: Complete six-row field coverage with landing approach
    """
    enable_curriculum: bool = True
    stage1_timesteps: int = 600_000     # Steps 0 to 600k
    stage2_timesteps: int = 600_000     # Steps 600k to 1.2M
    stage3_timesteps: int = 800_000     # Steps 1.2M to 2.0M
    stage4_timesteps: int = 1_000_000   # Steps 2.0M to 3.0M


@dataclass
class CheckpointAndLoggingConfig:
    """Periodic saving, evaluation, and diagnostic thresholds."""
    run_prefix: str = "FarmPPO6"
    checkpoint_freq_steps: int = 50_000
    eval_freq_steps: int = 25_000
    eval_episodes: int = 5
    tensorboard_log: bool = True
    action_collapse_entropy_threshold: float = 0.40  # Alert if entropy collapses below 0.40
    direction_bias_min_ratio: float = 0.05           # Alert if East (+X) or South (-Y) actions drop < 5%


@dataclass
class FarmPPO6TrainingConfig:
    ppo: PPOHyperparameters = field(default_factory=PPOHyperparameters)
    curriculum: CurriculumSchedule = field(default_factory=CurriculumSchedule)
    checkpoint: CheckpointAndLoggingConfig = field(default_factory=CheckpointAndLoggingConfig)

    # World & Simulation parameters
    gui: bool = False
    image_width: int = 128
    image_height: int = 128
    base_seed: int = 42
    max_steps_per_episode: int = 2500
    hybrid_25d_altitude_hold: bool = True
    cruise_altitude_m: float = 2.50

    def get_run_dirs(self) -> Dict[str, Path]:
        run_name = self.checkpoint.run_prefix
        model_dir = MODELS_DIR / run_name
        return {
            "model_dir": model_dir,
            "checkpoints_dir": model_dir / "checkpoints",
            "eval_dir": model_dir / "evaluation",
            "tensorboard_dir": model_dir / "tensorboard",
            "training_dir": model_dir / "training",
        }


def get_default_config() -> FarmPPO6TrainingConfig:
    return FarmPPO6TrainingConfig()
