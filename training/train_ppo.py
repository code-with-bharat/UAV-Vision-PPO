from pathlib import Path

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env.uav_navigation_env import UAVNavigationEnv


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = PROJECT_ROOT / "logs"
MODEL_DIR = PROJECT_ROOT / "models"
PATHS_DIR = PROJECT_ROOT / "paths"


LOG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PATHS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FIND NEXT PPO RUN NUMBER
# ============================================================

def get_next_run_number():

    existing_numbers = []

    # Check both models and paths.
    # This prevents accidental reuse of an existing run number.

    for base_dir in [MODEL_DIR, PATHS_DIR]:

        for directory in base_dir.iterdir():

            if directory.is_dir() and directory.name.startswith("PPO"):

                number = directory.name[3:]

                if number.isdigit():
                    existing_numbers.append(int(number))

    if not existing_numbers:
        return 1

    return max(existing_numbers) + 1


RUN_NUMBER = get_next_run_number()


# ============================================================
# RUN DIRECTORIES
# ============================================================

RUN_NAME = f"PPO{RUN_NUMBER}"

MODEL_RUN_DIR = MODEL_DIR / RUN_NAME

PATH_RUN_DIR = PATHS_DIR / RUN_NAME

TRAINING_PATH_DIR = PATH_RUN_DIR / "training"

EVALUATION_PATH_DIR = PATH_RUN_DIR / "evaluation"

# Checkpoints for THIS PPO run only.
CHECKPOINT_RUN_DIR = MODEL_RUN_DIR / "checkpoints"


# Automatically create all required directories.

MODEL_RUN_DIR.mkdir(parents=True, exist_ok=True)

TRAINING_PATH_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

EVALUATION_PATH_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CHECKPOINT_RUN_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

# PPO8 training target:
# 3 million environment timesteps.

TOTAL_TIMESTEPS = 3_000_000

# Save a checkpoint every 100,000 timesteps.

CHECKPOINT_FREQUENCY = 100_000

IMAGE_WIDTH = 128
IMAGE_HEIGHT = 128

NUMBER_OF_OBSTACLES = 8

SEED = 42

MAX_STEPS = 500


# ============================================================
# TRAINING TRAJECTORY CALLBACK
# ============================================================

class TrainingTrajectoryCallback(BaseCallback):
    """
    Saves the UAV trajectory for every completed training episode.

    Each trajectory contains XYZ coordinates:

        [
            [x1, y1, z1],
            [x2, y2, z2],
            ...
        ]

    Saved as NumPy .npy files.

    The trajectory is used only for analysis/visualization.

    IMPORTANT:
        The trajectory is NOT provided to PPO.
    """

    def __init__(self, save_directory, verbose=0):

        super().__init__(verbose)

        self.save_directory = Path(save_directory)

        self.trajectory = []

        self.episode_number = 1

    # --------------------------------------------------------
    # TRAINING START
    # --------------------------------------------------------

    def _on_training_start(self):

        self.trajectory = []

        self.episode_number = 1

    # --------------------------------------------------------
    # EACH STEP
    # --------------------------------------------------------

    def _on_step(self):

        env = self.training_env.envs[0]

        # Monitor wrapper -> underlying UAVNavigationEnv

        base_env = env

        while hasattr(base_env, "env"):
            base_env = base_env.env

        # Get UAV position from simulator.
        #
        # IMPORTANT:
        # This is ONLY recorded for trajectory analysis.
        # It is NOT passed to PPO.

        infos = self.locals.get("infos")

        # Prefer the position recorded in the environment info.
        # This preserves the true terminal position when DummyVecEnv
        # automatically resets an episode before returning from step().
        position = None

        if infos is not None and len(infos) > 0:
            position = infos[0].get("drone_position")

        if position is None:
            position = base_env.world.get_drone_position()

        position = np.asarray(
            position,
            dtype=np.float32,
        )

        self.trajectory.append(
            position.copy()
        )

        # ----------------------------------------------------
        # EPISODE FINISHED
        # ----------------------------------------------------

        dones = self.locals.get("dones")

        if dones is not None and dones[0]:

            trajectory = np.asarray(
                self.trajectory,
                dtype=np.float32,
            )

            file_path = (
                self.save_directory
                / f"episode_{self.episode_number}.npy"
            )

            np.save(
                file_path,
                trajectory,
            )

            print()
            print(
                f"Training trajectory saved: "
                f"{file_path}"
            )

            self.episode_number += 1

            self.trajectory = []

        return True


# ============================================================
# ENVIRONMENT CREATION
# ============================================================

def create_environment():

    env = UAVNavigationEnv(
        gui=False,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        number_of_obstacles=NUMBER_OF_OBSTACLES,
        seed=SEED,
        max_steps=MAX_STEPS,
    )

    env = Monitor(env)

    return env


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("PHASE 8 - PPO8 TRAINING")
    print("RGB IMAGE + RELATIVE GOAL VECTOR + 7 ACTIONS")
    print("=" * 70)

    print()
    print(f"Training Run: {RUN_NAME}")

    print()
    print("Training timesteps:")
    print(f"{TOTAL_TIMESTEPS:,}")

    print()
    print("Checkpoint frequency:")
    print(f"{CHECKPOINT_FREQUENCY:,} timesteps")

    print()
    print("Model directory:")
    print(MODEL_RUN_DIR)

    print()
    print("Checkpoint directory:")
    print(CHECKPOINT_RUN_DIR)

    print()
    print("Training trajectory directory:")
    print(TRAINING_PATH_DIR)

    print()
    print("Evaluation trajectory directory:")
    print(EVALUATION_PATH_DIR)

    # --------------------------------------------------------
    # CREATE ENVIRONMENT
    # --------------------------------------------------------

    print()
    print("Creating UAV navigation environment...")

    env = DummyVecEnv(
        [create_environment]
    )

    print("Environment created successfully.")

    # --------------------------------------------------------
    # OBSERVATION SPACE
    # --------------------------------------------------------

    print()
    print("Observation space:")
    print(env.observation_space)

    # Expected:
    #
    # Dict(
    #     image: Box(...),
    #     goal: Box(...)
    # )

    # --------------------------------------------------------
    # ACTION SPACE
    # --------------------------------------------------------

    print()
    print("Action space:")
    print(env.action_space)

    # --------------------------------------------------------
    # VERIFY 7-ACTION ENVIRONMENT
    # --------------------------------------------------------

    expected_action_space = 7

    actual_action_space = env.action_space.n

    print()
    print(
        f"Expected number of actions: "
        f"{expected_action_space}"
    )

    print(
        f"Actual number of actions: "
        f"{actual_action_space}"
    )

    if actual_action_space != expected_action_space:

        env.close()

        raise RuntimeError(
            "Incorrect action space detected. "
            f"Expected Discrete({expected_action_space}), "
            f"but received Discrete({actual_action_space}). "
            "PPO8 training has been stopped."
        )

    print()
    print("7-action environment verified successfully.")

    # --------------------------------------------------------
    # INITIALIZE PPO
    # --------------------------------------------------------

    print()
    print("Initializing PPO8...")

    model = PPO(
        policy="MultiInputPolicy",
        env=env,

        verbose=1,

        tensorboard_log=str(LOG_DIR),

        learning_rate=3e-4,

        n_steps=2048,

        batch_size=64,

        n_epochs=10,

        gamma=0.99,

        gae_lambda=0.95,

        clip_range=0.2,

        ent_coef=0.01,

        device="auto",
    )

    print()
    print("PPO8 initialized successfully.")

    print()
    print("Policy:")
    print(model.policy)

    # ========================================================
    # CHECKPOINT CALLBACK
    # ========================================================

    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQUENCY,
        save_path=str(CHECKPOINT_RUN_DIR),
        name_prefix="ppo_uav",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    print()
    print("Checkpoint system initialized.")

    print()
    print(
        "Checkpoints will be saved every "
        f"{CHECKPOINT_FREQUENCY:,} timesteps."
    )

    # ========================================================
    # TRAJECTORY CALLBACK
    # ========================================================

    trajectory_callback = TrainingTrajectoryCallback(
        save_directory=TRAINING_PATH_DIR
    )

    # ========================================================
    # COMBINE CALLBACKS
    # ========================================================

    callback = CallbackList(
        [
            checkpoint_callback,
            trajectory_callback,
        ]
    )

    # ========================================================
    # START TRAINING
    # ========================================================

    print()
    print("=" * 70)
    print("STARTING PPO8 TRAINING")
    print("=" * 70)

    print()
    print(
        f"Target timesteps: "
        f"{TOTAL_TIMESTEPS:,}"
    )

    print()
    print(
        "Checkpoint interval: "
        f"{CHECKPOINT_FREQUENCY:,}"
    )

    print()

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=callback,
    )

    print()
    print("PPO8 training completed.")

    # ========================================================
    # SAVE FINAL MODEL
    # ========================================================

    model_path = MODEL_RUN_DIR / "ppo_uav_rgb"

    model.save(
        str(model_path)
    )

    print()
    print("Final model saved to:")
    print(model_path.with_suffix(".zip"))

    # ========================================================
    # CHECKPOINT SUMMARY
    # ========================================================

    checkpoints = sorted(
        CHECKPOINT_RUN_DIR.glob(
            "ppo_uav_*_steps.zip"
        )
    )

    print()
    print("=" * 70)
    print("CHECKPOINT SUMMARY")
    print("=" * 70)

    print()
    print("Checkpoints saved:")
    print(len(checkpoints))

    for checkpoint in checkpoints:

        print(
            f"  - {checkpoint.name}"
        )

    # ========================================================
    # TRAINING PATH SUMMARY
    # ========================================================

    training_paths = sorted(
        TRAINING_PATH_DIR.glob(
            "episode_[0-9]*.npy"
        )
    )

    print()
    print("=" * 70)
    print("PPO8 TRAINING TRAJECTORY SUMMARY")
    print("=" * 70)

    print()
    print("Training trajectories saved:")
    print(len(training_paths))

    print()
    print("Training paths:")
    print(TRAINING_PATH_DIR)

    print()
    print("Checkpoints:")
    print(CHECKPOINT_RUN_DIR)

    print()
    print("Final model:")
    print(
        model_path.with_suffix(".zip")
    )

    # ========================================================
    # CLOSE ENVIRONMENT
    # ========================================================

    env.close()

    print()
    print("=" * 70)
    print("PPO8 TRAINING FINISHED")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()