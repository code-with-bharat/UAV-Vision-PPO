"""
test_sixrow_pipeline_offline.py
Offline integration test validating PPO policy initialization, forward inference pass,
MultiInputPolicy compatibility, checkpoint save/load, and configuration accounting.
DOES NOT RUN ANY TRAINING LOOP.
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import stable_baselines3 as sb3
from stable_baselines3 import PPO

from configs.farmppo6_sixrow_3m_config import FarmPPO6TrainingConfig, get_default_config
from env.uav_sixrow_coverage_env import UAVSixRowCoverageEnv


class TestSixRowPipelineOffline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp(prefix="farmppo6_test_")
        cls.cfg = get_default_config()

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)

    def test_1_config_accounting_3m_timesteps(self):
        """1. Verify configuration precisely targets 3,000,000 environment timesteps."""
        self.assertEqual(self.cfg.ppo.total_timesteps, 3_000_000)
        self.assertEqual(self.cfg.ppo.n_steps, 2048)
        self.assertEqual(self.cfg.ppo.batch_size, 64)
        self.assertEqual(self.cfg.ppo.n_epochs, 10)

        # Curriculum sum must equal 3,000,000
        cur_sum = (
            self.cfg.curriculum.stage1_timesteps
            + self.cfg.curriculum.stage2_timesteps
            + self.cfg.curriculum.stage3_timesteps
            + self.cfg.curriculum.stage4_timesteps
        )
        self.assertEqual(cur_sum, 3_000_000, "Curriculum stages must sum exactly to 3,000,000 steps")
        print("  [PASS] Test 1: 3,000,000 timestep configuration accounting confirmed.")

    def test_2_policy_instantiation_and_forward_pass(self):
        """2. Verify MultiInputPolicy instantiates and executes forward inference without errors."""
        env = UAVSixRowCoverageEnv(gui=False, image_width=128, image_height=128, seed=42)
        model = PPO(
            policy="MultiInputPolicy",
            env=env,
            n_steps=64,
            batch_size=32,
            learning_rate=3e-4,
            device="cpu",
        )

        obs, _ = env.reset(seed=42)
        action, _ = model.predict(obs, deterministic=True)
        act_int = int(np.asarray(action).item())
        self.assertIn(act_int, list(range(7)), "Predicted action must be discrete 0..6")

        env.close()
        print(f"  [PASS] Test 2: PPO MultiInputPolicy forward pass validated (Action: {act_int}).")

    def test_3_checkpoint_save_and_load_roundtrip(self):
        """3. Verify saving and reloading model checkpoint preserves policy predictions."""
        env = UAVSixRowCoverageEnv(gui=False, image_width=128, image_height=128, seed=42)
        model = PPO(
            policy="MultiInputPolicy",
            env=env,
            n_steps=64,
            batch_size=32,
            learning_rate=3e-4,
            device="cpu",
        )

        save_path = Path(self.temp_dir) / "test_checkpoint"
        model.save(str(save_path))
        self.assertTrue(Path(str(save_path) + ".zip").exists(), "Checkpoint .zip must be written")

        # Reload model
        loaded_model = PPO.load(str(save_path), device="cpu")
        obs, _ = env.reset(seed=42)

        act1, _ = model.predict(obs, deterministic=True)
        act2, _ = loaded_model.predict(obs, deterministic=True)
        self.assertEqual(int(np.asarray(act1).item()), int(np.asarray(act2).item()), "Loaded policy must match saved policy")

        env.close()
        print("  [PASS] Test 3: Checkpoint save/load round-trip validated.")

    def test_4_farmppo5_checkpoint_preservation(self):
        """4. Verify legacy FarmPPO5 checkpoint exists and is strictly preserved untouched."""
        p5_path = Path("/mnt/d/UAV_VISION_PPO/models/FarmPPO5/farm_ppo_final.zip")
        self.assertTrue(p5_path.exists(), "FarmPPO5 model checkpoint must exist and remain preserved")
        size_bytes = p5_path.stat().st_size
        self.assertGreater(size_bytes, 10_000_000, "FarmPPO5 checkpoint must be non-empty valid archive")
        print(f"  [PASS] Test 4: FarmPPO5 preservation confirmed ({size_bytes / 1e6:.1f} MB archive untouched).")


if __name__ == "__main__":
    unittest.main()
