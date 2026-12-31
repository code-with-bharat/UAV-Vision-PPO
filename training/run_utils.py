"""
Run management and model detection utilities for FarmPPO.

Provides:
- Automatic detection of existing FarmPPO runs
- Safe selection and creation of the next available training run directory
- Detection of the latest valid completed model for evaluation (ignoring incomplete runs)
- Environment version mapping across FarmPPO versions
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple, List, Dict, Any, Type


def parse_run_number(name: str, prefix: str = "FarmPPO") -> int | None:
    """Extract integer number from directory name matching prefix<number>."""
    m = re.fullmatch(rf"{prefix}(\d+)", name)
    return int(m.group(1)) if m else None


def get_existing_runs(
    models_dir: Path,
    paths_dir: Path | None = None,
    prefix: str = "FarmPPO",
) -> List[int]:
    """Scan models and paths directories to find existing run numbers."""
    runs = set()
    for base in [models_dir, paths_dir]:
        if base and base.exists():
            for entry in base.iterdir():
                if entry.is_dir():
                    num = parse_run_number(entry.name, prefix)
                    if num is not None:
                        runs.add(num)
    return sorted(runs)


def get_next_run(
    models_dir: Path,
    paths_dir: Path | None = None,
    prefix: str = "FarmPPO",
    target_run_number: int | None = None,
) -> Tuple[int, str, Path]:
    """
    Determine the next available run number and directory.
    If target_run_number is given, verifies it is available or finds the next one.
    """
    existing_nums = get_existing_runs(models_dir, paths_dir, prefix)

    if existing_nums:
        runs_str = ", ".join(f"{prefix}{n}" for n in existing_nums)
        print(f"Existing {prefix} runs detected: {runs_str}")
    else:
        print(f"No existing {prefix} runs detected.")

    if target_run_number is not None:
        candidate = int(target_run_number)
    else:
        candidate = max(existing_nums) + 1 if existing_nums else 1

    # Guarantee candidate does not collide with an existing directory
    while (models_dir / f"{prefix}{candidate}").exists() or (
        paths_dir and (paths_dir / f"{prefix}{candidate}").exists()
    ):
        candidate += 1

    run_name = f"{prefix}{candidate}"
    run_dir = models_dir / run_name

    print(f"Selected new training run: {run_name}")
    print(f"Output directory: {run_dir}")

    return candidate, run_name, run_dir


def setup_run_directory(model_dir: Path) -> Dict[str, Path]:
    """Atomically create the run directory and its standard subdirectories."""
    if model_dir.exists():
        raise FileExistsError(
            f"{model_dir} already exists. Refusing to overwrite existing run."
        )

    model_dir.mkdir(parents=True, exist_ok=False)

    subdirs = {
        "model_dir": model_dir,
        "checkpoint_dir": model_dir / "checkpoints",
        "tensorboard_dir": model_dir / "tensorboard",
        "evaluation_dir": model_dir / "evaluation",
        "training_dir": model_dir / "training",
    }

    for path in subdirs.values():
        path.mkdir(parents=True, exist_ok=True)

    return subdirs


def find_latest_completed_model(
    models_dir: Path,
    prefix: str = "FarmPPO",
) -> Tuple[int, Path, str]:
    """
    Find the latest valid completed model.
    A model is considered valid and completed ONLY if it contains 'farm_ppo_final.zip'.
    Incomplete or in-progress directories are safely ignored.
    """
    candidates = []
    if models_dir.exists():
        for entry in models_dir.iterdir():
            if entry.is_dir():
                num = parse_run_number(entry.name, prefix)
                if num is not None:
                    final_zip = entry / "farm_ppo_final.zip"
                    if final_zip.exists() and final_zip.is_file():
                        candidates.append((num, final_zip, entry.name))

    if not candidates:
        raise FileNotFoundError(
            f"No completed {prefix} model found in {models_dir}. "
            f"Expected {models_dir}/{prefix}<N>/farm_ppo_final.zip."
        )

    candidates.sort(key=lambda x: x[0])
    latest_num, latest_path, latest_name = candidates[-1]
    return latest_num, latest_path, latest_name


def get_environment_class(model_name: str) -> Tuple[Type, str]:
    """
    Map a model name to its corresponding environment class and version name.
    Preserves backwards compatibility for evaluation of earlier models.
    """
    num = parse_run_number(model_name, "FarmPPO")
    if num == 1:
        from env.uav_navigation_env_P9A import UAVNavigationEnv
        return UAVNavigationEnv, "P9A (env.uav_navigation_env_P9A)"
    elif num == 2:
        from env.uav_navigation_env_P9D import UAVNavigationEnv
        return UAVNavigationEnv, "P9D (env.uav_navigation_env_P9D)"
    else:
        from env.uav_navigation_env_P9E import UAVNavigationEnv
        return UAVNavigationEnv, "P9E (env.uav_navigation_env_P9E)"


def resolve_checkpoint_path(
    checkpoint_arg: str | Path,
    models_dir: Path | None = None,
    project_root: Path | None = None,
) -> Tuple[Path, str]:
    """
    Safely resolve a checkpoint path and infer its associated model run name.
    Preserves exact user-specified checkpoint path.
    """
    ckpt_path = Path(checkpoint_arg)
    if not ckpt_path.is_absolute():
        if project_root and (project_root / ckpt_path).exists():
            ckpt_path = project_root / ckpt_path
        elif models_dir and (models_dir / ckpt_path).exists():
            ckpt_path = models_dir / ckpt_path

    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    # Infer model run name from directory hierarchy (e.g., models/FarmPPO4/checkpoints/...)
    model_name = "FarmPPO"
    for part in ckpt_path.parts:
        if re.fullmatch(r"FarmPPO\d+", part):
            model_name = part
            break

    return ckpt_path, model_name
