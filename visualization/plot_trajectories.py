from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PATHS_DIR = PROJECT_ROOT / "paths"


# ============================================================
# FIND LATEST PPO FOLDER
# ============================================================

def get_latest_ppo_folder():

    ppo_folders = []

    for folder in PATHS_DIR.iterdir():

        if folder.is_dir() and folder.name.startswith("PPO"):

            try:
                number = int(folder.name[3:])
                ppo_folders.append((number, folder))

            except ValueError:
                pass

    if not ppo_folders:
        raise FileNotFoundError(
            "No PPO trajectory folders found inside paths/"
        )

    ppo_folders.sort(
        key=lambda x: x[0]
    )

    return ppo_folders[-1][1]


# ============================================================
# LOAD TRAJECTORIES
# ============================================================

def load_trajectories(ppo_folder):

    trajectory_dir = ppo_folder / "training"

    if not trajectory_dir.exists():
        raise FileNotFoundError(
            f"Trajectory directory not found:\n{trajectory_dir}"
        )

    trajectory_files = sorted(
        trajectory_dir.glob("*.npy")
    )

    if not trajectory_files:
        raise FileNotFoundError(
            f"No .npy trajectory files found in:\n{trajectory_dir}"
        )

    trajectories = []

    print()
    print("Loading trajectories...")
    print()

    for file in trajectory_files:

        trajectory = np.load(file)

        trajectory = np.asarray(
            trajectory,
            dtype=float,
        )

        if trajectory.ndim != 2 or trajectory.shape[1] < 2:
            print(
                f"Skipping invalid trajectory: {file.name}"
            )
            continue

        trajectories.append(
            (
                file.name,
                trajectory,
            )
        )

        print(
            f"{file.name:<30} "
            f"Shape: {trajectory.shape}"
        )

    return trajectories


# ============================================================
# PLOT ALL TRAJECTORIES - 2D
# ============================================================

def plot_all_trajectories(
    trajectories,
    ppo_folder,
):

    plt.figure(
        figsize=(12, 9)
    )

    for name, trajectory in trajectories:

        x = trajectory[:, 0]
        y = trajectory[:, 1]

        plt.plot(
            x,
            y,
            linewidth=2,
            label=name,
        )

        # Start position
        plt.scatter(
            x[0],
            y[0],
            marker="o",
            s=80,
        )

        # End position
        plt.scatter(
            x[-1],
            y[-1],
            marker="x",
            s=100,
        )

    plt.xlabel(
        "X position (m)"
    )

    plt.ylabel(
        "Y position (m)"
    )

    plt.title(
        f"PPO UAV Evaluation Trajectories - "
        f"{ppo_folder.name}"
    )

    plt.legend()

    plt.grid(True)

    plt.axis("equal")

    plt.tight_layout()

    output_file = (
        ppo_folder
        / "training"
        / "all_trajectories_2d.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
    )

    print()
    print("2D trajectory graph saved to:")
    print(output_file)

    plt.show()


# ============================================================
# PLOT ALL TRAJECTORIES - 3D
# ============================================================

def plot_all_trajectories_3d(
    trajectories,
    ppo_folder,
):

    fig = plt.figure(
        figsize=(12, 9)
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    for name, trajectory in trajectories:

        x = trajectory[:, 0]
        y = trajectory[:, 1]
        z = trajectory[:, 2]

        ax.plot(
            x,
            y,
            z,
            linewidth=2,
            label=name,
        )

        # Start
        ax.scatter(
            x[0],
            y[0],
            z[0],
            marker="o",
            s=60,
        )

        # End
        ax.scatter(
            x[-1],
            y[-1],
            z[-1],
            marker="x",
            s=80,
        )

    ax.set_xlabel(
        "X position (m)"
    )

    ax.set_ylabel(
        "Y position (m)"
    )

    ax.set_zlabel(
        "Z position (m)"
    )

    ax.set_title(
        f"PPO UAV Evaluation Trajectories - "
        f"{ppo_folder.name}"
    )

    ax.legend()

    plt.tight_layout()

    output_file = (
        ppo_folder
        / "training"
        / "all_trajectories_3d.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
    )

    print()
    print("3D trajectory graph saved to:")
    print(output_file)

    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("UAV TRAJECTORY VISUALIZATION")
    print("=" * 70)

    print()

    # Automatically select the newest PPO folder.
    ppo_folder = get_latest_ppo_folder()

    print(
        "Using trajectory folder:"
    )

    print(
        ppo_folder
    )

    trajectories = load_trajectories(
        ppo_folder
    )

    if not trajectories:
        print()
        print("No valid trajectories found.")
        return

    print()
    print(
        f"Loaded {len(trajectories)} trajectories."
    )

    print()
    print("Generating 2D graph...")

    plot_all_trajectories(
        trajectories,
        ppo_folder,
    )

    print()
    print("Generating 3D graph...")

    plot_all_trajectories_3d(
        trajectories,
        ppo_folder,
    )

    print()
    print("=" * 70)
    print("TRAJECTORY VISUALIZATION FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()