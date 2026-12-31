import time

from env.uav_navigation_env import UAVNavigationEnv


def main():

    env = UAVNavigationEnv(
        gui=True,
        image_width=128,
        image_height=128,
        number_of_obstacles=8,
        seed=42,
        max_steps=500,
    )

    print()
    print("=" * 60)
    print("PHASE 5 - UAV NAVIGATION ENVIRONMENT TEST")
    print("=" * 60)

    observation, info = env.reset()

    print()
    print("Environment reset successfully.")

    # --------------------------------------------------------------
    # PHASE 5 OBSERVATION
    # RGB IMAGE + RELATIVE GOAL VECTOR
    # --------------------------------------------------------------

    print("Observation type:", type(observation))
    print("Observation keys:", observation.keys())

    print()
    print("Image shape:", observation["image"].shape)
    print("Image dtype:", observation["image"].dtype)

    print("Goal vector:", observation["goal"])
    print("Goal shape:", observation["goal"].shape)
    print("Goal dtype:", observation["goal"].dtype)

    print()
    print("Initial drone position:", info["drone_position"])
    print("Goal position:", info["goal_position"])
    print("Initial relative goal:", info["relative_goal"])
    print("Initial distance:", info["distance_to_goal"])

    # --------------------------------------------------------------
    # ACTION NAMES
    # --------------------------------------------------------------

    action_names = {
        0: "FORWARD",
        1: "BACKWARD",
        2: "LEFT",
        3: "RIGHT",
        4: "UP",
        5: "DOWN",
    }

    # --------------------------------------------------------------
    # TEST EACH ACTION IN A BLOCK
    # --------------------------------------------------------------

    action_sequence = [
        (0, 20),   # Forward
        (2, 20),   # Left
        (4, 10),   # Up
        (3, 20),   # Right
        (1, 20),   # Backward
        (5, 10),   # Down
    ]

    step = 0

    try:

        for action, repetitions in action_sequence:

            print()
            print(
                f"Testing action {action}: "
                f"{action_names[action]}"
            )

            for _ in range(repetitions):

                observation, reward, terminated, truncated, info = (
                    env.step(action)
                )

                if step % 5 == 0:

                    position = info["drone_position"]

                    print(
                        f"Step: {step:03d} | "
                        f"Action: {action} "
                        f"({action_names[action]}) | "
                        f"Position: "
                        f"({position[0]:.2f}, "
                        f"{position[1]:.2f}, "
                        f"{position[2]:.2f}) | "
                        f"Distance: "
                        f"{info['distance_to_goal']:.2f} | "
                        f"Goal: "
                        f"({observation['goal'][0]:.3f}, "
                        f"{observation['goal'][1]:.3f}, "
                        f"{observation['goal'][2]:.3f}) | "
                        f"Reward: {reward:.3f}"
                    )

                step += 1

                if terminated:

                    print()
                    print("Episode terminated.")

                    if info["collision"]:
                        print("Reason: Collision")

                    if info["goal_reached"]:
                        print("Reason: Goal reached")

                    return

                if truncated:

                    print()
                    print("Episode truncated.")
                    return

                time.sleep(0.03)

        print()
        print("=" * 60)
        print("ALL MOVEMENT ACTIONS TESTED SUCCESSFULLY")
        print("=" * 60)

        final_position = env.world.get_drone_position()

        print()
        print("Final drone position:", final_position)
        print(
            "Final distance to goal:",
            env.world.get_distance_to_goal()
        )

        print()
        print("Phase 5 navigation environment test completed.")

    finally:

        env.close()

        print()
        print("Environment closed.")


if __name__ == "__main__":
    main()