import numpy as np

from env.farm_vision_world import FarmVisionWorld


# ======================================================================
# CAMERA IMAGE CONVERSION
# ======================================================================

def convert_camera_image(image, width=128, height=128):
    """
    Convert PyBullet camera output into a standard NumPy RGB image.

    Final format:
        Shape : (height, width, 3)
        Type  : uint8

    Handles:
        - Complete PyBullet camera tuple
        - Flat RGBA buffer
        - Flat RGB buffer
        - H x W x 4 image
        - H x W x 3 image
    """

    # --------------------------------------------------------------
    # Case 1:
    # Complete PyBullet camera tuple
    #
    # Typical structure:
    #
    # (
    #     width,
    #     height,
    #     rgb_data,
    #     depth_data,
    #     segmentation_data
    # )
    # --------------------------------------------------------------

    if isinstance(image, tuple):

        if len(image) >= 3:

            image = image[2]

        else:

            raise ValueError(
                "Unexpected PyBullet camera tuple."
            )

    image = np.asarray(image)

    # --------------------------------------------------------------
    # Empty image
    # --------------------------------------------------------------

    if image.size == 0:

        raise ValueError(
            "PyBullet returned an empty camera image buffer."
        )

    # --------------------------------------------------------------
    # Case 2:
    # Flat camera buffer
    # --------------------------------------------------------------

    if image.ndim == 1:

        expected_rgba = (
            width
            * height
            * 4
        )

        expected_rgb = (
            width
            * height
            * 3
        )

        # ----------------------------------------------------------
        # RGBA
        # ----------------------------------------------------------

        if image.size == expected_rgba:

            image = image.reshape(
                height,
                width,
                4,
            )

            # Remove alpha channel.
            image = image[:, :, :3]

        # ----------------------------------------------------------
        # RGB
        # ----------------------------------------------------------

        elif image.size == expected_rgb:

            image = image.reshape(
                height,
                width,
                3,
            )

        else:

            raise ValueError(
                "Unexpected flat camera buffer size: "
                f"{image.size}. "
                f"Expected {expected_rgba} "
                f"(RGBA) or {expected_rgb} "
                f"(RGB)."
            )

    # --------------------------------------------------------------
    # Case 3:
    # Already H x W x channels
    # --------------------------------------------------------------

    elif image.ndim == 3:

        # RGBA
        if image.shape == (
            height,
            width,
            4,
        ):

            image = image[:, :, :3]

        # RGB
        elif image.shape == (
            height,
            width,
            3,
        ):

            pass

        else:

            raise ValueError(
                "Unexpected camera image shape: "
                f"{image.shape}"
            )

    # --------------------------------------------------------------
    # Anything else
    # --------------------------------------------------------------

    else:

        raise ValueError(
            "Unexpected camera image dimensions: "
            f"{image.ndim}"
        )

    # --------------------------------------------------------------
    # Ensure uint8
    # --------------------------------------------------------------

    image = image.astype(
        np.uint8,
        copy=False,
    )

    # --------------------------------------------------------------
    # Final validation
    # --------------------------------------------------------------

    expected_shape = (
        height,
        width,
        3,
    )

    if image.shape != expected_shape:

        raise ValueError(
            "Final camera image has wrong shape: "
            f"{image.shape}. "
            f"Expected {expected_shape}."
        )

    return image


# ======================================================================
# ROBUST CAMERA CAPTURE
# ======================================================================

def get_valid_camera_image(
    world,
    width=128,
    height=128,
    attempts=10,
):
    """
    Obtain a valid RGB camera image from PyBullet.

    PyBullet's GUI renderer can occasionally return an empty
    camera buffer immediately after creating/resetting the world.

    To handle that safely:
        1. Advance the simulation.
        2. Request a camera frame.
        3. Convert/validate the frame.
        4. Retry if the renderer returns an empty frame.

    Returns:
        NumPy array with shape (height, width, 3), dtype uint8.
    """

    last_error = None

    for attempt in range(1, attempts + 1):

        # Give the PyBullet renderer time to initialize/update.
        for _ in range(5):
            world.step()

        try:

            raw_image = world.get_camera_image()

            image = convert_camera_image(
                raw_image,
                width=width,
                height=height,
            )

            return image

        except ValueError as error:

            last_error = error

            print(
                f"Camera attempt "
                f"{attempt}/{attempts} failed: "
                f"{error}"
            )

    raise RuntimeError(
        "Unable to obtain a valid camera image "
        f"after {attempts} attempts. "
        f"Last error: {last_error}"
    )


# ======================================================================
# MAIN TEST
# ======================================================================

def main():

    print("=" * 60)
    print("             FARM VISION WORLD TEST")
    print("=" * 60)

    world = None

    try:

        # ==========================================================
        # CREATE FARM WORLD
        # ==========================================================

        print()
        print("Creating agricultural farm environment...")

        world = FarmVisionWorld(
            gui=True,
            image_width=128,
            image_height=128,
            seed=42,
        )

        print()
        print(
            "3D farm environment created successfully."
        )

        # ==========================================================
        # DRONE POSITION
        # ==========================================================

        drone_position = (
            world.get_drone_position()
        )

        print()
        print("Drone position:")
        print(drone_position)

        # ==========================================================
        # GOAL POSITION
        # ==========================================================

        goal_position = (
            world.get_goal_position()
        )

        print()
        print("Goal position:")
        print(goal_position)

        # ==========================================================
        # OBSTACLE INFORMATION
        # ==========================================================

        obstacles = (
            world.get_obstacle_data()
        )

        print()
        print(
            "Number of registered obstacles: "
            f"{len(obstacles)}"
        )

        # ==========================================================
        # CAMERA TEST
        # ==========================================================

        print()
        print(
            "Testing UAV RGB camera..."
        )

        image = get_valid_camera_image(
            world,
            width=128,
            height=128,
            attempts=10,
        )

        print()
        print("Camera image:")
        print(
            f"Image shape : {image.shape}"
        )
        print(
            f"Image dtype : {image.dtype}"
        )
        print(
            f"Image min   : {image.min()}"
        )
        print(
            f"Image max   : {image.max()}"
        )

        # ==========================================================
        # RELATIVE GOAL VECTOR
        # ==========================================================

        relative_goal = (
            world.get_relative_goal_vector()
        )

        print()
        print("Relative goal vector:")
        print(relative_goal)

        # ==========================================================
        # DISTANCE TO GOAL
        # ==========================================================

        distance = (
            world.get_distance_to_goal()
        )

        print()
        print(
            f"Distance to goal: "
            f"{distance:.3f} m"
        )

        # ==========================================================
        # NEAREST OBSTACLE CLEARANCE
        # ==========================================================

        clearance = (
            world.get_nearest_obstacle_distance()
        )

        print()
        print(
            "Nearest obstacle clearance: "
            f"{clearance:.3f} m"
        )

        # ==========================================================
        # COLLISION STATUS
        # ==========================================================

        collision = (
            world.check_collision()
        )

        print()
        print(
            f"Collision: {collision}"
        )

        # ==========================================================
        # DRONE MOVEMENT TEST
        # ==========================================================

        print()
        print(
            "Testing one drone movement..."
        )

        world.move_drone(
            dx=0.30,
            dy=0.0,
            dz=0.0,
        )

        # Advance physics after movement.
        world.step()

        new_position = (
            world.get_drone_position()
        )

        print()
        print(
            "New drone position:"
        )
        print(new_position)

        # ==========================================================
        # CAMERA TEST AFTER MOVEMENT
        # ==========================================================

        print()
        print(
            "Testing camera after drone movement..."
        )

        image_after = get_valid_camera_image(
            world,
            width=128,
            height=128,
            attempts=10,
        )

        print()
        print(
            "Camera image after movement:"
        )

        print(
            f"Image shape : "
            f"{image_after.shape}"
        )

        print(
            f"Image dtype : "
            f"{image_after.dtype}"
        )

        print(
            f"Image min   : "
            f"{image_after.min()}"
        )

        print(
            f"Image max   : "
            f"{image_after.max()}"
        )

        # ==========================================================
        # FINAL SUCCESS
        # ==========================================================

        print()
        print("=" * 60)
        print("              FARM WORLD TEST PASSED")
        print("=" * 60)

        print()
        print(
            "The agricultural environment, UAV, "
            "camera, goal vector, movement, "
            "collision system and obstacle "
            "metadata are working."
        )

    finally:

        # ==========================================================
        # CLEANUP
        # ==========================================================

        if world is not None:

            world.close()

            print()
            print(
                "Environment closed."
            )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()