from dataclasses import dataclass


@dataclass
class SimulationConfig:
    # Physics
    time_step: float = 1.0 / 60.0
    gravity: float = -9.81

    # World
    world_size: float = 20.0

    # Drone
    drone_start_x: float = 0.0
    drone_start_y: float = 0.0
    drone_start_z: float = 2.0

    drone_radius: float = 0.25

    # Camera
    image_width: int = 128
    image_height: int = 128

    camera_fov: float = 90.0
    camera_near: float = 0.1
    camera_far: float = 30.0

    # Movement
    max_speed: float = 2.0

    # Obstacles
    number_of_obstacles: int = 8