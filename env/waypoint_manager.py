"""Waypoint mission manager for the agricultural UAV project."""
from __future__ import annotations
from typing import Iterable
import numpy as np


class WaypointMission:
    """Tracks ordered 3D waypoints and exposes the current relative goal to PPO."""

    def __init__(self, waypoints: Iterable[Iterable[float]], reach_threshold: float = 0.75,
                 target_altitude: float = 5.0, normalize_scale: float = 16.0) -> None:
        points = np.asarray(list(waypoints), dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("waypoints must be a non-empty sequence with shape (N, 3).")
        if reach_threshold <= 0 or normalize_scale <= 0:
            raise ValueError("reach_threshold and normalize_scale must be > 0.")
        self._waypoints = points.copy()
        self.reach_threshold = float(reach_threshold)
        self.target_altitude = float(target_altitude)
        self.normalize_scale = float(normalize_scale)
        self.current_index = 0
        self.mission_complete = False

    @property
    def total_waypoints(self) -> int:
        return len(self._waypoints)

    @property
    def current_waypoint(self) -> np.ndarray:
        return self._waypoints[self.current_index].copy()

    @property
    def current_waypoint_number(self) -> int:
        return self.current_index + 1

    def reset(self, start_index: int = 0) -> None:
        if not (0 <= start_index < self.total_waypoints):
            raise ValueError(f"start_index {start_index} out of bounds (total: {self.total_waypoints}).")
        self.current_index = int(start_index)
        self.mission_complete = False

    def distance_to_current_waypoint(self, drone_position: Iterable[float]) -> float:
        p = np.asarray(drone_position, dtype=np.float32)
        if p.shape != (3,):
            raise ValueError("drone_position must have shape (3,).")
        return float(np.linalg.norm(self.current_waypoint - p))

    def is_current_waypoint_reached(self, drone_position: Iterable[float]) -> bool:
        return self.distance_to_current_waypoint(drone_position) <= self.reach_threshold

    def update(self, drone_position: Iterable[float]) -> bool:
        """Advance to the next waypoint when the current one is reached."""
        if self.mission_complete:
            return True
        if self.is_current_waypoint_reached(drone_position):
            if self.current_index == self.total_waypoints - 1:
                self.mission_complete = True
            else:
                self.current_index += 1
        return self.mission_complete

    def get_relative_goal_vector(self, drone_position: Iterable[float]) -> np.ndarray:
        p = np.asarray(drone_position, dtype=np.float32)
        if p.shape != (3,):
            raise ValueError("drone_position must have shape (3,).")
        return (self.current_waypoint - p).astype(np.float32)

    def get_normalized_goal_vector(self, drone_position: Iterable[float]) -> np.ndarray:
        g = self.get_relative_goal_vector(drone_position) / self.normalize_scale
        return np.clip(g, -1.0, 1.0).astype(np.float32)

    def get_status(self, drone_position: Iterable[float]) -> dict:
        return {
            "mission_complete": self.mission_complete,
            "current_waypoint_number": self.current_waypoint_number,
            "total_waypoints": self.total_waypoints,
            "current_waypoint": self.current_waypoint.copy(),
            "distance_to_waypoint": self.distance_to_current_waypoint(drone_position),
            "relative_goal": self.get_relative_goal_vector(drone_position),
            "normalized_goal": self.get_normalized_goal_vector(drone_position),
        }
