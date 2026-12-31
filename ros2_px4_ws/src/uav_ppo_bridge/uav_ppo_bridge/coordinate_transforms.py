#!/usr/bin/env python3
"""
coordinate_transforms.py

Rigorous, bidirectional mathematical coordinate transformation library connecting:
1. Gazebo World ENU (East, North, Up)
2. Project NEU (North, East, Up relative to UAV Spawn)
3. PX4 Local NED (North, East, Down relative to UAV Spawn)
4. UAV Body Frame (Forward, Left, Up)

Origin Standards for Gazebo Agricultural Farm:
- Gazebo World Origin: Farm center [0.0, 0.0, 0.0]
- UAV Spawn Position: [-20.0, -20.0, 0.2] in Gazebo ENU (Ground surface at Z=0.0)
- Field Local Origin: Configurable (e.g. [-18.0, -18.0, 0.0] Gazebo ENU)
"""

from __future__ import annotations

import math
from typing import Tuple, Union
import numpy as np


class CoordinateTransformer:
    """
    Handles frame conversions across Gazebo ENU, Project NEU, PX4 NED, and Body Frame.
    """

    def __init__(
        self,
        spawn_gazebo_enu: Tuple[float, float, float] = (-20.0, -20.0, 0.0),
    ):
        """
        Initialize with the vehicle's spawn location in Gazebo ENU.
        """
        self.spawn_enu = np.array(spawn_gazebo_enu, dtype=np.float64)

    # --------------------------------------------------------------------------
    # GAZEBO ENU <-> PROJECT NEU
    # --------------------------------------------------------------------------
    def gazebo_enu_to_project_neu(
        self, p_enu: Union[np.ndarray, Tuple[float, float, float]]
    ) -> np.ndarray:
        """
        Convert Gazebo World ENU [East, North, Up] to Project NEU [North, East, Up].
        Project frame origin is anchored at the UAV spawn location.
        """
        p = np.asarray(p_enu, dtype=np.float64)
        east_rel = p[0] - self.spawn_enu[0]
        north_rel = p[1] - self.spawn_enu[1]
        up_rel = p[2] - self.spawn_enu[2]
        return np.array([north_rel, east_rel, up_rel], dtype=np.float32)

    def project_neu_to_gazebo_enu(
        self, p_neu: Union[np.ndarray, Tuple[float, float, float]]
    ) -> np.ndarray:
        """
        Convert Project NEU [North, East, Up] to Gazebo World ENU [East, North, Up].
        """
        p = np.asarray(p_neu, dtype=np.float64)
        east_global = self.spawn_enu[0] + p[1]
        north_global = self.spawn_enu[1] + p[0]
        up_global = self.spawn_enu[2] + p[2]
        return np.array([east_global, north_global, up_global], dtype=np.float32)

    # --------------------------------------------------------------------------
    # PROJECT NEU <-> PX4 LOCAL NED
    # --------------------------------------------------------------------------
    def project_neu_to_px4_ned(
        self, p_neu: Union[np.ndarray, Tuple[float, float, float]]
    ) -> np.ndarray:
        """
        Convert Project NEU [North, East, Up] to PX4 Local NED [North, East, Down].
        North = North
        East = East
        Down = -Up
        """
        p = np.asarray(p_neu, dtype=np.float64)
        return np.array([p[0], p[1], -p[2]], dtype=np.float32)

    def px4_ned_to_project_neu(
        self, p_ned: Union[np.ndarray, Tuple[float, float, float]]
    ) -> np.ndarray:
        """
        Convert PX4 Local NED [North, East, Down] to Project NEU [North, East, Up].
        """
        p = np.asarray(p_ned, dtype=np.float64)
        return np.array([p[0], p[1], -p[2]], dtype=np.float32)

    # --------------------------------------------------------------------------
    # GAZEBO ENU <-> PX4 LOCAL NED DIRECT
    # --------------------------------------------------------------------------
    def gazebo_enu_to_px4_ned(
        self, p_enu: Union[np.ndarray, Tuple[float, float, float]]
    ) -> np.ndarray:
        """
        Direct conversion: Gazebo ENU -> PX4 Local NED.
        x_ned = Y_enu - Y_spawn (North displacement)
        y_ned = X_enu - X_spawn (East displacement)
        z_ned = -(Z_enu - Z_spawn) (Down displacement)
        """
        neu = self.gazebo_enu_to_project_neu(p_enu)
        return self.project_neu_to_px4_ned(neu)

    def px4_ned_to_gazebo_enu(
        self, p_ned: Union[np.ndarray, Tuple[float, float, float]]
    ) -> np.ndarray:
        """
        Direct conversion: PX4 Local NED -> Gazebo ENU.
        """
        neu = self.px4_ned_to_project_neu(p_ned)
        return self.project_neu_to_gazebo_enu(neu)

    # --------------------------------------------------------------------------
    # GLOBAL <-> UAV BODY FRAME TRANSFORMS (HEADING ALIGNMENT)
    # --------------------------------------------------------------------------
    @staticmethod
    def world_vector_to_body_frame(
        vec_world: Union[np.ndarray, Tuple[float, float, float]],
        yaw_rad: float,
        frame: str = "ENU",
    ) -> np.ndarray:
        """
        Transform a 3D relative displacement vector from global frame to UAV body frame.

        If frame == 'ENU':
            vec_world = [dx_east, dy_north, dz_up]
            yaw_rad is measured counter-clockwise from East (+X).
            Body Frame: +X = Forward (optical axis), +Y = Left, +Z = Up.
            [dx_b] = [ cos(yaw)   sin(yaw)  0 ] [ dx ]
            [dy_b] = [-sin(yaw)   cos(yaw)  0 ] [ dy ]
            [dz_b] = [    0          0      1 ] [ dz ]

        If frame == 'NED':
            vec_world = [dx_north, dy_east, dz_down]
            yaw_rad is measured clockwise from North (+X).
            Body Frame: +X = Forward, +Y = Right, +Z = Down.
        """
        v = np.asarray(vec_world, dtype=np.float64)
        c = math.cos(yaw_rad)
        s = math.sin(yaw_rad)

        if frame.upper() == "ENU":
            dx_b = v[0] * c + v[1] * s
            dy_b = -v[0] * s + v[1] * c
            dz_b = v[2]
            return np.array([dx_b, dy_b, dz_b], dtype=np.float32)
        elif frame.upper() == "NED":
            dx_b = v[0] * c + v[1] * s
            dy_b = -v[0] * s + v[1] * c
            dz_b = v[2]
            return np.array([dx_b, dy_b, dz_b], dtype=np.float32)
        else:
            raise ValueError(f"Unknown frame '{frame}'. Supported: 'ENU', 'NED'.")


    @staticmethod
    def ned_to_enu(p_ned, spawn_enu=(-20.0, -20.0, 0.0)):
        """Static helper to convert PX4 Local NED to Gazebo World ENU."""
        p = np.asarray(p_ned, dtype=np.float64)
        sp = np.asarray(spawn_enu, dtype=np.float64)
        east_global = sp[0] + p[1]
        north_global = sp[1] + p[0]
        up_global = sp[2] - p[2]
        return np.array([east_global, north_global, up_global], dtype=np.float32)

    @staticmethod
    def enu_to_ned(p_enu, spawn_enu=(-20.0, -20.0, 0.0)):
        """Static helper to convert Gazebo World ENU to PX4 Local NED."""
        p = np.asarray(p_enu, dtype=np.float64)
        sp = np.asarray(spawn_enu, dtype=np.float64)
        north_rel = p[1] - sp[1]
        east_rel = p[0] - sp[0]
        down_rel = -(p[2] - sp[2])
        return np.array([north_rel, east_rel, down_rel], dtype=np.float32)

    @staticmethod
    def ned_to_enu_yaw(yaw_ned_rad: float) -> float:
        """Convert PX4 NED yaw (CW from North) to Gazebo ENU yaw (CCW from East)."""
        enu_yaw = (math.pi / 2.0) - float(yaw_ned_rad)
        return (enu_yaw + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def enu_to_ned_yaw(yaw_enu_rad: float) -> float:
        """Convert Gazebo ENU yaw (CCW from East) to PX4 NED yaw (CW from North)."""
        ned_yaw = (math.pi / 2.0) - float(yaw_enu_rad)
        return (ned_yaw + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def compute_bearing_yaw(
        p_from: Union[np.ndarray, Tuple[float, float]],
        p_to: Union[np.ndarray, Tuple[float, float]],
        frame: str = "ENU",
    ) -> float:
        """
        Compute target heading yaw angle to point from p_from toward p_to.
        If frame == 'ENU': atan2(dy_north, dx_east), angle CCW from East.
        If frame == 'NED': atan2(dy_east, dx_north), angle CW from North.
        """
        dx = float(p_to[0] - p_from[0])
        dy = float(p_to[1] - p_from[1])
        if frame.upper() == "ENU":
            return math.atan2(dy, dx)
        elif frame.upper() == "NED":
            return math.atan2(dy, dx)
        else:
            raise ValueError(f"Unknown frame '{frame}'.")
