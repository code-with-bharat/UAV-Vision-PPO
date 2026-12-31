#!/usr/bin/env python3
"""
generalized_route_adapter.py
Adapter and Schema Validator for Generalized Coverage Routes to PX4 Offboard Control.

Converts validated JSON coverage routes from GeneralizedFieldPipeline into the
coordinate representation expected by the PX4 offboard interface.

Strict Guarantees:
1. Rejects unvalidated, corrupted, or out-of-boundary routes.
2. Validates 3D geofence bounds (altitude in [1.0, 5.0] m).
3. Transforms Farm ENU coordinates to PX4 Local NED relative to vehicle spawn.
4. Preserves complete route provenance (selection source, confidence, pattern state).
5. Zero assumptions: Never infers metric coordinates from pixels without verified calibration.
"""

import os
import json
import math
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


class RouteAdapterError(Exception):
    """Raised when route fails schema or safety validation."""
    pass


class GeneralizedRouteAdapter:
    """
    Adapter between GeneralizedFieldPipeline route artifacts and PX4 Offboard Control.
    """

    # Supported Geofence Bounds in Farm ENU coordinates (meters)
    DEFAULT_GEOFENCE_X = (-25.0, 25.0)
    DEFAULT_GEOFENCE_Y = (-25.0, 25.0)
    DEFAULT_GEOFENCE_Z = (1.0, 5.0)

    def __init__(self,
                 geofence_x: Tuple[float, float] = DEFAULT_GEOFENCE_X,
                 geofence_y: Tuple[float, float] = DEFAULT_GEOFENCE_Y,
                 geofence_z: Tuple[float, float] = DEFAULT_GEOFENCE_Z):
        self.geofence_x = geofence_x
        self.geofence_y = geofence_y
        self.geofence_z = geofence_z

        self.route_data: Optional[Dict[str, Any]] = None
        self.route_id: str = ""
        self.selection_source: str = ""
        self.detection_confidence: float = 0.0
        self.pattern_state: str = ""
        self.creation_time: str = ""
        self.waypoints_farm_enu: Optional[np.ndarray] = None
        self.field_vertices: Optional[np.ndarray] = None
        self.total_path_length_m: float = 0.0
        self.min_obstacle_clearance_m: float = 0.0
        self.is_valid: bool = False

    def load_from_json(self, json_path: str) -> Dict[str, Any]:
        """
        Loads and validates a generalized coverage route JSON file.
        Raises RouteAdapterError if file is missing, malformed, or violates safety bounds.
        """
        if not os.path.exists(json_path):
            raise RouteAdapterError(f"Route file does not exist: {json_path}")

        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise RouteAdapterError(f"Malformed JSON syntax in {json_path}: {e}")
        except Exception as e:
            raise RouteAdapterError(f"Failed to read route file {json_path}: {e}")

        return self.load_from_dict(data)

    def load_from_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validates parsed route dictionary and extracts metric waypoints.
        """
        # 1. Required Top-Level Keys
        required_keys = [
            "route_id", "selection_source", "field_geometry",
            "parameters", "validation", "summary_metrics", "waypoints"
        ]
        missing = [k for k in required_keys if k not in data]
        if missing:
            raise RouteAdapterError(f"Route schema missing required top-level keys: {missing}")

        # 2. Provenance & Source Check
        self.route_id = str(data["route_id"])
        self.selection_source = str(data["selection_source"])
        if self.selection_source not in ["detected_aerial_pattern", "automatic_zigzag_generator"]:
            raise RouteAdapterError(f"Invalid route selection_source '{self.selection_source}'.")

        self.detection_confidence = float(data.get("detection_confidence", 0.0))
        self.pattern_state = str(data.get("pattern_state", "UNKNOWN"))
        self.creation_time = str(data.get("creation_time", "UNKNOWN"))

        # 3. Validation Section Integrity Check
        val_sec = data["validation"]
        if not bool(val_sec.get("is_valid", False)):
            reasons = val_sec.get("reasons", ["Unspecified failure"])
            raise RouteAdapterError(f"Route flagged invalid by planner validation: {reasons}")

        safety_margin = float(data["parameters"].get("safety_margin_m", 0.80))
        min_clr = float(val_sec.get("min_obstacle_clearance_m", 0.0))
        if min_clr < safety_margin - 1e-4:
            raise RouteAdapterError(f"Route obstacle clearance {min_clr:.3f}m < required safety margin {safety_margin:.2f}m")

        self.min_obstacle_clearance_m = min_clr
        self.total_path_length_m = float(val_sec.get("total_path_length_m", 0.0))

        # 4. Field Geometry Extraction
        geom = data["field_geometry"]
        verts = geom.get("vertices", [])
        if len(verts) < 3:
            raise RouteAdapterError(f"Field geometry has fewer than 3 vertices ({len(verts)})")
        self.field_vertices = np.array(verts, dtype=np.float64)

        # 5. Waypoints Array Extraction & Validation
        raw_wps = data["waypoints"]
        if len(raw_wps) < 2:
            raise RouteAdapterError(f"Route must contain at least 2 waypoints, got {len(raw_wps)}")

        wps_list = []
        for i, wp in enumerate(raw_wps):
            if not isinstance(wp, dict) or "x" not in wp or "y" not in wp or "z" not in wp:
                raise RouteAdapterError(f"Waypoint #{i+1} missing x, y, or z coordinates.")
            x = float(wp["x"])
            y = float(wp["y"])
            z = float(wp["z"])

            # Check 3D Geofence
            if not (self.geofence_x[0] <= x <= self.geofence_x[1]):
                raise RouteAdapterError(f"WP#{i+1} X={x:.2f}m outside geofence [{self.geofence_x[0]}, {self.geofence_x[1]}]")
            if not (self.geofence_y[0] <= y <= self.geofence_y[1]):
                raise RouteAdapterError(f"WP#{i+1} Y={y:.2f}m outside geofence [{self.geofence_y[0]}, {self.geofence_y[1]}]")
            if not (self.geofence_z[0] <= z <= self.geofence_z[1]):
                raise RouteAdapterError(f"WP#{i+1} Z={z:.2f}m outside altitude geofence [{self.geofence_z[0]}, {self.geofence_z[1]}]")

            wps_list.append([x, y, z])

        # Check for degenerate zero-length consecutive segments
        for i in range(len(wps_list) - 1):
            d = math.hypot(wps_list[i+1][0] - wps_list[i][0], wps_list[i+1][1] - wps_list[i][1])
            if d < 0.05:
                raise RouteAdapterError(f"Degenerate zero-length segment between WP#{i+1} and WP#{i+2} ({d:.4f}m)")

        self.waypoints_farm_enu = np.array(wps_list, dtype=np.float32)
        self.route_data = data
        self.is_valid = True

        return {
            "status": "VALID",
            "route_id": self.route_id,
            "selection_source": self.selection_source,
            "detection_confidence": self.detection_confidence,
            "pattern_state": self.pattern_state,
            "total_waypoints": len(self.waypoints_farm_enu),
            "total_path_length_m": self.total_path_length_m,
            "min_obstacle_clearance_m": self.min_obstacle_clearance_m
        }

    def get_farm_waypoints(self) -> np.ndarray:
        """
        Returns waypoints in Farm ENU coordinates [X_east, Y_north, Z_up].
        Shape: (N, 3), dtype: np.float32.
        """
        if not self.is_valid or self.waypoints_farm_enu is None:
            raise RouteAdapterError("No valid route loaded in adapter.")
        return self.waypoints_farm_enu.copy()

    def get_px4_ned_waypoints(self, spawn_x_farm: float, spawn_y_farm: float) -> np.ndarray:
        """
        Transforms Farm ENU waypoints to PX4 Local NED relative to vehicle spawn position.
        In PX4 Local NED:
          North = Farm Y - spawn_y_farm
          East  = Farm X - spawn_x_farm
          Down  = -Farm Z
        Shape: (N, 3) where columns are [North, East, Down].
        """
        if not self.is_valid or self.waypoints_farm_enu is None:
            raise RouteAdapterError("No valid route loaded in adapter.")

        n_wps = len(self.waypoints_farm_enu)
        ned_wps = np.zeros((n_wps, 3), dtype=np.float32)
        for i in range(n_wps):
            x_f, y_f, z_f = self.waypoints_farm_enu[i]
            north = float(y_f - spawn_y_farm)
            east = float(x_f - spawn_x_farm)
            down = -float(z_f)
            ned_wps[i] = [north, east, down]

        return ned_wps

    def get_trajectory_setpoint(self,
                                wp_index: int,
                                spawn_x_farm: float,
                                spawn_y_farm: float) -> Dict[str, Any]:
        """
        Generates the exact TrajectorySetpoint field values for waypoint wp_index.
        """
        if not self.is_valid or self.waypoints_farm_enu is None:
            raise RouteAdapterError("No valid route loaded in adapter.")
        if not (0 <= wp_index < len(self.waypoints_farm_enu)):
            raise IndexError(f"Waypoint index {wp_index} out of bounds (total: {len(self.waypoints_farm_enu)})")

        x_f, y_f, z_f = self.waypoints_farm_enu[wp_index]
        north = float(y_f - spawn_y_farm)
        east = float(x_f - spawn_x_farm)
        down = -float(z_f)

        return {
            "index": wp_index + 1,
            "farm_target_enu": [round(float(x_f), 3), round(float(y_f), 3), round(float(z_f), 3)],
            "px4_setpoint_ned": [round(north, 3), round(east, 3), round(down, 3)],
            "yaw": math.nan,
            "yawspeed": math.nan
        }

    def get_route_provenance(self) -> Dict[str, Any]:
        """
        Returns full provenance metadata.
        """
        if not self.is_valid:
            raise RouteAdapterError("No valid route loaded in adapter.")
        return {
            "route_id": self.route_id,
            "creation_time": self.creation_time,
            "selection_source": self.selection_source,
            "detection_confidence": self.detection_confidence,
            "pattern_state": self.pattern_state,
            "total_waypoints": len(self.waypoints_farm_enu) if self.waypoints_farm_enu is not None else 0,
            "total_path_length_m": self.total_path_length_m,
            "min_obstacle_clearance_m": self.min_obstacle_clearance_m,
            "is_collision_free": True
        }
