from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np
from core.scene_graph import ObjectNode

@dataclass
class NavigationGoal:
    x: float
    y: float
    yaw: float
    is_verification_waypoint: bool
    clearance_margin: float
    reason: str

class AccessibilitySolver:
    def __init__(self,
                 wheelchair_width: float = 0.70,
                 wheelchair_length: float = 1.10,
                 nominal_margin: float = 0.15,
                 worst_case_margin: float = 0.35,
                 nominal_standoff: float = 0.75,
                 reobs_standoff: float = 1.50):
        self. width = wheelchair_width
        self.length = wheelchair_length
        self.nominal_margin = nominal_margin
        self.worst_case_margin = worst_case_margin
        self.nominal_standoff = nominal_standoff
        self.reobs_standoff = reobs_standoff

    def solve_goal(self,
                   target_node: ObjectNode,
                   needs_reobservation: bool,
                   intent: str,
                   occupancy_grid: np.ndarray,
                   grid_resolution: float = 0.05,
                   grid_origin_xy: Tuple[float, float] = (-5.0, -5.0),
                   ) -> Optional[NavigationGoal]:
        margin = self.worst_case_margin if needs_reobservation else self.nominal_margin
        standoff = self.reobs_standoff if needs_reobservation else (0.35 if intent == "dock_under" else self.nominal_standoff)

        tx, ty = float(target_node.xyz[0]), float(target_node.xyz[1])
        half_obj = float(max(target_node.bbox_size[0], target_node.bbox_size[1])) / 2.0
        radius = half_obj + standoff

        best_goal = None
        for i in range(16):
            angle = (2.0 * math.pi * i) / 16.0
            gx = tx + radius * math.cos(angle)
            gy = ty + radius * math.sin(angle)

            yaw = math.atan2(ty-gy, tx-gx)
            if intent == "park_beside":
                yaw += math.pi / 2.0

            if self._is_footprint_free(gx, gy, yaw, margin, occupancy_grid, grid_resolution, grid_origin_xy):
                best_goal = NavigationGoal(
                    x=round(gx,3),
                    y=round(gy,3),
                    yaw=round(yaw,3),
                    is_verification_waypoint=needs_reobservation,
                    clearance_margin=margin,
                    reason=(
                        "Worst-case safety standoff for active re-observation" if needs_reobservation
                        else f"Safe collision-free pose for intent '{intent}'" 
                    ),
                )
                break
        return best_goal

    def _is_footprint_free(
            self,
            gx: float,
            gy: float,
            yaw: float,
            margin: float,
            grid: np.ndarray,
            res: float,
            origin: Tuple[float, float],
    ) -> bool:
        half_l = (self.length / 2.0) + margin
        half_w = (self.width / 2.0) + margin
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        for lx in np.arange(-half_l, half_l + res, res):
            for ly in np.arange(-half_w, half_w + res, res):
                wx = gx + (lx * cos_y -ly * sin_y)
                wy = gy + (lx * sin_y + ly * cos_y)
                col = int((wx-origin[0])/res)
                row = int((wy - origin[1])/res)

                if row < 0 or row >= grid.shape[0] or col < 0 or col >= grid.shape[1]:
                    return False
                if grid[row, col] > 0:
                    return False

            return True