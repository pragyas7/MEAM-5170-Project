"""Simulation configuration and RobotSpec config loader."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from env.models import RobotSpec


class SimConfig(BaseModel):
    timestep: float = 0.01
    g: float = 9.81
    waypoint_tol: float = 0.28
    angle_tol: float = 0.16
    wall_contact_tol: float = 0.008        # penetration / force threshold to trigger wall collision
    wall_force_tol: float = 4.0            # N: real contact force threshold on walls
    box_collision_force_tol: float = 5.0   # N: unintended collision force on non-target boxes
    fragile_push_force_tol: float = 4.0    # N: pushing a fragile box above this damages it
    fragile_lift_force_tol: float = 5.5    # N: excess dynamic/clamp force on fragile lift/carry
    slip_mu_threshold: float = 0.35        # slippery threshold for non-prehensile push instability
    effort_weight: float = 0.02
    record_fps: int = 18
    render_width: int = 640
    render_height: int = 480
    camera_name: str = "overview"


def load_robot_config(path: str | Path | None) -> RobotSpec:
    if path is None:
        return RobotSpec()
    data = json.loads(Path(path).read_text())
    return RobotSpec.model_validate(data)
