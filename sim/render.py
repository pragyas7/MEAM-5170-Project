"""3D MuJoCo GIF/MP4 and still-frame exporter."""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from env.models import Layout
from sim.config import SimConfig
from sim.mjcf import build_mjcf
from sim.verifier import RolloutResult, verify_plan_mujoco


def render_snapshot(
    layout: Layout,
    path: str | Path,
    *,
    camera: str = "overview",
    width: int = 800,
    height: int = 600,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig(render_width=width, render_height=height, camera_name=camera)
    model = mujoco.MjModel.from_xml_string(build_mjcf(layout, cfg))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=camera)
        frame = renderer.render()
    finally:
        renderer.close()
    Image.fromarray(frame).save(path)
    return path


def render_rollout_gif(
    layout: Layout,
    plan: list[list[str]],
    gif_path: str | Path,
    *,
    sim_cfg: SimConfig | None = None,
    camera: str = "overview",
    fps: int = 16,
    png_path: str | Path | None = None,
) -> RolloutResult:
    sim_cfg = (sim_cfg or SimConfig()).model_copy(update={"camera_name": camera, "record_fps": fps})
    res = verify_plan_mujoco(layout, plan, sim_cfg, record_frames=True)
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    if res.frames:
        # Hold final frame briefly so viewers see the outcome
        frames = list(res.frames) + [res.frames[-1]] * max(4, fps // 2)
        imageio.mimsave(gif_path, frames, fps=fps, loop=0)
        if png_path is not None:
            png_path = Path(png_path)
            png_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(res.frames[-1]).save(png_path)
    return res
