"""Procedural MuJoCo MJCF generator for multi-room layouts and the wheeled mobile manipulator.

Builds a physically simulated 3D scene matching `Layout` and `RobotSpec` 1-to-1:
- Floor with room tiling, green drop zones, alcove floors, and subtle waypoint markers
- 3D walls matching exact `Wall` segments and thickness
- Differential-drive wheeled mobile base (`length x width`) with motorized left/right wheels,
  front/rear caster spheres, telescoping prismatic arm (`arm_extra`), vertical lift joint,
  and parallel-jaw gripper fingers
- Free-joint dynamic boxes with true `(sx, sy, mass, mu)` and inactive `<equality><weld>` slots
  that activate dynamically on `grasp` and deactivate on `open-hand`
"""
from __future__ import annotations

import math
from xml.sax.saxutils import escape

from env.geometry import HEADING_ANGLE
from env.models import BoxState, Layout
from sim.config import SimConfig

WALL_HEIGHT = 0.65
BOX_HEIGHT = 0.30
WHEEL_RADIUS = 0.07
WHEEL_HALF_WIDTH = 0.018
CHASSIS_Z = 0.13
CHASSIS_HALF_H = 0.075


def _box_rgba(b: BoxState) -> str:
    if b.fragile:
        return "0.80 0.27 0.20 1"      # crimson = fragile
    if b.mu < 0.35:
        return "0.24 0.52 0.78 1"      # ice blue = slippery
    if b.mass >= 4.0:
        return "0.46 0.30 0.58 1"      # deep purple = heavy
    if b.mass <= 1.5:
        return "0.35 0.68 0.48 1"      # mint green = light
    return "0.84 0.56 0.24 1"          # warm amber = standard


def _initial_robot_spawn(layout: Layout) -> tuple[float, float, float]:
    """Compute a collision-free initial robot pose (offset behind any box sharing its spawn wp)."""
    rx, ry, rth = layout.state.robot.x, layout.state.robot.y, layout.state.robot.theta
    rb = layout.robot
    c, s = math.cos(rth), math.sin(rth)
    for b in layout.state.boxes:
        if math.hypot(b.pose.x - rx, b.pose.y - ry) < 0.45:
            half_along = 0.5 * (b.sx if abs(c) > 0.5 else b.sy)
            standoff = 0.5 * rb.length + rb.arm_extra + half_along + 0.04
            rx = b.pose.x - standoff * c
            ry = b.pose.y - standoff * s
            break
    return rx, ry, rth


def build_mjcf(layout: Layout, sim_cfg: SimConfig | None = None) -> str:
    """Return a complete MuJoCo XML string for `layout`."""
    sim_cfg = sim_cfg or SimConfig()
    rb = layout.robot
    rx, ry, rth = _initial_robot_spawn(layout)
    qz_w = math.cos(0.5 * rth)
    qz_z = math.sin(0.5 * rth)

    # Bounding box of rooms for floor & camera framing
    xs = [r.x for r in layout.rooms] + [r.x + r.w for r in layout.rooms]
    ys = [r.y for r in layout.rooms] + [r.y + r.h for r in layout.rooms]
    for a in layout.alcoves:
        xs += [a.x, a.x + a.w]
        ys += [a.y, a.y + a.h]
    min_x, max_x = min(xs) - 0.6, max(xs) + 0.6
    min_y, max_y = min(ys) - 0.6, max(ys) + 0.6
    cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y)

    half_l = 0.5 * rb.length
    half_w = 0.5 * rb.width
    wheel_y = max(0.08, half_w - WHEEL_HALF_WIDTH)
    chassis_half_w = max(0.06, half_w - 2.0 * WHEEL_HALF_WIDTH - 0.004)
    caster_x = max(0.06, half_l - 0.055)
    # Arm geometry: when arm_slide = 0 (stowed), arm tip sits right at +half_l.
    # When arm_slide = rb.arm_extra (extended-low), arm tip reaches +half_l + rb.arm_extra.
    arm_half_len = 0.5 * rb.arm_extra
    arm_base_x = half_l - arm_half_len
    finger_len = 0.14
    finger_x = half_l - 0.5 * finger_len  # retracted flush with chassis front

    wall_geoms: list[str] = []
    for idx, w in enumerate(layout.walls):
        wx = 0.5 * (w.x1 + w.x2)
        wy = 0.5 * (w.y1 + w.y2)
        if abs(w.x1 - w.x2) < 1e-6:
            sx = 0.5 * w.thickness
            sy = max(0.02, 0.5 * abs(w.y2 - w.y1))
        else:
            sx = max(0.02, 0.5 * abs(w.x2 - w.x1))
            sy = 0.5 * w.thickness
        wall_geoms.append(
            f'    <geom name="wall_{idx}" type="box" pos="{wx:.4f} {wy:.4f} {0.5 * WALL_HEIGHT:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {0.5 * WALL_HEIGHT:.4f}" '
            f'rgba="0.22 0.28 0.35 1" contype="1" conaffinity="1" friction="0.6 0.005 0.0001"/>'
        )

    decor_geoms: list[str] = []
    # Floor patches for rooms & alcoves (visual only: contype=0 conaffinity=0)
    for r in layout.rooms:
        decor_geoms.append(
            f'    <geom name="floor_{escape(r.name)}" type="box" pos="{r.center[0]:.4f} {r.center[1]:.4f} 0.0005" '
            f'size="{0.5 * r.w:.4f} {0.5 * r.h:.4f} 0.0005" rgba="0.91 0.93 0.96 0.45" contype="0" conaffinity="0"/>'
        )
    for fr in layout.floor_regions:
        fr_rgba = "0.66 0.88 0.98 0.92" if fr.surface == "ice" else "0.74 0.56 0.44 0.92"
        decor_geoms.append(
            f'    <geom name="vis_fr_{escape(fr.name)}" type="box" pos="{fr.center[0]:.4f} {fr.center[1]:.4f} 0.0014" '
            f'size="{0.5 * fr.w:.4f} {0.5 * fr.h:.4f} 0.0005" rgba="{fr_rgba}" contype="0" conaffinity="0"/>'
        )
    for a in layout.alcoves:
        decor_geoms.append(
            f'    <geom name="floor_{escape(a.name)}" type="box" pos="{a.center[0]:.4f} {a.center[1]:.4f} 0.0015" '
            f'size="{0.5 * a.w:.4f} {0.5 * a.h:.4f} 0.001" rgba="0.95 0.91 0.83 1" contype="0" conaffinity="0"/>'
        )
    for z in layout.zones:
        decor_geoms.append(
            f'    <geom name="zone_{escape(z.name)}" type="box" pos="{z.center[0]:.4f} {z.center[1]:.4f} 0.0025" '
            f'size="{0.5 * z.w:.4f} {0.5 * z.h:.4f} 0.001" rgba="0.32 0.72 0.46 0.55" contype="0" conaffinity="0"/>'
        )
    nt = set(layout.no_turn)
    for wp in layout.waypoints:
        if wp.kind == "button":
            rgba = "0.86 0.22 0.22 0.75"
        elif wp.name in nt:
            rgba = "0.82 0.28 0.22 0.6"
        else:
            rgba = "0.22 0.45 0.72 0.45"
        decor_geoms.append(
            f'    <geom name="wp_{escape(wp.name)}" type="cylinder" pos="{wp.x:.4f} {wp.y:.4f} 0.003" '
            f'size="0.065 0.0015" rgba="{rgba}" contype="0" conaffinity="0"/>'
        )

    # Physical floor slabs (exact top at z=0.0): partition ground around FloorRegion rectangles
    ground_geoms: list[str] = []
    if not layout.floor_regions:
        ground_geoms.append(
            f'    <geom name="ground" type="plane" pos="{cx:.2f} {cy:.2f} 0" size="{span + 4.0:.2f} {span + 4.0:.2f} 0.1"\n'
            f'          material="floor_mat" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>'
        )
    else:
        gx_lo, gx_hi = min_x - 2.0, max_x + 2.0
        gy_lo, gy_hi = min_y - 2.0, max_y + 2.0
        xs_cut = sorted({round(gx_lo, 4), round(gx_hi, 4)} | {round(v, 4) for fr in layout.floor_regions for v in (fr.x, fr.x + fr.w)})
        ys_cut = sorted({round(gy_lo, 4), round(gy_hi, 4)} | {round(v, 4) for fr in layout.floor_regions for v in (fr.y, fr.y + fr.h)})
        slab_h = 0.05
        cell_idx = 0
        for ix in range(len(xs_cut) - 1):
            x0, x1 = xs_cut[ix], xs_cut[ix + 1]
            if x1 - x0 < 1e-4:
                continue
            for iy in range(len(ys_cut) - 1):
                y0, y1 = ys_cut[iy], ys_cut[iy + 1]
                if y1 - y0 < 1e-4:
                    continue
                mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
                hit_fr = next((fr for fr in layout.floor_regions if fr.contains(mx, my)), None)
                if hit_fr is not None:
                    fr_rgba = "0.66 0.88 0.98 1" if hit_fr.surface == "ice" else "0.74 0.56 0.44 1"
                    ground_geoms.append(
                        f'    <geom name="floor_region_{escape(hit_fr.name)}_{cell_idx}" type="box" '
                        f'pos="{mx:.4f} {my:.4f} -{slab_h:.4f}" size="{hx:.4f} {hy:.4f} {slab_h:.4f}" '
                        f'priority="2" friction="{hit_fr.mu_floor:.3f} 0.005 0.0001" rgba="{fr_rgba}" contype="1" conaffinity="1"/>'
                    )
                else:
                    ground_geoms.append(
                        f'    <geom name="ground_{cell_idx}" type="box" '
                        f'pos="{mx:.4f} {my:.4f} -{slab_h:.4f}" size="{hx:.4f} {hy:.4f} {slab_h:.4f}" '
                        f'material="floor_mat" priority="0" friction="0.8 0.005 0.0001" contype="1" conaffinity="1"/>'
                    )
                cell_idx += 1

    # Physical hinged doors + unlock buttons for doorways with `has_door=True`
    door_bodies: list[str] = []
    door_actuators: list[str] = []
    for d in layout.doorways:
        if not d.has_door:
            continue
        leaf_len = max(0.20, 0.5 * d.width - 0.035)
        leaf_thick = 0.036
        door_gap_z = 0.035
        door_h = WALL_HEIGHT - door_gap_z - 0.02
        door_z = door_gap_z + 0.5 * door_h
        lock_range = "-80 80" if d.locked else "0 0"
        if d.axis == "x":
            h1x, h1y = d.x + 0.5 * layout.wall_t, d.y + 0.025
            g1x, g1y = 0.0, 0.5 * leaf_len
            h2x, h2y = d.x + 0.5 * layout.wall_t, d.y + d.h - 0.025
            g2x, g2y = 0.0, -0.5 * leaf_len
            sx_d, sy_d = 0.5 * leaf_thick, 0.5 * leaf_len
        else:
            h1x, h1y = d.x + 0.025, d.y + 0.5 * layout.wall_t
            g1x, g1y = 0.5 * leaf_len, 0.0
            h2x, h2y = d.x + d.w - 0.025, d.y + 0.5 * layout.wall_t
            g2x, g2y = -0.5 * leaf_len, 0.0
            sx_d, sy_d = 0.5 * leaf_len, 0.5 * leaf_thick
        for leaf_tag, (hx, hy, gx, gy) in (("", (h1x, h1y, g1x, g1y)), ("_2", (h2x, h2y, g2x, g2y))):
            door_bodies.append(
                f'    <body name="door_{escape(d.name)}{leaf_tag}" pos="{hx:.4f} {hy:.4f} {door_z:.4f}">\n'
                f'      <joint name="jnt_door_{escape(d.name)}{leaf_tag}" type="hinge" axis="0 0 1" range="-1.85 1.85" damping="0.35"/>\n'
                f'      <geom name="geom_door_{escape(d.name)}{leaf_tag}" type="box" pos="{gx:.4f} {gy:.4f} 0" '
                f'size="{sx_d:.4f} {sy_d:.4f} {0.5 * door_h:.4f}" mass="1.5" '
                f'rgba="0.62 0.36 0.18 1" contype="1" conaffinity="1" friction="0.25 0.005 0.0001"/>\n'
                f'    </body>'
            )
            door_actuators.append(
                f'    <position name="act_door_{escape(d.name)}{leaf_tag}" joint="jnt_door_{escape(d.name)}{leaf_tag}" '
                f'kp="180" kv="18" ctrlrange="-1.85 1.85" forcerange="{lock_range}"/>'
            )
        if d.button_pose is not None:
            bp = d.button_pose
            bqw = math.cos(0.5 * bp.theta)
            bqz = math.sin(0.5 * bp.theta)
            door_bodies.append(
                f'    <body name="btn_{escape(d.name)}" pos="{bp.x:.4f} {bp.y:.4f} {CHASSIS_Z + 0.01:.4f}" '
                f'quat="{bqw:.6f} 0 0 {bqz:.6f}">\n'
                f'      <joint name="jnt_btn_{escape(d.name)}" type="slide" axis="1 0 0" range="0 0.04" damping="2.0"/>\n'
                f'      <geom name="geom_btn_{escape(d.name)}" type="box" size="0.018 0.055 0.045" mass="0.2" '
                f'rgba="0.86 0.18 0.16 1" contype="1" conaffinity="1"/>\n'
                f'    </body>'
            )
            door_actuators.append(
                f'    <position name="act_btn_{escape(d.name)}" joint="jnt_btn_{escape(d.name)}" '
                f'kp="40" kv="4" ctrlrange="0 0.04" forcerange="-10 10"/>'
            )

    # Dynamic boxes
    box_bodies: list[str] = []
    weld_lines: list[str] = []
    for b in layout.state.boxes:
        bqz_w = math.cos(0.5 * b.pose.theta)
        bqz_z = math.sin(0.5 * b.pose.theta)
        # Keep box slightly narrower than visual margin to avoid phantom contact on tight doors
        hx = max(0.08, 0.5 * b.sx)
        hy = max(0.08, 0.5 * b.sy)
        hz = 0.5 * BOX_HEIGHT
        rgba = _box_rgba(b)
        box_bodies.append(
            f'    <body name="box_{escape(b.name)}" pos="{b.pose.x:.4f} {b.pose.y:.4f} {hz + 0.002:.4f}" '
            f'quat="{bqz_w:.6f} 0 0 {bqz_z:.6f}">\n'
            f'      <freejoint name="jnt_box_{escape(b.name)}"/>\n'
            f'      <geom name="geom_box_{escape(b.name)}" type="box" size="{hx:.4f} {hy:.4f} {hz:.4f}" '
            f'mass="{b.mass:.3f}" priority="1" friction="{b.mu:.3f} 0.005 0.0001" '
            f'rgba="{rgba}" contype="1" conaffinity="1" solref="0.015 1.0"/>\n'
            f'    </body>'
        )
        weld_lines.append(
            f'    <weld name="weld_{escape(b.name)}" body1="gripper_palm" body2="box_{escape(b.name)}" '
            f'active="false" solref="0.01 1.0" solimp="0.95 0.99 0.001"/>'
        )

    # Camera height based on floorplan span
    cam_h = max(7.5, 1.15 * span)
    iso_dist = max(6.5, 0.92 * span)

    xml = f"""<mujoco model="{escape(layout.id)}">
  <compiler angle="radian" coordinate="local"/>
  <option timestep="{sim_cfg.timestep}" gravity="0 0 -{sim_cfg.g}" integrator="implicitfast" solver="Newton" iterations="40" noslip_iterations="3"/>
  <visual>
    <global offwidth="{sim_cfg.render_width}" offheight="{sim_cfg.render_height}"/>
    <headlight diffuse="0.48 0.48 0.48" ambient="0.22 0.22 0.22" specular="0.10 0.10 0.10"/>
    <rgba haze="0.92 0.94 0.96 1"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.72 0.76 0.81" rgb2="0.78 0.82 0.87"/>
    <material name="floor_mat" texture="grid_tex" texrepeat="24 24" reflectance="0.03"/>
  </asset>

  <worldbody>
    <light pos="{cx:.2f} {cy:.2f} {cam_h + 2.0:.2f}" dir="0 0 -1" diffuse="0.55 0.55 0.55" directional="true" castshadow="true"/>
    <camera name="overview" pos="{cx:.2f} {cy - 0.10 * span:.2f} {cam_h:.2f}" xyaxes="1 0 0 0 0.99 0.10" fovy="50"/>
    <camera name="iso" pos="{cx - 0.55 * iso_dist:.2f} {cy - 0.72 * iso_dist:.2f} {0.72 * iso_dist:.2f}"
            mode="targetbody" target="robot_base" fovy="46"/>

{chr(10).join(ground_geoms)}

{chr(10).join(decor_geoms)}
{chr(10).join(wall_geoms)}
{chr(10).join(door_bodies)}

    <!-- Wheeled Mobile Manipulator matching RobotSpec -->
    <body name="robot_base" pos="{rx:.4f} {ry:.4f} {CHASSIS_Z:.4f}" quat="{qz_w:.6f} 0 0 {qz_z:.6f}">
      <freejoint name="robot_root"/>
      <geom name="robot_chassis" type="box" size="{half_l:.4f} {chassis_half_w:.4f} {CHASSIS_HALF_H:.4f}"
            mass="24.0" rgba="0.13 0.31 0.56 1" friction="0.2 0.005 0.0001" contype="1" conaffinity="1"/>
      <!-- Rear battery counterweight keeps both drive wheels firmly planted even with heavy front payload -->
      <geom name="robot_battery" type="box" pos="{-0.55 * half_l:.4f} 0 -0.02"
            size="{0.34 * half_l:.4f} {0.75 * chassis_half_w:.4f} 0.045"
            mass="28.0" rgba="0.10 0.24 0.44 1" contype="0" conaffinity="0"/>
      <!-- Front bumper indicator & LiDAR puck (visual heading cue) -->
      <geom name="robot_front_bar" type="box" pos="{half_l - 0.015:.4f} 0 {CHASSIS_HALF_H + 0.015:.4f}"
            size="0.018 {0.75 * chassis_half_w:.4f} 0.015" rgba="0.95 0.62 0.12 1" contype="0" conaffinity="0"/>
      <geom name="robot_lidar" type="cylinder" pos="-0.06 0 {CHASSIS_HALF_H + 0.04:.4f}"
            size="0.065 0.04" rgba="0.16 0.20 0.26 1" contype="0" conaffinity="0"/>

      <!-- Low-friction front and rear support casters (priority=3 keeps 0.001 omni-friction over all FloorRegions) -->
      <geom name="caster_front" type="sphere" pos="{caster_x:.4f} 0 -{CHASSIS_Z - 0.0405:.4f}" size="0.04"
            mass="0.3" priority="3" friction="0.001 0.0001 0.0001" rgba="0.3 0.3 0.3 1" contype="1" conaffinity="1"/>
      <geom name="caster_rear" type="sphere" pos="-{caster_x:.4f} 0 -{CHASSIS_Z - 0.0405:.4f}" size="0.04"
            mass="0.3" priority="3" friction="0.001 0.0001 0.0001" rgba="0.3 0.3 0.3 1" contype="1" conaffinity="1"/>

      <!-- Left & right differential-drive wheels (priority=3 keeps rubber traction over any floor surface) -->
      <body name="wheel_left" pos="0 {wheel_y:.4f} -{CHASSIS_Z - WHEEL_RADIUS:.4f}">
        <joint name="jnt_wheel_left" type="hinge" axis="0 1 0" damping="0.05"/>
        <geom name="geom_wheel_left" type="cylinder" quat="0.707107 0.707107 0 0"
              size="{WHEEL_RADIUS:.4f} {WHEEL_HALF_WIDTH:.4f}" mass="1.0"
              priority="3" friction="2.0 0.005 0.0005" rgba="0.12 0.14 0.17 1" contype="1" conaffinity="1"/>
      </body>
      <body name="wheel_right" pos="0 -{wheel_y:.4f} -{CHASSIS_Z - WHEEL_RADIUS:.4f}">
        <joint name="jnt_wheel_right" type="hinge" axis="0 1 0" damping="0.05"/>
        <geom name="geom_wheel_right" type="cylinder" quat="0.707107 0.707107 0 0"
              size="{WHEEL_RADIUS:.4f} {WHEEL_HALF_WIDTH:.4f}" mass="1.0"
              priority="3" friction="2.0 0.005 0.0005" rgba="0.12 0.14 0.17 1" contype="1" conaffinity="1"/>
      </body>

      <!-- Telescoping arm (extends forward by arm_extra) + vertical lift + parallel-jaw gripper -->
      <body name="arm_boom" pos="0 0 0.01">
        <joint name="jnt_arm_extend" type="slide" axis="1 0 0" range="0 {rb.arm_extra:.4f}" damping="6.0"/>
        <geom name="geom_arm_boom" type="box" pos="{arm_base_x:.4f} 0 0"
              size="{arm_half_len:.4f} 0.045 0.025" mass="0.5"
              rgba="0.88 0.48 0.14 1" contype="1" conaffinity="1"/>

        <body name="gripper_palm" pos="{half_l:.4f} 0 0">
          <joint name="jnt_arm_lift" type="slide" axis="0 0 1" range="0 0.06" damping="4.0"/>
          <geom name="geom_palm" type="box" pos="-0.02 0 0" size="0.02 0.11 0.04" mass="0.2"
                rgba="0.24 0.28 0.34 1" contype="1" conaffinity="1"/>

          <body name="finger_left" pos="-0.01 0.09 0">
            <joint name="jnt_finger_left" type="slide" axis="0 1 0" range="-0.075 0.15" damping="2.0"/>
            <geom name="geom_finger_left" type="box" pos="-0.045 0 0"
                  size="0.045 0.014 0.032" mass="0.08"
                  rgba="0.92 0.56 0.16 1" contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>
          </body>
          <body name="finger_right" pos="-0.01 -0.09 0">
            <joint name="jnt_finger_right" type="slide" axis="0 -1 0" range="-0.075 0.15" damping="2.0"/>
            <geom name="geom_finger_right" type="box" pos="-0.045 0 0"
                  size="0.045 0.014 0.032" mass="0.08"
                  rgba="0.92 0.56 0.16 1" contype="1" conaffinity="1" friction="1.0 0.01 0.001"/>
          </body>
        </body>
      </body>
    </body>

{chr(10).join(box_bodies)}
  </worldbody>

  <contact>
    <exclude body1="robot_base" body2="gripper_palm"/>
    <exclude body1="robot_base" body2="finger_left"/>
    <exclude body1="robot_base" body2="finger_right"/>
    <exclude body1="arm_boom" body2="finger_left"/>
    <exclude body1="arm_boom" body2="finger_right"/>
    <exclude body1="finger_left" body2="finger_right"/>
  </contact>

  <equality>
{chr(10).join(weld_lines)}
  </equality>

  <actuator>
    <velocity name="act_wheel_left" joint="jnt_wheel_left" kv="10.0" forcerange="-18 18"/>
    <velocity name="act_wheel_right" joint="jnt_wheel_right" kv="10.0" forcerange="-18 18"/>
    <position name="act_arm_extend" joint="jnt_arm_extend" kp="800" kv="50" ctrlrange="0 {rb.arm_extra:.4f}" forcerange="-200 200"/>
    <position name="act_arm_lift" joint="jnt_arm_lift" kp="2200" kv="90" ctrlrange="0 0.06" forcerange="-350 350"/>
    <position name="act_finger_left" joint="jnt_finger_left" kp="80" kv="8" ctrlrange="-0.075 0.15" forcerange="-25 25"/>
    <position name="act_finger_right" joint="jnt_finger_right" kp="80" kv="8" ctrlrange="-0.075 0.15" forcerange="-25 25"/>
{chr(10).join(door_actuators)}
  </actuator>
</mujoco>
"""
    return xml
