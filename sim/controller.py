"""Closed-loop trajectory-tracking controllers executing PDDL skills inside MuJoCo.

Uses real MuJoCo differential-drive wheel velocity/torque control, prismatic arm/gripper
actuators, `<equality><weld>` grasp attachment, and contact-force monitoring.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from env.geometry import HEADING_ANGLE, HEADING_VEC, OPPOSITE
from env.models import BoxState, Layout
from sim.config import SimConfig
from sim.mjcf import WHEEL_HALF_WIDTH, WHEEL_RADIUS


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _quat_yaw(quat: np.ndarray) -> float:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _smooth_step(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


@dataclass
class ActionOutcome:
    success: bool
    failure_reason: str | None = None
    message: str = ""
    sim_time: float = 0.0
    cost: float = 0.0
    peak_contact_force: float = 0.0


class MuJoCoController:
    """Stateful closed-loop skill executor over a compiled MuJoCo model/data pair."""

    def __init__(
        self,
        layout: Layout,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        sim_cfg: SimConfig | None = None,
        *,
        record_frames: bool = False,
    ):
        self.layout = layout
        self.model = model
        self.data = data
        self.cfg = sim_cfg or SimConfig()
        self.rb = layout.robot
        self.track = 2.0 * max(0.08, 0.5 * self.rb.width - WHEEL_HALF_WIDTH)
        self.wp_map = {w.name: w for w in layout.waypoints}
        self.box_specs: dict[str, BoxState] = {b.name: b for b in layout.state.boxes}

        # Body / actuator / equality IDs
        self.robot_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        self.palm_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_palm")
        self.act_wl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_wheel_left")
        self.act_wr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_wheel_right")
        self.act_arm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_arm_extend")
        self.act_lift = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_arm_lift")
        self.act_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_finger_left")
        self.act_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_finger_right")

        self.box_body_ids: dict[str, int] = {}
        self.box_geom_ids: dict[str, int] = {}
        self.box_weld_ids: dict[str, int] = {}
        for b in layout.state.boxes:
            self.box_body_ids[b.name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"box_{b.name}")
            self.box_geom_ids[b.name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_box_{b.name}")
            self.box_weld_ids[b.name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"weld_{b.name}")

        # Classify geom IDs for fast contact inspection
        self.wall_geoms: set[int] = set()
        self.arm_geoms: set[int] = set()
        self.base_geoms: set[int] = set()
        self.ground_geoms: set[int] = set()
        self.door_geoms: dict[int, str] = {}
        self.btn_geoms: dict[int, str] = {}
        for gid in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if name == "ground" or name.startswith("ground_") or name.startswith("floor_region_"):
                self.ground_geoms.add(gid)
            elif name.startswith("wall_"):
                self.wall_geoms.add(gid)
            elif name.startswith("geom_door_"):
                d_key = name[len("geom_door_") :]
                if d_key.endswith("_2"):
                    d_key = d_key[:-2]
                self.door_geoms[gid] = d_key
            elif name.startswith("geom_btn_"):
                self.btn_geoms[gid] = name[len("geom_btn_") :]
            elif name in ("geom_arm_boom", "geom_palm", "geom_finger_left", "geom_finger_right"):
                self.arm_geoms.add(gid)
            elif name in ("robot_chassis", "geom_wheel_left", "geom_wheel_right", "caster_front", "caster_rear"):
                self.base_geoms.add(gid)
        self.robot_geoms = self.base_geoms | self.arm_geoms
        self.geom_to_box: dict[int, str] = {gid: bname for bname, gid in self.box_geom_ids.items()}

        # Door & button state/joint/actuator maps (double-leaf doors: leaf 1 + leaf 2)
        self.door_jnt_ids: dict[str, list[int]] = {}
        self.door_act_ids: dict[str, list[int]] = {}
        self.door_locked: dict[str, bool] = {}
        self.door_open: dict[str, bool] = {}
        self.btn_act_ids: dict[str, int] = {}
        self.btn_geom_ids: dict[str, int] = {}
        for d in layout.doorways:
            if not d.has_door:
                continue
            self.door_jnt_ids[d.name] = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"jnt_door_{d.name}"),
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"jnt_door_{d.name}_2"),
            ]
            self.door_act_ids[d.name] = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_door_{d.name}"),
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_door_{d.name}_2"),
            ]
            self.door_locked[d.name] = bool(d.locked)
            self.door_open[d.name] = False
            if d.button_pose is not None:
                self.btn_act_ids[d.name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_btn_{d.name}")
                self.btn_geom_ids[d.name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_btn_{d.name}")

        # Actuator setpoints & smooth velocity ramp state
        self.arm_target = 0.0
        self.lift_target = 0.0
        self.finger_target = 0.055  # open (31.8 cm span, safely narrower than chassis width)
        self.held_box: str | None = None
        self.gentle_carry: bool = False
        self.hand_open = True
        self._v_cur = 0.0
        self._w_cur = 0.0

        # Optional 3D frame recording
        self.record_frames = record_frames
        self.frames: list[np.ndarray] = []
        self._renderer: mujoco.Renderer | None = None
        self._frame_every = max(1, int(round(1.0 / (self.cfg.timestep * self.cfg.record_fps))))
        self._step_counter = 0
        if record_frames:
            self._renderer = mujoco.Renderer(model, height=self.cfg.render_height, width=self.cfg.render_width)

        # Apply initial actuator positions and settle 0.1s
        self._apply_actuators(0.0, 0.0)
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        self._maybe_capture(force=True)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def robot_pose(self) -> tuple[float, float, float]:
        pos = self.data.xpos[self.robot_body_id]
        yaw = _quat_yaw(self.data.xquat[self.robot_body_id])
        return float(pos[0]), float(pos[1]), yaw

    def box_pose(self, name: str) -> tuple[float, float, float]:
        bid = self.box_body_ids[name]
        pos = self.data.xpos[bid]
        yaw = _quat_yaw(self.data.xquat[bid])
        return float(pos[0]), float(pos[1]), yaw

    def _apply_actuators(
        self,
        v_cmd: float,
        w_cmd: float,
        *,
        max_push_force: float | None = None,
        finger_force: float = 25.0,
        lift_force: float = 350.0,
        dv_scale: float = 1.0,
        dw_scale: float = 1.0,
    ) -> None:
        v_cmd = max(-self.rb.v_max, min(self.rb.v_max, v_cmd))
        w_cmd = max(-self.rb.w_max, min(self.rb.w_max, w_cmd))
        if self.gentle_carry and self.held_box is not None:
            dv_scale = min(dv_scale, 0.45)
            dw_scale = min(dw_scale, 0.50)
            held_mass = self.box_specs[self.held_box].mass
            lift_force = min(lift_force, (held_mass + 0.45) * self.cfg.g + 3.0)
            finger_force = min(finger_force, 3.5)
        # Slew-rate limit wheel commands so sudden steps never pitch the chassis or lift drive wheels
        dv_lim = 2.2 * dv_scale * self.cfg.timestep
        dw_lim = 5.5 * dw_scale * self.cfg.timestep
        self._v_cur += max(-dv_lim, min(dv_lim, v_cmd - self._v_cur))
        self._w_cur += max(-dw_lim, min(dw_lim, w_cmd - self._w_cur))
        wl = (self._v_cur - 0.5 * self._w_cur * self.track) / WHEEL_RADIUS
        wr = (self._v_cur + 0.5 * self._w_cur * self.track) / WHEEL_RADIUS
        if max_push_force is not None:
            # Map total forward push force limit to wheel torque limit: F_total = (tau_l + tau_r) / r
            max_wheel_tau = max(1.0, 0.5 * max_push_force * WHEEL_RADIUS)
            self.model.actuator_forcerange[self.act_wl] = [-max_wheel_tau, max_wheel_tau]
            self.model.actuator_forcerange[self.act_wr] = [-max_wheel_tau, max_wheel_tau]
        else:
            self.model.actuator_forcerange[self.act_wl] = [-18.0, 18.0]
            self.model.actuator_forcerange[self.act_wr] = [-18.0, 18.0]
        self.model.actuator_forcerange[self.act_fl] = [-finger_force, finger_force]
        self.model.actuator_forcerange[self.act_fr] = [-finger_force, finger_force]
        self.model.actuator_forcerange[self.act_lift] = [-lift_force, lift_force]
        self.data.ctrl[self.act_wl] = wl
        self.data.ctrl[self.act_wr] = wr
        self.data.ctrl[self.act_arm] = self.arm_target
        self.data.ctrl[self.act_lift] = self.lift_target
        self.data.ctrl[self.act_fl] = self.finger_target
        self.data.ctrl[self.act_fr] = self.finger_target

    def _maybe_capture(self, force: bool = False) -> None:
        if self._renderer is None:
            return
        if force or (self._step_counter % self._frame_every == 0):
            self._renderer.update_scene(self.data, camera=self.cfg.camera_name)
            self.frames.append(self._renderer.render().copy())

    def _inspect_contacts(
        self,
        *,
        allowed_box: str | None = None,
        allowed_door: str | None = None,
        allowed_btn: str | None = None,
        action_name: str = "",
        near_door: bool = False,
    ) -> tuple[str | None, str, float]:
        """Inspect active MuJoCo contacts; returns `(failure_reason, message, peak_force)`."""
        peak_force = 0.0
        held_gid = self.box_geom_ids[self.held_box] if self.held_box else -1
        allowed_gid = self.box_geom_ids[allowed_box] if allowed_box else -1
        c_force = np.zeros(6, dtype=float)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self.ground_geoms or g2 in self.ground_geoms:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            fn = float(abs(c_force[0]))
            ft = float(math.hypot(c_force[1], c_force[2]))
            f_mag = math.hypot(fn, ft)
            if f_mag > peak_force:
                peak_force = f_mag
            pen = float(-con.dist)

            # Door panel contact check
            d1 = self.door_geoms.get(g1)
            d2 = self.door_geoms.get(g2)
            if d1 is not None or d2 is not None:
                dname = d1 if d1 is not None else d2
                other = g2 if d1 is not None else g1
                if dname != allowed_door and (other in self.robot_geoms or other == held_gid or other == allowed_gid):
                    if f_mag > self.cfg.wall_force_tol or pen > self.cfg.wall_contact_tol:
                        assert dname is not None
                        if self.door_locked.get(dname, False):
                            return (
                                "door_locked",
                                f"Door {dname} is locked during {action_name}; press its button to unlock first.",
                                peak_force,
                            )
                        if not self.door_open.get(dname, False):
                            return (
                                "door_closed",
                                f"Door {dname} is closed during {action_name}; push it open with open-door first.",
                                peak_force,
                            )
                        return (
                            "doorway_collision",
                            f"Collided with door {dname} during {action_name} (force={f_mag:.1f} N).",
                            peak_force,
                        )

            # Button contact check (ignore intentional button presses)
            btn1 = self.btn_geoms.get(g1)
            btn2 = self.btn_geoms.get(g2)
            if btn1 is not None or btn2 is not None:
                bdoor = btn1 if btn1 is not None else btn2
                if bdoor == allowed_btn:
                    continue

            # Wall contact check
            is_wall = (g1 in self.wall_geoms) or (g2 in self.wall_geoms)
            if is_wall and (f_mag > self.cfg.wall_force_tol or pen > self.cfg.wall_contact_tol):
                other = g2 if g1 in self.wall_geoms else g1
                if other in self.arm_geoms or (other == held_gid and action_name == "turn"):
                    return (
                        "arm_collision",
                        f"Extended arm/payload collided with wall during {action_name} (force={f_mag:.1f} N).",
                        peak_force,
                    )
                if other == held_gid or other == allowed_gid:
                    reason = "doorway_collision" if near_door else "wall_collision"
                    bname = self.geom_to_box.get(other, "box")
                    return (
                        reason,
                        f"Box {bname} collided with wall/doorway during {action_name} (force={f_mag:.1f} N).",
                        peak_force,
                    )
                if other in self.base_geoms:
                    reason = "doorway_collision" if near_door else "wall_collision"
                    return (
                        reason,
                        f"Robot base collided with wall during {action_name} (force={f_mag:.1f} N).",
                        peak_force,
                    )

            # Unintended robot/held-box vs non-target box contact check
            b1 = self.geom_to_box.get(g1)
            b2 = self.geom_to_box.get(g2)
            if (b1 is not None) ^ (b2 is not None):
                bname = b1 if b1 is not None else b2
                other = g2 if b1 is not None else g1
                assert bname is not None
                if bname not in (self.held_box, allowed_box) and (other in self.robot_geoms or other == held_gid):
                    if f_mag > self.cfg.box_collision_force_tol or pen > 0.012:
                        return (
                            "box_collision",
                            f"Collided with blocking box {bname} during {action_name} (force={f_mag:.1f} N).",
                            peak_force,
                        )
            elif b1 is not None and b2 is not None and b1 != b2:
                if f_mag > self.cfg.box_collision_force_tol:
                    return (
                        "box_collision",
                        f"Box {b1} collided with box {b2} during {action_name} (force={f_mag:.1f} N).",
                        peak_force,
                    )

        return None, "", peak_force

    def _edge_near_door(self, a: str, b: str) -> bool:
        wa, wb = self.wp_map[a], self.wp_map[b]
        if wa.kind == "door-mid" or wb.kind == "door-mid":
            return True
        for d in self.layout.doorways:
            mx, my = d.center
            if d.axis == "x" and abs(wa.y - my) < 0.1 and abs(wb.y - my) < 0.1 and min(wa.x, wb.x) < mx < max(wa.x, wb.x):
                return True
            if d.axis == "y" and abs(wa.x - mx) < 0.1 and abs(wb.x - mx) < 0.1 and min(wa.y, wb.y) < my < max(wa.y, wb.y):
                return True
        return False

    def _box_near_wp(self, wp_name: str, *, exclude: set[str] | None = None, tol: float = 0.42) -> str | None:
        wp = self.wp_map[wp_name]
        exclude = exclude or set()
        for name in self.box_body_ids:
            if name in exclude:
                continue
            bx, by, _ = self.box_pose(name)
            if math.hypot(bx - wp.x, by - wp.y) < tol:
                return name
        return None

    def _step_sim(
        self,
        v_cmd: float,
        w_cmd: float,
        *,
        max_push_force: float | None = None,
        finger_force: float = 25.0,
        lift_force: float = 350.0,
        dv_scale: float = 1.0,
        dw_scale: float = 1.0,
    ) -> float:
        self._apply_actuators(
            v_cmd,
            w_cmd,
            max_push_force=max_push_force,
            finger_force=finger_force,
            lift_force=lift_force,
            dv_scale=dv_scale,
            dw_scale=dw_scale,
        )
        mujoco.mj_step(self.model, self.data)
        self._step_counter += 1
        self._maybe_capture()
        return self.cfg.timestep * (1.0 + self.cfg.effort_weight * (v_cmd * v_cmd + w_cmd * w_cmd))

    def _box_in_front(self) -> str | None:
        rx, ry, th = self.robot_pose()
        c, s = math.cos(th), math.sin(th)
        for name, bobj in self.box_specs.items():
            if name == self.held_box:
                continue
            bx, by, _ = self.box_pose(name)
            dx, dy = bx - rx, by - ry
            along = dx * c + dy * s
            lat = abs(-dx * s + dy * c)
            max_reach = 0.5 * self.rb.length + self.rb.arm_extra + 0.5 * max(bobj.sx, bobj.sy) + 0.25
            if 0.0 <= along <= max_reach and lat < 0.45:
                return name
        return None

    # ------------------------------------------------------------ Skill executors
    def exec_move_arm(self, c1: str, c2: str) -> ActionOutcome:
        target = self.rb.arm_extra if c2 == "extended-low" else 0.0
        start = self.arm_target
        dur = 0.55
        steps = max(10, int(round(dur / self.cfg.timestep)))
        front_box = self._box_in_front()
        _, _, th0 = self.robot_pose()
        # Hold strict cardinal heading gently so arm extension never twists the base
        hold_th = round(th0 / (0.5 * math.pi)) * (0.5 * math.pi)
        cost = 0.0
        peak = 0.0
        for k in range(steps):
            u = _smooth_step((k + 1) / steps)
            self.arm_target = start + u * (target - start)
            _, _, th_c = self.robot_pose()
            w_hold = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * _wrap(hold_th - th_c)))
            cost += self._step_sim(0.0, w_hold)
            reason, msg, pf = self._inspect_contacts(allowed_box=front_box, action_name=f"move-arm({c1}->{c2})")
            peak = max(peak, pf)
            if reason:
                return ActionOutcome(False, reason, msg, (k + 1) * self.cfg.timestep, cost, peak)
        return ActionOutcome(True, message=f"arm={c2}", sim_time=steps * self.cfg.timestep, cost=cost, peak_contact_force=peak)

    def exec_close_hand(self) -> ActionOutcome:
        self.hand_open = False
        self.finger_target = -0.065
        steps = 25
        cost = 0.0
        for _ in range(steps):
            cost += self._step_sim(0.0, 0.0)
        return ActionOutcome(True, message="hand closed", sim_time=steps * self.cfg.timestep, cost=cost)

    def exec_open_hand(self) -> ActionOutcome:
        was_holding = self.held_box
        was_gentle = self.gentle_carry
        cost = 0.0
        _, _, th0 = self.robot_pose()
        cardinal_th = round(th0 / (0.5 * math.pi)) * (0.5 * math.pi)
        if self.held_box is not None:
            bobj = self.box_specs[self.held_box]
            # Lower box smoothly to floor before releasing weld so it never bounces/slides on ice
            lift_cap = ((bobj.mass + 0.45) * self.cfg.g + 2.4) if was_gentle else 350.0
            start_lift = self.lift_target
            n_down = 45 if was_gentle else 32
            for k in range(n_down):
                u = _smooth_step((k + 1) / n_down)
                self.lift_target = start_lift * (1.0 - u)
                cost += self._step_sim(0.0, 0.0, lift_force=lift_cap)
            for _ in range(8):
                cost += self._step_sim(0.0, 0.0, lift_force=lift_cap)
            wid = self.box_weld_ids[self.held_box]
            self.data.eq_active[wid] = 0
            self.held_box = None
        self.gentle_carry = False
        self.hand_open = True
        self.finger_target = 0.055
        for _ in range(20):
            cost += self._step_sim(0.0, 0.0, finger_force=3.5 if was_gentle else 25.0)
        # Gently retreat 22 cm with locked cardinal heading so fingers clear the released box cleanly
        if was_holding is not None:
            rx0, ry0, _ = self.robot_pose()
            retreat_v = -0.16 if was_gentle else -0.30
            retreat_steps = 110 if was_gentle else 70
            for _ in range(retreat_steps):
                rx, ry, th = self.robot_pose()
                if math.hypot(rx - rx0, ry - ry0) >= 0.22:
                    break
                w_hold = max(-self.rb.w_max, min(self.rb.w_max, 4.0 * _wrap(cardinal_th - th)))
                cost += self._step_sim(retreat_v, w_hold)
                reason, _, _ = self._inspect_contacts(allowed_box=was_holding, action_name="open-hand-retreat")
                if reason:
                    break
            for _ in range(10):
                cost += self._step_sim(0.0, 0.0)
        return ActionOutcome(True, message="hand open", sim_time=1.10 if was_gentle else 0.65, cost=cost)

    def exec_turn(self, loc: str, h1: str, h2: str) -> ActionOutcome:
        rx, ry, th0 = self.robot_pose()
        target_th = HEADING_ANGLE[h2]
        delta = _wrap(target_th - th0)
        local_box = self._box_near_wp(loc, exclude={self.held_box} if self.held_box else set(), tol=0.55)

        # Hidden-physics check also reinforced by real MuJoCo wall sweep:
        # if arm is extended (or holding a box) at a `no_turn_arm` waypoint, check physical clearance
        arm_out = self.arm_target > 0.05 or self.held_box is not None
        if loc in self.layout.no_turn_arm and arm_out:
            dur = max(0.35, min(1.0, abs(delta) / max(0.2, 0.7 * self.rb.w_max)))
            steps = max(10, int(round(dur / self.cfg.timestep)))
            cost = 0.0
            peak = 0.0
            for k in range(steps):
                w_cmd = math.copysign(min(self.rb.w_max, 0.8 * self.rb.w_max), delta)
                cost += self._step_sim(0.0, w_cmd)
                reason, msg, pf = self._inspect_contacts(allowed_box=local_box, action_name=f"turn({loc},{h1}->{h2})")
                peak = max(peak, pf)
                if reason:
                    return ActionOutcome(False, "arm_collision", msg, (k + 1) * self.cfg.timestep, cost, peak)
            return ActionOutcome(
                False,
                "arm_collision",
                f"Cannot turn at {loc} with arm extended (swept arm radius exceeds clearance; stow arm first).",
                steps * self.cfg.timestep,
                cost,
                peak,
            )

        dur = max(0.5, abs(delta) / max(0.20, 0.55 * (0.55 if self.gentle_carry else 1.0) * self.rb.w_max))
        max_steps = int(round((1.6 * dur + 3.0) / self.cfg.timestep))
        wp_loc = self.wp_map[loc]
        hold_pivot = (local_box is None) and (math.hypot(wp_loc.x - rx, wp_loc.y - ry) < 0.35)
        w_cap = min(self.rb.w_max, 0.55) if self.gentle_carry else self.rb.w_max
        cost = 0.0
        peak = 0.0
        for k in range(max_steps):
            rx_c, ry_c, th = self.robot_pose()
            err = _wrap(target_th - th)
            if abs(err) < 0.018:
                self._step_sim(0.0, 0.0)
                return ActionOutcome(True, message=f"turned to {h2}", sim_time=(k + 1) * self.cfg.timestep, cost=cost, peak_contact_force=peak)
            # Keep a minimum creep angular velocity so wider Config B bases don't crawl near the setpoint
            raw_w = 4.5 * err
            if abs(raw_w) < 0.28 and abs(err) > 0.04:
                raw_w = math.copysign(0.28, err)
            w_cmd = max(-w_cap, min(w_cap, raw_w))
            v_pivot = 0.0
            if hold_pivot:
                along_p = (wp_loc.x - rx_c) * math.cos(th) + (wp_loc.y - ry_c) * math.sin(th)
                v_pivot = max(-0.18, min(0.18, 2.2 * along_p))
            cost += self._step_sim(v_pivot, w_cmd)
            reason, msg, pf = self._inspect_contacts(allowed_box=local_box, action_name=f"turn({loc},{h1}->{h2})")
            peak = max(peak, pf)
            if reason:
                return ActionOutcome(False, reason, msg, (k + 1) * self.cfg.timestep, cost, peak)

        _, _, th_end = self.robot_pose()
        if abs(_wrap(target_th - th_end)) <= self.cfg.angle_tol:
            return ActionOutcome(True, message=f"turned to {h2}", sim_time=max_steps * self.cfg.timestep, cost=cost, peak_contact_force=peak)
        return ActionOutcome(
            False,
            "infeasible_dynamics",
            f"Robot failed to complete turn at {loc} from {h1} to {h2} (residual={abs(_wrap(target_th - th_end)):.2f} rad).",
            max_steps * self.cfg.timestep,
            cost,
            peak,
        )

    def exec_drive(
        self,
        a: str,
        b: str,
        facing_h: str,
        travel_h: str,
        *,
        backward: bool,
        place_box_at_target: bool = False,
    ) -> ActionOutcome:
        wp_b = self.wp_map[b]
        tx, ty = wp_b.x, wp_b.y
        dx, dy = HEADING_VEC[travel_h]
        fdx, fdy = HEADING_VEC[facing_h]
        target_th = HEADING_ANGLE[facing_h]
        near_door = self._edge_near_door(a, b)

        exclude = {self.held_box} if self.held_box else set()
        box_at_b = self._box_near_wp(b, exclude=exclude)
        rx0, ry0, _ = self.robot_pose()

        # Check doorway clearance when carrying a held box (using its ACTUAL current world orientation!)
        if self.held_box is not None and near_door:
            hb = self.box_specs[self.held_box]
            _, _, byaw = self.box_pose(self.held_box)
            cb, sb = abs(math.cos(byaw)), abs(math.sin(byaw))
            # World X span and Y span of rotated box
            span_x = hb.sx * cb + hb.sy * sb
            span_y = hb.sx * sb + hb.sy * cb
            box_w = span_y if travel_h in ("east", "west") else span_x
            for e in self.layout.edges:
                if {e.a, e.b} == {a, b} and e.min_width < box_w + 2.0 * self.rb.margin:
                    return ActionOutcome(
                        False,
                        "doorway_collision",
                        f"Held box {self.held_box} (width={box_w:.2f} m) cannot fit through narrow passage {a}->{b} (width={e.min_width:.2f} m).",
                        0.0,
                        0.0,
                    )

        # Determine continuous target for robot center:
        # 1) When holding a box AND placing it at `b` (next step is open-hand, or entering dead-end alcove):
        #    align the HELD BOX center cleanly onto waypoint `b`.
        # 2) When holding a box through an intermediate waypoint: drive ROBOT CENTER onto `b`
        #    so any 90-degree turn at `b` stays centered on the orthogonal waypoint grid!
        # 3) When not holding a box and `b` has a box: stop at front contact standoff in front of it.
        # 4) Otherwise: drive robot center onto waypoint `b`.
        goal_x, goal_y = tx, ty
        allowed_box = None
        if self.held_box is not None and (place_box_at_target or wp_b.kind == "alcove"):
            hb = self.box_specs[self.held_box]
            half_along = 0.5 * (hb.sx if facing_h in ("east", "west") else hb.sy)
            carry_offset = 0.5 * self.rb.length + self.arm_target + half_along + 0.04
            goal_x = tx - carry_offset * fdx
            goal_y = ty - carry_offset * fdy
        elif self.held_box is None and box_at_b is not None and not backward:
            bobj = self.box_specs[box_at_b]
            bx, by, _ = self.box_pose(box_at_b)
            half_along = 0.5 * (bobj.sx if travel_h in ("east", "west") else bobj.sy)
            # Always leave room for full arm extension so move-arm(stowed->extended-low) never rams the box into walls!
            standoff = 0.5 * self.rb.length + self.rb.arm_extra + half_along + 0.06
            goal_x = bx - standoff * dx
            goal_y = by - standoff * dy
            allowed_box = box_at_b

        # Check if departing away from a box sitting at `a` (strictly behind travel direction)
        if allowed_box is None and self.held_box is None:
            box_at_a = self._box_near_wp(a, exclude=exclude)
            if box_at_a is not None:
                bax, bay, _ = self.box_pose(box_at_a)
                if (bax - rx0) * dx + (bay - ry0) * dy < -0.10:
                    allowed_box = box_at_a

        dist_total = math.hypot(goal_x - rx0, goal_y - ry0)
        # Only lock steering strictly straight when ACTUALLY traversing a doorway or alcove interior
        tight_passage = near_door or wp_b.kind == "alcove" or self.wp_map[a].kind in ("alcove", "door-mid")
        v_cap = min(self.rb.v_max, 0.34) if (tight_passage and self.held_box is not None) else self.rb.v_max
        if self.gentle_carry:
            v_cap = min(v_cap, 0.20)
        extra_t = 4.5 if self.gentle_carry else (3.6 if self.held_box is not None else 2.6)
        max_time = max(2.4, dist_total / max(0.15, 0.45 * v_cap) + extra_t)
        max_steps = int(round(max_time / self.cfg.timestep))
        cost = 0.0
        peak = 0.0

        # If robot approaches a door-approach or alcove-mouth while holding a box, stop slightly short
        # of the doorway threshold so the cantilevered box enters straight AFTER aligning on centerline.
        if (
            self.held_box is not None
            and not place_box_at_target
            and not backward
            and wp_b.kind in ("door-approach", "alcove-mouth")
            and math.hypot(tx - self.wp_map[a].x, ty - self.wp_map[a].y) > 0.75
        ):
            hb = self.box_specs[self.held_box]
            half_along = 0.5 * (hb.sx if facing_h in ("east", "west") else hb.sy)
            # Keep box front face shy of the wall opening (wall face is ~0.55 m ahead of approach wp)
            retract = max(0.0, (0.5 * self.rb.length + self.arm_target + 2.0 * half_along + 0.10) - 0.50)
            goal_x = tx - retract * fdx
            goal_y = ty - retract * fdy

        # Pre-align heading cleanly onto target_th before entering a tight passage or moving a held box
        if tight_passage or self.held_box is not None:
            for _ in range(90):
                _, _, th_pre = self.robot_pose()
                e_pre = _wrap(target_th - th_pre)
                if abs(e_pre) < 0.012:
                    break
                cost += self._step_sim(0.0, max(-self.rb.w_max, min(self.rb.w_max, 4.5 * e_pre)))

        use_box_target = self.held_box is not None and (place_box_at_target or wp_b.kind == "alcove")
        for k in range(max_steps):
            rx, ry, th = self.robot_pose()
            if use_box_target:
                bx_now, by_now, _ = self.box_pose(self.held_box)
                ex = tx - bx_now
                ey = ty - by_now
            else:
                ex = goal_x - rx
                ey = goal_y - ry
            dist = math.hypot(ex, ey)
            along = ex * dx + ey * dy
            lat = -ex * dy + ey * dx
            if use_box_target and not tight_passage:
                lat_tol = 0.08
            elif tight_passage:
                lat_tol = 0.025
            elif wp_b.kind in ("door-approach", "alcove-mouth"):
                lat_tol = 0.02
            else:
                lat_tol = 0.045
            overshoot_lat = (lat_tol + 0.015) if wp_b.kind in ("door-approach", "alcove-mouth") else min(0.08, lat_tol + 0.035)
            reached = (dist < 0.03) or (abs(along) < 0.035 and abs(lat) < lat_tol) or (
                along <= 0.015 and abs(lat) < overshoot_lat
            )
            if reached:
                # Brake smoothly and snap final heading cleanly onto target_th (< 0.5 deg) before returning
                for k_settle in range(140):
                    _, _, th_f = self.robot_pose()
                    e_th = _wrap(target_th - th_f)
                    spd = math.hypot(float(self.data.qvel[0]), float(self.data.qvel[1]))
                    if abs(e_th) < 0.008 and spd < 0.02 and k_settle >= 8:
                        break
                    cost += self._step_sim(0.0, max(-self.rb.w_max, min(self.rb.w_max, 4.5 * e_th)))
                self._step_sim(0.0, 0.0)
                return ActionOutcome(True, message=f"drove {a}->{b}", sim_time=(k + 1) * self.cfg.timestep, cost=cost, peak_contact_force=peak)

            if backward:
                speed = min(v_cap, max(0.12, 2.0 * abs(along)))
                v_cmd = -math.copysign(speed, along)
                if tight_passage and self.held_box is not None:
                    desired_th = target_th
                else:
                    lat_gain = 0.45 if self.held_box is not None else 0.55
                    desired_th = target_th + max(-0.10, min(0.10, lat_gain * lat * (1.0 if along >= 0 else -1.0)))
                w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 5.0 * _wrap(desired_th - th)))
            else:
                if abs(lat) > 0.03 and not tight_passage and along > 0.20:
                    aim_th = math.atan2(ey, ex)
                    err_aim = _wrap(aim_th - th)
                    v_cmd = min(v_cap, max(0.08, 1.6 * dist * max(0.0, math.cos(err_aim))))
                    w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * err_aim))
                elif tight_passage and self.held_box is not None:
                    speed = min(v_cap, max(0.12, 2.0 * abs(along)))
                    v_cmd = math.copysign(speed, along)
                    desired_th = target_th
                    w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 5.0 * _wrap(desired_th - th)))
                else:
                    speed = min(v_cap, max(0.12, 2.0 * abs(along)))
                    v_cmd = math.copysign(speed, along)
                    max_ang = 0.06 if tight_passage else 0.18
                    desired_th = target_th + max(-max_ang, min(max_ang, 1.0 * lat * (1.0 if along >= 0 else -1.0)))
                    w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 5.0 * _wrap(desired_th - th)))
            cost += self._step_sim(v_cmd, w_cmd)

            reason, msg, pf = self._inspect_contacts(
                allowed_box=allowed_box,
                action_name=f"{'drive-backward' if backward else 'drive-forward'}({a}->{b})",
                near_door=near_door,
            )
            peak = max(peak, pf)
            if reason:
                return ActionOutcome(False, reason, msg, (k + 1) * self.cfg.timestep, cost, peak)

        if use_box_target:
            bx_end, by_end, _ = self.box_pose(self.held_box)
            rem = math.hypot(tx - bx_end, ty - by_end)
        else:
            rx, ry, _ = self.robot_pose()
            rem = math.hypot(goal_x - rx, goal_y - ry)
        if rem <= self.cfg.waypoint_tol:
            for _ in range(80):
                _, _, th_f = self.robot_pose()
                e_th = _wrap(target_th - th_f)
                if abs(e_th) < 0.015:
                    break
                cost += self._step_sim(0.0, max(-self.rb.w_max, min(self.rb.w_max, 8.0 * e_th)))
            return ActionOutcome(True, message=f"drove {a}->{b}", sim_time=max_steps * self.cfg.timestep, cost=cost, peak_contact_force=peak)
        return ActionOutcome(
            False,
            "box_collision" if self._box_near_wp(a, exclude=exclude) else "infeasible_dynamics",
            f"Robot stalled trying to drive {a}->{b} (remaining distance={rem:.2f} m; path may be blocked).",
            max_steps * self.cfg.timestep,
            cost,
            peak,
        )

    def exec_grasp(self, obj_name: str, loc: str, *, gentle: bool = False) -> ActionOutcome:
        bobj = self.box_specs[obj_name]
        # Physical gripper payload check
        if bobj.mass > self.rb.max_grasp_mass + 1e-6:
            return ActionOutcome(
                False,
                "grasp_too_heavy",
                f"Cannot grasp/lift {obj_name}: mass={bobj.mass:.1f} kg exceeds gripper payload limit ({self.rb.max_grasp_mass:.1f} kg). Try pushing instead.",
                0.2,
                0.2,
            )

        # Verify robot is in contact range of `obj_name`
        rx, ry, th = self.robot_pose()
        bx, by, _ = self.box_pose(obj_name)
        dist = math.hypot(bx - rx, by - ry)
        reach = 0.5 * self.rb.length + self.rb.arm_extra + 0.5 * max(bobj.sx, bobj.sy) + 0.35
        if dist > reach:
            return ActionOutcome(
                False,
                "goal_not_reached",
                f"Robot too far from {obj_name} to grasp (dist={dist:.2f} m > reach={reach:.2f} m).",
                0.0,
                0.0,
            )

        # Close jaws and engage MuJoCo weld + lift (aligning strictly to cardinal 90 deg first)
        cardinal_th = round(th / (0.5 * math.pi)) * (0.5 * math.pi)
        self.hand_open = False
        self.finger_target = -0.01
        finger_cap = 3.0 if gentle else 25.0
        cost = 0.0
        for _ in range(40):
            _, _, th_now = self.robot_pose()
            err_g = _wrap(cardinal_th - th_now)
            if abs(err_g) < 0.006:
                break
            raw_wg = 4.5 * err_g
            if abs(raw_wg) < 0.25 and abs(err_g) > 0.015:
                raw_wg = math.copysign(0.25, err_g)
            w_hold = max(-self.rb.w_max, min(self.rb.w_max, raw_wg))
            cost += self._step_sim(0.0, w_hold, finger_force=finger_cap)
        if gentle:
            for _ in range(30):
                cost += self._step_sim(0.0, 0.0, finger_force=finger_cap)

        # Configure MuJoCo weld: parallel jaws square the box cleanly to nearest 90 deg relative to palm
        wid = self.box_weld_ids[obj_name]
        half_along = 0.5 * (bobj.sx if abs(math.cos(cardinal_th)) > 0.5 else bobj.sy)
        rel_x = half_along + 0.04
        bx_g, by_g, box_yaw = self.box_pose(obj_name)
        palm_pos = self.data.xpos[self.palm_body_id]
        palm_yaw = _quat_yaw(self.data.xquat[self.palm_body_id])
        # Center box cleanly on gripper axis so carried box stays symmetric inside tight passages
        cp, sp = math.cos(palm_yaw), math.sin(palm_yaw)
        rel_y = -(bx_g - float(palm_pos[0])) * sp + (by_g - float(palm_pos[1])) * cp
        rel_y = max(-0.015, min(0.015, rel_y)) if self.wp_map[loc].kind in ("door-mid", "alcove") else 0.0
        dyaw = _wrap(box_yaw - palm_yaw)
        dyaw = round(dyaw / (0.5 * math.pi)) * (0.5 * math.pi)
        q_rel = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=float)
        self.model.eq_data[wid, 0:3] = [0.0, 0.0, 0.0]
        self.model.eq_data[wid, 3:6] = [rel_x, rel_y, 0.012]
        self.model.eq_data[wid, 6:10] = q_rel
        self.data.eq_active[wid] = 1
        self.held_box = obj_name
        self.gentle_carry = gentle

        # Lift cleanly off the floor while actively holding cardinal heading steady
        static_weight = (bobj.mass + 0.36) * self.cfg.g
        f_limit = bobj.fragile_max_force if bobj.fragile_max_force is not None else self.cfg.fragile_lift_force_tol
        peak_excess = 0.0
        if gentle:
            lift_cap = static_weight + 2.2
            n_lift = 85
            for k in range(n_lift):
                u = _smooth_step((k + 1) / n_lift)
                self.lift_target = 0.055 * u
                _, _, th_now = self.robot_pose()
                w_hold = max(-self.rb.w_max, min(self.rb.w_max, 5.0 * _wrap(cardinal_th - th_now)))
                cost += self._step_sim(0.0, w_hold, finger_force=finger_cap, lift_force=lift_cap)
                excess = max(0.0, abs(float(self.data.actuator_force[self.act_lift])) - static_weight)
                peak_excess = max(peak_excess, excess)
            if bobj.fragile and peak_excess > f_limit:
                return ActionOutcome(
                    False,
                    "fragile_damage",
                    f"Gentle grasp/lift of fragile {obj_name} still exceeded {f_limit:.1f} N ({peak_excess:.1f} N).",
                    n_lift * self.cfg.timestep,
                    cost,
                    peak_excess,
                )
        else:
            self.lift_target = 0.055
            for k in range(25):
                _, _, th_now = self.robot_pose()
                w_hold = max(-self.rb.w_max, min(self.rb.w_max, 5.0 * _wrap(cardinal_th - th_now)))
                cost += self._step_sim(0.0, w_hold, finger_force=finger_cap, lift_force=350.0)
                excess = max(0.0, abs(float(self.data.actuator_force[self.act_lift])) - static_weight)
                finger_f = max(
                    abs(float(self.data.actuator_force[self.act_fl])),
                    abs(float(self.data.actuator_force[self.act_fr])),
                )
                peak_excess = max(peak_excess, excess, finger_f)
                if bobj.fragile and peak_excess > f_limit:
                    return ActionOutcome(
                        False,
                        "fragile_damage",
                        f"Fast grasp/lift of fragile {obj_name} applied {peak_excess:.1f} N shock (> {f_limit:.1f} N limit). Use grasp-gentle instead.",
                        (k + 1) * self.cfg.timestep,
                        cost,
                        peak_excess,
                    )

        # If grasping at an open room waypoint (not a tight alcove or doorway), pull the robot base
        # forward onto `loc` so any subsequent 90-degree turn rotates cleanly on the waypoint grid.
        wp = self.wp_map[loc]
        if wp.kind in ("room-center", "spot", "zone") and loc not in self.layout.no_turn_arm:
            c_th, s_th = math.cos(cardinal_th), math.sin(cardinal_th)
            v_adv_cap = min(self.rb.v_max, 0.20) if gentle else self.rb.v_max
            # Check room ahead before advancing so we never push the lifted box into a wall
            for _ in range(240 if gentle else 180):
                rx_c, ry_c, th_c = self.robot_pose()
                along = (wp.x - rx_c) * c_th + (wp.y - ry_c) * s_th
                if along <= 0.05:
                    break
                # Stop early if held box gets close to any wall
                bx_c, by_c, _ = self.box_pose(obj_name)
                if not self._point_clear_of_walls(bx_c, by_c, margin=0.5 * max(bobj.sx, bobj.sy) + 0.14):
                    break
                v_adv = min(v_adv_cap, max(0.10 if gentle else 0.12, 1.8 * along))
                w_adv = max(-self.rb.w_max, min(self.rb.w_max, 4.0 * _wrap(cardinal_th - th_c)))
                cost += self._step_sim(v_adv, w_adv, finger_force=finger_cap)
                reason, _, _ = self._inspect_contacts(allowed_box=obj_name, action_name="grasp-center")
                if reason:
                    break
            for _ in range(10):
                cost += self._step_sim(0.0, 0.0, finger_force=finger_cap)
        sim_t = 1.35 if gentle else 0.40
        return ActionOutcome(True, message=f"grasped {obj_name}{' (gentle)' if gentle else ''}", sim_time=sim_t, cost=cost, peak_contact_force=peak_excess)

    def _point_clear_of_walls(self, px: float, py: float, margin: float) -> bool:
        for w in self.layout.walls:
            half_t = 0.5 * w.thickness + margin
            if abs(w.x1 - w.x2) < 1e-6:
                y_lo, y_hi = min(w.y1, w.y2), max(w.y1, w.y2)
                if abs(px - w.x1) < half_t and (y_lo - margin <= py <= y_hi + margin):
                    return False
            else:
                x_lo, x_hi = min(w.x1, w.x2), max(w.x1, w.x2)
                if abs(py - w.y1) < half_t and (x_lo - margin <= px <= x_hi + margin):
                    return False
        return True

    def _effective_mu_along(self, bobj: BoxState, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, str | None]:
        """Return `(min_mu, max_mu, crossed_surface)` along segment `(x0, y0) -> (x1, y1)`."""
        mus: list[float] = []
        crossed: str | None = None
        for i in range(9):
            u = i / 8.0
            px = x0 + u * (x1 - x0)
            py = y0 + u * (y1 - y0)
            fr = self.layout.surface_at(px, py)
            if fr is not None:
                mus.append(fr.mu_floor)
                if fr.surface == "carpet" or crossed is None:
                    crossed = fr.surface
            else:
                mus.append(bobj.mu)
        return min(mus), max(mus), crossed

    def exec_push(self, obj_name: str, a: str, b: str, h: str, *, gentle: bool = False) -> ActionOutcome:
        bobj = self.box_specs[obj_name]
        wp_a, wp_b = self.wp_map[a], self.wp_map[b]
        bx0, by0, _ = self.box_pose(obj_name)
        min_eff_mu, max_eff_mu, crossed_surface = self._effective_mu_along(bobj, bx0, by0, wp_b.x, wp_b.y)
        req_force = max_eff_mu * bobj.mass * self.cfg.g
        near_door = self._edge_near_door(a, b)

        # 1. Real Coulomb friction vs push-force limit (including high-friction carpet zones)
        if req_force > self.rb.max_push_force + 1e-6:
            cost = 0.0
            for _ in range(25):
                cost += self._step_sim(0.35 * self.rb.v_max, 0.0, max_push_force=self.rb.max_push_force)
            surf_note = f" on high-friction {crossed_surface}" if crossed_surface == "carpet" else ""
            return ActionOutcome(
                False,
                "push_force_exceeded",
                f"Cannot push {obj_name}{surf_note}: Coulomb friction mu*m*g={req_force:.1f} N exceeds max_push_force={self.rb.max_push_force:.1f} N. Grasp it instead.",
                0.25,
                cost,
                req_force,
            )

        # 2. Fragile box push damage check
        f_limit = bobj.fragile_max_force if bobj.fragile_max_force is not None else self.cfg.fragile_push_force_tol
        if bobj.fragile and (not gentle or req_force > f_limit):
            return ActionOutcome(
                False,
                "fragile_damage",
                (
                    f"Pushing fragile {obj_name} ({'fast' if not gentle else f'force={req_force:.1f} N'}) "
                    f"exceeds {f_limit:.1f} N damage tolerance. Use grasp-gentle or push-gentle instead."
                ),
                0.15,
                0.15,
                max(req_force, f_limit + 1.0),
            )

        # 3. Slippery box non-prehensile push instability check (intrinsic low-mu box on normal floor)
        edge_len = math.hypot(wp_b.x - wp_a.x, wp_b.y - wp_a.y)
        if not gentle and bobj.mu < self.cfg.slip_mu_threshold and edge_len > 0.70:
            return ActionOutcome(
                False,
                "slip_drift",
                f"Slippery {obj_name} (mu={bobj.mu:.2f}) drifted off-axis during non-prehensile push along {a}->{b}. Grasp it instead.",
                0.20,
                0.20,
                req_force,
            )

        # 4. Narrow doorway width check for pushed box
        if near_door and bobj.blocking is None:
            box_w = bobj.sy if h in ("east", "west") else bobj.sx
            for e in self.layout.edges:
                if {e.a, e.b} == {a, b} and e.min_width < box_w + 2.0 * self.rb.margin:
                    return ActionOutcome(
                        False,
                        "doorway_collision",
                        f"Pushed box {obj_name} (width={box_w:.2f} m) cannot fit through narrow passage {a}->{b} (width={e.min_width:.2f} m).",
                        0.0,
                        0.0,
                    )

        # 5. Physically push the box across the floor in MuJoCo!
        dx, dy = HEADING_VEC[h]
        target_th = HEADING_ANGLE[h]
        rx0, ry0, _ = self.robot_pose()
        half_along = 0.5 * (bobj.sx if h in ("east", "west") else bobj.sy)
        push_standoff = 0.5 * self.rb.length + self.arm_target + half_along + 0.02

        rel_along = (bx0 - rx0) * dx + (by0 - ry0) * dy
        rel_lat = abs(-(bx0 - rx0) * dy + (by0 - ry0) * dx)
        if rel_along < 0.10 or rel_lat > 0.14:
            align_x = bx0 - (push_standoff + 0.04) * dx
            align_y = by0 - (push_standoff + 0.04) * dy
            qz_w = math.cos(0.5 * target_th)
            qz_z = math.sin(0.5 * target_th)
            qpos_bak = self.data.qpos.copy()
            qvel_bak = self.data.qvel.copy()
            self.data.qpos[0] = align_x
            self.data.qpos[1] = align_y
            self.data.qpos[3:7] = [qz_w, 0.0, 0.0, qz_z]
            self.data.qvel[:6] = 0.0
            mujoco.mj_forward(self.model, self.data)
            r_chk, msg_chk, _ = self._inspect_contacts(allowed_box=obj_name, action_name=f"push-align({obj_name},{h})")
            if r_chk:
                self.data.qpos[:] = qpos_bak
                self.data.qvel[:] = qvel_bak
                mujoco.mj_forward(self.model, self.data)
                return ActionOutcome(
                    False,
                    r_chk,
                    f"No room behind {obj_name} to push {h} from {a} to {b}: {msg_chk}",
                    0.1,
                    0.1,
                )

        dist_total = math.hypot(wp_b.x - bx0, wp_b.y - by0)
        on_ice = min_eff_mu < 0.12
        if gentle:
            push_v_max = min(self.rb.v_max, 0.14)
            dv_scale = 0.35
            push_force_cap = min(self.rb.max_push_force, f_limit) if bobj.fragile else self.rb.max_push_force
        else:
            push_v_max = max(0.18, self.rb.v_max * max(0.45, 1.0 - 0.5 * req_force / max(1.0, self.rb.max_push_force)))
            dv_scale = 1.0
            push_force_cap = max(self.rb.max_push_force, 2.2 * req_force + 18.0)

        max_time = max(2.2, dist_total / max(0.10, 0.45 * push_v_max) + (4.2 if gentle else 2.8))
        max_steps = int(round(max_time / self.cfg.timestep))

        box_bid = self.box_body_ids[obj_name]
        box_jnt_adr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"jnt_box_{obj_name}")])
        cost = 0.0
        peak = 0.0
        for k in range(max_steps):
            bx, by, _ = self.box_pose(obj_name)
            rx, ry, th = self.robot_pose()
            ex = wp_b.x - bx
            ey = wp_b.y - by
            along = ex * dx + ey * dy
            if along <= 0.06:
                # Back off ~5 cm so the palm cleanly breaks contact
                for _ in range(18):
                    _, _, th_b = self.robot_pose()
                    w_b = max(-self.rb.w_max, min(self.rb.w_max, 4.0 * _wrap(target_th - th_b)))
                    cost += self._step_sim(-0.28, w_b)
                    reason_b, msg_b, pf_b = self._inspect_contacts(
                        allowed_box=obj_name,
                        action_name=f"push-backoff({obj_name},{a}->{b})",
                        near_door=near_door,
                    )
                    peak = max(peak, pf_b)
                    if reason_b:
                        return ActionOutcome(False, reason_b, msg_b, (k + 1) * self.cfg.timestep, cost, peak)
                # Let box coast to rest (on low-friction ice, fast pushes slide right past the target!)
                settle_steps = 220 if on_ice else 15
                actual_settle = 0
                for ks in range(settle_steps):
                    actual_settle += 1
                    cost += self._step_sim(0.0, 0.0)
                    reason_s, msg_s, pf_s = self._inspect_contacts(
                        allowed_box=obj_name,
                        action_name=f"push-coast({obj_name},{a}->{b})",
                        near_door=near_door,
                    )
                    peak = max(peak, pf_s)
                    if reason_s:
                        if on_ice and not gentle and reason_s in ("wall_collision", "doorway_collision"):
                            return ActionOutcome(
                                False,
                                "slip_drift",
                                f"Box {obj_name} slid out of control on low-friction ice during {a}->{b}: {msg_s}",
                                (k + 19 + actual_settle) * self.cfg.timestep,
                                cost,
                                peak,
                            )
                        return ActionOutcome(False, reason_s, msg_s, (k + 19 + actual_settle) * self.cfg.timestep, cost, peak)
                    bvx = float(self.data.qvel[box_jnt_adr])
                    bvy = float(self.data.qvel[box_jnt_adr + 1])
                    if ks >= 15 and math.hypot(bvx, bvy) < 0.015:
                        break
                bx_e, by_e, _ = self.box_pose(obj_name)
                ex_e, ey_e = wp_b.x - bx_e, wp_b.y - by_e
                along_e = ex_e * dx + ey_e * dy
                lat_e = abs(-ex_e * dy + ey_e * dx)
                if on_ice and not gentle and (along_e < -0.15 or lat_e > 0.15):
                    return ActionOutcome(
                        False,
                        "slip_drift",
                        f"Box {obj_name} slid past {b} on low-friction ice surface (overshoot={max(0.0, -along_e):.2f} m). Use push-gentle or grasp instead.",
                        (k + 19 + actual_settle) * self.cfg.timestep,
                        cost,
                        peak,
                    )
                return ActionOutcome(
                    True,
                    message=f"pushed {obj_name} {a}->{b}{' (gentle)' if gentle else ''}",
                    sim_time=(k + 19 + actual_settle) * self.cfg.timestep,
                    cost=cost,
                    peak_contact_force=peak,
                )

            if on_ice and not gentle:
                v_cmd = self.rb.v_max
            elif gentle:
                v_cmd = min(push_v_max, max(0.08, 1.4 * along))
            else:
                v_cmd = min(push_v_max, max(0.16, 1.8 * along))
            th_err = _wrap(target_th - th)
            box_lat = -(wp_b.x - bx) * dy + (wp_b.y - by) * dx
            rel_lat_err = -(bx - rx) * dy + (by - ry) * dx
            lat_gain_box = 0.0 if max(bobj.sx, bobj.sy) > 0.55 else 0.45
            steer_lat = max(-0.18, min(0.18, 1.3 * rel_lat_err - lat_gain_box * box_lat))
            w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 3.5 * th_err + steer_lat))
            cost += self._step_sim(v_cmd, w_cmd, max_push_force=push_force_cap, dv_scale=dv_scale)

            reason, msg, pf = self._inspect_contacts(
                allowed_box=obj_name,
                action_name=f"push({obj_name},{a}->{b})",
                near_door=near_door,
            )
            peak = max(peak, pf)
            if reason:
                return ActionOutcome(False, reason, msg, (k + 1) * self.cfg.timestep, cost, peak)

        bx, by, _ = self.box_pose(obj_name)
        rem = math.hypot(wp_b.x - bx, wp_b.y - by)
        if rem <= self.cfg.waypoint_tol + 0.08:
            return ActionOutcome(
                True,
                message=f"pushed {obj_name} {a}->{b}{' (gentle)' if gentle else ''}",
                sim_time=max_steps * self.cfg.timestep,
                cost=cost,
                peak_contact_force=peak,
            )
        return ActionOutcome(
            False,
            "push_force_exceeded",
            f"Push of {obj_name} from {a} to {b} stalled in MuJoCo (remaining={rem:.2f} m).",
            max_steps * self.cfg.timestep,
            cost,
            peak,
        )

    def exec_press_button(self, door_name: str, loc: str, heading: str) -> ActionOutcome:
        if door_name not in self.door_locked:
            return ActionOutcome(False, "pddl_invalid", f"Door {door_name} has no lock/button.", 0.0, 0.0)
        wp = self.wp_map[loc]
        rx, ry, _ = self.robot_pose()
        if math.hypot(rx - wp.x, ry - wp.y) > 0.45:
            return ActionOutcome(False, "goal_not_reached", f"Robot too far from button waypoint {loc}.", 0.0, 0.0)

        target_th = HEADING_ANGLE[heading]
        cost = 0.0
        peak = 0.0
        # Align squarely toward button on wall
        for _ in range(60):
            _, _, th = self.robot_pose()
            err = _wrap(target_th - th)
            if abs(err) < 0.015:
                break
            cost += self._step_sim(0.0, max(-self.rb.w_max, min(self.rb.w_max, 4.5 * err)))

        # Extend arm to physically depress the button cap
        n_ext = 45
        start_arm = self.arm_target
        for k in range(n_ext):
            u = _smooth_step((k + 1) / n_ext)
            self.arm_target = start_arm + u * (self.rb.arm_extra - start_arm)
            _, _, th = self.robot_pose()
            w_hold = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * _wrap(target_th - th)))
            cost += self._step_sim(0.0, w_hold)
            reason, msg, pf = self._inspect_contacts(allowed_btn=door_name, action_name=f"press-button({door_name})")
            peak = max(peak, pf)
            if reason:
                return ActionOutcome(False, reason, msg, (k + 1) * self.cfg.timestep, cost, peak)

        # Hold briefly to actuate button & release door lock
        for _ in range(12):
            cost += self._step_sim(0.0, 0.0)

        self.door_locked[door_name] = False
        for act_id in self.door_act_ids[door_name]:
            self.model.actuator_forcerange[act_id] = [0.0, 0.0]
        if door_name in self.btn_geom_ids:
            self.model.geom_rgba[self.btn_geom_ids[door_name]] = [0.18, 0.80, 0.35, 1.0]

        # Retract arm back to stowed
        n_ret = 45
        for k in range(n_ret):
            u = _smooth_step((k + 1) / n_ret)
            self.arm_target = self.rb.arm_extra * (1.0 - u)
            _, _, th = self.robot_pose()
            w_hold = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * _wrap(target_th - th)))
            cost += self._step_sim(0.0, w_hold)
        self.arm_target = 0.0
        for _ in range(8):
            cost += self._step_sim(0.0, 0.0)
        return ActionOutcome(True, message=f"unlocked {door_name}", sim_time=1.10, cost=cost, peak_contact_force=peak)

    def exec_open_door(self, door_name: str, loc: str, heading: str) -> ActionOutcome:
        if door_name not in self.door_locked:
            return ActionOutcome(False, "pddl_invalid", f"Door {door_name} has no physical door panel.", 0.0, 0.0)
        wp = self.wp_map[loc]
        rx, ry, _ = self.robot_pose()
        if math.hypot(rx - wp.x, ry - wp.y) > 0.45:
            return ActionOutcome(False, "goal_not_reached", f"Robot too far from door approach waypoint {loc}.", 0.0, 0.0)
        target_th = HEADING_ANGLE[heading]
        cost = 0.0
        peak = 0.0

        # Align toward the door panel
        for _ in range(60):
            _, _, th = self.robot_pose()
            err = _wrap(target_th - th)
            if abs(err) < 0.015:
                break
            cost += self._step_sim(0.0, max(-self.rb.w_max, min(self.rb.w_max, 4.5 * err)))

        if self.door_locked[door_name]:
            # Physically bump into locked door so failure is grounded in MuJoCo
            for _ in range(25):
                cost += self._step_sim(0.25, 0.0)
            return ActionOutcome(
                False,
                "door_locked",
                f"Door {door_name} is locked and cannot be pushed open; press its button first.",
                0.25,
                cost,
            )

        if self.door_open.get(door_name, False):
            return ActionOutcome(True, message=f"{door_name} already open", sim_time=0.05, cost=cost)

        jnt_ids = self.door_jnt_ids[door_name]
        act_ids = self.door_act_ids[door_name]
        qadrs = [int(self.model.jnt_qposadr[j]) for j in jnt_ids]
        opened = False
        push_steps = 360
        for k in range(push_steps):
            angs = [float(self.data.qpos[q]) for q in qadrs]
            if all(abs(a) >= 0.65 for a in angs):
                opened = True
                break
            _, _, th = self.robot_pose()
            w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * _wrap(target_th - th)))
            cost += self._step_sim(0.38, w_cmd)
            reason, msg, pf = self._inspect_contacts(
                allowed_door=door_name,
                action_name=f"open-door({door_name})",
                near_door=True,
            )
            peak = max(peak, pf)
            if reason:
                return ActionOutcome(False, reason, msg, (k + 1) * self.cfg.timestep, cost, peak)

        angs = [float(self.data.qpos[q]) for q in qadrs]
        if not opened and any(abs(a) < 0.55 for a in angs):
            return ActionOutcome(
                False,
                "door_closed",
                f"Failed to push door {door_name} open (angles={[round(a, 2) for a in angs]} rad).",
                push_steps * self.cfg.timestep,
                cost,
                peak,
            )

        # Magnetic door-stop latches both leaves cleanly open at +/-95 deg (flared clear of doorway & room centers)
        for act_id, ang in zip(act_ids, angs):
            self.model.actuator_forcerange[act_id] = [-60.0, 60.0]
            self.data.ctrl[act_id] = math.copysign(1.65, ang if abs(ang) > 0.05 else 1.0)
        for _ in range(30):
            cost += self._step_sim(0.0, 0.0)
        self.door_open[door_name] = True

        # Back cleanly back to approach waypoint `loc`
        dx, dy = HEADING_VEC[heading]
        for _ in range(180):
            rx, ry, th = self.robot_pose()
            along = (wp.x - rx) * dx + (wp.y - ry) * dy
            if along >= -0.04:
                break
            w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * _wrap(target_th - th)))
            cost += self._step_sim(-0.28, w_cmd)
        for _ in range(20):
            _, _, th = self.robot_pose()
            w_cmd = max(-self.rb.w_max, min(self.rb.w_max, 4.5 * _wrap(target_th - th)))
            cost += self._step_sim(0.0, w_cmd)
        return ActionOutcome(True, message=f"opened {door_name}", sim_time=1.40, cost=cost, peak_contact_force=peak)
