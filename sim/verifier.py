"""End-to-end plan verifier: PDDL state-space validation + full MuJoCo physics rollout."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import mujoco

from env.models import Layout
from env.pddl import layout_to_symbolic
from planner.validator import validate_plan
from sim.config import SimConfig
from sim.controller import MuJoCoController
from sim.mjcf import build_mjcf


@dataclass
class StepRollout:
    index: int
    action: list[str]
    success: bool
    failure_reason: str | None = None
    message: str = ""
    sim_time: float = 0.0
    cost: float = 0.0
    peak_contact_force: float = 0.0

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "action": self.action,
            "success": self.success,
            "failure_reason": self.failure_reason,
            "message": self.message,
            "sim_time": round(self.sim_time, 4),
            "cost": round(self.cost, 4),
            "peak_contact_force": round(self.peak_contact_force, 3),
        }


@dataclass
class RolloutResult:
    success: bool
    pddl_valid: bool
    failure_reason: str | None = None
    failed_step: int | None = None
    message: str = ""
    total_cost: float = 0.0
    sim_time: float = 0.0
    wall_time: float = 0.0
    sim_calls: int = 0
    plan_length: int = 0
    attempts: int = 1
    peak_contact_force: float = 0.0
    steps: list[StepRollout] = field(default_factory=list)
    plan: list[list[str]] = field(default_factory=list)
    raw_response: str = ""
    frames: list = field(default_factory=list, repr=False)

    def feedback_text(self) -> str:
        act_str = ""
        if self.failed_step is not None and 0 <= self.failed_step < len(self.plan):
            act_str = " (" + " ".join(self.plan[self.failed_step]) + ")"
        hint = ""
        if self.failure_reason == "fragile_damage":
            hint = "\nHint: fragile object exceeded force tolerance; switch to (gentle-grasp-move <box> <wp>) or (clear-blocker <box> <wp> gentle-grasp) (or gentle-push-move if very light)."
        elif self.failure_reason == "slip_drift":
            hint = "\nHint: object slid past target on low-friction ice or slippery surface; switch to (gentle-push-move <box> <wp>) or (grasp-move <box> <wp>)."
        elif self.failure_reason == "push_force_exceeded":
            hint = "\nHint: push stalled (high-friction carpet or heavy mass); switch from push to grasp ((grasp-move ...) or (gentle-grasp-move ...) if fragile, or (clear-blocker ... grasp))."
        elif self.failure_reason == "door_locked":
            hint = "\nHint: door is locked; run (unlock-door <door>) to press its button, then (open-door <door>) before crossing."
        elif self.failure_reason == "door_closed":
            hint = "\nHint: unlocked door is closed; run (open-door <door>) to push it open before driving or carrying through it."
        elif self.failure_reason == "grasp_too_heavy":
            hint = "\nHint: box exceeds gripper payload limit; switch from grasp to push ((push-move ...) or (gentle-push-move ...) on ice, or (clear-blocker ... push))."
        elif self.failure_reason == "box_collision":
            hint = "\nHint: clear the blocking box to an off-path leaf parking spot first using (clear-blocker <box> <spot> <mode>)."
        elif self.failure_reason in ("wall_collision", "doorway_collision", "arm_collision"):
            hint = "\nHint: geometry collision occurred; try switching grasp <-> push, using gentle mode, or choosing a different off-path parking spot."
        elif self.failure_reason == "goal_not_reached":
            hint = "\nHint: one or more goal atoms were left unsatisfied. Output a skill for EVERY box and robot goal listed in Goal."
        return (
            f"Failure type: {self.failure_reason}\n"
            f"Failed step: {self.failed_step}{act_str}\n"
            f"Details: {self.message}{hint}"
        )

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "pddl_valid": self.pddl_valid,
            "failure_reason": self.failure_reason,
            "failed_step": self.failed_step,
            "message": self.message,
            "total_cost": round(self.total_cost, 4),
            "sim_time": round(self.sim_time, 4),
            "wall_time": round(self.wall_time, 4),
            "sim_calls": self.sim_calls,
            "plan_length": self.plan_length,
            "attempts": self.attempts,
            "peak_contact_force": round(self.peak_contact_force, 3),
            "plan": self.plan,
            "steps": [s.to_dict() for s in self.steps],
        }


def _check_continuous_goal(layout: Layout, ctrl: MuJoCoController, tol: float) -> tuple[bool, list[str]]:
    missing: list[str] = []
    wp_map = {w.name: w for w in layout.waypoints}
    for atom in layout.goal.atoms:
        wp = wp_map[atom.waypoint]
        if atom.kind == "box_at":
            assert atom.object is not None
            bx, by, _ = ctrl.box_pose(atom.object)
            d = math.hypot(bx - wp.x, by - wp.y)
            if d > tol + 0.12:
                missing.append(f"{atom.object} is {d:.2f} m away from {atom.waypoint}")
        elif atom.kind == "robot_at":
            rx, ry, _ = ctrl.robot_pose()
            d = math.hypot(rx - wp.x, ry - wp.y)
            if d > tol + 0.25:
                missing.append(f"robot is {d:.2f} m away from {atom.waypoint}")
    return len(missing) == 0, missing


def verify_plan_mujoco(
    layout: Layout,
    plan: list[list[str]],
    sim_cfg: SimConfig | None = None,
    *,
    record_frames: bool = False,
) -> RolloutResult:
    """Validate `plan` symbolically in PDDL, then execute every action in MuJoCo."""
    t0 = time.perf_counter()
    sim_cfg = sim_cfg or SimConfig()
    problem = layout_to_symbolic(layout)

    # 1. Symbolic PDDL validation
    val = validate_plan(problem, plan)
    if not val.ok:
        return RolloutResult(
            success=False,
            pddl_valid=False,
            failure_reason=val.error or "pddl_invalid",
            failed_step=val.failed_step,
            message=val.message,
            wall_time=time.perf_counter() - t0,
            sim_calls=0,
            plan_length=len(plan),
            plan=plan,
        )

    # 2. Build MuJoCo scene & roll out step-by-step
    xml = build_mjcf(layout, sim_cfg)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = MuJoCoController(layout, model, data, sim_cfg, record_frames=record_frames)

    steps: list[StepRollout] = []
    total_cost = 0.0
    total_sim_t = 0.0
    peak_force = 0.0

    try:
        for idx, act in enumerate(plan):
            name, args = act[0], act[1:]
            if name == "move-arm":
                out = ctrl.exec_move_arm(args[0], args[1])
            elif name == "close-hand":
                out = ctrl.exec_close_hand()
            elif name == "open-hand":
                out = ctrl.exec_open_hand()
            elif name == "turn":
                out = ctrl.exec_turn(args[0], args[1], args[2])
            elif name == "drive-forward":
                next_is_release = (idx + 1 < len(plan)) and (plan[idx + 1][0] == "open-hand")
                out = ctrl.exec_drive(args[0], args[1], args[2], args[2], backward=False, place_box_at_target=next_is_release)
            elif name == "drive-backward":
                next_is_release = (idx + 1 < len(plan)) and (plan[idx + 1][0] == "open-hand")
                out = ctrl.exec_drive(args[0], args[1], args[2], args[3], backward=True, place_box_at_target=next_is_release)
            elif name == "grasp":
                out = ctrl.exec_grasp(args[0], args[1], gentle=False)
            elif name == "grasp-gentle":
                out = ctrl.exec_grasp(args[0], args[1], gentle=True)
            elif name == "push":
                out = ctrl.exec_push(args[0], args[1], args[2], args[3], gentle=False)
            elif name == "push-gentle":
                out = ctrl.exec_push(args[0], args[1], args[2], args[3], gentle=True)
            elif name == "press-button":
                out = ctrl.exec_press_button(args[0], args[1], args[2])
            elif name == "open-door":
                out = ctrl.exec_open_door(args[0], args[1], args[2])
            else:
                out = None

            if out is None:
                return RolloutResult(
                    success=False,
                    pddl_valid=False,
                    failure_reason="pddl_invalid",
                    failed_step=idx,
                    message=f"Unsupported action {name}",
                    total_cost=total_cost,
                    sim_time=total_sim_t,
                    wall_time=time.perf_counter() - t0,
                    sim_calls=idx + 1,
                    plan_length=len(plan),
                    peak_contact_force=peak_force,
                    steps=steps,
                    plan=plan,
                    frames=ctrl.frames,
                )

            total_cost += out.cost
            total_sim_t += out.sim_time
            peak_force = max(peak_force, out.peak_contact_force)
            steps.append(
                StepRollout(
                    index=idx,
                    action=list(act),
                    success=out.success,
                    failure_reason=out.failure_reason,
                    message=out.message,
                    sim_time=out.sim_time,
                    cost=out.cost,
                    peak_contact_force=out.peak_contact_force,
                )
            )
            if not out.success:
                return RolloutResult(
                    success=False,
                    pddl_valid=True,
                    failure_reason=out.failure_reason,
                    failed_step=idx,
                    message=out.message,
                    total_cost=total_cost,
                    sim_time=total_sim_t,
                    wall_time=time.perf_counter() - t0,
                    sim_calls=idx + 1,
                    plan_length=len(plan),
                    peak_contact_force=peak_force,
                    steps=steps,
                    plan=plan,
                    frames=ctrl.frames,
                )

        # 3. Final continuous goal verification in MuJoCo
        goal_ok, missing = _check_continuous_goal(layout, ctrl, sim_cfg.waypoint_tol)
        if not goal_ok:
            return RolloutResult(
                success=False,
                pddl_valid=True,
                failure_reason="goal_not_reached",
                failed_step=len(plan) - 1,
                message="Continuous MuJoCo rollout missed goal: " + "; ".join(missing),
                total_cost=total_cost,
                sim_time=total_sim_t,
                wall_time=time.perf_counter() - t0,
                sim_calls=len(plan),
                plan_length=len(plan),
                peak_contact_force=peak_force,
                steps=steps,
                plan=plan,
                frames=ctrl.frames,
            )

        return RolloutResult(
            success=True,
            pddl_valid=True,
            failure_reason=None,
            failed_step=None,
            message=f"MuJoCo rollout succeeded ({len(plan)} steps, sim_t={total_sim_t:.2f}s, cost={total_cost:.2f})",
            total_cost=total_cost,
            sim_time=total_sim_t,
            wall_time=time.perf_counter() - t0,
            sim_calls=len(plan),
            plan_length=len(plan),
            peak_contact_force=peak_force,
            steps=steps,
            plan=plan,
            frames=ctrl.frames,
        )
    finally:
        ctrl.close()
