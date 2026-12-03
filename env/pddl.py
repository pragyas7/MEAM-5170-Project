"""Derived PDDL symbolic layer for mobile-grasp-push layouts.

Matches the interface expected by `generate_plans.py`:
  SymbolicProblem, SymEdge, SymObject, SymWaypoint
"""
from __future__ import annotations

import math
from typing import Optional

from pydantic import BaseModel, Field

from env.geometry import OPPOSITE, angle_to_heading
from env.models import Layout

NARROW_LABEL = 0.95


class SymWaypoint(BaseModel):
    name: str
    desc: str


class SymEdge(BaseModel):
    a: str
    b: str
    heading: str
    narrow: bool = False


class SymObject(BaseModel):
    name: str
    loc: str
    labels: list[str] = Field(default_factory=list)


class SymDoor(BaseModel):
    name: str
    a: str
    m: str
    b: str
    door_open: bool = False
    crossing_edges: list[tuple[str, str]] = Field(default_factory=list)


class SymbolicProblem(BaseModel):
    id: str
    waypoints: list[SymWaypoint]
    edges: list[SymEdge]
    no_turn: list[str] = Field(default_factory=list)
    objects: list[SymObject] = Field(default_factory=list)
    doors: list[SymDoor] = Field(default_factory=list)
    robot_loc: str
    heading: str
    goal: list[list[str]] = Field(default_factory=list)
    reveal_narrow: bool = False

    def render_description(self) -> str:
        lines: list[str] = []
        lines.append("Waypoints:")
        for wp in self.waypoints:
            tag = " [no-turn]" if wp.name in self.no_turn else ""
            lines.append(f"- {wp.name}: {wp.desc}{tag}")
        lines.append("Edges (directed neighbors per waypoint):")
        nbrs: dict[str, list[str]] = {w.name: [] for w in self.waypoints}
        for e in self.edges:
            ntag = " [narrow]" if (self.reveal_narrow and e.narrow) else ""
            nbrs.setdefault(e.a, []).append(f"{e.heading}->{e.b}{ntag}")
            nbrs.setdefault(e.b, []).append(f"{OPPOSITE[e.heading]}->{e.a}{ntag}")
        for wp in self.waypoints:
            adj_txt = ", ".join(nbrs.get(wp.name, [])) or "none"
            lines.append(f"- {wp.name}: {adj_txt}")
        if self.no_turn:
            lines.append("No-turn waypoints: " + ", ".join(sorted(self.no_turn)))
        else:
            lines.append("No-turn waypoints: none")
        lines.append("Objects:")
        for obj in self.objects:
            ltxt = ", ".join(obj.labels) if obj.labels else "standard"
            lines.append(f"- {obj.name}: at {obj.loc} ({ltxt})")
        if self.doors:
            lines.append("Hinged doors:")
            for d in self.doors:
                st = "open" if d.door_open else "closed"
                lines.append(f"- {d.name}: between {d.a} <-> {d.m} <-> {d.b} ({st})")
        lines.append(f"Robot: at {self.robot_loc}, facing {self.heading}, arm stowed, hand open")
        goal_txt = " AND ".join(
            f"{g[1]} at {g[2]}" if g[0] == "obj-at" else f"robot at {g[1]}"
            for g in self.goal
        )
        lines.append(f"Goal: {goal_txt}")
        return "\n".join(lines)

    def render_pddl(self) -> str:
        loc_names = " ".join(w.name for w in self.waypoints)
        obj_names = " ".join(o.name for o in self.objects)
        door_names = " ".join(d.name for d in self.doors)
        lines: list[str] = [
            f"(define (problem {self.id})",
            "  (:domain mobile-grasp-push)",
            "  (:objects",
            f"    {loc_names} - loc",
        ]
        if obj_names:
            lines.append(f"    {obj_names} - obj")
        if door_names:
            lines.append(f"    {door_names} - door")
        lines.append("  )")
        lines.append("  (:init")
        lines.append(f"    (robot-at {self.robot_loc})")
        lines.append(f"    (facing {self.heading})")
        lines.append("    (arm-at stowed)")
        lines.append("    (hand-open)")
        for obj in self.objects:
            lines.append(f"    (obj-at {obj.name} {obj.loc})")
            for lbl in obj.labels:
                lines.append(f"    ({lbl} {obj.name})")
        for d in self.doors:
            lines.append(f"    ({'door-open' if d.door_open else 'door-closed'} {d.name})")
            pairs = d.crossing_edges or [(d.a, d.m), (d.b, d.m)]
            facts = " ".join(f"(door-between {d.name} {u} {v}) (door-between {d.name} {v} {u})" for u, v in pairs)
            lines.append(f"    {facts}")
        lines.append("    (opposite north south) (opposite south north)")
        lines.append("    (opposite east west) (opposite west east)")
        for nt in sorted(set(self.no_turn)):
            lines.append(f"    (no-turn {nt})")
        for e in self.edges:
            opp = OPPOSITE[e.heading]
            lines.append(f"    (edge {e.a} {e.b} {e.heading}) (edge {e.b} {e.a} {opp})")
            if self.reveal_narrow and e.narrow:
                lines.append(f"    (narrow {e.a} {e.b}) (narrow {e.b} {e.a})")
        lines.append("  )")
        goal_atoms = " ".join(f"({' '.join(g)})" for g in self.goal)
        if len(self.goal) == 1:
            lines.append(f"  (:goal {goal_atoms})")
        else:
            lines.append(f"  (:goal (and {goal_atoms}))")
        lines.append(")")
        return "\n".join(lines)


def _nearest_waypoint(layout: Layout, x: float, y: float) -> str:
    return min(layout.waypoints, key=lambda w: math.hypot(w.x - x, w.y - y)).name


def _waypoint_desc(layout: Layout, wp) -> str:
    if wp.kind == "room-center":
        return f"centre of room {wp.room}"
    if wp.kind == "door-approach":
        return f"approach to doorway {wp.feature}, inside room {wp.room}"
    if wp.kind == "door-mid":
        d = layout.doorway(wp.feature)
        return f"centre of doorway {d.name} (between {d.room_a} and {d.room_b})"
    if wp.kind == "alcove-mouth":
        return f"mouth of alcove {wp.feature} in room {wp.room}"
    if wp.kind == "alcove":
        return f"inside alcove {wp.feature} (room {wp.room})"
    if wp.kind == "spot":
        return f"floor spot {wp.name} in room {wp.room}"
    if wp.kind == "zone":
        return f"drop zone {wp.name} in room {wp.room}"
    return f"waypoint {wp.name}"


def hinged_door_crossing_edges(layout: Layout) -> dict[str, list[tuple[str, str]]]:
    """Return undirected graph edges crossing each hinged doorway (handles max_hops >= 1)."""
    wp_map = {w.name: w for w in layout.waypoints}
    out: dict[str, list[tuple[str, str]]] = {}
    for d in layout.doorways:
        if not d.hinged:
            continue
        mid = wp_map[f"{d.name}_m"]
        pairs: list[tuple[str, str]] = []
        for e in layout.edges:
            if e.a == mid.name or e.b == mid.name:
                pairs.append((e.a, e.b))
                continue
            wa, wb = wp_map[e.a], wp_map[e.b]
            if d.axis == "x" and abs(wa.y - mid.y) < 0.1 and abs(wb.y - mid.y) < 0.1:
                if min(wa.x, wb.x) < mid.x < max(wa.x, wb.x):
                    pairs.append((e.a, e.b))
            elif d.axis == "y" and abs(wa.x - mid.x) < 0.1 and abs(wb.x - mid.x) < 0.1:
                if min(wa.y, wb.y) < mid.y < max(wa.y, wb.y):
                    pairs.append((e.a, e.b))
        out[d.name] = pairs
    return out


def layout_to_symbolic(
    layout: Layout,
    *,
    reveal_narrow: bool = False,
    narrow_threshold: float = NARROW_LABEL,
) -> SymbolicProblem:
    """Convert a concrete geometric Layout into the hidden-physics SymbolicProblem seen by the LLM."""
    wps = [SymWaypoint(name=w.name, desc=_waypoint_desc(layout, w)) for w in layout.waypoints]
    edges = [
        SymEdge(
            a=e.a,
            b=e.b,
            heading=e.heading,
            narrow=(e.min_width < narrow_threshold),
        )
        for e in layout.edges
    ]
    objs = [
        SymObject(
            name=b.name,
            loc=_nearest_waypoint(layout, b.pose.x, b.pose.y),
            labels=list(b.labels),
        )
        for b in layout.state.boxes
    ]
    cross = hinged_door_crossing_edges(layout)
    doors = [
        SymDoor(
            name=d.name,
            a=f"{d.name}_a",
            m=f"{d.name}_m",
            b=f"{d.name}_b",
            door_open=d.door_open,
            crossing_edges=cross.get(d.name, []),
        )
        for d in layout.doorways
        if d.hinged
    ]
    robot_loc = _nearest_waypoint(layout, layout.state.robot.x, layout.state.robot.y)
    heading = angle_to_heading(layout.state.robot.theta)
    goal: list[list[str]] = []
    for atom in layout.goal.atoms:
        if atom.kind == "box_at":
            assert atom.object is not None
            goal.append(["obj-at", atom.object, atom.waypoint])
        else:
            goal.append(["robot-at", atom.waypoint])
    return SymbolicProblem(
        id=layout.id,
        waypoints=wps,
        edges=edges,
        no_turn=list(layout.no_turn),
        objects=objs,
        doors=doors,
        robot_loc=robot_loc,
        heading=heading,
        goal=goal,
        reveal_narrow=reveal_narrow,
    )


def scenario_record(layout: Layout, *, reveal_narrow: bool = False) -> dict:
    """Serialize a Layout + derived SymbolicProblem into the scenarios.jsonl schema."""
    sym = layout_to_symbolic(layout, reveal_narrow=reveal_narrow)
    return {
        "id": layout.id,
        "family": layout.family,
        "split": layout.split,
        "seed": layout.seed,
        "idx": layout.idx,
        "topology": layout.topology,
        "n_rooms": layout.n_rooms,
        "n_boxes": layout.n_boxes,
        "n_blockers": layout.n_blockers,
        "description": sym.render_description(),
        "pddl_problem": sym.render_pddl(),
        "symbolic": sym.model_dump(),
        "layout": layout.model_dump(),
    }
