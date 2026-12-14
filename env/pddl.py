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
    room_a: str
    room_b: str
    approach_a: str
    approach_b: str
    mid_wp: str
    axis: str
    has_door: bool = False
    locked: bool = False
    button_wp: Optional[str] = None
    button_heading: Optional[str] = None
    edges: list[tuple[str, str]] = Field(default_factory=list)


class SymFloorRegion(BaseModel):
    name: str
    room: str
    surface: str
    waypoints: list[str] = Field(default_factory=list)


class SymbolicProblem(BaseModel):
    id: str
    waypoints: list[SymWaypoint]
    edges: list[SymEdge]
    no_turn: list[str] = Field(default_factory=list)
    objects: list[SymObject] = Field(default_factory=list)
    doors: list[SymDoor] = Field(default_factory=list)
    floor_regions: list[SymFloorRegion] = Field(default_factory=list)
    robot_loc: str
    heading: str
    goal: list[list[str]] = Field(default_factory=list)
    reveal_narrow: bool = False

    def render_description(self) -> str:
        wp_surfaces: dict[str, str] = {}
        for fr in self.floor_regions:
            for w in fr.waypoints:
                wp_surfaces[w] = fr.surface

        lines: list[str] = []
        lines.append("Waypoints:")
        for wp in self.waypoints:
            tags: list[str] = []
            if wp.name in self.no_turn:
                tags.append("no-turn")
            if wp.name in wp_surfaces:
                tags.append(wp_surfaces[wp.name])
            tag = f" [{' '.join(tags)}]" if tags else ""
            lines.append(f"- {wp.name}: {wp.desc}{tag}")
        lines.append("Edges (undirected; opposite direction also valid):")
        for e in self.edges:
            ntag = " [narrow]" if (self.reveal_narrow and e.narrow) else ""
            lines.append(f"- {e.a} --({e.heading})--> {e.b}{ntag}")
        if self.doors:
            locked_doors = [d for d in self.doors if d.has_door]
            if locked_doors:
                lines.append("Doors with buttons:")
                for d in locked_doors:
                    lines.append(
                        f"- {d.name} ({d.room_a}--{d.room_b}): locked & closed; "
                        f"button at {d.button_wp} (face {d.button_heading}), "
                        f"push open from {d.approach_a} or {d.approach_b}"
                    )
        if self.floor_regions:
            lines.append("Surface zones:")
            for fr in self.floor_regions:
                wps_txt = ", ".join(fr.waypoints) if fr.waypoints else "none"
                lines.append(f"- {fr.name} ({fr.surface} in {fr.room}, waypoints: {wps_txt})")
        if self.no_turn:
            lines.append("No-turn waypoints: " + ", ".join(sorted(self.no_turn)))
        else:
            lines.append("No-turn waypoints: none")
        lines.append("Objects:")
        for obj in self.objects:
            ltxt = ", ".join(obj.labels) if obj.labels else "standard"
            lines.append(f"- {obj.name}: at {obj.loc} ({ltxt})")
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
        door_names = " ".join(d.name for d in self.doors if d.has_door)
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
        lines.append("    (opposite north south) (opposite south north)")
        lines.append("    (opposite east west) (opposite west east)")
        for nt in sorted(set(self.no_turn)):
            lines.append(f"    (no-turn {nt})")
        for e in self.edges:
            opp = OPPOSITE[e.heading]
            lines.append(f"    (edge {e.a} {e.b} {e.heading}) (edge {e.b} {e.a} {opp})")
            if self.reveal_narrow and e.narrow:
                lines.append(f"    (narrow {e.a} {e.b}) (narrow {e.b} {e.a})")
        for d in self.doors:
            if not d.has_door:
                continue
            if d.locked:
                lines.append(f"    (door-locked {d.name})")
            lines.append(f"    (door-closed {d.name})")
            if d.button_wp and d.button_heading:
                lines.append(f"    (button-for {d.name} {d.button_wp} {d.button_heading})")
            ha = "east" if d.axis == "x" else "north"
            hb = OPPOSITE[ha]
            lines.append(f"    (door-approach {d.name} {d.approach_a} {ha})")
            lines.append(f"    (door-approach {d.name} {d.approach_b} {hb})")
            for u, v in d.edges:
                lines.append(f"    (door-edge {d.name} {u} {v})")
                lines.append(f"    (edge-closed {u} {v})")
        for fr in self.floor_regions:
            pred = "on-ice" if fr.surface == "ice" else "on-carpet"
            for wp in fr.waypoints:
                lines.append(f"    ({pred} {wp})")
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
    if wp.kind == "button":
        return f"unlock button for door {wp.feature} in room {wp.room}"
    return f"waypoint {wp.name}"


def _edge_crosses_door(layout: Layout, a: str, b: str, d_name: str) -> bool:
    wp_map = {w.name: w for w in layout.waypoints}
    wa, wb = wp_map[a], wp_map[b]
    d = layout.doorway(d_name)
    if wa.feature == d_name and wa.kind == "door-mid":
        return True
    if wb.feature == d_name and wb.kind == "door-mid":
        return True
    mx, my = d.center
    if d.axis == "x":
        return abs(wa.y - my) < 0.1 and abs(wb.y - my) < 0.1 and min(wa.x, wb.x) < mx < max(wa.x, wb.x)
    return abs(wa.x - mx) < 0.1 and abs(wb.x - mx) < 0.1 and min(wa.y, wb.y) < my < max(wa.y, wb.y)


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
    doors: list[SymDoor] = []
    for d in layout.doorways:
        if not d.has_door:
            continue
        d_edges: list[tuple[str, str]] = []
        for e in layout.edges:
            if _edge_crosses_door(layout, e.a, e.b, d.name):
                d_edges.append((e.a, e.b))
                d_edges.append((e.b, e.a))
        doors.append(
            SymDoor(
                name=d.name,
                room_a=d.room_a,
                room_b=d.room_b,
                approach_a=f"{d.name}_a",
                approach_b=f"{d.name}_b",
                mid_wp=f"{d.name}_m",
                axis=d.axis,
                has_door=True,
                locked=d.locked,
                button_wp=d.button_wp,
                button_heading=d.button_heading,
                edges=d_edges,
            )
        )
    floor_regions: list[SymFloorRegion] = [
        SymFloorRegion(
            name=fr.name,
            room=fr.room,
            surface=fr.surface,
            waypoints=[w.name for w in layout.waypoints if fr.contains(w.x, w.y)],
        )
        for fr in layout.floor_regions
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
        floor_regions=floor_regions,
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
