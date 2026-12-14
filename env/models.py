"""Serializable world model: geometry, hidden physics, and the derived symbolic layer.

Coordinates are metres. Rooms, doorways, alcoves and zones are axis-aligned rectangles.
Box pose is its centre (theta about +z, radians). The robot is a rectangular wheeled base
(length x width) with an optional extended arm that adds `arm_extra` to its length.

Hidden from the LLM by default: Doorway.width, Alcove.width, BoxState.{sx,sy,mass,mu},
WpEdge.min_width, RobotSpec limits, Layout.no_turn_arm.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Heading = Literal["north", "east", "south", "west"]
WpKind = Literal["room-center", "door-approach", "door-mid", "alcove-mouth", "alcove", "spot", "zone", "button"]
SurfaceKind = Literal["ice", "carpet"]


class Pose(BaseModel):
    x: float
    y: float
    theta: float = 0.0


class Rect(BaseModel):
    x: float
    y: float
    w: float
    h: float

    def contains(self, px: float, py: float, margin: float = 0.0) -> bool:
        return (
            self.x + margin <= px <= self.x + self.w - margin
            and self.y + margin <= py <= self.y + self.h - margin
        )

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + 0.5 * self.w, self.y + 0.5 * self.h)


class Room(Rect):
    name: str


class Doorway(Rect):
    """Gap in a wall (rectangle spans the wall thickness). `axis` is the travel direction."""
    name: str
    room_a: str                 # west / south side
    room_b: str                 # east / north side
    axis: Literal["x", "y"]
    width: float                # free span across travel direction (hidden)
    has_door: bool = False      # physical hinged door panel + unlock button
    locked: bool = False        # starts locked until button is pressed
    button_wp: Optional[str] = None
    button_pose: Optional[Pose] = None
    button_heading: Optional[Heading] = None

    def other(self, room: str) -> str:
        if room == self.room_a:
            return self.room_b
        if room == self.room_b:
            return self.room_a
        raise KeyError(room)


class Alcove(Rect):
    """Niche carved into an exterior wall. x,y,w,h is the niche interior; `gap` is the opening."""
    name: str
    room: str
    side: Heading
    gap: Rect
    width: float                # mouth width (hidden)


class Zone(Rect):
    """Marked drop zone on the floor of a room."""
    name: str
    room: str


class FloorRegion(Rect):
    """Sub-rectangle inside a Room with a distinct surface friction coefficient."""
    name: str
    room: str
    surface: SurfaceKind = "ice"
    mu_floor: float = 0.04      # hidden surface friction coefficient


class Wall(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    thickness: float = 0.15


class RobotSpec(BaseModel):
    length: float = 0.50
    width: float = 0.40
    arm_extra: float = 0.30     # extra length ahead of the base when the arm is extended-low
    margin: float = 0.03        # collision inflation
    v_max: float = 0.5
    w_max: float = 1.0
    max_push_force: float = 30.0
    max_grasp_mass: float = 7.0 # maximum payload mass the gripper arm can lift/carry (hidden)


class BoxState(BaseModel):
    name: str
    pose: Pose
    sx: float                   # size along x when theta = 0 (hidden)
    sy: float
    mass: float                 # hidden
    mu: float                   # hidden
    fragile: bool = False
    fragile_max_force: Optional[float] = None  # hidden max excess/contact force (N)
    blocking: Optional[str] = None   # doorway this box is wedged in (initial scene only)

    @property
    def labels(self) -> list[str]:
        out = []
        if self.mass >= 4.0:
            out.append("heavy")
        elif self.mass <= 1.5:
            out.append("light")
        if self.mu < 0.35:
            out.append("slippery")
        if self.fragile:
            out.append("fragile")
        return out


class SceneState(BaseModel):
    robot: Pose
    boxes: list[BoxState] = Field(default_factory=list)

    def box(self, name: str) -> BoxState:
        for b in self.boxes:
            if b.name == name:
                return b
        raise KeyError(name)

    def copy(self) -> "SceneState":
        return self.model_copy(deep=True)


class Waypoint(BaseModel):
    name: str
    kind: WpKind
    x: float
    y: float
    room: Optional[str] = None
    feature: Optional[str] = None     # doorway / alcove / zone this waypoint belongs to

    @property
    def pose(self) -> Pose:
        return Pose(x=self.x, y=self.y)


class WpEdge(BaseModel):
    """Undirected edge; `heading` is the compass direction of a -> b."""
    a: str
    b: str
    heading: Heading
    length: float
    min_width: float            # narrowest free span along the segment (hidden)


class GoalAtom(BaseModel):
    kind: Literal["box_at", "robot_at"]
    waypoint: str
    object: Optional[str] = None


class Goal(BaseModel):
    atoms: list[GoalAtom] = Field(default_factory=list)

    def text(self) -> str:
        parts = [
            f"{a.object} at {a.waypoint}" if a.kind == "box_at" else f"robot at {a.waypoint}"
            for a in self.atoms
        ]
        return " AND ".join(parts) if parts else "(none)"


class Layout(BaseModel):
    seed: int
    idx: int = 0
    family: str = "custom"
    split: str = "custom"
    topology: str = ""
    bounds: tuple[float, float] = (0.0, 0.0)        # (x_max, y_max) of the occupancy grid
    wall_t: float = 0.15
    grid_res: float = 0.05
    max_hops: int = 1                 # edges may skip up to max_hops-1 waypoints on a clear line
    robot: RobotSpec = Field(default_factory=RobotSpec)
    rooms: list[Room] = Field(default_factory=list)
    doorways: list[Doorway] = Field(default_factory=list)
    alcoves: list[Alcove] = Field(default_factory=list)
    zones: list[Zone] = Field(default_factory=list)
    floor_regions: list[FloorRegion] = Field(default_factory=list)
    walls: list[Wall] = Field(default_factory=list)
    waypoints: list[Waypoint] = Field(default_factory=list)
    edges: list[WpEdge] = Field(default_factory=list)
    no_turn: list[str] = Field(default_factory=list)       # cannot rotate in place, arm stowed (visible)
    no_turn_arm: list[str] = Field(default_factory=list)   # cannot rotate with arm extended (hidden)
    state: SceneState = Field(default_factory=lambda: SceneState(robot=Pose(x=0.0, y=0.0)))
    goal: Goal = Field(default_factory=Goal)
    n_rooms: int = 0
    n_boxes: int = 0
    n_blockers: int = 0

    @property
    def id(self) -> str:
        return f"{self.family}_{self.seed}_{self.idx:04d}"

    def room(self, name: str) -> Room:
        return next(r for r in self.rooms if r.name == name)

    def doorway(self, name: str) -> Doorway:
        return next(d for d in self.doorways if d.name == name)

    def waypoint(self, name: str) -> Waypoint:
        return next(w for w in self.waypoints if w.name == name)

    def room_names(self) -> list[str]:
        return [r.name for r in self.rooms]

    def adjacency(self) -> dict[str, list[str]]:
        graph = {r.name: [] for r in self.rooms}
        for d in self.doorways:
            graph[d.room_a].append(d.room_b)
            graph[d.room_b].append(d.room_a)
        return {k: sorted(set(v)) for k, v in graph.items()}

    def wp_adjacency(self) -> dict[str, list[str]]:
        g = {w.name: [] for w in self.waypoints}
        for e in self.edges:
            g[e.a].append(e.b)
            g[e.b].append(e.a)
        return g

    def surface_at(self, px: float, py: float) -> FloorRegion | None:
        for fr in self.floor_regions:
            if fr.contains(px, py):
                return fr
        return None

    def waypoint_surface(self, wp_name: str) -> FloorRegion | None:
        w = self.waypoint(wp_name)
        return self.surface_at(w.x, w.y)
