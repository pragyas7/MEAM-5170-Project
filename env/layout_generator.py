"""Geometry-first layout generator.

1. rooms on a column/row grid, doorways at wall mid-points, optional alcoves on exterior walls
2. waypoints at room centres, doorway approach / centre points, alcove mouths and interiors,
   floor spots (object locations) and drop zones
3. edges = axis-aligned neighbours on a waypoint line whose swept base footprint is collision-free
   on the occupancy grid; no-turn waypoints = places where the base cannot rotate in place
4. a task for the requested family, rejected unless every task waypoint is reachable

Doors sit at wall mid-points so every door axis passes through the room centres. That keeps the
graph axis-aligned (4 compass headings) without approximating diagonal motion.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .geometry import HEADING_ANGLE, HEADING_VEC, OccupancyGrid
from .models import (
    Alcove,
    BoxState,
    Doorway,
    FloorRegion,
    Goal,
    GoalAtom,
    Layout,
    Pose,
    Rect,
    RobotSpec,
    Room,
    SceneState,
    Wall,
    Waypoint,
    WpEdge,
    Zone,
)

FAMILIES = ["relocate", "relocate_return", "multi_relocate", "no_turn", "blocked_door", "blocked_relocate"]
ID_FAMILIES = ["relocate", "relocate_return", "no_turn", "blocked_door"]
OOD_FAMILIES = ["multi_relocate", "no_turn", "blocked_door", "relocate_return"]
HARD_FAMILIES = ["blocked_relocate", "multi_relocate", "no_turn", "relocate_return"]
HEADINGS = ["north", "east", "south", "west"]
T = 0.15            # wall thickness
RES = 0.05          # occupancy resolution
MARGIN = 1.8        # solid margin around the rooms (alcoves are carved into it)
APPROACH = 0.55     # distance of approach / mouth waypoints from the wall
NARROW_LABEL = 0.95  # edges narrower than this get the optional `narrow` label

SPLIT_SEED = {"train": 1000, "test_id": 20000, "test_ood": 40000, "test_hard": 60000}


class Retry(Exception):
    pass


@dataclass
class GenConfig:
    min_rooms: int = 3
    max_rooms: int = 5
    narrow_door_p: float = 0.35
    door_p: float = 0.45
    n_floor_regions: tuple[int, int] = (1, 2)
    n_spots: tuple[int, int] = (3, 5)
    n_zones: tuple[int, int] = (1, 2)
    n_alcoves: tuple[int, int] = (1, 2)
    max_hops: int = 3             # 1 = only neighbouring waypoints; higher = shorter plans, denser graph
    robot: RobotSpec = field(default_factory=RobotSpec)


# ============================================================ geometry construction
def _rc(cx, cy, w, h) -> Rect:
    return Rect(x=cx - w / 2, y=cy - h / 2, w=w, h=h)


def _grow_cells(rng, n, G, H):
    cells = {(rng.randrange(G), rng.randrange(H))}
    for _ in range(10000):
        if len(cells) >= n:
            break
        c = rng.choice(sorted(cells))
        dx, dy = HEADING_VEC[rng.choice(HEADINGS)]
        nxt = (c[0] + dx, c[1] + dy)
        if 0 <= nxt[0] < G and 0 <= nxt[1] < H:
            cells.add(nxt)
    return cells


def _door_cells(rng, cells, extra_p=0.25):
    cand = [
        (c, (c[0] + dx, c[1] + dy), d)
        for c in sorted(cells)
        for d, (dx, dy) in (("east", (1, 0)), ("north", (0, 1)))
        if (c[0] + dx, c[1] + dy) in cells
    ]
    rng.shuffle(cand)
    parent = {c: c for c in cells}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out = []
    for a, b, d in cand:                      # spanning tree, then a few loops
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            out.append((a, b, d))
        elif rng.random() < extra_p:
            out.append((a, b, d))
    return out


def _make_alcove(rng, k, room, side, tight):
    nx_, ny_ = HEADING_VEC[side]
    cx, cy = room.center
    bx = cx + nx_ * room.w / 2 if nx_ else cx
    by = cy + ny_ * room.h / 2 if ny_ else cy
    if tight:
        aw = rng.uniform(0.60, 0.66)                       # base cannot turn inside
    else:
        aw = rng.uniform(0.60, 0.70) if rng.random() < 0.4 else rng.uniform(0.80, 1.30)
    depth = rng.uniform(0.9, 1.4)
    if nx_:
        gap = _rc(bx + nx_ * T / 2, by, T, aw)
        niche = _rc(bx + nx_ * (T + depth / 2), by, depth, aw)
    else:
        gap = _rc(bx, by + ny_ * T / 2, aw, T)
        niche = _rc(bx, by + ny_ * (T + depth / 2), aw, depth)
    alc = Alcove(
        name=f"a{k}",
        room=room.name,
        side=side,
        gap=gap,
        width=round(aw, 2),
        x=niche.x,
        y=niche.y,
        w=niche.w,
        h=niche.h,
    )
    mouth = Waypoint(
        name=f"a{k}_m",
        kind="alcove-mouth",
        x=bx - nx_ * APPROACH,
        y=by - ny_ * APPROACH,
        room=room.name,
        feature=alc.name,
    )
    inside = Waypoint(
        name=f"a{k}",
        kind="alcove",
        x=niche.center[0],
        y=niche.center[1],
        room=room.name,
        feature=alc.name,
    )
    return alc, [mouth, inside]


def _split(lo, hi, openings):
    cur, segs = lo, []
    for a, b in sorted(openings):
        if a > cur + 1e-6:
            segs.append((cur, a))
        cur = max(cur, b)
    if hi > cur + 1e-6:
        segs.append((cur, hi))
    return segs


def _walls(rooms, cell_of, cells, doors, alcoves):
    walls = []
    h = T / 2
    for room in rooms:
        c = cell_of[room.name]
        for side in HEADINGS:
            dx, dy = HEADING_VEC[side]
            nb = (c[0] + dx, c[1] + dy)
            if side in ("west", "south") and nb in cells:
                continue                                    # shared wall emitted by the neighbour
            ops = []
            if side in ("east", "west"):
                x = room.x + room.w + h if side == "east" else room.x - h
                for d in doors:
                    if (
                        d.axis == "x"
                        and abs(d.x - (room.x + room.w)) < 1e-6
                        and side == "east"
                        and room.y - 1e-6 <= d.y <= room.y + room.h
                    ):
                        ops.append((d.y, d.y + d.h))
                for a in alcoves:
                    if a.room == room.name and a.side == side:
                        ops.append((a.gap.y, a.gap.y + a.gap.h))
                for y1, y2 in _split(room.y - h, room.y + room.h + h, ops):
                    walls.append(Wall(x1=x, y1=y1, x2=x, y2=y2, thickness=T))
            else:
                y = room.y + room.h + h if side == "north" else room.y - h
                for d in doors:
                    if (
                        d.axis == "y"
                        and abs(d.y - (room.y + room.h)) < 1e-6
                        and side == "north"
                        and room.x - 1e-6 <= d.x <= room.x + room.w
                    ):
                        ops.append((d.x, d.x + d.w))
                for a in alcoves:
                    if a.room == room.name and a.side == side:
                        ops.append((a.gap.x, a.gap.x + a.gap.w))
                for x1, x2 in _split(room.x - h, room.x + room.w + h, ops):
                    walls.append(Wall(x1=x1, y1=y, x2=x2, y2=y, thickness=T))
    for a in alcoves:                                       # three closed sides of each niche
        if a.side in ("east", "west"):
            x_lo, x_hi = min(a.gap.x, a.x), max(a.gap.x + a.gap.w, a.x + a.w)
            for y in (a.y - h, a.y + a.h + h):
                walls.append(Wall(x1=x_lo, y1=y, x2=x_hi, y2=y, thickness=T))
            x = a.x + a.w + h if a.side == "east" else a.x - h
            walls.append(Wall(x1=x, y1=a.y - T, x2=x, y2=a.y + a.h + T, thickness=T))
        else:
            y_lo, y_hi = min(a.gap.y, a.y), max(a.gap.y + a.gap.h, a.y + a.h)
            for x in (a.x - h, a.x + a.w + h):
                walls.append(Wall(x1=x, y1=y_lo, x2=x, y2=y_hi, thickness=T))
            y = a.y + a.h + h if a.side == "north" else a.y - h
            walls.append(Wall(x1=a.x - T, y1=y, x2=a.x + a.w + T, y2=y, thickness=T))
    return walls


def _axis_spot(rng, room, taken, min_sep=0.75):
    cx, cy = room.center
    # Prefer spots with >= 1.15 m wall clearance so heavy-box push alignment fits behind them,
    # falling back to >= 0.88 m wall clearance for smaller rooms.
    for wall_clear in (1.15, 0.88):
        cands = []
        for ax in ("h", "v"):
            half = room.w / 2 if ax == "h" else room.h / 2
            for off in (0.85, 0.95, 1.05, 1.15, 1.25):
                if off > half - wall_clear:
                    continue
                for sgn in (1, -1):
                    p = (cx + sgn * off, cy) if ax == "h" else (cx, cy + sgn * off)
                    if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= min_sep for q in taken):
                        cands.append(p)
        if cands:
            return rng.choice(cands)
    return None


def _build_geometry(rng, cfg, seed, idx, family, split="custom") -> Layout:
    grid_choices = [(3, 1), (2, 2)] if cfg.max_rooms <= 4 else [(2, 2), (3, 2)]
    if cfg.min_rooms <= 3 and cfg.max_rooms >= 5:
        grid_choices = [(3, 1), (2, 2), (3, 2)]
    G, H = rng.choice(grid_choices)
    n_rooms = rng.randint(min(cfg.min_rooms, G * H), min(cfg.max_rooms, G * H))
    if split == "test_hard":
        cw = [rng.uniform(4.1, 4.8) for _ in range(G)]
        rh = [rng.uniform(3.9, 4.5) for _ in range(H)]
    else:
        cw = [rng.uniform(3.6, 4.6) for _ in range(G)]
        rh = [rng.uniform(3.4, 4.2) for _ in range(H)]
    xs = [MARGIN + sum(cw[:c]) + c * T for c in range(G)]
    ys = [MARGIN + sum(rh[:r]) + r * T for r in range(H)]
    x_max = 2 * MARGIN + sum(cw) + (G - 1) * T
    y_max = 2 * MARGIN + sum(rh) + (H - 1) * T

    cells = _grow_cells(rng, n_rooms, G, H)
    order = sorted(cells, key=lambda c: (c[1], c[0]))
    rooms, cell_of, room_at = [], {}, {}
    for i, (c, r) in enumerate(order):
        rooms.append(Room(name=f"r{i}", x=xs[c], y=ys[r], w=cw[c], h=rh[r]))
        cell_of[f"r{i}"], room_at[(c, r)] = (c, r), f"r{i}"

    wps, doors = [], []
    for room in rooms:
        wps.append(
            Waypoint(
                name=f"{room.name}_c",
                kind="room-center",
                x=room.center[0],
                y=room.center[1],
                room=room.name,
            )
        )
    for k, (a, b, d) in enumerate(_door_cells(rng, cells)):
        ra = rooms[[r.name for r in rooms].index(room_at[a])]
        rb = rooms[[r.name for r in rooms].index(room_at[b])]
        dw = round(rng.uniform(0.55, 0.75) if rng.random() < cfg.narrow_door_p else rng.uniform(0.9, 1.4), 2)
        if d == "east":
            wall_x, yc = ra.x + ra.w, ra.center[1]
            gap = Rect(x=wall_x, y=yc - dw / 2, w=T, h=dw)
            pa, pm, pb = (wall_x - APPROACH, yc), (wall_x + T / 2, yc), (wall_x + T + APPROACH, yc)
            axis = "x"
        else:
            wall_y, xc = ra.y + ra.h, ra.center[0]
            gap = Rect(x=xc - dw / 2, y=wall_y, w=dw, h=T)
            pa, pm, pb = (xc, wall_y - APPROACH), (xc, wall_y + T / 2), (xc, wall_y + T + APPROACH)
            axis = "y"
        doors.append(
            Doorway(
                name=f"d{k}",
                room_a=ra.name,
                room_b=rb.name,
                axis=axis,
                width=dw,
                x=gap.x,
                y=gap.y,
                w=gap.w,
                h=gap.h,
            )
        )
        for nm, kind, p, rm in (
            (f"d{k}_a", "door-approach", pa, ra.name),
            (f"d{k}_m", "door-mid", pm, None),
            (f"d{k}_b", "door-approach", pb, rb.name),
        ):
            wps.append(Waypoint(name=nm, kind=kind, x=p[0], y=p[1], room=rm, feature=f"d{k}"))

    exterior = [
        (room, side)
        for room in rooms
        for side in HEADINGS
        if (cell_of[room.name][0] + HEADING_VEC[side][0], cell_of[room.name][1] + HEADING_VEC[side][1])
        not in cells
    ]
    rng.shuffle(exterior)
    n_alc = rng.randint(*cfg.n_alcoves)
    alcoves = []
    for k, (room, side) in enumerate(exterior[:n_alc]):
        alc, aw = _make_alcove(rng, k, room, side, tight=(family in ("no_turn", "blocked_relocate") and k == 0))
        alcoves.append(alc)
        wps += aw

    # Add physical hinged doors + unlock buttons to *some* wide doorways (not all, and never d0 in blocked_door/blocked_relocate)
    room_by_name = {r.name: r for r in rooms}
    wp_by_name = {w.name: w for w in wps}
    # Compute BFS depth from a random hub room so door buttons prefer the hub-facing side (prevents button deadlocks)
    hub_room = rng.choice(rooms).name
    room_adj: dict[str, list[str]] = {r.name: [] for r in rooms}
    for d in doors:
        room_adj[d.room_a].append(d.room_b)
        room_adj[d.room_b].append(d.room_a)
    room_depth: dict[str, int] = {hub_room: 0}
    dq = deque([hub_room])
    while dq:
        u = dq.popleft()
        for v in room_adj[u]:
            if v not in room_depth:
                room_depth[v] = room_depth[u] + 1
                dq.append(v)

    min_door_w = max(0.84, cfg.robot.width + 2.0 * cfg.robot.margin + 0.30)
    for d_idx, d in enumerate(doors):
        if family in ("blocked_door", "blocked_relocate") and d_idx == 0:
            continue
        if d.width < min_door_w or rng.random() >= cfg.door_p:
            continue
        da = room_depth.get(d.room_a, 99)
        db = room_depth.get(d.room_b, 99)
        side_choices = [0, 1] if da <= db else [1, 0]
        placed_btn = False
        for s_idx in side_choices:
            side_room = room_by_name[d.room_a if s_idx == 0 else d.room_b]
            ap_wp = wp_by_name[f"{d.name}_a" if s_idx == 0 else f"{d.name}_b"]
            lat_opts = [0.85, -0.85]
            rng.shuffle(lat_opts)
            for lat in lat_opts:
                if d.axis == "x":
                    bx, by = ap_wp.x, ap_wp.y + lat
                    if not (side_room.y + 0.65 <= by <= side_room.y + side_room.h - 0.65):
                        continue
                    wall_side = "east" if s_idx == 0 else "west"
                    if any(
                        a.room == side_room.name and a.side == wall_side and (a.gap.y - 0.45 <= by <= a.gap.y + a.gap.h + 0.45)
                        for a in alcoves
                    ):
                        continue
                    wall_x = d.x if s_idx == 0 else d.x + T
                    btn_x = wall_x - 0.04 if s_idx == 0 else wall_x + 0.04
                    btn_y = by
                    btn_heading = "east" if s_idx == 0 else "west"
                else:
                    bx, by = ap_wp.x + lat, ap_wp.y
                    if not (side_room.x + 0.65 <= bx <= side_room.x + side_room.w - 0.65):
                        continue
                    wall_side = "north" if s_idx == 0 else "south"
                    if any(
                        a.room == side_room.name and a.side == wall_side and (a.gap.x - 0.45 <= bx <= a.gap.x + a.gap.w + 0.45)
                        for a in alcoves
                    ):
                        continue
                    wall_y = d.y if s_idx == 0 else d.y + T
                    btn_x = bx
                    btn_y = wall_y - 0.04 if s_idx == 0 else wall_y + 0.04
                    btn_heading = "north" if s_idx == 0 else "south"
                if any(math.hypot(bx - w.x, by - w.y) < 0.70 for w in wps):
                    continue
                btn_wp = Waypoint(
                    name=f"{d.name}_btn",
                    kind="button",
                    x=bx,
                    y=by,
                    room=side_room.name,
                    feature=d.name,
                )
                wps.append(btn_wp)
                wp_by_name[btn_wp.name] = btn_wp
                d.has_door = True
                d.locked = True
                d.button_wp = btn_wp.name
                d.button_heading = btn_heading
                d.button_pose = Pose(
                    x=round(btn_x, 3),
                    y=round(btn_y, 3),
                    theta=float(HEADING_ANGLE[btn_heading]),
                )
                placed_btn = True
                break
            if placed_btn:
                break

    taken = [(w.x, w.y) for w in wps]
    zones = []
    for k in range(rng.randint(*cfg.n_zones)):
        room = rng.choice(rooms)
        p = _axis_spot(rng, room, taken)
        if p:
            zones.append(Zone(name=f"z{k}", room=room.name, x=p[0] - 0.4, y=p[1] - 0.4, w=0.8, h=0.8))
            wps.append(Waypoint(name=f"z{k}", kind="zone", x=p[0], y=p[1], room=room.name, feature=f"z{k}"))
            taken.append(p)
    for k in range(rng.randint(*cfg.n_spots)):
        room = rng.choice(rooms)
        p = _axis_spot(rng, room, taken)
        if p:
            wps.append(Waypoint(name=f"s{k}", kind="spot", x=p[0], y=p[1], room=room.name))
            taken.append(p)

    # Surface Zones (FloorRegion): sub-rectangles inside rooms with low-friction ice or high-friction carpet
    floor_regions: list[FloorRegion] = []
    n_fr = rng.randint(*cfg.n_floor_regions) if cfg.n_floor_regions[1] > 0 else 0
    cand_rooms = list(rooms)
    rng.shuffle(cand_rooms)
    for fr_idx, r in enumerate(cand_rooms[:n_fr]):
        surface = "ice" if (fr_idx % 2 == 0 and rng.random() < 0.65) or rng.random() < 0.5 else "carpet"
        mu_floor = round(rng.uniform(0.020, 0.036), 3) if surface == "ice" else round(rng.uniform(2.8, 3.6), 2)
        anchor_kinds = ("room-center", "door-approach", "spot", "zone") if surface == "ice" else ("spot", "zone", "room-center")
        room_anchors = [w for w in wps if w.room == r.name and w.kind in anchor_kinds]
        anchor = rng.choice(room_anchors) if room_anchors else None
        ax, ay = (anchor.x, anchor.y) if anchor else r.center
        fw = rng.uniform(2.0, 2.8) if surface == "ice" else rng.uniform(1.15, 1.55)
        fh = rng.uniform(2.0, 2.8) if surface == "ice" else rng.uniform(1.15, 1.55)
        x0 = max(r.x + 0.10, min(r.x + r.w - 0.10 - fw, ax - 0.5 * fw))
        y0 = max(r.y + 0.10, min(r.y + r.h - 0.10 - fh, ay - 0.5 * fh))
        x1 = min(r.x + r.w - 0.10, x0 + fw)
        y1 = min(r.y + r.h - 0.10, y0 + fh)
        if x1 - x0 >= 0.8 and y1 - y0 >= 0.8:
            floor_regions.append(
                FloorRegion(
                    name=f"fr{len(floor_regions)}",
                    room=r.name,
                    surface=surface,
                    mu_floor=mu_floor,
                    x=round(x0, 3),
                    y=round(y0, 3),
                    w=round(x1 - x0, 3),
                    h=round(y1 - y0, 3),
                )
            )

    for w in wps:                                            # plain floats, 3-decimal positions
        w.x, w.y = round(float(w.x), 3), round(float(w.y), 3)
    return Layout(
        seed=seed,
        idx=idx,
        family=family,
        split=split,
        topology=f"{G}x{H}",
        bounds=(x_max, y_max),
        wall_t=T,
        grid_res=RES,
        max_hops=cfg.max_hops,
        robot=cfg.robot,
        rooms=rooms,
        doorways=doors,
        alcoves=alcoves,
        zones=zones,
        floor_regions=floor_regions,
        walls=_walls(rooms, cell_of, cells, doors, alcoves),
        waypoints=wps,
        n_rooms=len(rooms),
    )


# ============================================================ occupancy + derived graph
def build_grid(layout: Layout) -> OccupancyGrid:
    g = OccupancyGrid(layout.bounds[0], layout.bounds[1], layout.grid_res)
    for r in layout.rooms:
        g.carve(r.x, r.y, r.w, r.h)
    for d in layout.doorways:
        g.carve(d.x, d.y, d.w, d.h)
    for a in layout.alcoves:
        g.carve(a.gap.x, a.gap.y, a.gap.w, a.gap.h)
        g.carve(a.x, a.y, a.w, a.h)
    return g


def derive_graph(layout: Layout, grid: OccupancyGrid | None = None):
    """Edges, no-turn sets and hidden widths from geometry + the robot footprint."""
    grid, rb = grid or build_grid(layout), layout.robot
    lines = {}
    for w in layout.waypoints:
        lines.setdefault(("v", round(w.x, 3)), []).append((w.y, w))
        lines.setdefault(("h", round(w.y, 3)), []).append((w.x, w))
    door_widths = {d.name: d.width for d in layout.doorways}
    alc_widths = {a.name: a.width for a in layout.alcoves}
    edges = []
    for (kind, _), pts in lines.items():
        pts.sort(key=lambda t: t[0])
        for i in range(len(pts)):
            for j in range(i + 1, min(len(pts), i + 1 + layout.max_hops)):
                p, q = pts[i][1], pts[j][1]                      # sorted ascending: p -> q is north / east
                heading = "north" if kind == "v" else "east"
                if grid.sweep_collides((p.x, p.y), (q.x, q.y), HEADING_ANGLE[heading], rb.length, rb.width, rb.margin):
                    break                                         # blocked: farther pairs are blocked too
                mw = grid.min_width_along((p.x, p.y), (q.x, q.y), heading)
                # Clamp grid-rasterized width to exact analytical doorway / alcove width
                for wp_end in (p, q):
                    if wp_end.kind == "door-mid" and wp_end.feature in door_widths:
                        mw = min(mw, door_widths[wp_end.feature])
                    elif wp_end.kind == "alcove" and wp_end.feature in alc_widths:
                        mw = min(mw, alc_widths[wp_end.feature])
                edges.append(
                    WpEdge(
                        a=p.name,
                        b=q.name,
                        heading=heading,
                        length=round(math.hypot(q.x - p.x, q.y - p.y), 3),
                        min_width=round(mw, 2),
                    )
                )
    no_turn = [w.name for w in layout.waypoints if not grid.can_turn(w.x, w.y, rb.length, rb.width, rb.margin)]
    no_turn_arm = [
        w.name
        for w in layout.waypoints
        if not grid.can_turn(w.x, w.y, rb.length, rb.width, rb.margin, rb.arm_extra)
    ]
    return edges, no_turn, no_turn_arm


def with_robot(layout: Layout, robot: RobotSpec) -> Layout:
    """Same geometry and task, re-derived for a different footprint (RQ2: change the capability)."""
    out = layout.model_copy(deep=True)
    out.robot = robot
    out.edges, out.no_turn, out.no_turn_arm = derive_graph(out)
    return out


def _bfs(adj, s, banned: set[str] | None = None):
    banned = banned or set()
    if s in banned:
        return {}
    d, q = {s: 0}, deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in d and v not in banned:
                d[v] = d[u] + 1
                q.append(v)
    return d


def _max_bottleneck_width(layout: Layout, src: str, dst: str) -> float:
    """Widest-path bottleneck `min_width` between `src` and `dst` in the waypoint graph."""
    import heapq

    adj_w: dict[str, list[tuple[str, float]]] = {w.name: [] for w in layout.waypoints}
    for e in layout.edges:
        adj_w[e.a].append((e.b, e.min_width))
        adj_w[e.b].append((e.a, e.min_width))
    best: dict[str, float] = {src: float("inf")}
    pq: list[tuple[float, str]] = [(-float("inf"), src)]
    while pq:
        neg_w, u = heapq.heappop(pq)
        w = -neg_w
        if u == dst:
            return w
        if w < best.get(u, 0.0) - 1e-9:
            continue
        for v, ew in adj_w[u]:
            nw = min(w, ew)
            if nw > best.get(v, 0.0) + 1e-9:
                best[v] = nw
                heapq.heappush(pq, (-nw, v))
    return 0.55


# ============================================================ tasks
def _make_box(
    rng,
    name,
    wp,
    across=None,
    door_axis=None,
    along=None,
    max_size=0.54,
    max_mass=6.8,
    min_mass=0.8,
    max_push_force: float | None = None,
):
    lo, hi = 0.30, max(0.32, min(0.54, max_size))
    sx, sy = round(rng.uniform(lo, hi), 2), round(rng.uniform(lo, hi), 2)
    if across is not None:                                   # wedged box: blocks doorway cleanly
        sx, sy = (along, across) if door_axis == "x" else (across, along)
    hi_mass = max(min_mass + 0.3, max_mass)
    mass = round(rng.uniform(min_mass, hi_mass), 1)
    if mass >= 3.5:
        # Heavy crates are sturdy & non-slippery so pushing succeeds within robot push_force_cap
        # while forcing non-graspable crates to be pushed instead of lifted.
        push_cap = max_push_force if max_push_force is not None else 45.0
        max_mu = min(0.72, max(0.36, (0.65 * push_cap) / (mass * 9.81)))
        min_mu = min(0.38, max_mu)
        mu = round(rng.uniform(min_mu, max_mu), 2)
        fragile = False
        fragile_max_force = None
    else:
        mu = round(rng.uniform(0.22, 0.72), 2)
        fragile = rng.random() < 0.32
        fragile_max_force = round(rng.uniform(3.5, 5.5), 1) if fragile else None
    return BoxState(
        name=name,
        pose=Pose(x=wp.x, y=wp.y, theta=0.0),
        sx=sx,
        sy=sy,
        mass=mass,
        mu=mu,
        fragile=fragile,
        fragile_max_force=fragile_max_force,
    )


def _assign_task(rng, layout, family):
    names = [w.name for w in layout.waypoints]
    kind = {w.name: w.kind for w in layout.waypoints}
    nt = set(layout.no_turn)
    adj = layout.wp_adjacency()
    dist = {n: _bfs(adj, n) for n in names}
    pick = lambda *ks: [n for n in names if kind[n] in ks]
    starts = [n for n in pick("room-center", "spot", "zone") if n not in nt]
    obj_pool, dest_pool = pick("spot", "alcove", "room-center"), pick("zone", "room-center", "spot", "alcove")
    if not starts or not obj_pool:
        raise Retry

    def _reach_with_doors(start_wp: str) -> dict[str, int]:
        locked_mids = {f"{d.name}_m" for d in layout.doorways if d.has_door}
        r = _bfs(adj, start_wp, banned=locked_mids)
        changed = True
        while changed and locked_mids:
            changed = False
            for d in layout.doorways:
                mid = f"{d.name}_m"
                if d.has_door and mid in locked_mids and d.button_wp in r:
                    locked_mids.remove(mid)
                    changed = True
            if changed:
                r = _bfs(adj, start_wp, banned=locked_mids)
        return r

    # Prefer starts that can unlock all (or the most) locked doors
    reach_by_start = {s: _reach_with_doors(s) for s in starts}
    best_r_count = max(len(r) for r in reach_by_start.values())
    good_starts = [s for s in starts if len(reach_by_start[s]) == best_r_count]
    robot_wp = rng.choice(good_starts)
    heading = rng.choice(HEADINGS)
    boxes, goal = [], []

    def far_dest(src, banned, min_d):
        c = [d for d in dest_pool if d not in banned and dist[src].get(d, -1) >= min_d]
        if not c:
            raise Retry
        return rng.choice(c)

    alc_widths = {a.name: a.width for a in layout.alcoves}

    def max_box_at(wp_name: str) -> float:
        w = layout.waypoint(wp_name)
        if w.kind == "alcove" and w.feature in alc_widths:
            return max(0.32, alc_widths[w.feature] - 0.16)
        return 0.54

    def box_size_cap(src: str, dst: str) -> float:
        bn = _max_bottleneck_width(layout, src, dst)
        return max(0.32, min(max_box_at(src), max_box_at(dst), bn - 0.12))

    carpet_wps = {
        w.name
        for w in layout.waypoints
        if (fr := layout.surface_at(w.x, w.y)) is not None and fr.surface == "carpet"
    }
    non_carpet_adj: dict[str, list[str]] = {n: [] for n in names}
    for e in layout.edges:
        wa, wb = layout.waypoint(e.a), layout.waypoint(e.b)
        hits_carpet = any(
            (fr := layout.surface_at(wa.x + (i / 8.0) * (wb.x - wa.x), wa.y + (i / 8.0) * (wb.y - wa.y))) is not None
            and fr.surface == "carpet"
            for i in range(9)
        )
        if not hits_carpet:
            non_carpet_adj[e.a].append(e.b)
            non_carpet_adj[e.b].append(e.a)

    def touches_carpet(src: str, dst: str) -> bool:
        if src in carpet_wps or dst in carpet_wps:
            return True
        # Also if every path from src to dst passes through a carpet waypoint or edge
        return dst not in _bfs(non_carpet_adj, src, banned=carpet_wps)

    hard = layout.split == "test_hard"
    rb = layout.robot

    def box_mass_bounds(src: str, dst: str) -> tuple[float, float]:
        # Returns (min_mass, max_mass) guaranteeing solvability.
        # Carpet stalls pushing completely, so box must be graspable (<= 3.4 kg) and >= 2.2 kg
        # so even Config B (48 N) cannot push across carpet.
        if touches_carpet(src, dst):
            return (2.2, 3.4)
        # Dead-end alcoves require pulling out (grasp), so keep mass liftable by both Config A and B.
        # Also if src is a spot very close to a wall (< 1.15 m clearance), keep mass liftable
        # because a longer-arm pusher (Config B) cannot fit behind the box against the wall.
        if kind[src] == "alcove" or kind[dst] == "alcove":
            return (0.8, 3.4)
        # Ice patches require grasping or gentle-push (low force), so keep ice paths liftable unless heavy push-gentle is light enough.
        on_ice_end = any(
            (fr := layout.surface_at(layout.waypoint(w).x, layout.waypoint(w).y)) is not None and fr.surface == "ice"
            for w in (src, dst)
        )
        w_src = layout.waypoint(src)
        wall_dist = 9.9
        if w_src.room:
            rm = layout.room(w_src.room)
            wall_dist = min(
                w_src.x - rm.x,
                (rm.x + rm.w) - w_src.x,
                w_src.y - rm.y,
                (rm.y + rm.h) - w_src.y,
            )
        if wall_dist < 1.08:
            return (0.8, 3.4)
        # When robot's push capacity comfortably exceeds grasp capacity (e.g. Config B in train/test_hard),
        # sample unconstrained relocations above max_grasp_mass yet easily pushable, forcing push vs grasp.
        p_heavy = 0.75 if hard else (0.55 if (layout.split == "train" and rb.max_grasp_mass <= 3.6) else 0.0)
        if not on_ice_end and p_heavy > 0 and rng.random() < p_heavy:
            lo_heavy = round(max(rb.max_grasp_mass + 0.3, 3.8), 1)
            hi_heavy = round(min(4.6, (0.45 * rb.max_push_force) / (0.36 * 9.81)), 1)
            if hi_heavy >= lo_heavy + 0.3:
                return (lo_heavy, hi_heavy)
        if on_ice_end:
            return (0.8, 3.4)
        return (0.8, 6.8)

    if family in ("relocate", "relocate_return"):
        src = rng.choice(obj_pool)
        if family == "relocate_return":
            # Avoid trapping the robot behind the dropped box on a cut-vertex between src and robot_wp,
            # and avoid placing the box directly on top of the robot's return waypoint `robot_wp`.
            safe_dests = [
                d
                for d in dest_pool
                if d not in (src, robot_wp)
                and dist[src].get(d, -1) >= 3
                and (len(adj[d]) <= 1 or robot_wp in _bfs(adj, src, banned={d}))
            ]
            if not safe_dests:
                raise Retry
            dst = rng.choice(safe_dests)
        else:
            dst = far_dest(src, {src}, 3)
        mn_m, mx_m = box_mass_bounds(src, dst)
        boxes.append(
            _make_box(
                rng,
                "box0",
                layout.waypoint(src),
                max_size=box_size_cap(src, dst),
                max_mass=mx_m,
                min_mass=mn_m,
                max_push_force=rb.max_push_force,
            )
        )
        goal.append(GoalAtom(kind="box_at", waypoint=dst, object="box0"))
        if family == "relocate_return":
            goal.append(GoalAtom(kind="robot_at", waypoint=robot_wp))
    elif family == "multi_relocate":
        # Prefer leaf/non-bridge waypoints so placing box0 does not permanently trap box1
        leaf_or_open = [n for n in obj_pool if len(adj[n]) <= 1]
        used: set[str] = set()
        pairs: list[tuple[str, str]] = []
        for i in range(2):
            pool = [n for n in leaf_or_open if n not in used] or [n for n in obj_pool if n not in used]
            if not pool:
                raise Retry
            src = rng.choice(pool)
            used.add(src)
            safe_d = [
                d
                for d in dest_pool
                if d not in used
                and d not in {g.waypoint for g in goal}
                and dist[src].get(d, -1) >= 2
                and len(adj[d]) <= 1
            ]
            dst = rng.choice(safe_d) if safe_d else far_dest(src, used | {g.waypoint for g in goal}, 2)
            used.add(dst)
            pairs.append((src, dst))
            mn_m, mx_m = box_mass_bounds(src, dst)
            boxes.append(
                _make_box(
                    rng,
                    f"box{i}",
                    layout.waypoint(src),
                    max_size=box_size_cap(src, dst),
                    max_mass=mx_m,
                    min_mass=mn_m,
                    max_push_force=rb.max_push_force,
                )
            )
            goal.append(GoalAtom(kind="box_at", waypoint=dst, object=f"box{i}"))
        # Reject topological deadlocks where neither ordering (0->1 nor 1->0) is connected
        (s0, d0), (s1, d1) = pairs
        ok_01 = (s0 in _bfs(adj, robot_wp, banned={s1})) and (d0 in _bfs(adj, s0, banned={s1})) and (s1 in _bfs(adj, d0, banned={d0}) or any(s1 in _bfs(adj, nb, banned={d0}) for nb in adj[d0])) and (d1 in _bfs(adj, s1, banned={d0}))
        ok_10 = (s1 in _bfs(adj, robot_wp, banned={s0})) and (d1 in _bfs(adj, s1, banned={s0})) and (s0 in _bfs(adj, d1, banned={d1}) or any(s0 in _bfs(adj, nb, banned={d1}) for nb in adj[d1])) and (d0 in _bfs(adj, s0, banned={d1}))
        if not (ok_01 or ok_10):
            raise Retry
    elif family == "no_turn":
        tight = [n for n in pick("alcove") if n in nt]
        if not tight:
            raise Retry
        alc = rng.choice(tight)
        others = [n for n in obj_pool if kind[n] != "alcove" and dist[alc].get(n, -1) >= 2]
        if not others:
            raise Retry
        other = rng.choice(others)
        src, dst = (alc, other) if rng.random() < 0.5 else (other, alc)     # fetch out of / deposit into
        mn_m, mx_m = box_mass_bounds(src, dst)
        boxes.append(
            _make_box(
                rng,
                "box0",
                layout.waypoint(src),
                max_size=box_size_cap(src, dst),
                max_mass=mx_m,
                min_mass=mn_m,
                max_push_force=rb.max_push_force,
            )
        )
        goal.append(GoalAtom(kind="box_at", waypoint=dst, object="box0"))
    elif family == "blocked_door":
        open_doors = [d for d in layout.doorways if not d.has_door]
        if not open_doors:
            raise Retry
        door = rng.choice(open_doors)
        a_c, b_c = f"{door.room_a}_c", f"{door.room_b}_c"
        robot_wp, goal_wp = (a_c, b_c) if rng.random() < 0.5 else (b_c, a_c)
        if robot_wp in nt:
            raise Retry
        door_wp = layout.waypoint(f"{door.name}_m")
        park_wps = [w.name for w in layout.waypoints if w.kind in ("spot", "zone") and w.name != goal_wp]
        push_park_ok = any(p in _bfs(non_carpet_adj, door_wp.name, banned=carpet_wps) for p in park_wps)
        max_m_blk = 3.4 if (not push_park_ok or f"{door.name}_a" in carpet_wps or f"{door.name}_b" in carpet_wps) else 6.8
        box = _make_box(
            rng,
            "box0",
            door_wp,
            across=round(max(0.42, door.width - 0.18), 2),
            door_axis=door.axis,
            along=round(rng.uniform(0.30, 0.42), 2),
            max_mass=max_m_blk,
            max_push_force=rb.max_push_force,
        )
        box.blocking = door.name
        boxes.append(box)
        goal.append(GoalAtom(kind="robot_at", waypoint=goal_wp))
    elif family == "blocked_relocate":
        # Combined navigation + manipulation: clear a doorway blocker AND relocate a second box across rooms.
        open_doors = [d for d in layout.doorways if not d.has_door]
        if not open_doors:
            raise Retry
        door = rng.choice(open_doors)
        door_wp = layout.waypoint(f"{door.name}_m")
        start_side = door.room_a if rng.random() < 0.5 else door.room_b
        other_side = door.room_b if start_side == door.room_a else door.room_a
        cand_starts = [
            w.name
            for w in layout.waypoints
            if w.room == start_side and w.kind in ("room-center", "spot", "zone") and w.name not in nt
        ]
        if not cand_starts:
            raise Retry
        robot_wp = rng.choice(cand_starts)
        reach_pre = _bfs(adj, robot_wp, banned={door_wp.name})
        leaf_park = [
            w.name
            for w in layout.waypoints
            if w.kind in ("spot", "zone") and w.name in reach_pre and len(adj[w.name]) <= 1 and w.name != robot_wp
        ]
        if not leaf_park:
            raise Retry
        # Place goal box on the far side or require crossing the blocked doorway to reach destination
        far_srcs = [
            n
            for n in obj_pool
            if n not in leaf_park and n != robot_wp and n != door_wp.name and n not in reach_pre
        ]
        near_srcs = [
            n
            for n in obj_pool
            if n not in leaf_park and n != robot_wp and n != door_wp.name and n in reach_pre and len(adj[n]) <= 1
        ]
        if far_srcs:
            src = rng.choice(far_srcs)
            dst_cands = [
                d
                for d in dest_pool
                if d not in (src, robot_wp, door_wp.name, *leaf_park)
                and dist[src].get(d, -1) >= 3
                and len(adj[d]) <= 1
            ] or [
                d for d in dest_pool if d not in (src, robot_wp, door_wp.name, *leaf_park) and dist[src].get(d, -1) >= 2
            ]
        elif near_srcs:
            src = rng.choice(near_srcs)
            dst_cands = [
                d
                for d in dest_pool
                if d not in (src, robot_wp, door_wp.name, *leaf_park)
                and d not in reach_pre
                and dist[src].get(d, -1) >= 3
            ]
        else:
            raise Retry
        if not dst_cands:
            raise Retry
        dst = rng.choice(dst_cands)

        push_park_ok = any(p in _bfs(non_carpet_adj, door_wp.name, banned=carpet_wps) for p in leaf_park)
        blk_carpet_blocked = not push_park_ok or f"{door.name}_a" in carpet_wps or f"{door.name}_b" in carpet_wps
        # Doorway blockers must be graspable under Config B because pushing cannot approach from behind the blocked doorway
        max_m_blk = 3.4 if (blk_carpet_blocked or rb.max_grasp_mass <= 3.6) else 6.8
        blocker = _make_box(
            rng,
            "box0",
            door_wp,
            across=round(max(0.42, door.width - 0.18), 2),
            door_axis=door.axis,
            along=round(rng.uniform(0.30, 0.42), 2),
            min_mass=0.8,
            max_mass=max_m_blk,
            max_push_force=rb.max_push_force,
        )
        blocker.blocking = door.name
        boxes.append(blocker)

        mn_m, mx_m = box_mass_bounds(src, dst)
        goal_box = _make_box(
            rng,
            "box1",
            layout.waypoint(src),
            max_size=box_size_cap(src, dst),
            max_mass=mx_m,
            min_mass=mn_m,
            max_push_force=rb.max_push_force,
        )
        boxes.append(goal_box)
        goal.append(GoalAtom(kind="box_at", waypoint=dst, object="box1"))
        if rng.random() < 0.5 and (len(adj[dst]) <= 1 or robot_wp in _bfs(adj, src, banned={dst})):
            goal.append(GoalAtom(kind="robot_at", waypoint=robot_wp))
    else:
        raise ValueError(family)

    reach = _reach_with_doors(robot_wp)
    box_wps = [
        min(layout.waypoints, key=lambda w: math.hypot(w.x - b.pose.x, w.y - b.pose.y)).name
        for b in boxes
    ]
    for wp in box_wps:
        if wp not in reach:
            raise Retry
    if any(g.waypoint not in reach for g in goal):
        raise Retry
    # For non-blocker tasks, ensure initial boxes don't sit on a corridor blocking a locked door's button
    if family not in ("blocked_door", "blocked_relocate") and any(d.has_door for d in layout.doorways):
        box_wp_set = set(box_wps)
        locked_mids = {f"{d.name}_m" for d in layout.doorways if d.has_door}
        r_nb = _bfs(adj, robot_wp, banned=locked_mids | box_wp_set)
        changed = True
        while changed and locked_mids:
            changed = False
            for d in layout.doorways:
                mid = f"{d.name}_m"
                if d.has_door and mid in locked_mids and d.button_wp in r_nb:
                    locked_mids.remove(mid)
                    changed = True
            if changed:
                r_nb = _bfs(adj, robot_wp, banned=locked_mids | box_wp_set)
        for d in layout.doorways:
            if d.has_door and d.button_wp and f"{d.name}_m" in locked_mids:
                # If this door wasn't unlocked without crossing a box, check if all boxes+goals are already reachable without it
                if any(wp not in r_nb for wp in box_wp_set) or any(g.waypoint not in r_nb for g in goal):
                    raise Retry
    layout.state = SceneState(
        robot=Pose(
            x=layout.waypoint(robot_wp).x,
            y=layout.waypoint(robot_wp).y,
            theta=float(HEADING_ANGLE[heading]),
        ),
        boxes=boxes,
    )
    layout.goal = Goal(atoms=goal)
    layout.n_boxes, layout.n_blockers = len(boxes), sum(1 for b in boxes if b.blocking)


def generate_layout(
    idx: int,
    seed: int,
    family: str,
    cfg: GenConfig | None = None,
    *,
    split: str = "custom",
) -> Layout:
    cfg = cfg or GenConfig()
    for attempt in range(80):
        rng = random.Random(f"{seed}-{idx}-{attempt}")        # str seeds are deterministic
        try:
            layout = _build_geometry(rng, cfg, seed, idx, family, split=split)
            layout.edges, layout.no_turn, layout.no_turn_arm = derive_graph(layout)
            _assign_task(rng, layout, family)
            return layout
        except Retry:
            continue
    raise RuntimeError(f"no valid layout for family={family} idx={idx} seed={seed}")


def split_config(split: str, robot: RobotSpec | None = None) -> tuple[GenConfig, list[str], int]:
    """Return `(GenConfig, families, base_seed)` for train, test_id, or test_ood.

    - train / test_id: 2-3 rooms, single-object & blocked-door families
    - test_ood: 4-5 rooms (including 3x2 grids) + held-out `multi_relocate` family
    """
    rb = robot or RobotSpec()
    if split in ("train", "test_id"):
        return (
            GenConfig(min_rooms=2, max_rooms=3, narrow_door_p=0.35, max_hops=1, robot=rb),
            list(ID_FAMILIES),
            SPLIT_SEED[split],
        )
    if split == "test_ood":
        return (
            GenConfig(min_rooms=4, max_rooms=5, narrow_door_p=0.40, n_floor_regions=(1, 3), max_hops=1, robot=rb),
            list(OOD_FAMILIES),
            SPLIT_SEED[split],
        )
    if split == "test_hard":
        return (
            GenConfig(
                min_rooms=4,
                max_rooms=6,
                narrow_door_p=0.50,
                door_p=0.68,
                n_floor_regions=(1, 3),
                n_alcoves=(2, 3),
                max_hops=1,
                robot=rb,
            ),
            list(HARD_FAMILIES),
            SPLIT_SEED[split],
        )
    raise ValueError(f"unknown split {split!r}")


def load_split(
    split: str,
    n: int,
    *,
    robot: RobotSpec | None = None,
    families: list[str] | None = None,
    seed: int | None = None,
) -> list[Layout]:
    cfg, default_fams, base_seed = split_config(split, robot=robot)
    use_seed = base_seed if seed is None else seed
    fams = families or default_fams
    layouts: list[Layout] = []
    for i in range(n):
        fam = fams[i % len(fams)]
        layouts.append(generate_layout(i, use_seed, fam, cfg, split=split))
    return layouts
