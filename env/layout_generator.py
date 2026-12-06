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

FAMILIES = ["relocate", "relocate_return", "multi_relocate", "no_turn", "blocked_door"]
ID_FAMILIES = ["relocate", "relocate_return", "no_turn", "blocked_door"]
OOD_FAMILIES = ["multi_relocate", "no_turn", "blocked_door", "relocate_return"]
HEADINGS = ["north", "east", "south", "west"]
T = 0.15            # wall thickness
RES = 0.05          # occupancy resolution
MARGIN = 1.8        # solid margin around the rooms (alcoves are carved into it)
APPROACH = 0.55     # distance of approach / mouth waypoints from the wall
NARROW_LABEL = 0.95  # edges narrower than this get the optional `narrow` label

SPLIT_SEED = {"train": 1000, "test_id": 20000, "test_ood": 40000}


class Retry(Exception):
    pass


@dataclass
class GenConfig:
    min_rooms: int = 3
    max_rooms: int = 5
    narrow_door_p: float = 0.35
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
        alc, aw = _make_alcove(rng, k, room, side, tight=(family == "no_turn" and k == 0))
        alcoves.append(alc)
        wps += aw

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
):
    lo, hi = 0.30, max(0.32, min(0.54, max_size))
    sx, sy = round(rng.uniform(lo, hi), 2), round(rng.uniform(lo, hi), 2)
    if across is not None:                                   # wedged box: blocks doorway cleanly
        sx, sy = (along, across) if door_axis == "x" else (across, along)
    mass = round(rng.uniform(0.8, max(1.2, max_mass)), 1)
    if mass >= 3.5:
        # Heavy crates are sturdy & non-slippery so pusher-class robots (Config B) can push them
        # while lifter-class robots (Config A) must grasp them when mu*m*g > 30 N.
        max_mu = min(0.72, max(0.40, 45.0 / (mass * 9.81)))
        mu = round(rng.uniform(0.38, max_mu), 2)
        fragile = False
    else:
        mu = round(rng.uniform(0.22, 0.72), 2)
        fragile = rng.random() < 0.28
    return BoxState(
        name=name,
        pose=Pose(x=wp.x, y=wp.y, theta=0.0),
        sx=sx,
        sy=sy,
        mass=mass,
        mu=mu,
        fragile=fragile,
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
    robot_wp = rng.choice(starts)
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

    def box_mass_cap(src: str, dst: str) -> float:
        # Dead-end alcoves require pulling out (grasp), so keep mass liftable by both Config A and B.
        # Also if src is a spot very close to a wall (< 1.15 m clearance), keep mass liftable
        # because a longer-arm pusher (Config B) cannot fit behind the box against the wall.
        if kind[src] == "alcove" or kind[dst] == "alcove":
            return 3.4
        w_src = layout.waypoint(src)
        if w_src.room:
            rm = layout.room(w_src.room)
            wall_dist = min(
                w_src.x - rm.x,
                (rm.x + rm.w) - w_src.x,
                w_src.y - rm.y,
                (rm.y + rm.h) - w_src.y,
            )
            if wall_dist < 1.15:
                return 3.4
        return 6.8

    if family in ("relocate", "relocate_return"):
        src = rng.choice(obj_pool)
        if family == "relocate_return":
            # Avoid trapping the robot behind the dropped box on a cut-vertex between src and robot_wp
            safe_dests = [
                d
                for d in dest_pool
                if d != src
                and dist[src].get(d, -1) >= 3
                and (d == robot_wp or len(adj[d]) <= 1 or robot_wp in _bfs(adj, src, banned={d}))
            ]
            if not safe_dests:
                raise Retry
            dst = rng.choice(safe_dests)
        else:
            dst = far_dest(src, {src}, 3)
        boxes.append(
            _make_box(
                rng,
                "box0",
                layout.waypoint(src),
                max_size=box_size_cap(src, dst),
                max_mass=box_mass_cap(src, dst),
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
            boxes.append(
                _make_box(
                    rng,
                    f"box{i}",
                    layout.waypoint(src),
                    max_size=box_size_cap(src, dst),
                    max_mass=box_mass_cap(src, dst),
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
        boxes.append(
            _make_box(
                rng,
                "box0",
                layout.waypoint(src),
                max_size=box_size_cap(src, dst),
                max_mass=box_mass_cap(src, dst),
            )
        )
        goal.append(GoalAtom(kind="box_at", waypoint=dst, object="box0"))
    elif family == "blocked_door":
        door = rng.choice(layout.doorways)
        a_c, b_c = f"{door.room_a}_c", f"{door.room_b}_c"
        robot_wp, goal_wp = (a_c, b_c) if rng.random() < 0.5 else (b_c, a_c)
        if robot_wp in nt:
            raise Retry
        door_wp = layout.waypoint(f"{door.name}_m")
        box = _make_box(
            rng,
            "box0",
            door_wp,
            across=round(max(0.42, door.width - 0.18), 2),
            door_axis=door.axis,
            along=round(rng.uniform(0.30, 0.42), 2),
        )
        box.blocking = door.name
        boxes.append(box)
        goal.append(GoalAtom(kind="robot_at", waypoint=goal_wp))
    else:
        raise ValueError(family)

    reach = dist[robot_wp]
    for b in boxes:
        wp = min(layout.waypoints, key=lambda w: math.hypot(w.x - b.pose.x, w.y - b.pose.y)).name
        if wp not in reach:
            raise Retry
    if any(g.waypoint not in reach for g in goal):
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
            GenConfig(min_rooms=4, max_rooms=5, narrow_door_p=0.40, max_hops=1, robot=rb),
            list(OOD_FAMILIES),
            SPLIT_SEED[split],
        )
    raise ValueError(f"unknown split {split!r}")


def load_split(
    split: str,
    n: int,
    *,
    robot: RobotSpec | None = None,
    families: list[str] | None = None,
) -> list[Layout]:
    cfg, default_fams, base_seed = split_config(split, robot=robot)
    fams = families or default_fams
    layouts: list[Layout] = []
    for i in range(n):
        fam = fams[i % len(fams)]
        layouts.append(generate_layout(i, base_seed, fam, cfg, split=split))
    return layouts
