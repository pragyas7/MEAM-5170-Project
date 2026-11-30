"""Turn a collision-free polyline into a dynamically feasible unicycle trajectory.

With min_turn_radius == 0 the unicycle stops and spins, then drives straight.
With a positive minimum turning radius, corners are replaced by circular fillets
of that radius. If a corner does not have room for the fillet, the path is
dynamically infeasible.

An optional IPOPT polish (CasADi) shortens the same trajectory. The analytic
timing is already a feasible solution, so a polish failure does not make a
feasible plan infeasible.
"""

from __future__ import annotations

import math

import numpy as np

from env.geometry import wrap_angle
from opt.dynamics import trajectory_cost


def time_parameterize(
    points: list[tuple[float, float]],
    start_theta: float,
    *,
    v_max: float,
    w_max: float,
    min_turn_radius: float,
    final_theta: float | None = None,
    v_min: float = 0.0,
    sample_dt: float = 0.08,
) -> dict | None:
    """Return a trajectory dict, or None if the bounds cannot track the path."""
    if not points:
        return None
    if len(points) == 1 or _path_length(points) < 1e-3:
        return _wait(points[0][0], points[0][1], start_theta)
    if v_max <= 1e-6:
        return None
    # A zero yaw rate can still track a straight line that is already aligned.
    if w_max <= 1e-8 and not _is_aligned_straight(points, start_theta, final_theta):
        return None
    cruise = max(min(0.15, v_max), min(0.8 * v_max, v_max))
    if min_turn_radius > 1e-4:
        expanded = _plan_filleted_pieces(points, start_theta, final_theta, min_turn_radius)
        if expanded is None:
            return None
        return _sample_filleted(
            expanded,
            start_theta,
            v_max=v_max,
            w_max=w_max,
            cruise=cruise,
            final_theta=final_theta,
            sample_dt=sample_dt,
            min_turn_radius=min_turn_radius,
        )
    return _sample_spin_drive(
        points,
        start_theta,
        v_max=v_max,
        w_max=w_max,
        cruise=cruise,
        v_min=v_min,
        final_theta=final_theta,
        sample_dt=sample_dt,
    )


def _path_length(points: list[tuple[float, float]]) -> float:
    return sum(
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])
    )


def _wait(x: float, y: float, theta: float) -> dict:
    return _pack([(0.0, x, y, theta, 0.0, 0.0), (0.05, x, y, theta, 0.0, 0.0)], "analytic")


def _pack(samples: list[tuple[float, float, float, float, float, float]], solver: str) -> dict:
    """samples are (t, x, y, theta, v, omega) with v, omega applied until the next sample."""
    t, x, y, th, v, w = zip(*samples)
    traj = {
        "t": [float(v_) for v_ in t],
        "x": [float(v_) for v_ in x],
        "y": [float(v_) for v_ in y],
        "theta": [float(v_) for v_ in th],
        "v": [float(v_) for v_ in v],
        "omega": [float(v_) for v_ in w],
        "solver": solver,
    }
    traj["cost"] = trajectory_cost(traj["t"], traj["v"], traj["omega"])
    return traj


def _sample_spin_drive(
    points,
    start_theta,
    *,
    v_max,
    w_max,
    cruise,
    v_min,
    final_theta,
    sample_dt,
) -> dict | None:
    theta = start_theta
    # Primitives: ("spin", x, y, dtheta) or ("drive", x0, y0, x1, y1, heading).
    prims: list[tuple] = []
    cursor = points[0]
    heading = start_theta
    for nxt in points[1:]:
        dx = nxt[0] - cursor[0]
        dy = nxt[1] - cursor[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            cursor = nxt
            continue
        heading = math.atan2(dy, dx)
        dth = wrap_angle(heading - theta)
        if abs(dth) > 1e-3:
            if w_max <= 1e-8:
                return None
            prims.append(("spin", cursor[0], cursor[1], dth))
            theta = heading
        prims.append(("drive", cursor[0], cursor[1], nxt[0], nxt[1], heading))
        cursor = nxt
        theta = heading
    if final_theta is not None:
        dth = wrap_angle(final_theta - theta)
        if abs(dth) > 1e-3:
            if w_max <= 1e-8:
                return None
            prims.append(("spin", cursor[0], cursor[1], dth))
            theta = final_theta
    samples = [(0.0, points[0][0], points[0][1], start_theta, 0.0, 0.0)]
    t = 0.0
    th = start_theta
    x, y = points[0]
    for prim in prims:
        if prim[0] == "spin":
            _, sx, sy, dth = prim
            duration = abs(dth) / w_max
            omega = 0.0 if duration < 1e-9 else dth / duration
            n = max(1, int(math.ceil(duration / sample_dt)))
            for i in range(1, n + 1):
                tau = duration * i / n
                samples.append((t + tau, sx, sy, th + omega * tau, 0.0, omega))
            # The control stored on a sample is the control that *produced* it,
            # except the first sample. Rebuild controls after the loop.
            t += duration
            th = th + dth
            x, y = sx, sy
        else:
            _, x0, y0, x1, y1, face = prim
            dist = math.hypot(x1 - x0, y1 - y0)
            speed = min(v_max, max(cruise, v_min))
            duration = dist / speed
            n = max(1, int(math.ceil(duration / sample_dt)))
            for i in range(1, n + 1):
                u = i / n
                samples.append(
                    (
                        t + duration * u,
                        x0 + u * (x1 - x0),
                        y0 + u * (y1 - y0),
                        face,
                        speed,
                        0.0,
                    )
                )
            t += duration
            th = face
            x, y = x1, y1
    return _with_interval_controls(samples, v_min=v_min, v_max=v_max, w_max=w_max)


def _with_interval_controls(samples, *, v_min, v_max, w_max) -> dict | None:
    """Recompute (v, omega) so each Euler step matches the next sample."""
    packed = _controls_from_states(samples, v_min=v_min, v_max=v_max, w_max=w_max)
    for k in range(len(packed) - 1):
        t0, x0, y0, th0, v, omega = packed[k]
        t1, x1, y1, _, _, _ = packed[k + 1]
        dt = t1 - t0
        if dt <= 1e-9:
            return None
        c, s = math.cos(th0), math.sin(th0)
        lateral = abs(-(x1 - x0) * s + (y1 - y0) * c) / dt
        if lateral > 2e-2:
            return None
        if v < v_min - 1e-2 or v > v_max + 1e-2 or abs(omega) > w_max + 1e-2:
            return None
    return _pack(packed, "analytic")


def _is_aligned_straight(points, start_theta, final_theta, tol: float = 0.2) -> bool:
    if _path_length(points) < 1e-3:
        return True
    for a, b in zip(points, points[1:]):
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-4:
            continue
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        if abs(wrap_angle(heading - start_theta)) > tol:
            return False
        start_theta = heading
    if final_theta is not None and abs(wrap_angle(final_theta - start_theta)) > tol:
        return False
    return True


def _controls_from_states(samples, *, v_min, v_max, w_max) -> list[tuple]:
    out = []
    thetas = []
    th = samples[0][3]
    thetas.append(th)
    for k in range(len(samples) - 1):
        th = th + wrap_angle(samples[k + 1][3] - samples[k][3])
        thetas.append(th)
    for k in range(len(samples) - 1):
        t0, x0, y0 = samples[k][0], samples[k][1], samples[k][2]
        t1, x1, y1 = samples[k + 1][0], samples[k + 1][1], samples[k + 1][2]
        dt = max(1e-6, t1 - t0)
        th0 = thetas[k]
        c, s = math.cos(th0), math.sin(th0)
        v = ((x1 - x0) * c + (y1 - y0) * s) / dt
        omega = (thetas[k + 1] - thetas[k]) / dt
        v = min(max(v, v_min), v_max)
        omega = min(max(omega, -w_max), w_max)
        out.append((t0, x0, y0, th0, v, omega))
    last = samples[-1]
    out.append((last[0], last[1], last[2], thetas[-1], 0.0, 0.0))
    return out


def _plan_filleted_pieces(
    points: list[tuple[float, float]],
    start_theta: float,
    final_theta: float | None,
    radius: float,
) -> list[tuple] | None:
    """Build C1 line/arc pieces honoring `start_theta`, optional `final_theta`, and `radius`."""
    pts = [np.asarray(p, dtype=float) for p in points]
    cleaned = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - cleaned[-1])) > 1e-3:
            cleaned.append(p)
    pts = cleaned
    if len(pts) < 2:
        return [("line", pts[0], pts[0])]
    # Grid A* prepends/appends the continuous start/goal right next to their
    # grid cell centers (<= 0.07 m away), which creates microscopic stubs that
    # cannot host a turning arc. Drop tiny endpoint stubs before filleting.
    stub = max(0.12, 1.05 * radius)
    while len(pts) > 2 and float(np.linalg.norm(pts[1] - pts[0])) < stub:
        pts.pop(1)
    while len(pts) > 2 and float(np.linalg.norm(pts[-1] - pts[-2])) < stub:
        pts.pop(-2)
    if len(pts) == 2 and final_theta is not None:
        return _dubins_csc(pts[0], start_theta, pts[1], final_theta, radius)

    pieces: list[tuple] = []
    # Align start_theta onto the first segment with a circular arc when needed.
    first_heading = math.atan2(float(pts[1][1] - pts[0][1]), float(pts[1][0] - pts[0][0]))
    if abs(wrap_angle(first_heading - start_theta)) > 0.12:
        entry = _entry_arc_to_point(pts[0], start_theta, pts[1], radius)
        while entry is None and len(pts) > 2:
            pts.pop(1)
            entry = _entry_arc_to_point(pts[0], start_theta, pts[1], radius)
        if entry is None:
            return None
        entry_arc, tangent_pt = entry
        if entry_arc is not None:
            pieces.append(entry_arc)
        pts = [tangent_pt, *pts[1:]]

    if final_theta is None:
        body = _fillet([tuple(p) for p in pts], radius)
        if body is None:
            return None
        pieces.extend(body)
        return pieces

    # Multi-segment path with a constrained arrival heading: fillet up to the
    # penultimate waypoint, then connect the final leg with Dubins CSC.
    if len(pts) == 2:
        arr_th = math.atan2(float(pts[1][1] - pts[0][1]), float(pts[1][0] - pts[0][0]))
        if abs(wrap_angle(final_theta - arr_th)) <= 0.15:
            pieces.append(("line", pts[0], pts[1]))
            return pieces
        end_pieces = _dubins_csc(pts[0], arr_th, pts[1], final_theta, radius)
        if end_pieces is None:
            return None
        pieces.extend(end_pieces)
        return pieces

    prefix = _fillet([tuple(p) for p in pts[:-1]], radius)
    if prefix is None:
        return None
    pieces.extend(prefix)
    last_pt, arr_th = _pieces_end(pieces, start_theta)
    end_pieces = _dubins_csc(last_pt, arr_th, pts[-1], final_theta, radius)
    if end_pieces is None:
        return None
    pieces.extend(end_pieces)
    return pieces


def _arc_sweep(a0: float, a1: float, side: float) -> float:
    if side > 0:
        sweep = (a1 - a0) % (2.0 * math.pi)
        return 0.0 if sweep < 1e-6 or abs(sweep - 2.0 * math.pi) < 1e-6 else sweep
    sweep = (a0 - a1) % (2.0 * math.pi)
    return 0.0 if sweep < 1e-6 or abs(sweep - 2.0 * math.pi) < 1e-6 else -sweep


def _entry_arc_to_point(
    p0: np.ndarray,
    th0: float,
    target: np.ndarray,
    radius: float,
) -> tuple[tuple | None, np.ndarray] | None:
    """Turn from `(p0, th0)` on a circle of `radius` until tangent to `target`."""
    best = None
    for side in (1.0, -1.0):
        center = np.array([p0[0] - side * radius * math.sin(th0), p0[1] + side * radius * math.cos(th0)])
        v = target - center
        dist = float(np.linalg.norm(v))
        if dist < radius + 1e-4:
            continue
        phi = math.atan2(float(v[1]), float(v[0]))
        psi = phi + side * math.asin(min(1.0, radius / dist))
        a0 = th0 - side * (math.pi / 2.0)
        a1 = psi - side * (math.pi / 2.0)
        sweep = _arc_sweep(a0, a1, side)
        tangent_pt = center + radius * np.array([math.cos(a1), math.sin(a1)])
        line_len = math.sqrt(max(0.0, dist * dist - radius * radius))
        total = abs(sweep) * radius + line_len
        arc = None if abs(sweep) < 1e-5 else ("arc", center, radius, a0, sweep, side)
        if best is None or total < best[0]:
            best = (total, arc, tangent_pt)
    if best is None:
        return None
    return best[1], best[2]


def _dubins_csc(
    p0: np.ndarray,
    th0: float,
    p1: np.ndarray,
    th1: float,
    radius: float,
) -> list[tuple] | None:
    """Shortest Dubins CSC (LSL, RSR, LSR, RSL) path of turning radius `radius`."""
    best: tuple[float, list[tuple]] | None = None
    for s0 in (1.0, -1.0):
        c0 = np.array([p0[0] - s0 * radius * math.sin(th0), p0[1] + s0 * radius * math.cos(th0)])
        a0s = th0 - s0 * (math.pi / 2.0)
        for s1 in (1.0, -1.0):
            c1 = np.array([p1[0] - s1 * radius * math.sin(th1), p1[1] + s1 * radius * math.cos(th1)])
            a1e = th1 - s1 * (math.pi / 2.0)
            v = c1 - c0
            dist = float(np.linalg.norm(v))
            phi = math.atan2(float(v[1]), float(v[0]))
            if s0 == s1:
                psi = phi
                line_len = dist
            else:
                if dist < 2.0 * radius - 1e-6:
                    continue
                ratio = min(1.0, (2.0 * radius) / max(dist, 1e-9))
                psi = phi + s0 * math.asin(ratio)
                line_len = math.sqrt(max(0.0, dist * dist - 4.0 * radius * radius))
            a0e = psi - s0 * (math.pi / 2.0)
            a1s = psi - s1 * (math.pi / 2.0)
            sw0 = _arc_sweep(a0s, a0e, s0)
            sw1 = _arc_sweep(a1s, a1e, s1)
            t0 = c0 + radius * np.array([math.cos(a0e), math.sin(a0e)])
            t1 = c1 + radius * np.array([math.cos(a1s), math.sin(a1s)])
            total = (abs(sw0) + abs(sw1)) * radius + line_len
            pieces: list[tuple] = []
            if abs(sw0) > 1e-5:
                pieces.append(("arc", c0, radius, a0s, sw0, s0))
            if line_len > 1e-4:
                pieces.append(("line", t0, t1))
            if abs(sw1) > 1e-5:
                pieces.append(("arc", c1, radius, a1s, sw1, s1))
            if not pieces:
                pieces.append(("line", p0, p1))
            if best is None or total < best[0]:
                best = (total, pieces)
    return None if best is None else best[1]


def _pieces_end(pieces: list[tuple], fallback_th: float) -> tuple[np.ndarray, float]:
    last = pieces[-1]
    if last[0] == "line":
        _, a, b = last
        th = math.atan2(float(b[1] - a[1]), float(b[0] - a[0])) if float(np.linalg.norm(b - a)) > 1e-6 else fallback_th
        return b, th
    _, center, radius, a0, sweep, side = last
    a1 = a0 + sweep
    pt = center + radius * np.array([math.cos(a1), math.sin(a1)])
    th = wrap_angle(a1 + side * (math.pi / 2.0))
    return pt, th


def _fillet(points: list[tuple[float, float]], radius: float) -> list[tuple] | None:
    """Replace corners with arcs.

    Returns a list of ("line", p0, p1) and ("arc", center, radius, a0, sweep) pieces,
    or None if some corner cannot host the requested radius.
    """
    pts = [np.asarray(p, dtype=float) for p in points]
    cleaned = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - cleaned[-1]) > 1e-3:
            cleaned.append(p)
    pts = cleaned
    if len(pts) < 2:
        return [("line", pts[0], pts[0])]
    if len(pts) == 2:
        return [("line", pts[0], pts[1])]
    pieces: list[tuple] = []
    cursor = pts[0]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        d1 = b - a
        d2 = c - b
        l1 = float(np.linalg.norm(d1))
        l2 = float(np.linalg.norm(d2))
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        u1 = d1 / l1
        u2 = d2 / l2
        cross = float(u1[0] * u2[1] - u1[1] * u2[0])
        dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
        delta = math.atan2(abs(cross), dot)  # magnitude of the turn
        if delta < 1e-3:
            continue
        tdist = radius * math.tan(delta / 2.0)
        # Leave a little of the incoming segment so successive fillets do not overlap.
        avail_in = float(np.linalg.norm(b - cursor))
        if tdist > avail_in - 1e-3 or tdist > l2 - 1e-3:
            return None
        t1 = b - u1 * tdist
        t2 = b + u2 * tdist
        side = 1.0 if cross > 0 else -1.0
        normal = np.array([-u1[1], u1[0]]) * side
        center = t1 + normal * radius
        a0 = math.atan2(t1[1] - center[1], t1[0] - center[0])
        a1 = math.atan2(t2[1] - center[1], t2[0] - center[0])
        sweep = wrap_angle(a1 - a0)
        if side > 0 and sweep < 0:
            sweep += 2 * math.pi
        if side < 0 and sweep > 0:
            sweep -= 2 * math.pi
        if float(np.linalg.norm(t1 - cursor)) > 1e-3:
            pieces.append(("line", cursor, t1))
        pieces.append(("arc", center, radius, a0, sweep, side))
        cursor = t2
    if float(np.linalg.norm(pts[-1] - cursor)) > 1e-3:
        pieces.append(("line", cursor, pts[-1]))
    return pieces


def _sample_filleted(
    pieces,
    start_theta,
    *,
    v_max,
    w_max,
    cruise,
    final_theta,
    sample_dt,
    min_turn_radius,
) -> dict | None:
    line_speed = min(v_max, cruise)
    arc_speed = min(line_speed, w_max * min_turn_radius) if min_turn_radius > 1e-6 else line_speed
    if line_speed <= 1e-4 or arc_speed <= 1e-4:
        return None
    samples = []
    t = 0.0
    th = start_theta
    # Start point.
    p0 = _piece_start(pieces[0])
    samples.append((0.0, float(p0[0]), float(p0[1]), th, 0.0, 0.0))
    for piece in pieces:
        if piece[0] == "line":
            _, a, b = piece
            dist = float(np.linalg.norm(b - a))
            if dist < 1e-4:
                continue
            heading = math.atan2(float(b[1] - a[1]), float(b[0] - a[0]))
            dth = wrap_angle(heading - th)
            # A fillet should already align headings. A small residual is a spin,
            # which a positive turning radius forbids.
            if abs(dth) > 0.15:
                return None
            duration = dist / line_speed
            n = max(1, int(math.ceil(duration / sample_dt)))
            for i in range(1, n + 1):
                u = i / n
                samples.append(
                    (
                        t + duration * u,
                        float(a[0] + u * (b[0] - a[0])),
                        float(a[1] + u * (b[1] - a[1])),
                        heading,
                        line_speed,
                        0.0,
                    )
                )
            t += duration
            th = heading
        else:
            _, center, radius, a0, sweep, side = piece
            arc_len = abs(sweep) * radius
            duration = arc_len / arc_speed
            omega = (sweep / duration) if duration > 1e-8 else 0.0
            if abs(omega) > w_max + 1e-3:
                return None
            n = max(2, int(math.ceil(duration / sample_dt)))
            for i in range(1, n + 1):
                u = i / n
                ang = a0 + sweep * u
                # Tangent heading is the radius angle plus/minus pi/2.
                heading = ang + side * (math.pi / 2)
                samples.append(
                    (
                        t + duration * u,
                        float(center[0] + radius * math.cos(ang)),
                        float(center[1] + radius * math.sin(ang)),
                        heading,
                        arc_speed,
                        omega,
                    )
                )
            t += duration
            th = samples[-1][3]
    if final_theta is not None and abs(wrap_angle(final_theta - th)) > 0.2:
        # Cannot spin in place under a turning-radius constraint.
        return None
    return _pack(_controls_from_states(samples, v_min=0.0, v_max=v_max, w_max=w_max), "analytic")


def _piece_start(piece):
    if piece[0] == "line":
        return piece[1]
    _, center, radius, a0, sweep, side = piece
    return center + radius * np.array([math.cos(a0), math.sin(a0)])


def polish_unicycle(
    traj: dict,
    *,
    v_min: float,
    v_max: float,
    w_max: float,
    min_turn_radius: float,
    corridor: float,
    timeout_s: float,
    horizon_n: int,
) -> dict | None:
    """Shorten `traj` with direct collocation. None if CasADi/IPOPT cannot."""
    try:
        import casadi as ca
    except Exception:
        return None
    ref = _resample_traj(traj, horizon_n)
    if ref is None:
        return None
    n = ref.shape[0]
    opti = ca.Opti()
    x = opti.variable(n)
    y = opti.variable(n)
    th = opti.variable(n)
    v = opti.variable(n - 1)
    w = opti.variable(n - 1)
    dt = opti.variable()
    opti.subject_to(opti.bounded(0.02, dt, 1.5))
    opti.subject_to(x[0] == ref[0, 0])
    opti.subject_to(y[0] == ref[0, 1])
    opti.subject_to(th[0] == ref[0, 2])
    for k in range(n - 1):
        opti.subject_to(x[k + 1] == x[k] + dt * v[k] * ca.cos(th[k]))
        opti.subject_to(y[k + 1] == y[k] + dt * v[k] * ca.sin(th[k]))
        opti.subject_to(th[k + 1] == th[k] + dt * w[k])
        opti.subject_to(opti.bounded(v_min, v[k], v_max))
        opti.subject_to(opti.bounded(-w_max, w[k], w_max))
        if min_turn_radius > 1e-4:
            opti.subject_to(v[k] * v[k] >= (min_turn_radius * w[k]) ** 2)
    for k in range(n):
        opti.subject_to((x[k] - ref[k, 0]) ** 2 + (y[k] - ref[k, 1]) ** 2 <= corridor**2)
    opti.minimize(dt * (n - 1) + 0.02 * dt * ca.sumsqr(ca.vertcat(v, w)))
    opti.set_initial(dt, max(0.05, float(traj["t"][-1]) / (n - 1)))
    opti.set_initial(x, ref[:, 0])
    opti.set_initial(y, ref[:, 1])
    opti.set_initial(th, ref[:, 2])
    # Finite-difference controls as the guess.
    dts = np.diff(ref[:, 3]) if ref.shape[1] > 3 else None
    v_guess = np.zeros(n - 1)
    w_guess = np.zeros(n - 1)
    for k in range(n - 1):
        dtk = float(ref[k + 1, 3] - ref[k, 3]) if dts is not None else 0.1
        dtk = max(dtk, 1e-3)
        c, s = math.cos(float(ref[k, 2])), math.sin(float(ref[k, 2]))
        v_guess[k] = ((ref[k + 1, 0] - ref[k, 0]) * c + (ref[k + 1, 1] - ref[k, 1]) * s) / dtk
        w_guess[k] = (ref[k + 1, 2] - ref[k, 2]) / dtk
    opti.set_initial(v, v_guess)
    opti.set_initial(w, w_guess)
    opti.solver(
        "ipopt",
        {"print_time": False},
        {
            "print_level": 0,
            "sb": "yes",
            "max_iter": 60,
            "max_cpu_time": float(timeout_s),
            "tol": 1e-3,
            "acceptable_tol": 5e-3,
            "acceptable_iter": 4,
        },
    )
    try:
        sol = opti.solve()
    except RuntimeError:
        return None
    xs = np.array(sol.value(x)).reshape(-1)
    ys = np.array(sol.value(y)).reshape(-1)
    ths = np.array(sol.value(th)).reshape(-1)
    vs = np.array(sol.value(v)).reshape(-1)
    ws = np.array(sol.value(w)).reshape(-1)
    dtk = float(sol.value(dt))
    samples = []
    t = 0.0
    for k in range(n - 1):
        samples.append((t, float(xs[k]), float(ys[k]), float(ths[k]), float(vs[k]), float(ws[k])))
        t += dtk
    samples.append((t, float(xs[-1]), float(ys[-1]), float(ths[-1]), 0.0, 0.0))
    return _pack(samples, "ipopt")


def _resample_traj(traj: dict, n: int) -> np.ndarray | None:
    t = np.asarray(traj["t"], dtype=float)
    if t[-1] < 1e-6 or len(t) < 2:
        return None
    grid = np.linspace(0.0, float(t[-1]), n)
    cols = []
    for key in ("x", "y", "theta"):
        cols.append(np.interp(grid, t, np.asarray(traj[key], dtype=float)))
    cols.append(grid)
    return np.stack(cols, axis=1)


def goal_reached(traj: dict, xy: tuple[float, float], tol: float, theta: float | None = None, theta_tol: float = 0.5) -> bool:
    if not traj["x"]:
        return False
    if math.hypot(traj["x"][-1] - xy[0], traj["y"][-1] - xy[1]) > tol:
        return False
    if theta is not None and abs(wrap_angle(traj["theta"][-1] - theta)) > theta_tol:
        return False
    return True
