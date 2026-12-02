"""2D occupancy grid and compass heading helpers for layout geometry derivation."""
from __future__ import annotations

import math

import numpy as np

HEADING_VEC: dict[str, tuple[int, int]] = {
    "east": (1, 0),
    "north": (0, 1),
    "west": (-1, 0),
    "south": (0, -1),
}

HEADING_ANGLE: dict[str, float] = {
    "east": 0.0,
    "north": math.pi / 2.0,
    "west": math.pi,
    "south": -math.pi / 2.0,
}

OPPOSITE: dict[str, str] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}


def angle_to_heading(theta: float) -> str:
    """Snap a yaw angle (radians) to the nearest compass heading."""
    best = "east"
    best_err = float("inf")
    for name, ang in HEADING_ANGLE.items():
        err = abs(math.atan2(math.sin(theta - ang), math.cos(theta - ang)))
        if err < best_err:
            best_err = err
            best = name
    return best


class OccupancyGrid:
    """Rasterized free-space grid: True = solid/occupied, False = carved free space."""

    def __init__(self, x_max: float, y_max: float, res: float = 0.05):
        self.x_max = float(x_max)
        self.y_max = float(y_max)
        self.res = float(res)
        self.nx = max(1, int(math.ceil(self.x_max / self.res)))
        self.ny = max(1, int(math.ceil(self.y_max / self.res)))
        self.occ = np.ones((self.nx, self.ny), dtype=bool)

    def _ix(self, x: float) -> int:
        return int(math.floor(x / self.res))

    def _iy(self, y: float) -> int:
        return int(math.floor(y / self.res))

    def carve(self, x: float, y: float, w: float, h: float) -> None:
        """Mark axis-aligned rectangle [x, x+w] x [y, y+h] as free space."""
        ix0 = max(0, int(math.floor((x + 1e-9) / self.res)))
        ix1 = min(self.nx, int(math.ceil((x + w - 1e-9) / self.res)))
        iy0 = max(0, int(math.floor((y + 1e-9) / self.res)))
        iy1 = min(self.ny, int(math.ceil((y + h - 1e-9) / self.res)))
        if ix1 > ix0 and iy1 > iy0:
            self.occ[ix0:ix1, iy0:iy1] = False

    def is_free(self, x: float, y: float) -> bool:
        ix = self._ix(x)
        iy = self._iy(y)
        if ix < 0 or ix >= self.nx or iy < 0 or iy >= self.ny:
            return False
        return not bool(self.occ[ix, iy])

    def footprint_collides(
        self,
        cx: float,
        cy: float,
        theta: float,
        length: float,
        width: float,
        margin: float = 0.0,
        arm_extra: float = 0.0,
    ) -> bool:
        """Check whether the oriented robot rectangle (optionally with extended arm) hits solid space.

        In the robot frame, the chassis spans x in [-length/2, +length/2], y in [-width/2, +width/2].
        When `arm_extra > 0`, the arm extends forward to +length/2 + arm_extra.
        """
        x_lo = -0.5 * length - margin
        x_hi = 0.5 * length + arm_extra + margin
        y_lo = -0.5 * width - margin
        y_hi = 0.5 * width + margin

        step = max(self.res * 0.6, 0.025)
        n_l = max(2, int(math.ceil((x_hi - x_lo) / step)) + 1)
        n_w = max(2, int(math.ceil((y_hi - y_lo) / step)) + 1)
        xs = np.linspace(x_lo, x_hi, n_l)
        ys = np.linspace(y_lo, y_hi, n_w)
        lx, ly = np.meshgrid(xs, ys, indexing="ij")
        c, s = math.cos(theta), math.sin(theta)
        wx = cx + c * lx - s * ly
        wy = cy + s * lx + c * ly

        ix = np.floor(wx / self.res).astype(int)
        iy = np.floor(wy / self.res).astype(int)
        oob = (ix < 0) | (ix >= self.nx) | (iy < 0) | (iy >= self.ny)
        if np.any(oob):
            return True
        return bool(np.any(self.occ[ix, iy]))

    def sweep_collides(
        self,
        p: tuple[float, float],
        q: tuple[float, float],
        theta: float,
        length: float,
        width: float,
        margin: float = 0.0,
        arm_extra: float = 0.0,
    ) -> bool:
        """Sweep the oriented robot footprint linearly from `p` to `q`."""
        dist = math.hypot(q[0] - p[0], q[1] - p[1])
        steps = max(2, int(math.ceil(dist / max(self.res * 0.75, 0.03))) + 1)
        for k in range(steps):
            u = k / (steps - 1)
            x = p[0] + u * (q[0] - p[0])
            y = p[1] + u * (q[1] - p[1])
            if self.footprint_collides(x, y, theta, length, width, margin, arm_extra):
                return True
        return False

    def min_width_along(
        self,
        p: tuple[float, float],
        q: tuple[float, float],
        heading: str,
    ) -> float:
        """Narrowest free span perpendicular to `heading` along segment `p -> q`."""
        dx, dy = HEADING_VEC[heading]
        # Perpendicular unit vector
        px, py = -dy, dx
        dist = math.hypot(q[0] - p[0], q[1] - p[1])
        steps = max(2, int(math.ceil(dist / max(self.res * 0.75, 0.03))) + 1)
        ray_step = self.res * 0.5
        max_ray = max(self.x_max, self.y_max)
        min_span = float("inf")
        for k in range(steps):
            u = k / (steps - 1)
            x0 = p[0] + u * (q[0] - p[0])
            y0 = p[1] + u * (q[1] - p[1])
            if not self.is_free(x0, y0):
                return 0.0
            span = 0.0
            for sgn in (1.0, -1.0):
                d = ray_step
                while d <= max_ray:
                    if not self.is_free(x0 + sgn * d * px, y0 + sgn * d * py):
                        break
                    d += ray_step
                span += max(0.0, d - 0.5 * ray_step)
            if span < min_span:
                min_span = span
        return float(min_span if math.isfinite(min_span) else 0.0)

    def can_turn(
        self,
        cx: float,
        cy: float,
        length: float,
        width: float,
        margin: float = 0.0,
        arm_extra: float = 0.0,
        n_angles: int = 36,
    ) -> bool:
        """True iff the robot can rotate 360 degrees in place around `(cx, cy)` without wall collision."""
        for k in range(n_angles):
            theta = (2.0 * math.pi * k) / n_angles
            if self.footprint_collides(cx, cy, theta, length, width, margin, arm_extra):
                return False
        return True
