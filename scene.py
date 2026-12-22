"""
Work-cell definition: floor objects, three shelves and a collision checker.

All coordinates are in the robot base frame (origin at the foot of the robot,
z up), in metres. The objects are 6 cm cubes picked from above by a suction
cup, so the tool points straight down for every pick and place.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import robot as R

CUBE = 0.06            # cube edge length (m)
APPROACH = 0.15        # vertical approach/retreat distance above each pick and place point (m)
LINK_RADIUS = 0.03     # links are modelled as capsules of this radius for collision checks (m)


def polar(r: float, az_deg: float, z: float) -> np.ndarray:
    """Convert cylindrical coordinates (radius, azimuth in degrees, height) to Cartesian."""
    a = np.radians(az_deg)
    return np.array([r * np.cos(a), r * np.sin(a), z])


@dataclass
class Shelf:
    """A square shelf board supported by four corner posts.

    Attributes
    ----------
    name : str
        Display name.
    centre : (3,) array
        Centre of the board's top surface.
    size : float
        Board edge length.
    thickness : float
        Board thickness.
    """
    name: str
    centre: np.ndarray
    size: float = 0.30
    thickness: float = 0.02

    @property
    def height(self) -> float:
        """Height of the board's top surface above the floor."""
        return float(self.centre[2])

    def board_box(self):
        """Return the board as an axis-aligned box ``(lo, hi)``."""
        c = self.centre
        lo = np.array([c[0] - self.size / 2, c[1] - self.size / 2, c[2] - self.thickness])
        hi = np.array([c[0] + self.size / 2, c[1] + self.size / 2, c[2]])
        return lo, hi

    def post_boxes(self, w: float = 0.02):
        """Return the four corner posts, floor to board underside, as ``(lo, hi)`` boxes."""
        c, s = self.centre, self.size / 2 - w / 2
        out = []
        for dx in (-s, s):
            for dy in (-s, s):
                lo = np.array([c[0] + dx - w / 2, c[1] + dy - w / 2, 0.0])
                hi = np.array([c[0] + dx + w / 2, c[1] + dy + w / 2, c[2] - self.thickness])
                out.append((lo, hi))
        return out


# ---------------------------------------------------------------------------
# Task layout. Edit these values to test a different cell; run validate.py
# afterwards to confirm that every target remains reachable and collision-free.
# ---------------------------------------------------------------------------
OBJECT_NAMES = ["Red", "Green", "Blue"]
OBJECT_COLOURS = ["#e5484d", "#30a46c", "#3e63dd"]

# Bottom-face centre of each cube, resting on the floor
OBJECTS_START = [
    polar(0.70, -40, 0.0),
    polar(0.80, -90, 0.0),
    polar(0.65, -140, 0.0),
]

# Shelves at three heights and azimuths; cube i is placed on shelf i
SHELVES = [
    Shelf("Shelf 1 (low)", polar(0.75, 30, 0.40)),
    Shelf("Shelf 2 (mid)", polar(0.70, 90, 0.80)),
    Shelf("Shelf 3 (high)", polar(0.65, 150, 1.20)),
]


def pick_point(i: int) -> np.ndarray:
    """TCP position for gripping cube i: the centre of its top face."""
    return OBJECTS_START[i] + np.array([0, 0, CUBE])


def place_point(i: int) -> np.ndarray:
    """TCP position at which cube i rests centred on shelf i."""
    return SHELVES[i].centre + np.array([0, 0, CUBE])


# ---------------------------------------------------------------------------
# Collision checking
# ---------------------------------------------------------------------------
def _obstacles():
    """Collect every shelf board and post as a named ``(name, lo, hi)`` box."""
    boxes = []
    for sh in SHELVES:
        boxes.append((sh.name, *sh.board_box()))
        for lo, hi in sh.post_boxes():
            boxes.append((sh.name + " post", lo, hi))
    return boxes


OBSTACLES = _obstacles()


def _seg_points(p0, p1, step=0.02):
    """Sample a line segment at intervals no longer than ``step``, end points included."""
    n = max(2, int(np.ceil(np.linalg.norm(p1 - p0) / step)) + 1)
    return p0 + np.linspace(0, 1, n)[:, None] * (p1 - p0)


def link_points(q: np.ndarray) -> np.ndarray:
    """Sample points along the moving links: shoulder to elbow, elbow to wrist, wrist to TCP.

    The base column and lift are excluded because they stay on the vertical
    axis, clear of every obstacle.
    """
    P = R.joint_positions(q)
    return np.vstack([_seg_points(P[i], P[i + 1]) for i in (2, 3, 4)])


def collisions(q: np.ndarray, radius: float = LINK_RADIUS) -> list[str]:
    """Return the names of the obstacles intersected by the arm at configuration q.

    Each obstacle box is inflated by the link radius and tested against the
    sampled link points. An empty list means the configuration is collision-free.
    """
    pts = link_points(q)
    hits = []
    # Links must stay above the floor; the margin is half a radius so that the
    # TCP can still reach the top face of a cube resting on the floor.
    if np.any(pts[:, 2] < radius * 0.5):
        hits.append("floor")
    for name, lo, hi in OBSTACLES:
        inside = np.all((pts >= lo - radius) & (pts <= hi + radius), axis=1)
        if np.any(inside):
            hits.append(name)
    return hits


def is_collision_free(q: np.ndarray) -> bool:
    """Return True if configuration q intersects no obstacle."""
    return not collisions(q)
