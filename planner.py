"""
Motion planning: converts the pick-and-place task into a smooth,
collision-checked joint trajectory sampled at a fixed frame rate.

Two motion primitives are used, mirroring industrial robot controllers:

* Joint-space moves (cf. ABB ``MoveJ``). Every joint follows the same quintic
  time-scaling from start to goal, so position, velocity and acceleration are
  continuous and the motion starts and ends at rest. Used for large transfers.
* Cartesian straight-line moves (cf. ``MoveL``). The TCP follows a straight
  line under quintic time-scaling. Used for approach and retreat, so that
  cubes are lowered vertically onto their targets. Because J2 is a vertical
  prismatic joint, a vertical line needs the lift alone while the arm stays
  fixed; this is the principal design rationale for the prismatic joint.
  Any other line is tracked by solving the IK at every frame.

If a joint-space move would collide with the scene, the planner inserts a
clearance detour: rise on the lift, transfer, then lower.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import robot as R
import scene as S

FPS = 30                                        # trajectory sampling rate (frames/s)
V_MAX = np.array([1.0, 0.30, 1.0, 1.2, 1.5])   # joint speed limits (rad/s; m/s for the lift)
V_CART = 0.15                                   # TCP speed limit for straight-line moves (m/s)
DWELL = 0.5                                     # pause for the suction cup to grip or release (s)


# ---------------------------------------------------------------------------
# Time scaling
# ---------------------------------------------------------------------------
def quintic(T: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample the quintic time-scaling ``s = 10 tau^3 - 15 tau^4 + 6 tau^5``.

    s rises from 0 to 1 with zero velocity and acceleration at both ends; its
    peak rate is ``1.875 / T``, which is used to size move durations against
    the speed limits.

    Parameters
    ----------
    T : float
        Duration in seconds.
    n : int
        Number of samples, including both end points.

    Returns
    -------
    s, sdot : (n,) arrays
        Path parameter and its time derivative.
    """
    tau = np.linspace(0.0, 1.0, n)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    sd = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T
    return s, sd


def _n_frames(T: float) -> int:
    """Number of samples covering a segment of duration T, end points included."""
    return max(2, int(round(T * FPS)) + 1)


# ---------------------------------------------------------------------------
# Trajectory container
# ---------------------------------------------------------------------------
@dataclass
class Trajectory:
    """Frame-by-frame record of a planned motion, sampled at `FPS`.

    Each list holds one entry per frame.
    """
    q: list = field(default_factory=list)          # joint vectors
    phase: list = field(default_factory=list)      # human-readable motion label
    holding: list = field(default_factory=list)    # index of the carried cube, or -1
    obj_pos: list = field(default_factory=list)    # (3, 3) bottom-centre position of every cube

    def __len__(self):
        return len(self.q)

    @property
    def t(self) -> np.ndarray:
        """Timestamp of each frame, in seconds."""
        return np.arange(len(self.q)) / FPS

    def as_arrays(self):
        """Return ``(q, obj_pos, holding)`` as NumPy arrays."""
        return np.array(self.q), np.array(self.obj_pos), np.array(self.holding)


class Planner:
    """Builds a `Trajectory` incrementally from motion primitives.

    The planner tracks the current configuration and the positions of the
    cubes, so successive primitives chain together without discontinuities.

    Parameters
    ----------
    q_start : (5,) array
        Initial configuration.
    check_collisions : bool
        If False, collision checking is skipped entirely.
    """

    def __init__(self, q_start: np.ndarray, check_collisions: bool = True):
        self.traj = Trajectory()
        self.q = np.array(q_start, float)
        self.holding = -1
        self.objects = [p.copy() for p in S.OBJECTS_START]
        self.check = check_collisions
        self.detours = 0

    # -- bookkeeping -------------------------------------------------------
    def _push(self, q: np.ndarray, label: str):
        """Append one frame and advance the planner state to configuration q."""
        if self.holding >= 0:   # the carried cube hangs directly below the suction cup
            self.objects[self.holding] = R.fk(q)[:3, 3] - np.array([0, 0, S.CUBE])
        self.traj.q.append(np.array(q))
        self.traj.phase.append(label)
        self.traj.holding.append(self.holding)
        self.traj.obj_pos.append(np.array(self.objects))
        self.q = np.array(q)

    def _valid(self, q):
        """Collision predicate, honouring the `check_collisions` setting."""
        return S.is_collision_free(q) if self.check else True

    # -- motion primitives -------------------------------------------------
    def _joint_samples(self, qa, qb):
        """Sample a quintic joint-space path from qa to qb.

        The duration is set by the joint that is slowest relative to its speed
        limit, with a 5 % margin to absorb discretisation error.
        """
        T = max(0.8, 1.05 * 1.875 * float(np.max(np.abs(qb - qa) / V_MAX)))
        s, _ = quintic(T, _n_frames(T))
        return qa + s[:, None] * (qb - qa)

    def move_joint(self, q_goal: np.ndarray, label: str):
        """Joint-space move to ``q_goal``, detouring over obstacles if required.

        Raises
        ------
        RuntimeError
            If no collision-free detour exists.
        """
        qa, qb = self.q.copy(), np.array(q_goal, float)
        qb[0] = R.waist_angle(qb[0], qa[0])
        path = self._joint_samples(qa, qb)
        if not self.check or all(self._valid(q) for q in path):
            for q in path[1:]:
                self._push(q, label)
            return
        # Clearance detour of increasing height. Moving the lift alone translates
        # the whole arm vertically, so the rise and lower legs sweep no new area
        # sideways; only the elevated transfer leg needs to clear the obstacle.
        for dz in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
            up_a = qa.copy(); up_a[1] = min(R.Q_MAX[1], qa[1] + dz)
            up_b = qb.copy(); up_b[1] = min(R.Q_MAX[1], qb[1] + dz)
            legs = [self._joint_samples(qa, up_a), self._joint_samples(up_a, up_b),
                    self._joint_samples(up_b, qb)]
            if all(self._valid(q) for leg in legs for q in leg):
                self.detours += 1
                for name, leg in zip(("rise", "transfer", "lower"), legs):
                    for q in leg[1:]:
                        self._push(q, f"{label} ({name})")
                return
        raise RuntimeError(f"No collision-free path found for '{label}'")

    def move_linear(self, p_goal: np.ndarray, label: str):
        """Straight-line TCP move to ``p_goal`` with quintic time-scaling.

        Purely vertical moves are executed by the lift alone, which traces an
        exact straight line with no IK. All other moves solve the IK at every
        frame, searching near the previous configuration for continuity.

        Raises
        ------
        RuntimeError
            If the IK fails at any point along the line.
        """
        p_start = R.fk(self.q)[:3, 3]
        delta = p_goal - p_start
        dist = float(np.linalg.norm(delta))
        T = max(0.8, 1.05 * 1.875 * dist / V_CART)
        s, _ = quintic(T, _n_frames(T))

        # Vertical move: drive the lift only
        if np.linalg.norm(delta[:2]) < 1e-9:
            q_end = self.q.copy(); q_end[1] += delta[2]
            path = self.q + s[:, None] * (q_end - self.q)
            if R.within_limits(q_end) and all(self._valid(q) for q in path):
                for q in path[1:]:
                    self._push(q, label)
                return

        # General case: per-frame IK with a narrow lift window and a strong
        # continuity weight, so the arm does not switch between solutions
        for si in s[1:]:
            p = p_start + si * (p_goal - p_start)
            res = R.solve_ik(p, q_prev=self.q, lift_window=0.05, lift_samples=41,
                             w_continuity=50.0, is_valid=self._valid)
            if not res.success:
                raise RuntimeError(f"IK failed during '{label}' at {p}")
            self._push(res.q, label)

    def dwell(self, label: str, seconds: float = DWELL):
        """Hold the current configuration for the given duration."""
        for _ in range(int(seconds * FPS)):
            self._push(self.q, label)

    def ik(self, p: np.ndarray, label: str, lift_room: float = 0.0) -> np.ndarray:
        """Solve a collision-free IK for waypoint ``p``.

        Parameters
        ----------
        p : (3,) array
            Target TCP position.
        label : str
            Waypoint name, used in error messages.
        lift_room : float
            Minimum lift travel to keep in reserve below the solution, so that
            the following vertical approach can be made by the lift alone.

        Raises
        ------
        RuntimeError
            If the waypoint is unreachable.
        """
        ok = lambda q: q[1] >= R.Q_MIN[1] + lift_room and self._valid(q)
        res = R.solve_ik(p, q_prev=self.q, is_valid=ok)
        if not res.success:
            raise RuntimeError(f"Target for '{label}' at {p} is unreachable")
        return res.q

    # -- task --------------------------------------------------------------
    def pick_and_place(self, i: int):
        """Append the full pick-and-place cycle that moves cube i to shelf i.

        Sequence: transfer above the cube, descend, grip, lift, transfer above
        the shelf, lower, release, retreat.
        """
        name = S.OBJECT_NAMES[i]
        up = np.array([0, 0, S.APPROACH])
        pick, place = S.pick_point(i), S.place_point(i)

        self.move_joint(self.ik(pick + up, f"Above {name} cube", S.APPROACH + 0.01), f"Move above {name} cube")
        self.move_linear(pick, f"Descend to {name} cube (floor)")
        self.dwell("Suction ON")
        self.holding = i
        self.move_linear(pick + up, f"Lift {name} cube")
        self.move_joint(self.ik(place + up, f"Above {S.SHELVES[i].name}", S.APPROACH + 0.01),
                        f"Carry {name} cube to {S.SHELVES[i].name}")
        self.move_linear(place, f"Lower onto {S.SHELVES[i].name}")
        self.dwell("Suction OFF")
        self.holding = -1
        self.move_linear(place + up, "Retreat")


def plan_full_task(order=(0, 1, 2), check_collisions: bool = True) -> Trajectory:
    """Plan the complete task: start at home, place every cube in turn, return home.

    Parameters
    ----------
    order : sequence of int
        Order in which the cubes are handled.
    check_collisions : bool
        Passed through to `Planner`.

    Returns
    -------
    Trajectory
        Also carries a ``detours`` attribute: the number of clearance detours inserted.
    """
    p = Planner(R.Q_HOME, check_collisions)
    p._push(R.Q_HOME, "Home")
    p.dwell("Home", 1.0)
    for i in order:
        p.pick_and_place(i)
    p.move_joint(R.Q_HOME, "Return home")
    p.dwell("Task complete", 1.5)
    p.traj.detours = p.detours
    return p.traj


def plan_point_to_point(q_from: np.ndarray, q_to: np.ndarray, label: str,
                        objects=None) -> Trajectory:
    """Plan a single collision-checked joint-space move, as used by the GUI pose buttons.

    Parameters
    ----------
    q_from, q_to : (5,) arrays
        Start and goal configurations.
    label : str
        Phase label recorded for every frame.
    objects : list of (3,) arrays, optional
        Current cube positions, kept unchanged in the output frames.
    """
    p = Planner(q_from)
    if objects is not None:
        p.objects = [np.array(o) for o in objects]
    p.move_joint(q_to, label)
    return p.traj
