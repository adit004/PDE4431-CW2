"""
Kinematic model of a 5-DOF RPRRR "lift-and-reach" manipulator.

The arm is described with standard Denavit-Hartenberg (DH) parameters, where each
link transform is ``A_i = Rz(theta_i) Tz(d_i) Tx(a_i) Rx(alpha_i)``.

    J1  R  waist     rotates the arm about the vertical base axis
    J2  P  lift      vertical prismatic column; sets the working height
    J3  R  shoulder  pitch about a horizontal axis
    J4  R  elbow     pitch about a horizontal axis
    J5  R  wrist     pitch; holds the tool vertical for top-down grasping

Joints 3-5 form a planar 3R chain in the vertical plane selected by the waist.
Within that plane the task has three constraints (reach, height and tool pitch)
while four joints (q2-q5) contribute, so the manipulator is kinematically
redundant by one degree of freedom. `solve_ik` exploits this redundancy to
optimise a secondary objective.

Units: metres and radians throughout.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# Kinematic parameters
# ----------------------------------------------------------------------------
BASE_HEIGHT = 0.50   # d1: height of the lift column base above the floor
L_UPPER = 0.50       # a3: upper arm, shoulder to elbow
L_FORE = 0.40        # a4: forearm, elbow to wrist
L_TOOL = 0.15        # a5: wrist to tool centre point (TCP)

# One row per joint: (type, theta offset, d, a, alpha). The joint variable is
# added to theta for a revolute joint and to d for a prismatic joint.
DH = [
    ("R", 0.0, BASE_HEIGHT, 0.0, 0.0),         # J1 waist
    ("P", 0.0, 0.0, 0.0, np.pi / 2),           # J2 lift: the 90 deg twist makes J3-J5 horizontal
    ("R", 0.0, 0.0, L_UPPER, 0.0),             # J3 shoulder
    ("R", 0.0, 0.0, L_FORE, 0.0),              # J4 elbow
    ("R", 0.0, 0.0, L_TOOL, 0.0),              # J5 wrist
]
JOINT_NAMES = ["waist", "lift", "shoulder", "elbow", "wrist"]
JOINT_TYPES = [row[0] for row in DH]
N_JOINTS = len(DH)

# Joint limits (rad for revolute joints, m for the prismatic joint)
Q_MIN = np.array([np.radians(-170), 0.00, np.radians(-110), np.radians(-150), np.radians(-150)])
Q_MAX = np.array([np.radians(170), 0.80, np.radians(110), np.radians(150), np.radians(150)])

# Home configuration: lift at mid-travel, arm folded, tool pointing down
Q_HOME = np.array([0.0, 0.40, np.radians(60), np.radians(-100), np.radians(-50)])

TOOL_DOWN = -np.pi / 2   # tool pitch within the arm plane for top-down pick and place


# ----------------------------------------------------------------------------
# Forward kinematics
# ----------------------------------------------------------------------------
def dh_transform(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Return the standard DH link transform ``Rz(theta) Tz(d) Tx(a) Rx(alpha)``."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca,  st * sa, a * ct],
        [st,  ct * ca, -ct * sa, a * st],
        [0.0,      sa,       ca,      d],
        [0.0,     0.0,      0.0,    1.0],
    ])


def fk_all(q: np.ndarray) -> list[np.ndarray]:
    """Compute the pose of every DH frame.

    Parameters
    ----------
    q : (5,) array
        Joint vector.

    Returns
    -------
    list of (4, 4) arrays
        ``[T0_0, T0_1, ..., T0_5]``, each expressed in the base frame.
    """
    T = np.eye(4)
    frames = [T.copy()]
    for qi, (jtype, theta0, d0, a, alpha) in zip(q, DH):
        if jtype == "R":
            A = dh_transform(theta0 + qi, d0, a, alpha)
        else:
            A = dh_transform(theta0, d0 + qi, a, alpha)
        T = T @ A
        frames.append(T.copy())
    return frames


def fk(q: np.ndarray) -> np.ndarray:
    """Return the TCP pose ``T0_5`` as a (4, 4) homogeneous transform."""
    return fk_all(q)[-1]


def joint_positions(q: np.ndarray) -> np.ndarray:
    """Return the (6, 3) array of frame origins from the base to the TCP."""
    return np.array([T[:3, 3] for T in fk_all(q)])


def tool_pitch(q: np.ndarray) -> float:
    """Return the tool pitch within the arm plane (0 is horizontal, -pi/2 points down).

    The shoulder, elbow and wrist axes are parallel, so their angles simply add.
    """
    return q[2] + q[3] + q[4]


# ----------------------------------------------------------------------------
# Jacobian and manipulability
# ----------------------------------------------------------------------------
def jacobian(q: np.ndarray) -> np.ndarray:
    """Compute the (6, 5) geometric Jacobian from the DH frames.

    For joint i, with z_{i-1} and p_{i-1} the axis and origin of frame i-1 and
    p_e the TCP position:

    * revolute:  Jv = z_{i-1} x (p_e - p_{i-1}),  Jw = z_{i-1}
    * prismatic: Jv = z_{i-1},                     Jw = 0

    Rows 0-2 map joint rates to linear velocity, rows 3-5 to angular velocity.
    """
    frames = fk_all(q)
    p_e = frames[-1][:3, 3]
    J = np.zeros((6, N_JOINTS))
    for i, jtype in enumerate(JOINT_TYPES):
        z = frames[i][:3, 2]
        p = frames[i][:3, 3]
        if jtype == "R":
            J[:3, i] = np.cross(z, p_e - p)
            J[3:, i] = z
        else:
            J[:3, i] = z
    return J


def manipulability(q: np.ndarray) -> float:
    """Return Yoshikawa's translational manipulability, ``sqrt(det(Jv Jv^T))``.

    The measure is proportional to the volume of the velocity ellipsoid and
    falls to zero at a singular configuration.
    """
    Jv = jacobian(q)[:3]
    return float(np.sqrt(max(np.linalg.det(Jv @ Jv.T), 0.0)))


def arm_manipulability(q: np.ndarray) -> float:
    """Return the manipulability of the shoulder-elbow pair, ``L_UPPER * L_FORE * |sin q4|``.

    This is the absolute Jacobian determinant of a planar 2R arm: it peaks with
    the elbow at +/-90 deg and vanishes when the arm is fully stretched or
    folded. It serves as the IK objective because the whole-robot measure can
    stay high through the lift alone, even with the elbow almost straight.
    """
    return float(L_UPPER * L_FORE * abs(np.sin(q[3])))


def within_limits(q: np.ndarray, tol: float = 1e-9) -> bool:
    """Return True if every joint lies within its limits (to tolerance ``tol``)."""
    return bool(np.all(q >= Q_MIN - tol) and np.all(q <= Q_MAX + tol))


# ----------------------------------------------------------------------------
# Inverse kinematics (1): analytic solution with redundancy resolution
# ----------------------------------------------------------------------------
@dataclass
class IKResult:
    """Outcome of an IK query.

    Attributes
    ----------
    q : (5,) array
        Joint solution (NaN if none was found).
    success : bool
        True if the solution reproduces the target within tolerance.
    position_error : float
        Euclidean TCP position error of the solution, in metres.
    info : dict
        Solver diagnostics, such as candidate count, cost or iteration count.
    """
    q: np.ndarray
    success: bool
    position_error: float
    info: dict = field(default_factory=dict)


def _planar_ik(r: float, h: float, phi: float, elbow_sign: int):
    """Solve the planar 3R chain (J3-J5) in closed form.

    Parameters
    ----------
    r, h : float
        TCP position relative to the shoulder, in the arm plane.
    phi : float
        Required tool pitch.
    elbow_sign : {+1, -1}
        Selects between the two elbow branches.

    Returns
    -------
    tuple of float or None
        ``(q3, q4, q5)``, or None if the wrist centre is out of reach.
    """
    # Decouple orientation from position: back off from the TCP along the tool
    # axis to find the wrist centre, which depends on q3 and q4 alone.
    rw = r - L_TOOL * np.cos(phi)
    hw = h - L_TOOL * np.sin(phi)
    c4 = (rw**2 + hw**2 - L_UPPER**2 - L_FORE**2) / (2 * L_UPPER * L_FORE)
    if abs(c4) > 1.0:
        return None
    q4 = elbow_sign * np.arccos(c4)                              # law of cosines
    q3 = np.arctan2(hw, rw) - np.arctan2(L_FORE * np.sin(q4), L_UPPER + L_FORE * np.cos(q4))
    q5 = phi - q3 - q4                                            # wrist supplies the remaining pitch
    return q3, q4, _wrap(q5)


def _wrap(a: float) -> float:
    """Wrap an angle to the interval [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def waist_angle(a: float, ref: float) -> float:
    """Return the equivalent of ``a`` (modulo 2*pi) nearest to ``ref`` within the waist limits.

    Plain wrapping to [-pi, pi) fails for moves of exactly 180 deg, where it
    can choose a representation outside the joint limits.
    """
    cands = [a + k * 2 * np.pi for k in (-1, 0, 1)]
    cands = [c for c in cands if Q_MIN[0] <= c <= Q_MAX[0]] or [_wrap(a)]
    return min(cands, key=lambda c: abs(c - ref))


def solve_ik(target: np.ndarray, phi: float = TOOL_DOWN, q_prev: np.ndarray | None = None,
             lift_window: float | None = None, lift_samples: int = 161,
             w_continuity: float = 5.0, w_manip: float = 5.0, w_limits: float = 0.02,
             is_valid=None) -> IKResult:
    """Analytic IK for a TCP position and tool pitch, with redundancy resolution.

    Both the lift and the shoulder can raise the TCP, so the exact solutions
    form a one-parameter family indexed by the lift extension d2. The solver
    samples d2 across its range, solves the planar chain in closed form for
    each sample and both elbow branches, and returns the candidate minimising

        cost = w_continuity * ||q - q_prev||^2        (motion continuity)
             - w_manip      * arm_manipulability(q)   (singularity avoidance)
             + w_limits     * sum_j 1 / margin_j      (joint-limit avoidance)

    with joint differences and margins normalised by each joint's range.
    Every candidate is an exact solution, so the optimisation only decides
    *which* one to use; the position error remains at machine precision.

    Parameters
    ----------
    target : (3,) array
        Desired TCP position in the base frame.
    phi : float
        Desired tool pitch within the arm plane.
    q_prev : (5,) array, optional
        Current configuration. Enables the continuity term and keeps the waist
        on the same branch.
    lift_window : float, optional
        Restrict the d2 search to ``q_prev[1] +/- lift_window``. Intended for
        the small steps of a Cartesian path.
    lift_samples : int
        Number of d2 samples.
    w_continuity, w_manip, w_limits : float
        Weights of the cost terms.
    is_valid : callable, optional
        Predicate ``q -> bool`` used to reject candidates, for example a
        collision check. This makes the solver scene-aware without coupling
        the kinematics module to a particular scene.

    Returns
    -------
    IKResult
    """
    x, y, z = target
    q1 = np.arctan2(y, x)
    r = np.hypot(x, y)
    if q_prev is not None:  # avoid 360 deg waist flips between consecutive solutions
        q1 = waist_angle(q1, q_prev[0])

    lo, hi = Q_MIN[1], Q_MAX[1]
    if lift_window is not None and q_prev is not None:
        lo, hi = max(lo, q_prev[1] - lift_window), min(hi, q_prev[1] + lift_window)

    span = Q_MAX - Q_MIN
    candidates = []
    for d2 in np.linspace(lo, hi, lift_samples):
        h = z - (BASE_HEIGHT + d2)
        for elbow in (+1, -1):
            sol = _planar_ik(r, h, phi, elbow)
            if sol is None:
                continue
            q = np.array([q1, d2, *sol])
            if not within_limits(q):
                continue
            # Normalised distance to the nearer limit: 0 at a limit, 0.5 at mid-range
            margin = np.minimum(q - Q_MIN, Q_MAX - q) / span
            cost = -w_manip * arm_manipulability(q) + w_limits * float(np.sum(1.0 / (margin + 0.02)))
            if q_prev is not None:
                dq = (q - q_prev) / span
                cost += w_continuity * float(dq @ dq)
            candidates.append((cost, q))

    # Evaluate the (comparatively expensive) validity predicate lazily, in order
    # of increasing cost, stopping at the first candidate that passes.
    candidates.sort(key=lambda c: c[0])
    best = best_cost = None
    for cost, q in candidates:
        if is_valid is None or is_valid(q):
            best, best_cost = q, cost
            break
    n_valid = len(candidates)

    if best is None:
        return IKResult(np.full(N_JOINTS, np.nan), False, np.inf, {"valid_candidates": 0})
    err = float(np.linalg.norm(fk(best)[:3, 3] - target))
    return IKResult(best, err < 1e-6, err, {"valid_candidates": n_valid, "cost": best_cost})


# ----------------------------------------------------------------------------
# Inverse kinematics (2): numerical damped least squares, used as a cross-check
# ----------------------------------------------------------------------------
def solve_ik_dls(target: np.ndarray, phi: float = TOOL_DOWN, q0: np.ndarray | None = None,
                 damping: float = 0.05, max_iter: int = 500, tol: float = 1e-7) -> IKResult:
    """Iterative IK by damped least squares (Levenberg-Marquardt).

    Each iteration applies

        dq = J^T (J J^T + lambda^2 I)^-1 e

    to the task error ``e = [x, y, z, pitch]``: four constraints on five
    joints. The damping term bounds the step size near singularities, where an
    undamped pseudo-inverse would diverge. Joint limits are enforced by clamping.

    Parameters
    ----------
    target : (3,) array
        Desired TCP position.
    phi : float
        Desired tool pitch.
    q0 : (5,) array, optional
        Initial guess (defaults to `Q_HOME`).
    damping : float
        Damping factor lambda.
    max_iter : int
        Iteration limit.
    tol : float
        Convergence threshold on the task-error norm.

    Returns
    -------
    IKResult
        ``info["iterations"]`` holds the number of iterations used.
    """
    q = (Q_HOME if q0 is None else q0).astype(float).copy()
    for it in range(max_iter):
        p = fk(q)[:3, 3]
        e = np.append(target - p, _wrap(phi - tool_pitch(q)))
        if np.linalg.norm(e) < tol:
            break
        J = np.vstack([jacobian(q)[:3], [0, 0, 1, 1, 1]])   # pitch row: d(q3 + q4 + q5)/dq
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(4), e)
        q = np.clip(q + dq, Q_MIN, Q_MAX)
    err = float(np.linalg.norm(fk(q)[:3, 3] - target))
    return IKResult(q, err < 1e-5, err, {"iterations": it + 1})


def dh_table_str() -> str:
    """Format the DH table as fixed-width text, for display panels and reports."""
    lines = ["J  type  theta   d (m)   a (m)  alpha",
             "-  ----  -----   -----   -----  -----"]
    for i, (jt, th, d, a, al) in enumerate(DH, 1):
        theta = f"q{i}" if jt == "R" else f"{np.degrees(th):.0f}"
        dstr = f"q{i}" if jt == "P" else f"{d:.2f}"
        lines.append(f"{i}   {jt}    {theta:<5}   {dstr:<5}   {a:.2f}   {np.degrees(al):3.0f}°")
    return "\n".join(lines)
