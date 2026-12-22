"""
Automated verification that the design meets the coursework specification.

    python validate.py

Prints a structured report and exits with status 1 if any check fails, so it
can also serve as a regression test after changes to the robot or the scene.
"""
import sys

import numpy as np

import planner as P
import robot as R
import scene as S

results = []


def check(name, ok, detail=""):
    """Record and print one PASS/FAIL result, with optional supporting detail."""
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def fmt_q(q):
    """Format a joint vector in display units (deg for revolute, mm for prismatic)."""
    return "[" + ", ".join(f"{np.degrees(v):7.1f}°" if t == "R" else f"{v*1000:6.1f}mm"
                           for v, t in zip(q, R.JOINT_TYPES)) + "]"


print("=" * 78)
print("PDE4431 CW2 - design validation")
print("=" * 78)
print("\nDH parameters (standard convention, A = Rz(theta) Tz(d) Tx(a) Rx(alpha))\n")
print(R.dh_table_str())

# 1. The brief: at least four joints, at least one of them prismatic
print("\n1. Specification")
check("at least 4 joints", R.N_JOINTS >= 4, f"{R.N_JOINTS} joints")
check("at least one prismatic joint", "P" in R.JOINT_TYPES, "".join(R.JOINT_TYPES))

# 2. The analytic Jacobian must agree with central finite differences of the FK
print("\n2. Jacobian vs finite differences")
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(50):
    q = rng.uniform(R.Q_MIN, R.Q_MAX)
    Jn = np.zeros((3, R.N_JOINTS))
    for i in range(R.N_JOINTS):
        e = np.zeros(R.N_JOINTS); e[i] = 1e-6
        Jn[:, i] = (R.fk(q + e)[:3, 3] - R.fk(q - e)[:3, 3]) / 2e-6
    worst = max(worst, np.abs(R.jacobian(q)[:3] - Jn).max())
check("analytic Jacobian matches numerical (50 random poses)", worst < 1e-6, f"max diff {worst:.1e}")

# 3. Every task location must be reachable, and two independent IK methods must agree
print("\n3. Inverse kinematics at the four required locations (floor + 3 shelves)")
targets = [(f"Floor - {S.OBJECT_NAMES[i]} cube", S.pick_point(i)) for i in range(3)]
targets += [(S.SHELVES[i].name, S.place_point(i)) for i in range(3)]
for name, p in targets:
    a = R.solve_ik(p, is_valid=S.is_collision_free)
    n = R.solve_ik_dls(p)
    print(f"\n  {name}: target {np.round(p, 3)} m")
    print(f"    analytic IK q = {fmt_q(a.q)}   manipulability {R.manipulability(a.q):.3f}")
    check("analytic IK reaches target", a.success, f"FK error {a.position_error:.1e} m")
    check("tool points straight down", abs(R.tool_pitch(a.q) - R.TOOL_DOWN) < 1e-9)
    check("inside joint limits, collision-free", R.within_limits(a.q) and S.is_collision_free(a.q))
    check("numerical DLS IK agrees", n.success,
          f"error {n.position_error:.1e} m in {n.info['iterations']} iterations")

# 4. The planned task must be feasible at every frame, not only at its waypoints
print("\n4. Full pick-and-place trajectory")
traj = P.plan_full_task()
q, objs, hold = traj.as_arrays()
dt = 1 / P.FPS
v = np.diff(q, axis=0) / dt
a = np.diff(v, axis=0) / dt
print(f"  {len(traj)} frames at {P.FPS} fps = {len(traj)*dt:.1f} s of motion, "
      f"{traj.detours} clearance detours")
check("every frame inside joint limits", all(R.within_limits(x) for x in q))
n_hit = sum(bool(S.collisions(x)) for x in q)
check("every frame collision-free", n_hit == 0, f"{n_hit} frames in collision")
check("joint speeds within limits", np.all(np.abs(v).max(0) <= P.V_MAX * 1.001),
      "peak " + ", ".join(f"{x:.2f}" for x in np.abs(v).max(0)))
check("no jumps (max per-frame step < 3° / 1 cm)",
      np.all(np.abs(np.diff(q, axis=0)).max(0) < np.array([0.05, 0.01, 0.05, 0.05, 0.05])))
print(f"  peak joint accelerations: " + ", ".join(f"{x:.2f}" for x in np.abs(a).max(0)))
for i in range(3):
    err = np.linalg.norm(objs[-1][i] - S.SHELVES[i].centre)
    check(f"{S.OBJECT_NAMES[i]} cube ends on {S.SHELVES[i].name}", err < 1e-6, f"error {err:.1e} m")

# 5. The nominal task needs no detours, so exercise the detour logic directly
#    with a temporary obstacle that blocks the direct path.
print("\n5. Clearance-detour self-test (temporary wall placed in the robot's path)")
wall = ("test wall", np.array([0.45, -0.05, 0.0]), np.array([0.95, 0.05, 0.75]))
S.OBSTACLES.append(wall)
try:
    pl = P.Planner(R.Q_HOME)
    q_a = pl.ik(S.pick_point(0) + [0, 0, S.APPROACH], "a")
    q_b = pl.ik(S.place_point(0) + [0, 0, S.APPROACH], "b")
    pl.q = q_a
    direct = pl._joint_samples(q_a, q_b)
    blocked = any(S.collisions(x) for x in direct)
    pl.move_joint(q_b, "test")
    clear = all(not S.collisions(x) for x in pl.traj.q)
    check("direct path is blocked by the wall", blocked)
    check("planner finds a collision-free detour", pl.detours == 1 and clear)
except RuntimeError as err:
    check("planner finds a collision-free detour", False, str(err))
finally:
    S.OBSTACLES.remove(wall)   # always restore the scene, even on failure

print("\n" + "=" * 78)
print(f"{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
