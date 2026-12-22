"""
Analysis figures for the report and video, written to ./figures.

    python plots.py

Outputs
    joint_trajectories.png   position and velocity of every joint over the full task
    workspace.png            Monte Carlo workspace and tool-down reachability map
    manipulability.png       distance from singularity along the task
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless backend: figures are written to file, never shown
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import planner as P
import robot as R
import scene as S

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def shade_holding(ax, t, holding):
    """Shade each interval during which a cube is carried, in that cube's colour."""
    h = np.asarray(holding)
    for i, c in enumerate(S.OBJECT_COLOURS):
        on = h == i
        if on.any():
            k = np.where(on)[0]
            ax.axvspan(t[k[0]], t[k[-1]], color=c, alpha=0.10, lw=0)


def joint_trajectories(traj):
    """Plot joint positions and velocities against their limits for a trajectory."""
    q, _, hold = traj.as_arrays()
    t = traj.t
    v = np.gradient(q, 1 / P.FPS, axis=0)
    fig, axes = plt.subplots(R.N_JOINTS, 2, figsize=(12, 10), sharex=True)
    for j, (name, jt) in enumerate(zip(R.JOINT_NAMES, R.JOINT_TYPES)):
        scale, unit = (np.degrees(1), "deg") if jt == "R" else (1000, "mm")
        for col, (data, lim, lbl) in enumerate(((q[:, j], (R.Q_MIN[j], R.Q_MAX[j]), unit),
                                                 (v[:, j], (-P.V_MAX[j], P.V_MAX[j]), unit + "/s"))):
            ax = axes[j, col]
            shade_holding(ax, t, hold)
            ax.plot(t, data * scale, color="#1f4e79", lw=1.4)
            for L in lim:
                ax.axhline(L * scale, color="#c0392b", ls="--", lw=0.8)
            ax.set_ylabel(f"q{j+1} {name}\n({lbl})")
    axes[0, 0].set_title("Joint position  (dashed = joint limits)")
    axes[0, 1].set_title("Joint velocity  (dashed = speed limits)")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)  —  shaded = carrying Red / Green / Blue cube")
    fig.suptitle("Full pick-and-place task: quintic joint & Cartesian segments", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/joint_trajectories.png", dpi=150)
    plt.close(fig)


def workspace():
    """Plot (a) a sampled top view of the workspace and (b) the tool-down reach map."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6))

    # (a) Forward kinematics of uniformly sampled joint vectors, coloured by manipulability
    rng = np.random.default_rng(1)
    Q = rng.uniform(R.Q_MIN, R.Q_MAX, size=(12000, R.N_JOINTS))
    pts = np.array([R.fk(q)[:3, 3] for q in Q])
    m = np.array([R.manipulability(q) for q in Q])
    sc = a1.scatter(pts[:, 0], pts[:, 1], c=m, s=1.5, cmap="viridis", alpha=0.6)
    fig.colorbar(sc, ax=a1, label="manipulability")
    for i, sh in enumerate(S.SHELVES):
        lo, hi = sh.board_box()
        a1.add_patch(Rectangle(lo[:2], *(hi - lo)[:2], fill=False, ec="#6b5235", lw=2))
        a1.text(sh.centre[0], sh.centre[1] + 0.2, f"{sh.name}\nz={sh.height:.2f} m",
                ha="center", fontsize=8)
        p = S.OBJECTS_START[i]
        a1.plot(p[0], p[1], "s", color=S.OBJECT_COLOURS[i], ms=8, mec="k")
    a1.plot(0, 0, "k^", ms=10)
    a1.set_aspect("equal"); a1.set_xlabel("x (m)"); a1.set_ylabel("y (m)")
    a1.set_title("(a) Top view: 12 000 random joint configurations")

    # (b) Grid over the arm plane (radius r, height z): can the TCP reach each
    # point with the tool pointing straight down? The map is identical at every
    # azimuth, because the waist simply rotates this plane.
    rs = np.linspace(0.0, 1.25, 64)
    zs = np.linspace(0.0, 2.1, 90)
    ok = np.zeros((len(zs), len(rs)))
    for a, z in enumerate(zs):
        for b, r in enumerate(rs):
            ok[a, b] = R.solve_ik(np.array([r, 0.0, z]), lift_samples=41).success
    a2.contourf(rs, zs, ok, levels=[0.5, 1.5], colors=["#9ecae1"], alpha=0.8)
    a2.contour(rs, zs, ok, levels=[0.5], colors=["#08519c"], linewidths=1.2)
    for i, sh in enumerate(S.SHELVES):
        r = np.hypot(*sh.centre[:2])
        a2.add_patch(Rectangle((r - sh.size / 2, sh.height - sh.thickness), sh.size, sh.thickness,
                               color="#b08a5a"))
        a2.plot(r, sh.height + S.CUBE, "+", color=S.OBJECT_COLOURS[i], ms=12, mew=2)
        rp = np.hypot(*S.OBJECTS_START[i][:2])
        a2.plot(rp, S.CUBE, "x", color=S.OBJECT_COLOURS[i], ms=10, mew=2)
    a2.axhline(0, color="k", lw=1)
    a2.plot([0, 0], [R.BASE_HEIGHT, R.BASE_HEIGHT + R.Q_MAX[1]], color="#f5a524", lw=6,
            label="lift travel (prismatic q2)")
    a2.set_xlabel("horizontal reach r (m)"); a2.set_ylabel("height z (m)")
    a2.set_aspect("equal"); a2.legend(loc="upper right")
    a2.set_title("(b) Where the TCP can reach with the tool pointing DOWN\n"
                 "(x = floor picks, + = shelf places)")
    fig.suptitle("Workspace analysis", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/workspace.png", dpi=150)
    plt.close(fig)


def manipulability_plot(traj):
    """Plot whole-robot and shoulder-elbow manipulability over a trajectory."""
    q, _, hold = traj.as_arrays()
    t = traj.t
    m = [R.manipulability(x) for x in q]
    me = [R.arm_manipulability(x) for x in q]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    shade_holding(ax, t, hold)
    ax.plot(t, m, label="whole robot  sqrt(det(Jv Jv^T))", color="#1f4e79")
    ax.plot(t, me, label="shoulder-elbow  L1 L2 |sin q4|  (IK objective)", color="#e67e22")
    ax.axhline(R.L_UPPER * R.L_FORE, color="#e67e22", ls=":", lw=0.8)   # theoretical maximum, at q4 = +/-90 deg
    ax.set_ylim(bottom=0)
    ax.set_xlabel("time (s)"); ax.set_ylabel("manipulability")
    ax.set_title("Distance from singularity during the task (0 = singular)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/manipulability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    traj = P.plan_full_task()
    joint_trajectories(traj); print("saved figures/joint_trajectories.png")
    manipulability_plot(traj); print("saved figures/manipulability.png")
    workspace(); print("saved figures/workspace.png")
