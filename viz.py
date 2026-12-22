"""
3D visualisation of the robot and work cell, plus a textual status read-out.

Shared by the simulator (main.py), the teach pendant (teach.py) and the
animation exporter, so that all three render identically.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import robot as R
import scene as S

C_BASE = "#3a3f47"
C_LIFT = "#f5a524"      # highlights the prismatic joint
C_LINKS = ["#4f6d8f", "#5d84ad", "#7aa0c8"]
C_JOINT = "#111418"


def box_faces(lo, hi):
    """Return the six quadrilateral faces of the axis-aligned box ``[lo, hi]``."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    idx = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    return [v[f] for f in idx]


def cube_faces(bottom_centre, size=S.CUBE):
    """Return the faces of a cube given the centre of its bottom face."""
    c = np.asarray(bottom_centre)
    h = size / 2
    return box_faces(c + [-h, -h, 0], c + [h, h, size])


class RobotView:
    """Draws the work cell once and updates the robot and cubes on each frame.

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.Axes3D
        Target axes.
    show_frames : bool
        Draw the TCP coordinate frame (x red, y green, z blue).
    trail : int
        Number of past TCP positions kept in the path trail.
    """

    def __init__(self, ax, show_frames: bool = True, trail: int = 400):
        self.ax = ax
        self.trail_len = trail
        self.trail = []
        self.show_frames = show_frames
        self._setup_scene()
        self._setup_robot()

    # -- static scene ------------------------------------------------------
    def _setup_scene(self):
        """Draw the static elements: floor, base frame, shelves, targets and cubes."""
        ax = self.ax
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(0, 1.7)
        ax.set_box_aspect((2.2, 2.2, 1.7))
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
        ax.view_init(elev=24, azim=-58)
        # Matplotlib depth-sorts whole artists rather than individual faces, which
        # often hides small objects behind large ones. Use a fixed drawing order
        # instead: floor < shelves < cubes < robot.
        ax.computed_zorder = False
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_alpha(0.0)

        g = np.linspace(-1.1, 1.1, 2)
        X, Y = np.meshgrid(g, g)
        ax.plot_surface(X, Y, np.zeros_like(X), color="#c9ced6", alpha=0.25, zorder=0)
        ax.text(0, -1.25, 0, "orange = prismatic lift (q2)", color=C_LIFT, fontsize=8, ha="center")

        # Base coordinate frame
        for v, c in zip(np.eye(3) * 0.25, ("r", "g", "b")):
            ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color=c, lw=1.5, alpha=0.7)

        # Full travel of the prismatic lift
        z0 = R.BASE_HEIGHT
        ax.plot([0, 0], [0, 0], [z0, z0 + R.Q_MAX[1]], color=C_LIFT, lw=1, ls=":", alpha=0.6, zorder=5)

        for sh in S.SHELVES:
            ax.add_collection3d(Poly3DCollection(box_faces(*sh.board_box()), facecolor="#b08a5a",
                                                 edgecolor="#6b5235", lw=0.5, alpha=0.85, zorder=2))
            for lo, hi in sh.post_boxes():
                c = (lo + hi) / 2
                ax.plot([c[0], c[0]], [c[1], c[1]], [0, hi[2]], color="#6b5235", lw=2, zorder=1)
            ax.text(*(sh.centre + [0, 0, 0.12]), sh.name, fontsize=8, ha="center", color="#3d2f1f",
                    zorder=10)

        # Target markers: x = pick point, + = place point
        for i in range(3):
            p, q = S.pick_point(i), S.place_point(i)
            ax.plot(*[[v] for v in p], marker="x", color=S.OBJECT_COLOURS[i], ms=6, alpha=0.6, zorder=3)
            ax.plot(*[[v] for v in q], marker="+", color=S.OBJECT_COLOURS[i], ms=8, alpha=0.6, zorder=3)

        self.cubes = []
        for i, p in enumerate(S.OBJECTS_START):
            pc = Poly3DCollection(cube_faces(p), facecolor=S.OBJECT_COLOURS[i],
                                  edgecolor="k", lw=0.4, alpha=0.95, zorder=4)
            ax.add_collection3d(pc)
            self.cubes.append(pc)

    # -- robot -------------------------------------------------------------
    def _setup_robot(self):
        """Create the line artists that make up the stick-figure robot."""
        ax = self.ax
        self.l_base, = ax.plot([], [], [], color=C_BASE, lw=14, solid_capstyle="butt", zorder=6)
        self.l_lift, = ax.plot([], [], [], color=C_LIFT, lw=9, solid_capstyle="butt", zorder=7)
        self.l_links = [ax.plot([], [], [], color=c, lw=w, solid_capstyle="round", zorder=8)[0]
                        for c, w in zip(C_LINKS, (7, 6, 4))]
        self.l_joints, = ax.plot([], [], [], "o", color=C_JOINT, ms=7, mfc="white", mew=2, zorder=9)
        self.l_tcp, = ax.plot([], [], [], "o", color="#888", ms=8, zorder=9)
        self.l_trail, = ax.plot([], [], [], color="#7c3aed", lw=1.2, alpha=0.55, zorder=5)
        self.l_frame = [ax.plot([], [], [], color=c, lw=2, zorder=10)[0] for c in ("r", "g", "b")]

    def update(self, q, objects=None, holding: int = -1):
        """Redraw the robot at configuration q.

        Parameters
        ----------
        q : (5,) array
            Joint configuration.
        objects : list of (3,) arrays, optional
            Bottom-centre position of each cube; omit to leave the cubes in place.
        holding : int
            Index of the carried cube, or -1. The TCP marker turns green
            while the suction cup is active.
        """
        frames = R.fk_all(q)
        P = np.array([T[:3, 3] for T in frames])
        seg = lambda line, a, b: line.set_data_3d(*[[P[a][k], P[b][k]] for k in range(3)])
        seg(self.l_base, 0, 1)
        seg(self.l_lift, 1, 2)
        for line, (a, b) in zip(self.l_links, ((2, 3), (3, 4), (4, 5))):
            seg(line, a, b)
        J = P[[1, 2, 3, 4]]
        self.l_joints.set_data_3d(J[:, 0], J[:, 1], J[:, 2])
        tcp = P[5]
        self.l_tcp.set_data_3d([tcp[0]], [tcp[1]], [tcp[2]])
        self.l_tcp.set_color("#22c55e" if holding >= 0 else "#888")

        self.trail.append(tcp)
        self.trail = self.trail[-self.trail_len:]
        tr = np.array(self.trail)
        self.l_trail.set_data_3d(tr[:, 0], tr[:, 1], tr[:, 2])

        if self.show_frames:
            Rm = frames[-1][:3, :3]
            for k, line in enumerate(self.l_frame):
                e = tcp + Rm[:, k] * 0.1
                line.set_data_3d([tcp[0], e[0]], [tcp[1], e[1]], [tcp[2], e[2]])

        if objects is not None:
            for pc, p in zip(self.cubes, objects):
                pc.set_verts(cube_faces(p))

    def clear_trail(self):
        """Discard the recorded TCP path."""
        self.trail = []


def readout(q, phase: str = "", t: float | None = None) -> str:
    """Format the status panel: phase, joint values, TCP pose, manipulability and collisions.

    Parameters
    ----------
    q : (5,) array
        Joint configuration.
    phase : str
        Current motion label; omitted if empty.
    t : float, optional
        Elapsed time to display.
    """
    T = R.fk(q)
    p = T[:3, 3]
    lines = []
    if phase:
        lines += [f"PHASE  {phase}", ""]
    if t is not None:
        lines += [f"t = {t:6.2f} s", ""]
    lines.append("JOINT       VALUE")
    for i, (n, jt) in enumerate(zip(R.JOINT_NAMES, R.JOINT_TYPES)):
        val = f"{np.degrees(q[i]):8.1f} deg" if jt == "R" else f"{q[i]*1000:8.1f} mm "
        lines.append(f"q{i+1} {n:<8}{val}  [{jt}]")
    lines += ["",
              f"TCP  x={p[0]:+.3f}  y={p[1]:+.3f}  z={p[2]:+.3f} m",
              f"tool pitch     {np.degrees(R.tool_pitch(q)):7.1f} deg",
              f"manipulability {R.manipulability(q):7.3f}",
              f"elbow manip.   {R.arm_manipulability(q):7.3f}"]
    hits = S.collisions(q)
    lines.append("collision      " + ("NONE" if not hits else ", ".join(sorted(set(hits)))))
    return "\n".join(lines)
