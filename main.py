"""
Interactive simulator for the 5-DOF RPRRR manipulator.

Usage
    python main.py                  open the interactive simulator
    python main.py --save task.gif  render the full task to a file instead
                                    (.mp4 output requires ffmpeg)

Controls
    Home / Floor / Shelf 1-3   smooth, collision-checked move to that pose via IK
    Run full task              animate the complete three-cube pick-and-place sequence
    Pause                      pause or resume playback
    Reset                      return the cubes to the floor and the robot to home
    speed                      playback speed multiplier
    orbit camera               slowly rotate the view
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, Slider

import planner as P
import robot as R
import scene as S
from viz import RobotView, readout

TITLE = "PDE4431 CW2  |  5-DOF RPRRR lift-and-reach manipulator"


class Simulator:
    """Matplotlib GUI that plays planned trajectories in real time.

    The full task is planned once at start-up. Pose buttons plan a single move
    from the current configuration on demand. Playback is driven by a GUI
    timer that advances through a queue of pre-computed frames.
    """

    def __init__(self):
        print("Planning full task ...", end=" ", flush=True)
        t0 = time.time()
        self.task = P.plan_full_task()
        print(f"{len(self.task)} frames ({len(self.task)/P.FPS:.1f} s of motion) "
              f"planned in {time.time()-t0:.2f} s")

        self.fig = plt.figure(figsize=(15, 8.5))
        self.fig.canvas.manager.set_window_title("PDE4431 CW2 manipulator simulator")
        self.fig.suptitle(TITLE, fontsize=13, fontweight="bold", x=0.36, y=0.97)
        self.ax = self.fig.add_axes([0.0, 0.02, 0.70, 0.92], projection="3d")
        self.view = RobotView(self.ax)
        self.hud = self.fig.text(0.715, 0.93, "", family="monospace", fontsize=9.5, va="top")
        self.fig.text(0.715, 0.585, "DH parameters (standard)\n\n" + R.dh_table_str(),
                      family="monospace", fontsize=8, va="top", color="#333")

        # Displayed state
        self.q = R.Q_HOME.copy()
        self.objects = [p.copy() for p in S.OBJECTS_START]
        self.holding = -1
        self.phase = "Home"

        # Playback state
        self.frames = []          # queue of (q, objects, holding, phase) tuples
        self.cursor = 0.0         # fractional index into self.frames
        self.paused = False
        self.last_tick = time.time()
        self.play_t0 = 0.0

        self._build_controls()
        self._draw()
        self.timer = self.fig.canvas.new_timer(interval=30)
        self.timer.add_callback(self._tick)
        self.timer.start()

    # -- controls ----------------------------------------------------------
    def _build_controls(self):
        """Create the button grid, the speed slider and the orbit toggle."""
        f = self.fig
        bw, bh, x0 = 0.085, 0.05, 0.72
        specs = [("Home", lambda e: self.goto(R.Q_HOME, "Home")),
                 ("Floor", lambda e: self.goto_point(S.pick_point(0), "Floor (Red cube)")),
                 ("Shelf 1", lambda e: self.goto_point(S.place_point(0), S.SHELVES[0].name)),
                 ("Shelf 2", lambda e: self.goto_point(S.place_point(1), S.SHELVES[1].name)),
                 ("Shelf 3", lambda e: self.goto_point(S.place_point(2), S.SHELVES[2].name)),
                 ("Run full task", self.run_task),
                 ("Pause", self.toggle_pause),
                 ("Reset", self.reset)]
        self.buttons = []
        for k, (label, cb) in enumerate(specs):
            col, row = k % 3, k // 3
            ax = f.add_axes([x0 + col * (bw + 0.008), 0.26 - row * (bh + 0.012), bw, bh])
            colour = "#d6f5e0" if label == "Run full task" else "#e8edf3"
            b = Button(ax, label, color=colour, hovercolor="#c7d7ea")
            b.on_clicked(cb)
            self.buttons.append(b)

        sax = f.add_axes([0.76, 0.055, 0.17, 0.025])
        self.speed = Slider(sax, "speed", 0.25, 3.0, valinit=1.0, valstep=0.25)
        cax = f.add_axes([0.72, 0.31, 0.16, 0.05], frameon=False)
        self.orbit = CheckButtons(cax, ["orbit camera"], [False])

    # -- actions -----------------------------------------------------------
    def _enqueue(self, traj: P.Trajectory):
        """Replace the playback queue with ``traj`` and start playing it."""
        self.frames = list(zip(traj.q, traj.obj_pos, traj.holding, traj.phase))
        self.cursor = 0.0
        self.paused = False
        self.buttons[6].label.set_text("Pause")

    def goto(self, q_goal, label):
        """Plan and play a move to configuration ``q_goal``; report on the panel if none exists."""
        try:
            self._enqueue(P.plan_point_to_point(self.q, q_goal, f"Move to {label}", self.objects))
        except RuntimeError as err:
            self.phase = f"NO PATH: {err}"

    def goto_point(self, p, label):
        """Solve a collision-free IK for TCP position ``p``, then move there."""
        res = R.solve_ik(p, q_prev=self.q, is_valid=S.is_collision_free)
        if not res.success:
            self.phase = f"UNREACHABLE: {label}"
            return
        self.goto(res.q, label)

    def run_task(self, _event=None):
        """Reset the scene and play the pre-planned full task."""
        self.reset(None, keep_queue=True)
        self.view.clear_trail()
        self._enqueue(self.task)

    def toggle_pause(self, _event=None):
        """Pause or resume playback."""
        self.paused = not self.paused
        self.buttons[6].label.set_text("Resume" if self.paused else "Pause")

    def reset(self, _event=None, keep_queue=False):
        """Return the robot to home and the cubes to the floor.

        With ``keep_queue`` set, the playback queue is left untouched so that
        the caller can enqueue a new trajectory immediately.
        """
        self.q = R.Q_HOME.copy()
        self.objects = [p.copy() for p in S.OBJECTS_START]
        self.holding, self.phase = -1, "Home"
        if not keep_queue:
            self.frames = []
        self.view.clear_trail()

    # -- render loop -------------------------------------------------------
    def _tick(self):
        """Timer callback: advance playback and redraw."""
        now = time.time()
        dt, self.last_tick = now - self.last_tick, now
        if self.frames and not self.paused:
            # Advance by elapsed wall-clock time rather than one frame per tick,
            # so playback stays real-time even when rendering is slow.
            self.cursor = min(self.cursor + dt * P.FPS * self.speed.val, len(self.frames) - 1)
            q, objs, hold, phase = self.frames[int(self.cursor)]
            self.q, self.objects, self.holding, self.phase = np.array(q), list(objs), hold, phase
            if int(self.cursor) >= len(self.frames) - 1:
                self.frames = []
        if self.orbit.get_status()[0]:
            self.ax.azim += 12 * dt   # deg/s
        self._draw()

    def _draw(self):
        """Push the current state to the 3D view and the read-out panel."""
        self.view.update(self.q, self.objects, self.holding)
        self.hud.set_text(readout(self.q, self.phase))
        self.fig.canvas.draw_idle()


def save_animation(path: str, step: int = 2, orbit: bool = True, dpi: int = 70):
    """Render the full task to an animation file.

    Parameters
    ----------
    path : str
        Output file; ``.mp4`` uses ffmpeg, any other extension uses Pillow (GIF).
    step : int
        Keep every ``step``-th frame; the output frame rate is ``FPS / step``.
    orbit : bool
        Sweep the camera azimuth gently back and forth during the animation.
    dpi : int
        Output resolution.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    traj = P.plan_full_task()
    fig = plt.figure(figsize=(12, 7))
    fig.suptitle(TITLE, fontsize=12, fontweight="bold", x=0.38)
    ax = fig.add_axes([0.0, 0.0, 0.70, 0.93], projection="3d")
    view = RobotView(ax)
    hud = fig.text(0.70, 0.88, "", family="monospace", fontsize=8.5, va="top")
    idx = list(range(0, len(traj), step))

    def frame(k):
        i = idx[k]
        view.update(traj.q[i], traj.obj_pos[i], traj.holding[i])
        hud.set_text(readout(traj.q[i], traj.phase[i], i / P.FPS))
        if orbit:
            ax.azim = -58 + 40 * np.sin(2 * np.pi * k / len(idx))
        return []

    anim = FuncAnimation(fig, frame, frames=len(idx), blit=False)
    fps = P.FPS / step
    writer = FFMpegWriter(fps=fps, bitrate=4000) if path.endswith(".mp4") else PillowWriter(fps=fps)
    anim.save(path, writer=writer, dpi=dpi,
              progress_callback=lambda i, n: print(f"\rrendering {i+1}/{n}", end=""))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--save", help="render the full task to .gif or .mp4 instead of opening the GUI")
    ap.add_argument("--step", type=int, default=2, help="frame decimation when saving (default 2)")
    ap.add_argument("--dpi", type=int, default=70, help="resolution when saving (default 70)")
    args = ap.parse_args()
    if args.save:
        save_animation(args.save, args.step, dpi=args.dpi)
    else:
        sim = Simulator()
        plt.show()
