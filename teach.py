"""
Teach pendant: drive each joint individually and observe the forward kinematics.

    python teach.py

One slider per joint sets the configuration directly; the TCP pose,
manipulability and collision status update live. Useful for demonstrating the
effect of each DH joint before running the full task.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

import robot as R
from viz import RobotView, readout


def main():
    """Build the teach-pendant window and enter the Matplotlib event loop."""
    fig = plt.figure(figsize=(15, 8.5))
    fig.suptitle("Teach pendant - forward kinematics from the DH table", fontsize=13,
                 fontweight="bold", x=0.36, y=0.97)
    ax = fig.add_axes([0.0, 0.02, 0.70, 0.92], projection="3d")
    view = RobotView(ax, trail=0)
    hud = fig.text(0.715, 0.93, "", family="monospace", fontsize=9.5, va="top")
    dh = fig.text(0.715, 0.50, "DH table (standard convention)\n\n" + R.dh_table_str(),
                  family="monospace", fontsize=8.5, va="top")

    # Revolute joints are presented in degrees, the prismatic joint in metres
    sliders = []
    for i, (name, jt) in enumerate(zip(R.JOINT_NAMES, R.JOINT_TYPES)):
        sax = fig.add_axes([0.76, 0.27 - i * 0.04, 0.18, 0.022])
        if jt == "R":
            s = Slider(sax, f"q{i+1} {name} (deg)", np.degrees(R.Q_MIN[i]), np.degrees(R.Q_MAX[i]),
                       valinit=np.degrees(R.Q_HOME[i]))
        else:
            s = Slider(sax, f"q{i+1} {name} (m)", R.Q_MIN[i], R.Q_MAX[i], valinit=R.Q_HOME[i])
        sliders.append(s)

    def q_now():
        """Read the sliders into a joint vector in SI units."""
        return np.array([np.radians(s.val) if jt == "R" else s.val
                         for s, jt in zip(sliders, R.JOINT_TYPES)])

    def refresh(_=None):
        """Redraw the robot and the read-out for the current slider values."""
        q = q_now()
        view.update(q)
        hud.set_text(readout(q))
        fig.canvas.draw_idle()

    for s in sliders:
        s.on_changed(refresh)

    bax = fig.add_axes([0.76, 0.02, 0.08, 0.04])
    home = Button(bax, "Home")
    home.on_clicked(lambda e: [s.reset() for s in sliders])   # reset() restores each valinit

    refresh()
    plt.show()


if __name__ == "__main__":
    main()
