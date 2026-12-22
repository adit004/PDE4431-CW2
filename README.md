# PDE4431 CW2 – Industrial Manipulator Kinematics Modelling

**Student:** Adithya Krishna — **MISIS number:** M01146572  
**Demo video:** ▶ [https://youtu.be/aywYDcmu_s8](https://youtu.be/aywYDcmu_s8)

A 5-DOF **RPRRR "lift-and-reach" manipulator**, designed and tested purely in simulation (Python),
that picks three cubes off the floor and places them on three shelves at different heights and
positions around the robot.

---

## 1. The robot

| | Joint | Type | Purpose |
|---|---|---|---|
| q1 | Waist | Revolute | Turns the robot toward each object or shelf |
| q2 | **Lift** | **Prismatic** | Vertical column that sets the working height |
| q3 | Shoulder | Revolute | Pitch |
| q4 | Elbow | Revolute | Pitch |
| q5 | Wrist | Revolute | Pitch: keeps the suction tool pointing straight down |

### Denavit–Hartenberg parameters (standard convention, `A = Rz(θ)·Tz(d)·Tx(a)·Rx(α)`)

| Joint | θ | d (m) | a (m) | α | Range |
|---|---|---|---|---|---|
| 1 | **q1** | 0.50 | 0 | 0° | ±170° |
| 2 | 0 | **q2** | 0 | 90° | 0 – 0.80 m |
| 3 | **q3** | 0 | 0.50 | 0° | ±110° |
| 4 | **q4** | 0 | 0.40 | 0° | ±150° |
| 5 | **q5** | 0 | 0.15 | 0° | ±150° |

The base frame is on the floor at the foot of the robot, with z pointing up. The α = 90° twist on
joint 2 turns the next joint axes horizontal, so joints 3–5 form a planar arm in the vertical plane
that the waist selects.

### Why this design
* **The prismatic lift has a clear job.** Shelves at 0.4 m, 0.8 m and 1.2 m, plus the floor, cover a 1.2 m
  height range. The lift handles most of it, so the arm links stay short (0.50 m and 0.40 m).
* **Vertical approach uses only one joint.** Because the lift is vertical, lowering a cube straight down
  onto a shelf moves *only* q2. The arm stays frozen, which makes the motion exact and easy to control,
  much like the Z axis of a SCARA robot.
* **The wrist joint keeps the tool vertical** for top-down suction picking, whatever the arm's pose.
* **The robot is deliberately redundant.** In the arm plane, the task needs 3 values (reach, height,
  tool pitch), and 4 joints act there (q2–q5). That one spare degree of freedom is used to keep away
  from singularities and joint limits (§2).

## 2. Features

| Feature | Where |
|---|---|
| Forward kinematics from the DH table | `robot.py` → `fk_all`, `fk` |
| **Analytic inverse kinematics** (waist by `atan2`, wrist-centre decoupling, cosine rule for the elbow) | `robot.py` → `solve_ik` |
| **Redundancy resolution by optimisation**: picks, among all exact IK solutions, the one that best balances elbow manipulability, joint-limit margin and continuity with the previous pose | `robot.py` → `solve_ik` |
| **Numerical IK by damped least squares**, used as an independent cross-check | `robot.py` → `solve_ik_dls` |
| Geometric Jacobian and **Yoshikawa manipulability** | `robot.py` → `jacobian`, `manipulability` |
| **Quintic trajectories** (smooth position, velocity and acceleration; start and end at rest), joint speed limits | `planner.py` |
| Industrial-style **MoveJ / MoveL** motions: joint moves for transfers, straight-line moves for approach and retreat | `planner.py` |
| **Collision checking** of the links against shelves and the floor, **collision-aware IK**, and an automatic *rise–transfer–lower* detour around obstacles | `scene.py`, `planner.py` |
| Interactive 3D GUI: 4 required pose buttons, full-task animation, pause, playback speed, orbiting camera, live joint and TCP read-out | `main.py` |
| Teach pendant: one slider per joint to explore the forward kinematics | `teach.py` |
| Workspace analysis (Monte Carlo cloud + tool-down reach map) | `plots.py` |
| Automated validation, 36 checks | `validate.py` |

### Beyond the taught material (independent study)
1. Using the robot's **redundancy** to optimise a secondary objective (manipulability and limit
   avoidance) instead of picking an arbitrary IK solution.
2. **Damped-least-squares** IK, which stays stable near singularities.
3. **Quintic time scaling** and the distinction between joint-space and Cartesian moves.
4. **Collision-aware** IK and path planning with automatic detours.
5. Quantitative **workspace and manipulability analysis**.

## 3. Results

`python validate.py` → **36/36 checks pass**, including:

* All 6 targets (3 floor picks + 3 shelf places) are reached by the analytic IK with a position error of about 1e-16 m.
  The numerical IK agrees to within 1e-7 m.
* The analytic Jacobian matches finite differences to 3e-10 over 50 random poses.
* The full task (67 s of motion) stays within every joint limit and speed limit, never collides and
  has no jumps between frames. Each cube finishes on its shelf with an error below 1e-15 m.
* With a test wall placed in the robot's path, the planner detects the collision and finds a detour.

| Joint trajectories | Workspace |
|---|---|
| ![](figures/joint_trajectories.png) | ![](figures/workspace.png) |

![](figures/manipulability.png)

## 4. Running it

```bash
pip install -r requirements.txt
python main.py          # interactive simulator (buttons: Home, Floor, Shelf 1-3, Run full task)
python teach.py         # joint sliders / forward kinematics
python validate.py      # automated checks
python plots.py         # regenerate figures/
python main.py --save figures/task.gif --step 4 --dpi 55   # export the animation
```

Requires Python 3.9+, NumPy and Matplotlib. To change the cell layout (object and shelf
positions or heights), edit the top of `scene.py`. Everything else adapts automatically.

## 5. Limitations and future work
* Kinematics only: no dynamics, torques or gripper physics. The carried cube is not
  collision-checked, and neither is the arm against itself.
* Collision checking samples points along the links. A capsule–box distance query would be exact.
* Next steps: dynamics in PyBullet, time-optimal trajectories, and a full 6-DOF wrist for
  tilted placements.

## Acknowledgements
AI assistance (Claude, Anthropic) was used during development to help me draft code and
documentation. I reviewed, ran and verified the design, results and final submission myself.

## References
* J. J. Craig, *Introduction to Robotics: Mechanics and Control*, 4th ed., Pearson.
* M. W. Spong, S. Hutchinson, M. Vidyasagar, *Robot Modeling and Control*, Wiley.
* P. Corke, *Robotics, Vision and Control*, 3rd ed., Springer.
* T. Yoshikawa, "Manipulability of robotic mechanisms", *IJRR* 4(2), 1985.
* C. W. Wampler, "Manipulator inverse kinematic solutions based on vector formulations and damped
  least-squares methods", *IEEE Trans. SMC* 16(1), 1986.
