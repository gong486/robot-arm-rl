# Robot Arm RL | Reaching a Moving Target in PyBullet

A Panda arm reaches a block on a tabletop using seven discrete actions. The gripper stays open. An episode ends successfully when the gripper center comes within 5 mm of the block.

**At step 72, the gripper was 4.54 mm from the block and 37.27 mm from its starting point.** The episode counted as a success. The replay shows why the choice of target matters.

![Panda reaching the displaced block, with distances to its current and original positions tracked separately](figures/reach.gif)

[Replay this episode](#run-the-simulation) · [Episode records](data/paired.csv) · [Experiment settings](EXPERIMENTS.md)

## Two definitions of success

The first DQN policy reached a fixed target in 20 of 20 trials. Moving the target a few centimeters reduced that count to 11. Logging the block position revealed a second source of variation. Around step 40 in the replay, the two distance curves start to diverge as the block moves.

To isolate the effect of approach direction, two simple controllers use the same observations, action interface, inverse kinematics solver, and physics step as DQN.

- **Largest error first** moves along the axis with the greatest positional error. The arm can start descending while still far from the block horizontally.
- **Align before descending** corrects both horizontal errors to within 4 mm before adjusting height.

Each controller ran 50 episodes at each of four target ranges. The stricter endpoint test requires the gripper to finish within 5 mm of **both** the current and initial block centers.

| Controller | Reached the block | Also reached the original position |
| --- | ---: | ---: |
| Largest error first | 180 / 200 | 0 / 200 |
| Align before descending | **200 / 200** | **196 / 200** |
| Original DQN | 140 / 200 | 124 / 200 |

Every successful largest-error-first episode displaced the block by at least 5 mm at some point. Delaying descent worked particularly well on this unobstructed table. A useful next experiment would penalize displacement during training and check whether the learned policy adopts the same approach order.

## Generalization to unseen target positions

The initial 20-trial comparisons used different starting joint angles. The expanded evaluation pairs policies on the same 50 starting configurations per range. Horizontal offsets are sampled independently along X and Y. The table shows the limit on each axis.

Starting from one 300,000-step DQN checkpoint, three pairs of runs continued training for 40,000 steps with either a fixed target or a target randomized within ±30 mm. A separate control froze the fixed-target policies and shifted the observed gripper and block together to recenter the target.

| Episodes reaching the block | Fixed | ±10 mm | ±30 mm | ±60 mm |
| --- | ---: | ---: | ---: | ---: |
| Original DQN | 49/50 | 48/50 | 31/50 | 12/50 |
| Fixed-target training | 143/150 | 132/150 | 84/150 | 35/150 |
| Randomized-target training | 111/150 | 98/150 | 73/150 | 38/150 |
| Fixed training + recentered observations | 141/150 | 131/150 | 66/150 | 34/150 |

![Reach rates across target offsets, with a stricter endpoint criterion in the right panel](figures/shift.png)

At ±30 mm, randomization produced 11 fewer successes overall. The three paired differences were −5, −9, and +3. At ±60 mm the randomized policies gained three successes. These short continuations show no consistent generalization benefit. All six policies share an initial checkpoint, and 150 evaluations at a given range represent 50 distinct scenarios.

## Implementation

The project covers the robot action interface, reward design, policy training, paired evaluation, and trajectory replay. A Panda action requests a 1 cm change along a single axis in either direction, or holds position. The joint controller and simulator determine the actual displacement.

| Modules | Role |
| --- | --- |
| [Arm](arm.py) · [Panda environment](panda_env.py) | Joint control, 26-dimensional observations, and randomized starts. |
| [DQN](dqn.py) · [Replay buffer](replay.py) · [Training pairs](pairs.py) | Q-learning, target synchronization, and paired continuations. |
| [Evaluation](evaluate.py) · [Recentering](recenter.py) · [Controllers](greedy.py) | Shared rollout loop and geometric baselines. |
| [Report](report.py) · [Demo](demo.py) | Verify matched starts, compute both distance metrics, and render the replay. |
| [Dofbot environment](dofbot_env.py) · [SAC](sac.py) | Continuous joint control, twin Q-functions, and entropy tuning. |

A separate **Dofbot experiment** used Soft Actor-Critic to control five joint increments. It reached a fixed target within 10 mm in 50 of 50 trials with perturbed initial joints. The robot, block size, action space, and tolerance differ from Panda. See the [separate evaluation records](data/archive.csv).

## Run the simulation

For a data-only check, run `python report.py` with Python 3.10. It verifies all **2,400 episode records** and checks that paired starts match. No simulator is needed for this step.

The simulation was tested on Ubuntu 22.04 under WSL 2 with Python 3.10 and CPU PyTorch 2.5.1.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
```

The replay is saved to `runs/replay.gif`.

<details>
<summary>Rerun the paired evaluations</summary>

The [six fine-tuned policies](policies) support 2,200 headless rollouts including the geometric controls. Use fresh output paths. The scripts stop if a destination already exists.

```bash
python evaluate.py --out runs/paired.csv
python recenter.py --out runs/centered.csv
python greedy.py --out runs/controllers.csv
python report.py --data runs --without-base --plot runs/shift.png
```

The remaining 200 original DQN episodes are available as archived records. The base training checkpoint and Dofbot meshes are kept separately. [Experiment notes](EXPERIMENTS.md) cover retraining, verification, and the optional SAC run.

</details>

Simulation uses [PyBullet](https://github.com/bulletphysics/bullet3), the Panda model from `pybullet_data`, and [Gymnasium](https://github.com/Farama-Foundation/Gymnasium). Training code draws on CleanRL's [DQN](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py) and [SAC](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py) implementations.
