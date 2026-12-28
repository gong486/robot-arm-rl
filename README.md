# 机械臂到达控制与目标位置泛化

在 PyBullet 里训练 Panda 机械臂，让夹爪中心靠近桌上的绿色方块。控制器每步只能沿一个坐标轴移动，或者停在原地。夹爪保持张开，末端与方块中心的距离小于 **5 mm** 就结束回合。

最初的目标很简单，换一个初始姿态，机械臂还能不能找到方块？固定方块位置时，DQN 连续通过了 20 次测试。把方块在桌面上挪动几厘米，20 次里只剩 11 次成功。为了弄清楚策略在哪里出了问题，我把方块的位置也记进了评估日志。最值得回看的一次，恰好被记成了成功。

![Panda 在第 72 步到达移动后的方块。右侧两条曲线分别跟踪末端到方块当前位置和初始位置的距离。](figures/reach.gif)

第 40 步左右，两条曲线开始分开。到第 72 步，夹爪离方块只剩 **4.54 mm**，但离方块最初的位置还有 **37.27 mm**。把这次动作算作“追上了方块”很合理。如果下一步要在指定位置完成操作，这个结果就有些可疑了。

[复现这段回放](#运行与复现) · [逐回合数据](data/paired.csv) · [实验配置与指标](EXPERIMENTS.md)

## 接近方向对结果的影响

先拿两条简单的规则做对照。它们和 DQN 共用相同的观测、动作、逆运动学求解器和物理步长，都能读到方块相对夹爪的位置。

- **最大误差优先**。每一步找出偏差最大的轴，沿这个方向移动。如果高度差很大，夹爪会很早开始下降。
- **先水平对齐**。优先修正水平偏差，等两个水平方向的误差都小于 4 mm，再调整高度。

四档目标范围各测 50 次，下面的两列都以全部 200 个回合为分母。

| 控制方式 | 结束时到达方块 | 同时距方块起点小于 5 mm |
| --- | ---: | ---: |
| 最大误差优先 | 180 / 200 | 0 / 200 |
| 先水平对齐 | 200 / 200 | 196 / 200 |
| 原始 DQN | 140 / 200 | 124 / 200 |

第一条规则的 180 次成功里，方块都曾偏离起点至少 5 mm。第二条规则把下降时机往后推，在这张无遮挡的桌面上效果很好。这个对照也给了训练一个更具体的改进方向，后续可以把方块位移加入奖励，验证策略会不会自己学出先对齐再下降的动作顺序。

## 目标随机化实验

早期的两组测试用了不同的初始关节角。重新评估时，每个策略都从相同的 50 组初态出发，在桌面的 X、Y 两个方向分别独立采样目标偏移。表头是每个轴的采样上限，单位为毫米。

从同一个 30 万步 DQN 检查点出发，分别用固定目标和随机目标继续训练 4 万步。每种设置跑了三个种子，统一使用最后一步的网络。另取固定目标组的网络，冻结权重，将观测中的末端和方块一起平移，使方块回到训练时的水平坐标，检验只改变输入能否改善泛化。

| 末端到达方块的回合数 | 固定 | ±10 | ±30 | ±60 |
| --- | ---: | ---: | ---: | ---: |
| 原始 DQN | 49/50 | 48/50 | 31/50 | 12/50 |
| 固定目标续训 | 143/150 | 132/150 | 84/150 | 35/150 |
| 随机目标续训（±30 mm） | 111/150 | 98/150 | 73/150 | 38/150 |
| 固定目标续训 + 输入平移 | 141/150 | 131/150 | 66/150 | 34/150 |

![目标偏移下的成功率曲线。右图额外要求末端同时靠近方块初始位置。](figures/shift.png)

在最关心的 ±30 mm 上，随机目标组比固定组少成功了 11 次。拆开看，三个种子分别少了 5 次、少了 9 次、多了 3 次。偏移范围扩大到 ±60 mm 后，两组只差 3 次。**这轮短期续训没有带来稳定的泛化收益。** 三对模型共享同一个初始网络，150 次评估也只对应 50 个不同的场景。

## 实现与代码结构

主要工作包括机械臂的动作接口、奖励设计、策略训练、配对评估和轨迹回放。Panda 的七个动作对应沿三个轴正负方向各移动 1 cm 或保持不动。这里的 1 cm 是发给逆运动学求解器的目标增量，实际位移由关节控制器和物理仿真决定。

| 模块 | 内容 |
| --- | --- |
| [arm.py](arm.py) · [panda_env.py](panda_env.py) | 关节控制、末端位姿、26 维观测、方块与初始姿态扰动 |
| [dqn.py](dqn.py) · [replay.py](replay.py) · [pairs.py](pairs.py) | Q 网络、经验回放、目标网络同步和三对续训实验 |
| [evaluate.py](evaluate.py) · [recenter.py](recenter.py) · [greedy.py](greedy.py) | 统一评估循环、坐标平移实验、两种几何控制器 |
| [report.py](report.py) · [demo.py](demo.py) | 校验相同起点，汇总两种距离指标，渲染仿真回放 |
| [dofbot_env.py](dofbot_env.py) · [sac.py](sac.py) | 五自由度机械臂的连续关节控制、双 Q 网络与自动熵调节 |

另外做过一组 **Dofbot + SAC** 实验。策略每步直接给出五个关节的增量，固定目标、扰动初始关节角时，50 次评估均进入 10 mm 范围。这里使用的机械臂、方块尺寸、动作空间和成功阈值都与 Panda 不同，结果单独记录在[原始评估表](data/archive.csv)里。

## 运行与复现

只核对数据时，用 Python 3.10 运行 `python report.py` 即可，无需安装仿真环境。脚本会检查 2,400 条记录是否完整、同一场景的起点是否一致，再按目标范围统计结果。

仿真在 Ubuntu 22.04 / WSL 2、Python 3.10、PyTorch 2.5.1 CPU 上验证。以下命令从仓库根目录运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
```

回放写入 `runs/replay.gif`。仓库附有[六个续训策略](policies)，可以直接运行下面的命令。评估默认使用无窗口仿真，输出路径已存在时会停止，避免覆盖上次实验。

```bash
python evaluate.py --out runs/paired.csv
python recenter.py --out runs/centered.csv
python greedy.py --out runs/controllers.csv
python report.py --data runs --without-base --plot runs/shift.png
```

这组命令会重跑 2,200 个回合。另有 200 个原始 DQN 的回合可以直接查表。原始训练权重和 Dofbot 网格模型留在本地，重新训练、核对新结果以及可选的 SAC 实验见[复现说明](EXPERIMENTS.md)。

仿真使用 [PyBullet](https://github.com/bulletphysics/bullet3) 和 [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)，Panda 模型来自 `pybullet_data`。训练实现参考了 CleanRL 的 [DQN](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/dqn.py) 与 [SAC](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py)。
