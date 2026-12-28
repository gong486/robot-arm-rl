# 实验记录与复现

## 任务定义

Panda 的输入依次为 9 个关节位置、末端位置和四元数、方块相对末端的三维位移，以及方块的世界坐标位姿。四元数按 xyzw 排列。夹爪中心用 Panda 的第 11 号连杆表示。每次动作推进 4 个物理步，每个物理步为 1/120 秒，最多执行 300 次动作。

设当前末端到方块中心的距离为 d，单位为米。奖励为 `100 × (d_prev − d) − d − 0.01 + 10 × success`。训练时只使用随方块移动的目标，原始位置和方块位移仅用于评估。达到 5 mm 以内即终止，时间耗尽的样本仍保留价值自举项。

## 模型选择与训练

初始训练采用种子 42，每 10 万步保留一次模型。用 3000–3009 号初态比较四个检查点，按成功数、平均步数、平均末端距离依次选取。验证集方块位置固定。

| 训练步数 | 10 万 | 20 万 | 30 万 | 40 万 |
| --- | ---: | ---: | ---: | ---: |
| 成功次数 | 9 | 10 | 10 | 8 |
| 平均步数 | 85.3 | 37.4 | 35.1 | 88.8 |

初次测试使用 1000–1019 号初态，方块随机偏移测试使用 4000–4019。两批起点不同，结果只作为提出问题的线索。旧版模型的校验值如下，仓库保留[历史评估](data/archive.csv)和新的续训策略。

```text
SHA256  d90e5ec35d6ffdcc1a63e80de264ab46f7633d8a6cb9081e296548882b52a9ce
```

六组续训都从同一份 30 万步网络开始，重新初始化 Adam 和经验池，固定训练 4 万步。每对使用同一个种子，两组的差异在于方块是固定在 (0.615, 0.100) m，还是每回合在两个水平轴上独立均匀偏移 ±30 mm。关节初始噪声均为 ±0.03 rad。由于每回合长度不同，相同环境步数内经历的重置次数也会不同。

| 参数 | 从头训练 | 续训 |
| --- | ---: | ---: |
| 隐藏层 | 120、84 | 120、84 |
| 学习率 | 0.00025 | 0.00005 |
| ε，前半程线性下降 | 1 → 0.05 | 0.15 → 0.05 |
| 批大小 / 经验池 | 128 / 10,000 | 128 / 10,000 |
| 梯度更新 / 目标同步间隔 | 4 / 300 步 | 4 / 300 步 |
| 折扣因子 | 0.99 | 0.99 |

[训练摘要](data/training.csv)按 5,000 步分段，统计该时间段结束的回合。训练中有探索动作，评估统一取 Q 值最大的动作。

## 配对数据

新评估使用 5000–5049 号初态。每次重置先采样七个关节角偏移，再采样目标偏移。环境稳定 30 个物理步后，将方块中心记作起点。相同种子在不同宽度下沿相同方向缩放水平偏移，±60 mm 表示长宽均为 120 mm 的正方形范围。

| 文件 | 回合 | 内容 |
| --- | ---: | --- |
| [paired.csv](data/paired.csv) | 1,400 | 原始策略和六个续训策略，各 4 档 × 50 次 |
| [centered.csv](data/centered.csv) | 600 | 三个固定目标续训策略，每步对齐末端与目标的输入坐标 |
| [controllers.csv](data/controllers.csv) | 400 | 两个几何控制器，各 200 次 |
| [archive.csv](data/archive.csv) | 130 | 早期 Panda 四组与 Dofbot 一组，独立于以上 2,400 次新评估 |

同一档、同一重置种子的起始末端位置和方块位置由 `report.py` 校验。输入平移保持关节角和相对位移不变，因此调整后的绝对坐标可能与正运动学不一致。它只用来探索策略对输入的敏感性。

- **reach** 取决于 `final_mm`，即最后一步末端到方块当前位置的距离。
- **+origin** 同时要求 reach 成功且 `original_goal_mm < 5`，衡量终点是否仍接近起点。
- **+low drift** 同时要求 reach 成功且 `block_drift_mm < 5`，检查每个控制步结束时观测到的最大三维位移。两项附加条件分别统计。方块可能先移动再回来。
- `dx_mm` 和 `dy_mm` 是稳定后的方块坐标相对名义中心的偏移，`tcp_start_*` 用米，`closest_mm` 为回合内控制步结束时的最小距离。

### ±30 mm 下的种子差异

| 续训种子 | 固定目标 | 随机目标 | 固定目标 + 平移 |
| --- | ---: | ---: | ---: |
| 11 | 26/50 | 21/50 | 23/50 |
| 22 | 30/50 | 21/50 | 20/50 |
| 33 | 28/50 | 31/50 | 23/50 |

先水平对齐的规则是在观察到方块位移之后加入的探索性对照。所有方法都读得到方块位置，桌面没有遮挡或障碍。这里评估的是到达动作，未测试抓起物块、视觉定位或真机控制。

## 重新训练 Panda

下列命令用当前实现重新训练一份基础网络，并取同一步数的检查点建立新的三对实验。原始网络来自早期训练实现，同步更新、随机数流和软件环境的变化都可能影响轨迹。对照仓库结果时，优先使用随附的六个 NPZ 策略。

```bash
python dqn.py --out runs/base --seed 42 --steps 400000
python pairs.py --init runs/base/step-300000.pt --out runs/pairs
python export.py --source runs/pairs --dest runs/policies
python evaluate.py --base runs/base/step-300000.pt --pairs runs/pairs --out runs/new/paired.csv
python recenter.py --policies runs/policies --out runs/new/centered.csv
python greedy.py --out runs/new/controllers.csv
python report.py --data runs/new --plot runs/new/shift.png
```

单独回放其他策略可用 `python demo.py --policy policies/seed-33-train-30.npz --seed 5012 --width 30`。回放横轴为控制步，动画每两步采样一帧，结尾停留 2.4 秒。

## 可选的 Dofbot 实验

Dofbot 需要额外的 `dofbot_with_gripper.urdf` 及其引用的 STL 网格。保持相对路径不变，将环境变量 `DOFBOT_URDF` 设为该文件的绝对路径。缺少资产时只跳过对应测试，不影响 Panda。

```bash
export DOFBOT_URDF=/path/to/dofbot_urdf_with_gripper/dofbot_with_gripper.urdf
python sac.py --out runs/sac --steps 150000
python sac.py --model runs/sac/actor.pt --out runs/sac-eval
```

Dofbot 使用 30 mm 方块，Panda 使用 50 mm 方块。Dofbot 初始化时通过有界数值逆运动学验证目标位置可达，策略推理不读取逆解。每步运行 5 个物理步，5 个关节增量分别限制在 ±0.03 rad，最多 500 步。历史策略在 2000–2049 号初态下平均用时 42.6 步，平均终点距离 8.15 mm。动画和主表仅涉及 Panda。
