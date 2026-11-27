# NERO 参数化挥鞭 V1

V1 已实现独立任务空间轨迹、连续 IK、原控制器下的完整绳索仿真和 `evaluate(theta)`。**只验证一条安全基本动作，不要求命中；未实现或运行 CEM/CMA-ES。** 原 CSV/C、历史场景/测试、物理和控制参数不变。

最终基线及独立重跑已通过，初态、关节参考和保存状态逐位一致；全量回归 209 项通过。实测数值、图表、离线动画与约束报告见 [V1 验证结果](../build/parametric_whip/v1_final/REPORT.md)。参数变化案例只做运动学验证，不宣称整个提议域都满足动态约束。

## 运行与回看

在项目根目录激活现有环境，输出目录必须全新：

```bash
conda activate /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4
python evaluate_parametric_whip.py --output-dir build/parametric_whip/my_v1

# 查看已验证的新动作，不重新求解动力学
python replay_task.py \
  --report build/parametric_whip/v1_final/run.json --speed 0.25 --loop

# 修改六个参数，只评估这一条轨迹
python evaluate_parametric_whip.py \
  --theta 0.24 0.01 0.01 1.0 0.7 0.05 \
  --output-dir build/parametric_whip/my_v1_changed
```

`--viewer` 在执行时打开原生 MuJoCo 窗口；默认 headless。默认 CLI 输出四张 PNG，使用当前环境已有的 Matplotlib；`--no-plots` 只生成数据/回放。计算不依赖绘图，未新增依赖。原生保存状态每 20 ms 一帧，轨迹测量每 2 ms，限位/接触/首次距离按原生 0.2 ms 步长记录。

## 六个参数与动作阶段

配置为 [`configs/parametric_whip_v1.json`](../configs/parametric_whip_v1.json)，顺序固定：

| 参数 | 单位/定义 | 默认 | 提议范围 |
|---|---|---:|---:|
| `A` | m，蓄势/末端相对中心各移动 A，主挥总行程约 2A | 0.24 | 0.12–0.28 |
| `dy` | m，世界 Y 方向的挥动走廊偏移；蓄势阶段平滑引入 | 0 | −0.03–0.03 |
| `dz` | m，前挥末端相对基准高度的偏移 | 0 | −0.02–0.05 |
| `T_forward` | s，从静止加速至峰值速度的时间 | 0.9 | 0.7–1.6 |
| `T_brake` | s，从峰值速度制动至保持的时间 | 0.65 | 0.5–1.2 |
| `phi_wrist` | 主挥总时长的相位偏移比例，不是关节角；正值延后腕部动作 | 0 | −0.2–0.2 |

这些是保守提议域，**不保证域内任意组合都可行**。每次调用仍检查 IK、连续性、关节裕量、5 rad/s 原速度限制、20 rad/s² V1 参考加速度预算及原执行器限幅。逆动力学还要求估计载荷低于原执行器限幅的 90%，实际动态力矩另行核验，不能把无接触的预算估计当成动力学证明。加速度预算是本生成器的保守仿真选择，不是硬件标定值。

名义时序：0–0.4 s 静止建立动力学；0.4–1.2 s 准备抬起；1.2–2.3 s 安全蓄势；2.3–3.2 s 加速前挥；3.2–3.85 s 制动；3.85–6.35 s 保持观察。主要水平挥动方向从**生成场景中木块的实际世界位置减去初始 TCP 位置**计算，不写死为世界 +X。

主挥对 quintic 速度函数积分：加速阶段速度从 0 连续升至峰值，制动阶段从同一峰值连续降至 0；交界速度为 `2 / (T_forward + T_brake)` 乘主挥位移。交界不停车、加速度为零。准备和后摆的停顿分别对应建立姿态与运动方向反转，不在前挥中间关键点逐段停顿。

## 从任务空间到七关节

1. 只读取现有模型、机器人/场景/尼龙材料配置。建立全新的右臂悬垂绳场景，不加载任何 CSV 或 C 的轨迹/快照。
2. 初始 TCP 约为 `(0.3, −0.5, 1.4) m`，右臂从固定种子求位置 IK，左臂固定在有裕量的停放姿态。夹爪开度固定为 15 mm，两个滑动关节分别为 **+0.015/−0.015 m**，依据模型范围符号设置。
3. 绳长保持 0.845 m、43 段，初始垂直悬挂且零速。初态与六参数无关，用完整状态 SHA-256 核对。仿真中不重置机器人或绳状态。
4. 按约 10 ms 采样任务路径，以上一解热启动位置 IK，用 Jacobian 零空间软引导冗余姿态、限位裕量及工具轴。软引导在准备段逐渐引入，避免初次 IK 带来姿态跳变。
5. 腕部采用固定幅值的内部平滑脉冲，`phi_wrist` 控制脉冲中心。由模型中夹爪基座至 TCP 的约 0.1358 m 工具长度构造小弧形 TCP 动作，同时引导腕部冗余姿态。这样相位变化会改变点抓持的真实位置激励，而非只有关节外观变化。脉冲在主挥内部平滑归零，不改变初态或终点。工具局部 +Z 朝向目标只是软项，不要求精确对准，也不假定工具轴等同出绳方向。
6. 关节参考使用已有 PCHIP；检查跳支、整段扫掠碰撞、参考速度/加速度、采样逆动力学与 TCP—木块裕量。末端保持相同姿态。失败明确返回阶段及原因，不提高限幅或悄悄拉长用户指定的主挥时间。

参考入口复用原 `motion_source=demonstration` 的数值格式，仅作为已有控制器的通用轨迹容器，**不是导入示教/CSV**。TCP 与木块至少保持 0.12 m 几何裕量，接触任务由绳的动力学完成。

## 完整仿真与评价

`run_task.run_scene`、`RobotController`、`RopePhysics`、原碰撞和抓持约束原样复用。每个物理步执行 `RopePhysics.apply()`。没有禁碰对照、碰臂豁免、放松求解器或提高力矩/速度限制。

`WhipRecorder` 被动观察：

- 全部受控有限位关节（含非活动臂与夹爪）的实际越界；手臂速度、执行器力矩占比、跟踪误差和实际加速度；默认跟踪误差上限为额外保守的 5°。
- 原生步长有效接触（法向力 ≥1 mN）：绳臂、桌棱、小台、其他环境及机器人自身/环境接触。准备或观察时普通桌面支撑可单列保留；首次挥动窗口中的绳桌接触、准备时绳块接触属于否决项。原模型近端抓持排除项保持不变。
- 远端段 32–42 与木块 OBB 的胶囊表面最小距离、时刻和段号；最近轴材料点的碰前速度、目标方向相对速度。距离在每个原生步计算，负值只表示几何重叠，不是真实穿透深度。
- 每 2 ms 保存实际/目标关节、实际速度/力矩、实际/目标 TCP、TCP 速度、远端位置/速度、绳梢位置/速度、木块状态和有限桌棱间隙。桌棱间隙是采样指标，接触否决依赖原生步接触记录。

完整参考和阶段未被观察到、仿真数值异常、越限或禁用碰撞场景均不能通过。首次前挥窗口为加速开始至制动结束后 0.35 s，复用已有逐段首次回向锁存，不开发额外分类器。

`success=True` 同时要求：完整数值有效、全部运动约束通过、首次远端前甩有效接触、木块持续失去小台支撑、木块顶面实际降至台面以下，且没有在首次离台之前的回甩/不合格接触制造结果。单纯回甩命中、几何接近或短暂离开支撑都不算成功。V1 的 `v1_motion_validated=True` **不要求命中**，两者必须区分。

评分以**越大越好**：运动不可行约 −1e6，生成失败 −2e6；可行轨迹用负最小距离和水平位移反馈，合格掉落另加 100。返回动作可行性与任务成功标志，后续优化不得只凭原始命中或未经门槛过滤的位移晋升。

## evaluate 接口与文件

```python
from evaluate_parametric_whip import evaluate

theta = [0.24, 0.0, 0.0, 0.9, 0.65, 0.0]
result = evaluate(theta)  # 自动创建唯一目录，默认无绘图，不运行优化
print(result['v1_motion_validated'], result['success'], result['score'])
```

也接受恰好包含六个参数名的字典。期望的参数/IK/限位/路径预检失败返回 `generation_success=False`、有限分数及 `failure_stage/failure_reason`；既有输出目录、损坏文件等操作错误直接抛出，不伪装成普通低分候选。输出目录不可复用。

| 文件 | 用途 |
|---|---|
| `result.json` | 统一结果、约束、分数、参数、初态/源码哈希和文件路径 |
| `trajectory/trajectory.json`、`reference.npz` | 阶段/参数/预检、完整七关节及任务空间参考 |
| `trajectory/initial.scene.xml/json` | 独立初态、全碰撞模型及新参考的冻结输入 |
| `run.json`、`run.scene.xml/json`、`run.npz` | 原运行报告、冻结场景与 MuJoCo 回放 |
| `run.motion.npz` | 2 ms 同步轨迹和速度 |
| `run.contacts.csv.gz` | 原生步长接触审计 |
| `joints.png`、`tcp.png`、`rope.png`、`distances.png` | 关节/TCP/绳运动与表面间隙图 |

新文件：`parametric_whip.py`、`evaluate_parametric_whip.py`、`plot_parametric_whip.py`、`verify_parametric_whip.py`、独立 JSON、`tests/test_parametric_whip.py` 和本文。核心旧模块及测试不改。

## 有界复核与后续 CEM

```bash
python -m pytest -q
python verify_parametric_whip.py \
  --baseline-dir build/parametric_whip/v1_final \
  --output-dir build/parametric_whip/my_validation
```

复核只做一次同条件完整重跑，以及六次单参数的运动学生成检查，不做仿真参数搜索。结果在 `verification.json`，包含初态一致性、参考/保存状态差异、每步 RopePhysics 调用数及六参数实际变化量。

CEM 后续只需按顺序传入六维参数，并读取 `evaluate` 返回的有限分数和硬门槛标志；一个候选一个独立输出目录、一个进程的 MuJoCo 状态。批量调用用 `plots=False`；最终候选再完整绘图、回放和重复验收。本轮不增加 CEM 的采样、精英更新或自动搜索。
