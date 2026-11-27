# Nero 上位机右臂示教验证

> 历史参考：旧轨迹实验已停止，部分中间输出已裁剪；代表性案例与恢复说明见 [归档索引](../README.md)。以下结论保留其原实验语境。

以下为接触判据下的历史验证。2026-10-27 起抽打成功改为接触后木块水平净位移达到阈值（默认 5 mm），新速度对比另存，旧报告和成功标签保持原样。

## 输入与映射

用户提供 `/home/email/Downloads/rope.csv`，并确认录制的是机器人右臂。源文件保持不变，SHA256 为 `f484b801408338c0cd943c23b4412f0cd53e7e98a618d03e84d58a7dc8e76ce8`。

仓库内的精确数据副本保存在 [`data/demonstrations/nero_right_rope.csv`](../../../data/demonstrations/nero_right_rope.csv)，同名 JSON 保存映射与单位解释，避免仅依赖 Downloads 或可清理的 build 目录。

- 1,028 个采样；按毫秒解释 `timestamp`，归零后长度 10.493951 秒，采样间隔中位数 10.19 ms。
- `j0..j6` 按弧度映射到 `right_joint1..right_joint7`，不改变关节符号或零位。
- 单位依据数值范围和采样节奏解释，源 CSV 本身没有单位字段。
- `gripper` 原值保留，未推定其与两个指关节的转换；继续采用理想持绳点约束。

## 原样轨迹预检

原始记录四号关节最小为 −1.04899 rad，当前 URDF 下限为 −1.01 rad；265 个点越限，最大 2.23396°。严格导入被拒绝，见 [`import_report.json`](../../../build/demonstrations/nero_rope_right_original/import_report.json)。机器人原始采样路径没有发现超过 1 mm 的机器人/环境穿透；这不能抵消关节越限。

另建测试副本，将四号关节越限部分投影到模型下限，最大改动 0.03899 rad；其余关节与所有时间戳不变。模型限位没有放宽。**以下动力学结果均属于此副本，不代表原始记录原样通过。** 后续需确认实物与模型的关节范围或零位差异。

## 录制数据的控制处理

编码器数据包含重复保持值。直接二次微分并作为逆动力学加速度前馈，会造成持续限幅。机器人独立诊断（4.2 秒）中，原设置最大跟踪误差 27.50°；关闭该加速度前馈后为 0.54°。该诊断只隔离控制问题，不是绳索任务验收，见 [`controller_diagnostic.json`](../../../build/verification/nero_csv/controller_diagnostic.json)。

CSV 导入因此使用连续速度 PCHIP 位置参考、PD 与速度参考、重力/科氏力补偿。仿真力矩上限仍为 20 N·m，其他有效性门槛不变。原脚本基线继续使用原控制配置。

## 完整基线结果

配置沿用实测侧装支架、顶部相机、80 mm 木块、20 cm 垫台、84.5 cm 尼龙绳、20 mm 分段及 0.2 ms 步长。按 CSV 首姿重新生成右手持绳初态，绳子从未包绕的桌面展开形状开始；该绳形是仿真假设，尚未与录制现场确认。

| 指标 | 结果 |
| --- | --- |
| 数值有效 / 完整结束 | 是 / 是，11.494 秒 |
| 抽打命中 | 否，绳块接触冲量为零 |
| 最大关节跟踪误差 | 1.266° |
| 最大关节速度 | 3.050 rad/s |
| 最大绳端约束误差 | 1.216 mm |
| 最大穿透 | 0.816 mm |
| 绳段最前端 x | 0.679 m；木块近侧面 x=0.86 m |
| 记录 | 575 帧，完整覆盖运行，未在 500 帧截断 |

报告见 [`run.json`](../../../build/demonstrations/nero_rope_right_gravity/run.json)，可视回放见 [`baseline.html`](../../../build/verification/nero_csv/baseline.html)。之前保留的 `nero_rope_right_projected/run.json` 是加速度前馈导致的 3.82 秒失败诊断，不是完整基线。

在项目根目录打开 MuJoCo 状态回放：

```bash
conda activate nero_env
python replay_task.py --report build/demonstrations/nero_rope_right_gravity/run.json --loop
```

## 按计划推进残差探索

`archive/legacy_whip/refine_demonstration.py` 围绕限位内基线进行有限残差探索。首姿保持一致，沿用相同绳子、目标、控制和失败检查，不移动木块。每个候选都重新检查限位、解析峰值速度及路径碰撞；保存命中和失败样本。

| 第一轮候选 | 数值有效 / 命中 | 最近绳段中心到木块中心距离 |
| --- | --- | --- |
| 用时缩为 75% | 是 / 否 | 28.13 cm |
| 后段一号关节 +0.35 rad | 是 / 否 | 22.71 cm |
| 两者结合 | 是 / 否 | 14.48 cm |

第二轮尝试一号关节 +0.50/+0.55 rad 和用时 72%/75%，三个候选均有效但未命中；最近距离改善到 8.02 cm。随后用二号关节 −0.04/−0.08 rad 做两组横向对准检查。所有残差均在录制准备段后平滑加入，随后保持；它们属于改动后的动作，不能当作原样示教。+0.50 rad 相当于 +28.65°，并非微小角度修正。

```bash
python -m archive.legacy_whip.refine_demonstration \
  --demonstration build/demonstrations/nero_rope_right_gravity/demo.json \
  --output-dir build/verification/my_nero_residual_search --workers 2
```

用 `--family alignment` 或 `--family lateral` 选择后两轮参数，并分别使用新输出目录。机器可读汇总保存在 `build/verification/nero_csv/{residual_search,alignment_search,lateral_search}/summary.json`。

第三轮二号关节 −0.08 rad 的候选已数值有效并命中。其用时为原来的 72%，后段一号关节 +0.50 rad、二号关节 −0.08 rad（约 +28.65°、−4.58°），四号关节仍按前述限位投影。这是明显改动后的示教派生动作。

该次运行记录到绳块接触冲量 0.1310 N·s、接触时长 0.1022 秒、木块位移约 5.99 mm；无机器人直接碰块。最大关节速度 4.102 rad/s、跟踪误差 2.099°、绳端约束误差 2.030 mm、穿透 1.090 mm。首次命中约在 8.430 秒，处于末姿保持阶段，绳子仍在继续运动。位移与冲量仅对应保存的观察窗口，不能当作最终静止位移或强力击飞证明。

报告见 [`run.json`](../../../build/verification/nero_csv/lateral_search/joint2_m008/run.json)，[命中回放](../../../build/verification/nero_csv/refined_hit.html)。MuJoCo 原生回放：

```bash
python replay_task.py --report build/verification/nero_csv/lateral_search/joint2_m008/run.json --loop
```

该动作再完成两次 ±0.1° 初始关节扰动复测，两次均数值有效并命中。连同零扰动试验为 **3 次试验、3 次命中**；接触冲量为 0.1310、0.1340、0.1453 N·s，观察窗口内木块位移约 6.0、13.7、18.3 mm，均无机械臂直接碰块。小样本不能当作正式稳定成功率。汇总见 [`summary.json`](../../../build/verification/nero_csv/summary.json)。

原始脚本基线仍保留作为对照；启动这个右臂派生动作的物理仿真时需显式选择：

```bash
python run_task.py \
  --demonstration build/verification/nero_csv/lateral_search/joint2_m008/demo.json \
  --record-frames --output build/runs/nero_csv_right_hit.json
```

这属于有界参数探索，没有训练神经网络。原始关节范围、初始绳形、材料和实际抓持状态仍需核实；当前结果不足以完成材料比较或实物验证。

## 数据与验证状态

完整回归 **80 项通过**，日志为 `build/verification/nero_csv/pytest.txt`。已检查 11 次有效完整运行的状态有限性、时间单调性、场景哈希、完整记录覆盖和运行源码哈希。它们包括 9 种动作及最佳动作的两次扰动复测，详见 [`dataset_index.json`](../../../build/verification/nero_csv/dataset_index.json)。首次错误加速度前馈的失败诊断单独保留，不作为有效训练回合。

目前完成了“真实示教输入—限位检查—物理复现—残差参数探索—小样本复测”。没有创建独立训练/验证划分或训练策略网络。所有数据来自同一原始示教和同一材料场景，不能随机拆分相近帧来宣称泛化能力。下一阶段需要核实录制时的绳子与初态、处理原始四号关节范围差异，再扩展独立动作/目标条件和重复试验；三种材料完整比较、数值收敛与实物标定仍未完成。
