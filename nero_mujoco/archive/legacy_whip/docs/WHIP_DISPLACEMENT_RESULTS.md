# 抽打位移判据与提速试验（2026-10-27）

> 历史参考：旧轨迹实验已停止，部分中间输出已裁剪；代表性案例与恢复说明见 [归档索引](../README.md)。以下结论保留其原实验语境。

## 判定与速度定义

新成功条件为：动作阶段第一次绳块接触后，到观察结束时木块的 **世界 XY 平面净位移至少 5 mm**，并且没有机器人直接碰块，运行数值有效且完整结束。默认阈值可通过 `--minimum-displacement` 调整。只接触不移动、接触前漂移、竖直沉降都不计成功。

报告保存 `cube_position_at_first_action_contact_m`、`cube_post_contact_horizontal_displacement_m` 和 `whip_run_settings`；历史报告不改写，其旧“命中”标签不能直接当成新判据结果。

速度倍率相对上一次右臂派生动作：该动作已经把原始 CSV 用时缩为 72%，并在后段加入一号关节 +0.50 rad、二号关节 −0.08 rad。`--speed-factor 1.05` 是在此基础上再快 5%，不是原始 CSV 的 1.05 倍。

试验均采用同一 80 mm 木块、84.5 cm 尼龙绳、点约束持绳、20 mm 分段、0.2 ms 步长、20 N·m 执行器力矩上限，以及从启动算起 **11.6 秒**的统一观察窗口。木块、材料、积分步长和位置限位不随倍率改变。

## 固定路径提速结果

| 相对速度 | 接触后水平净位移 | 运行有效 | 新判据结果 |
| --- | --- | --- | --- |
| 1.00 | 5.987 mm | 是 | 成功 |
| 1.02 | 0.083 mm | 是 | 位移不足；虽然发生接触，仍失败 |
| 1.05 | 0 mm | 是 | 无绳块接触 |
| 1.10 | 不适用 | 否 | 绳子与右臂穿透超过 4 mm，提前终止 |
| 1.20 | 0 mm | 是 | 无绳块接触 |

1.10 倍试验在约 7.059 秒失败，不能用其提前结束时的木块位置代替完整结果。1.20 倍参考峰值约 5.991 rad/s、实际关节峰值约 4.810 rad/s；其仿真速度上限显式设为 6 rad/s。这不是对真机允许速度的验证。

固定路径下，提速改变了绳子的空间轨迹和到达时间，因此没有出现速度越快位移越大的关系。为排除侧向擦过的影响，另在 1.05 倍速度下测试三组二号关节后段偏置 −0.06、−0.05、−0.04 rad，其他条件保持一致；属于重新对准后的派生动作。

| 1.05 倍下的后段二号关节偏置 | 接触后水平净位移 | 结果 |
| --- | --- | --- |
| −0.06 rad | 0 mm | 有效，无绳块接触 |
| −0.05 rad | 0 mm | 有效，无绳块接触 |
| −0.04 rad | 0.082 mm | 有效，但位移不足 |

本轮共八组运行，七组数值有效且完整结束，只有原速度对照通过位移标准。当前保留原速度作为已经验证的位移方案；较快动作需要进一步联合优化，不能直接用更大速度倍率替换。

回归 **98 项通过**。机器可读结果见 [`summary.json`](../../../build/verification/displacement_speed/summary.json)，日志见 `build/verification/displacement_speed/pytest.txt`。本轮同时核对了运行源码哈希、状态有限性、场景记录对应关系和判定条件；旧接触判据报告未改写。

可查看[原速度通过位移判据的回放](../../../build/verification/displacement_speed/base.html)和[提速 2% 接触但位移不足的回放](../../../build/verification/displacement_speed/faster_102.html)。

## 运行和复现

以下命令复现固定路径的 1.05 倍提速试验，其当前结果为未接触：

```bash
python run_task.py \
  --scene build/verification/nero_csv/lateral_search/joint2_m008/run.scene.xml \
  --speed-factor 1.05 --max-arm-speed 6 --minimum-displacement 0.005 \
  --duration 11.6 --headless --record-frames \
  --output build/runs/displacement_speed105.json
```

三组对准试验使用同一上位机导入基线重新生成，可以复现：

```bash
python -m archive.legacy_whip.refine_demonstration \
  --demonstration build/demonstrations/nero_rope_right_gravity/demo.json \
  --family speed_alignment --workers 2 \
  --output-dir build/verification/my_displacement_alignment
```

所有结果保存在 `build/verification/displacement_speed/`。本轮仍为离线仿真与有界参数探索，没有训练神经网络，也没有完成材料标定或数值收敛。
