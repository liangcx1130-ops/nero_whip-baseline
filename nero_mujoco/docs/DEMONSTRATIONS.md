# 在 MuJoCo 中录制抽打示教

当前支持在原生可视化窗口中**拖动 TCP 目标，自动求逆解**，也可使用关节滑块。记录左臂关键姿态和每段时间，再在相同场景中执行绳索物理回放。右臂保持初姿；沿用侧装支架、顶部相机、80 mm 木块和抽打垫台。

## 启动录制

在有桌面显示的终端执行：

```bash
conda activate /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4
python teach_whip.py --material nylon --output-dir build/demonstrations/my_whip
```

目录必须尚不存在，避免覆盖示教。默认生成当前配置的抽打场景；也可用 `--scene path/to/whip.xml` 录制已有场景。材料和安装尺寸随后以场景快照为准。仅编辑参考姿态时移除绳子，使调整流畅；编辑窗口不执行动力学，也不代表动作已经可实现。

## 窗口操作

启动时已经记录第一帧，**不需要先按“开始录制”按钮**。移动到下一个姿态后按 **Space（空格键）**，才会记录该姿态；拖动过程中不会自动连续录制。

### 拖动 TCP 示教

1. 启动后自动选中左夹爪 TCP 的绿色手柄。也可按 **G** 重新选中、对齐目标并打开跟随；不用精确双击小球。G 不会删除已保存关键帧。
2. 鼠标放在中央三维画面内，先按住键盘 **Ctrl**，再按住**鼠标右键**，两者同时按住并移动鼠标。双击只是选择，普通左键拖动会转动视角。在当前视角的竖直平面移动使用 **Ctrl＋右键**，水平平面使用 **Ctrl＋Shift＋右键**。手势采用 [MuJoCo 原生鼠标控制](https://github.com/google-deepmind/mujoco/blob/main/doc/programming/samples.rst)。
3. 左臂通过阻尼最小二乘逆运动学跟随目标位置。目标到位后按 **Space** 记录；继续拖动并记录下一帧。

此版仅跟随 TCP **位置**，没有姿态旋转控制。手柄颜色变红表示逆解失败或检查到碰撞，机器人保留上一有效姿态；把目标移近后重试。拖动跟随采用小步更新、关节限位和采样碰撞检查，导出时还会检查完整关键帧路径。目标未到位时会拒绝记录，错误显示在终端。

窗口左下角显示当前目标是否选中、是否正在拖动、跟随是否关闭、目标是否受阻，以及已保存姿态数。若提示 `TCP NOT selected`，按 G；若只看到视角移动，检查是否同时按住 Ctrl 和右键；若目标变红，按 G 对齐后尝试小幅移动。

**T** 可开关 TCP 跟随。也可直接打开右侧 **Control** 调整 `left_joint1` 至 `left_joint7` 滑块（弧度），手柄会重新对齐实际 TCP。请拖动专用目标手柄；拖机器人本体施力不会成为逆解目标。

| 按键 | 操作 |
| --- | --- |
| Space | 保存当前姿态，时间增加一个设定段长 |
| `+` / `-` | 将下一段用时增加/减少 0.05 秒，初始 0.5 秒 |
| U | 撤销最后一个关键帧，恢复前一姿态 |
| P | 预览已保存姿态的运动，再按停止 |
| T | 开关 TCP 逆解跟随 |
| G | 重新选中 TCP 手柄、对齐目标并打开跟随 |
| Enter | 检查整条路径，导出 JSON、CSV 并关闭 |

首帧自动记录为已持绳初姿，不能删除。建议录制“准备—挥动—结束保持”；不同段可设不同用时。静止保持可连续记录相同姿态。每两个关键帧之间使用五次平滑插值，关键帧处速度为零，因此它是分段示教，**不是连续拖动采样**。超限速的段会拒绝记录，终端显示所需最短用时；增加段长再记录。

关闭窗口也会尝试保存至少两个关键帧。导出检查关节范围、解析峰值速度和每 2 ms 的机器人碰撞；它不能保证连续碰撞安全或绳子动态安全。若关闭时路径检查失败，保留 `draft.json` 原始姿态及错误，草稿不能直接执行。

## 物理回放

```bash
python run_task.py --demonstration build/demonstrations/my_whip/demo.json \
  --record-frames --output build/demonstrations/my_whip/replay.json
```

加 `--headless` 可无窗口执行。回放使用冻结的场景及网格哈希，拒绝场景、步长和分段覆盖；保留原生伺服、绳子动力学、接触、跟踪误差和失败检查。默认执行示教全长后保持一秒，不额外添加脚本回收动作。`demo.csv` 是 100 Hz 的**期望关节参考**；实际仿真状态保存在 `replay.npz`，不是同一种数据。

查看报告中的 `numerically_valid`、`completed`、`task_success`。没有命中仍会完整记录；`--require-success` 可将未命中视为命令失败。录制不会保证命中。

## 后续训练

本次实现录制、预检和物理复现，没有训练网络。拿到实际示教后，可将其作为初始动作，在仿真中扰动关键帧及用时，采集绳形、目标偏差和接触结果，再训练残差调整策略，并用独立试验验证。

[IRP 原论文](https://www.roboticsproceedings.org/rss18/p016.pdf)学习动作调整与绳索轨迹变化的关系，并迭代修正；单条示教回放不等于 IRP。其[官方代码](https://github.com/real-stanford/irp)使用旧版 `mujoco-py` 环境，本项目使用原生 MuJoCo Python 接口，训练组件仍需单独适配。材料标定和数值收敛的原有限制仍然适用。

## 导入 Nero 上位机 CSV

`import_nero_csv.py` 支持 `timestamp,j0,j1,j2,j3,j4,j5,j6,gripper` 格式。必须明确录制手臂、时间和角度单位；`j0..j6` 按顺序对应选定手臂的 `joint1..joint7`，不自动换符号、镜像或添加零位偏置。

```bash
python import_nero_csv.py /home/email/Downloads/rope.csv \
  --arm right --time-unit ms --angle-unit rad \
  --output-dir build/demonstrations/nero_csv_check
```

默认拒绝关节越限，并保存 `original.csv` 和 `import_report.json`。输出目录必须是新目录。若需要单独测试限位内副本，显式加 `--limit-policy project`，换一个输出目录；只投影越限采样，原始 CSV 不变，每个关节最大改动和原始越限状态都会记录。不能把副本结果当成原始数据原样执行结果。

导入保留完整采样时序，采用连续速度的 PCHIP 插值，避免将每个编码器采样都变成停顿关键帧。实现使用现有 NumPy，算法依据见 [PCHIP 官方说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)。插值不越过相邻采样的角度范围，解析检查段内峰值速度，并进行路径碰撞预检。

CSV 测量值可能包含重复保持和量化噪声。此类数据使用原生 PD、速度参考及重力/科氏力前馈，关闭对测量位置二阶差分得到的加速度前馈；脚本基线仍使用原有设置。两种控制模式都保留相同力矩、速度和跟踪误差检查。

导入场景从 CSV 首姿开始，绳端连接到所选手臂。当前 CSV 场景使用未包绕的桌面展开绳形；材料、绳长和木块沿用任务配置。`gripper` 原始读数保留，但不直接映射夹爪两个指关节，仍使用理想持绳点约束。初始绳形和真实夹持状态需另外核实。

成功导入后，用同一物理回放入口运行：

```bash
python run_task.py --demonstration path/to/imported/demo.json \
  --headless --record-frames --output path/to/imported/run.json
python replay_task.py --report path/to/imported/run.json --loop
```

记录不再限制为前 500 帧，超过 10 秒的示教也会保存完整运行状态。物理运行失败会保存截止失败时的记录，需检查报告中的 `completed`。

## 原始 CSV 姿态回放的动作速度

`replay_nero_pose.py --motion-speed 1.5` 将机器人 CSV 动作速度提高 50%，
动作时间缩短为原来的 2/3，在新时序下重新积分绳索动力学。
关节角采样、仿真步长、场景参数、准备过渡和末姿保持均不变；
这仍是外部指定机器人姿态的诊断回放，不验证力矩控制器执行能力。

```bash
python replay_nero_pose.py --csv /home/email/Downloads/rope.csv \
  --scene build/parametric_whip/v1_final/run.scene.xml \
  --motion-speed 1.5 --output-dir build/pose_replays/rope_csv_speed_150
python replay_task.py \
  --report build/pose_replays/rope_csv_speed_150/csv_motion.json --speed 1 --loop
```

输出目录必须尚不存在；默认 `--motion-speed 1` 保留原时序。
回放的 `--speed 1` 保持正常播放速度。

## 示教接口验证

MuJoCo 3.16 环境下，录制、导出及模拟窗口回调流程通过。TCP 扩展覆盖原生 mocap 扰动到 IK 跟随、另一臂保持、碰撞/逆解失败拒绝及恢复、两种输入方式录制。另用初姿附近 0.001 rad 的测试参考执行 1.1 秒尼龙绳物理回放，运行有效、完整结束，结果为未命中；它只验证接口，不是用户示教或训练结果。证据保存在 `build/verification/demonstration_smoke/`。当前会话无法连接 X11 显示，真实窗口交互尚未人工验收。
