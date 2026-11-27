# 运行与验收

旧挥鞭轨迹修补实验已经停止，相关命令仅用于历史复现，入口与配置见 [旧实验归档](../archive/legacy_whip/README.md)。当前后续开发采用 [独立参数化轨迹 + CEM 方案](PARAMETRIC_WHIP_PLAN.md)，尚未实现；以下核心仿真、回放及验收接口继续保留。

**最新目标覆盖下文旧位移标准：** 用户已要求一次挥动把木块抽离小台。`run_task.py` 默认 `--whip-goal knock_off`，严格定义见 [单次离台任务](WHIP_KNOCKOFF.md)。复现旧位移标准时须显式加 `--whip-goal displacement`；旧命中报告不等于新目标通过。

## 环境和基础修复

后续开发固定使用项目的 `.conda/envs/nero_mujoco4` Conda 环境和 MuJoCo 4.0.0，需要 Python 3.11 及以上版本。在项目根目录激活环境，或用 `bash run_mujoco.sh <脚本及参数>` 运行。历史报告中的 `mujoco_version` 记录当时的引擎版本，新版复算结果另存于 `build/mujoco4_upgrade/current_task/`。

```bash
conda activate /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4
python -m pytest -q
python check_model.py --export-mjcf build/dual_nero_controlled.xml
python run_demo.py --mode hold --duration 10 --perturb-deg 0.5 --headless
python run_demo.py --mode sine --duration 6 --headless
```

去掉 `--headless` 打开可视化。`run_demo.py` 会将输入 URDF 转为带原生位置伺服的模型再运行，不能通过直接打开原始 URDF 来执行同样的保持控制。参数在 `configs/robot.json`；原生 PD 的力矩限幅包含前馈力，数值仍是仿真假设。

`check_model.py` 已改为检查初始穿透并运行 10 秒受控保持；超过角度阈值、数值异常或仿真重置会报错。CSV 中的末端列改为真正的 `left_grasp/right_grasp` site，旧 `link7` 坐标不能当作相同含义比较。

## 生成六个场景

```bash
python build_scene.py --task all --material all
```

生成 `build/scenes/{whip,retrieve}_{cotton,nylon,cloth}.xml` 及同名 JSON 参数快照。XML 网格路径相对生成文件，网格仍来自 `build/assets/`。上游描述文件没有修改。

当前安装尺寸与相机配置见 [实测支架布局](MEASURED_LAYOUT.md)，验证状态见 [任务进展](TASK_PROGRESS.md)。抽打目标改为 60 mm、0.10546875 kg，中心为 `[0.90, 0, 0.68] m`，由原来的 20 cm 高、10×10 cm 顶面固定垫台支撑；套取保持 80 mm、0.25 kg，中心为 `[0.90, 0, 0.49] m`。抽打的尺寸和质量覆盖只保存在 `scene.json` 的 `whip` 中，公共参数保留套取原值。两者整个外接球均处于双臂保守抓取边界外。半径仍约 0.7845 m，球心随实测安装升高；进入边界不等同于最终可抓取，回拉还需通过 IK 与碰撞检查。历史冻结场景仍保留原尺寸，不会自动随配置改变。

抽打采用 0.845 m 自然下垂绳，依次准备、前送、下挥和回收。布条初始绕长度方向转过 90°，使窄边迎向挥动方向；仍保留方向相关弯曲及法向空气阻力。套取采用 1.5 m 开放 U 形，从身体前方悬链线起姿，依次前甩、收拢下放、降腕收紧、低位回拉，双手始终各持一端。三种材料均有 20 mm 标准模型的完整回拉记录，批量与物理验收状态另见任务进展。

生成器拒绝重叠动作时序、初态超过 1 mm 的穿透，以及 IK 路径中的机器人碰撞。可配置 `initial_shape: "catenary"` 测试悬空悬链线起姿，或为套取增加 `capture_start_s/capture_duration_s` 下放阶段；这些扩展尚不能保证任务成功。

个别转场的笛卡尔直线会经过 IK 奇异区域，造成关节速度尖峰。可对该阶段设置如 `capture_path_interpolation: "joint"`，在相同端点之间采用关节插值；手部路径将改变，仍执行碰撞预检。此选项不能同时要求全过程固定抓持方向。

场景以 `initial` keyframe 保存已抓持起姿。用任务入口启动可同时恢复起姿、初始化伺服、施加方向相关弯曲力和布条阻力。单独打开 XML 不能替代此流程。

## 运行任务原型

如需使用自己在 MuJoCo 中编排的抽打轨迹，先用 `python teach_whip.py` 录制，再用 `python run_task.py --demonstration path/to/demo.json` 回放。详细操作见 [示教录制说明](DEMONSTRATIONS.md)。这是录制与物理执行入口，尚未包含网络训练。

```bash
# 标准 20 mm 分段模型，运算量较大
python run_task.py  # 默认尼龙绳抽打，打开可视化窗口
python run_task.py --task whip --material nylon --headless --record-frames
python run_task.py --task retrieve --material nylon --headless --record-frames

# 40 mm 分段用于动作探索，结果需通过更细分段验证
python run_task.py --task whip --material nylon --segment-length 0.04 --dt 0.0002 --headless
```

替换 `--material` 为 `cotton` 或 `cloth` 切换材料。去掉 `--headless` 使用同一控制循环打开窗口。默认抽打 43 段，套取 75 段；带轴向自由度和闭环端点约束的模型可能明显慢于实际时间。可先查看保存状态的 HTML 回放。

使用 `--config path/to/config.json` 可按 `configs/scene.json` 格式生成自定义试验。使用 `--scene path/to/scene.xml` 则直接运行已有场景或冻结快照，不重新生成；任务和材料以快照为准，不能同时传入 `--config`、步长或分段覆盖。`run_demo_backup.py` 是保留的旧版备份，未参与本次验收，请使用 `run_demo.py`。

默认日志保存在 `build/runs/`，也可用 `--output path/to/run.json`。JSON 包含：

- `numerically_valid`：未触发状态、跟踪、抓持或拉伸失败检查。
- `completed`：是否运行到指定时长或明确的任务终止条件；查看 `termination` 区分。
- `task_success`：是否同时满足运行有效性和任务成功条件。
- 接触冲量、接触时刻、木块位移、抓持误差、角度误差、轴向应变，以及完整参数快照和运行代码哈希。

三项状态需要分别阅读。默认命令允许稳定但未命中的试验正常结束；使用 `--require-success` 可让任务失败也返回非零状态。数值、跟踪或初始穿透检查失败始终返回非零状态。

每次试验同时保存 `.scene.xml` 和 `.scene.json` 快照，后续重新生成公共场景不会覆盖它们；网格引用及哈希随快照保存。回放应使用运行报告中的 `scene_path`，以免公共场景被重建后与记录不匹配。

**历史位移比较模式 `--whip-goal displacement`：** 动作阶段第一次绳块接触后，到观察结束时木块的水平净位移至少 **5 mm**，并且没有机械臂直接碰块。竖直沉降和接触前漂移不计入。接触冲量 `0.0001 N·s` 作为排除无绳块接触的门槛。报告用 `cube_post_contact_horizontal_displacement_m` 记录判定值；此模式 `outcome` 为 `displaced`、`insufficient_displacement`、`no_rope_contact` 或 `robot_hit_cube`。默认离台模式成功为 `knocked_off_pedestal`，不同判据的报告不能混用成功率。

比较模式中使用 `--minimum-displacement 0.01` 可将阈值提高到 10 mm。观察窗口会影响净位移；比较动作时应使用一致的 `--duration`，给木块留出运动时间。抽打试验不会仅因机械臂回收后静止而提前结束。

套取判据保持原样：要求甩出后的接触、回拉期间指向机器人的接触冲量、最终可抓取以及无机器人直接碰块；到回拉开始时仍未将绳段中心线甩过立方体远侧面，提前判为 `cast_short`。前向范围按绳段两端计算，避免仅用几何中心漏算半段长度。

## 抽打提速

`--speed-factor 1.1` 表示动作执行速度提高 10%，不改变关节路径或物理积分步长。它会缩短动作时间；示教结束后的默认保持时间保留。`--duration` 始终表示实际仿真秒数，显式给出时不随速度倍率缩短。

这与 `replay_task.py --speed` 不同：回放速度只改变已有状态的播放节奏，不会改变机械臂动力学或木块位移。

```bash
python run_task.py \
  --scene build/verification/nero_csv/lateral_search/joint2_m008/run.scene.xml \
  --whip-goal displacement --speed-factor 1.1 --max-arm-speed 6 --minimum-displacement 0.005 \
  --duration 11.6 --headless --record-frames \
  --output build/runs/whip_speed110_displacement.json
```

上面的 1.1 倍是参数用法示例，该组合当前试验未通过绳子与右臂的穿透检查，不作为推荐动作。速度与位移对比见 [提速试验结果](../archive/legacy_whip/docs/WHIP_DISPLACEMENT_RESULTS.md)。

默认保留原模型参考速度上限 5 rad/s；提速后参考速度超过上限时，预检会拒绝。`--max-arm-speed 6` 是明确的**仿真速度上限覆盖**，不会修改 URDF 或真实机器人参数，也不代表真机可用速度。报告的 `whip_run_settings` 保存实际倍率、参考峰值、上限、位移阈值和覆盖标记。力矩上限及关节位置限位不随提速放宽。

碰撞穿透超过 4 mm、跟踪失败、手臂速度超出该次配置上限等试验仍判无效。提高速度不保证命中或位移增大，不应通过放宽穿透门槛把失败改成成功。速度/位移覆盖选项仅适用于抽打。

## 独立验证、批量试验和收敛检查

```bash
python validate_physics.py
python validate_tasks.py --trials 20 --workers 2
python validate_tasks.py --convergence --task whip --material nylon \
  --segment-length 0.04 --dt 0.0002 --duration 8 \
  --output build/validation/nylon_convergence
```

加载—卸载验证使用短直绳、零重力和已知端部力，将伸长量与线性弹簧预测比较，覆盖三种材料。这验证模型内部一致性，不能证明参数对应实际绳子。整绳下垂、弯曲、接触、摩擦和抓持仍需另外验收。

批量试验默认每类材料、每项任务 20 次，施加 ±0.1° 初始关节角扰动，包含失败样本并报告成功率。运行耗时取决于硬件与碰撞复杂度；不以短时冒烟代替完整批次。各材料使用相同固定动作，没有完整 IRP 网络或每次试验的独立调参预算。

收敛入口分别将步长和分段长度减半，对位移、接触冲量及绳索前向范围进行比较，并按材料坐标和实际时间对齐 50 Hz 的三维绳形、木块轨迹。绳形点误差上限 10 mm，木块轨迹误差上限 5 mm；记录截断也会判失败。`passed` 表示这些数值判据通过，`task_success_all_resolutions` 独立表示任务成功；稳定但未命中不能算任务验收通过。连续时间的高频形变、真实材料与摩擦抓持仍需独立验证。

## 保存状态与可视回放

已有状态记录也可在 MuJoCo 原生窗口中播放，无需重新计算动力学：

```bash
python replay_task.py --report build/verification/task_progress/retrieve_lower_fine_0/run.json --loop
```

这份记录对应 `retrieve_standard_success.html` 的标准尼龙绳套取演示。鼠标可调整视角；Space 暂停/播放，R 重播，左右方向键逐帧查看。`--speed 0.5` 半速播放，`--check` 只检查状态及场景哈希，不打开窗口。窗口播放需要可访问的桌面显示。

`--record-frames` 生成同名 `.npz` 状态序列。可在支持 EGL 的无桌面环境生成 HTML 动画和首帧 PNG，无需额外图像库：

```bash
MUJOCO_GL=egl python render_task.py \
  --scene build/runs/whip_nylon_0.scene.xml \
  --recording build/runs/whip_nylon_0.npz \
  --output build/runs/whip_nylon.html
```

回放检查 XML 哈希与录制是否匹配。重新生成后场景发生变化，需要重新录制。HTML 是状态回放；任务成功与否以对应运行报告为准。

## 物理简化与剩余限制

- 当前用点约束连接已抓持的端点，尚未验证摩擦夹持、滑移和自主抓绳；立方体没有绑定约束或任务执行器。
- 尼龙轴向刚度、三种材料的阻尼、弯曲、扭转与摩擦均有待标定。厂家高载荷伸长数据未直接外推至本任务的低载荷。
- 为抑制细绳段的高频转动，加入按段质量和长度平方缩放的转动惯量正则项。该项是数值假设，需随分段与步长一起检查。
- 阻尼按 20 mm 参考段长换算，轴向刚度按实际段长换算，抓持局部碰撞排除采用约 8 cm 固定物理长度。圆绳细分到绳径以下时，还排除直绳胶囊体端帽造成的相邻材料段假重叠；非相邻绳段自碰撞仍保留，具体排除范围记录在快照中。
- 当前腕部相机已移除，支架和顶部相机使用简化碰撞包络；其外形和相机内外参尚未精确标定。任务碰撞的 1 ms 接触响应属于数值假设，需通过更细步长检验。
- 布条是具有宽度、方向相关弯曲及简化法向空气阻力的分段带，不是完整织物模型。
- 机器人碰撞排除仅覆盖配置中列明的装配凸包重叠；全工作范围的几何精度、动态绳索缠绕和实际任务成功率仍需分别验证。
- 当前动作是有碰撞预检的 IK 路径和脚本基线，未实现 IRP 学习、真实材料标定或真机控制。

`search_actions.py` 提供固定 4 组候选的离线动作搜索，逐个保留成功或失败报告；`--clamped` 用于比较夹紧端点约束与点约束。候选通过不等于已通过细化和重复性验收，不会自动覆盖默认参数。实验配置也可指定抓持方向约束，但位置可达不保证该方向可达，生成器会明确拒绝不满足 IK 或碰撞条件的路径。

## 首次前甩的独立判定

使用 `archive/legacy_whip/configs/whip_first_forward.json` 运行独立对照，或在包含显式 `first_forward_window_s` 的冻结场景上选择 `--whip-goal forward_hit`。它要求首次阶段的实际正 X 远端接触；回扫或碰撞后反弹不算成功。离台通过 `knock_off_success` 另行报告。名义命中、时序敏感性、图表和运行命令见 [FIRST_FORWARD_STRIKE.md](../archive/legacy_whip/docs/FIRST_FORWARD_STRIKE.md)。

## 桌边干涉的 A/B/C 复现

```bash
python -m archive.legacy_whip.table_edge_experiment --experiment-config archive/legacy_whip/configs/whip_table_edge.json \
  --experiment C --output-dir build/verification/table_edge_rerun/C
```

选择 A 运行原参考，B 临时禁用绳索—大桌面碰撞且只作诊断，C 使用蓄势方向修正并保持原有全部碰撞。报告分别给出 `layer_1_success` 和 `layer_2_success`，最终 `task_success` 要求两层均通过。当前 C 仅通过桌边干涉这一层。参数、接触证据及限制见 [TABLE_EDGE_INTERFERENCE.md](../archive/legacy_whip/docs/TABLE_EDGE_INTERFERENCE.md)。

## 末端工具轴朝向对照

```bash
python -m archive.legacy_whip.run_aim_experiment --config archive/legacy_whip/configs/whip_tool_aim_selected.json \
  --output-dir build/verification/whip_aim_rerun --workers 2
```

该命令比较原 C 与 1.5° 绕夹爪基座转向，保持物理参数和 C 蓄势。完整角度扫描用 `whip_tool_aim_comparison.json`。角度改善、TCP 自然位移和实际绳索距离分别报告；当前没有有效命中，不能作为任务成功轨迹。定义及结果见 [WHIP_TOOL_AIM.md](../archive/legacy_whip/docs/WHIP_TOOL_AIM.md)。
