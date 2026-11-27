# NERO 双臂 MuJoCo：绳索任务离线仿真

**运行环境已切换至 MuJoCo 4.0.0。** 后续开发使用项目内的 `.conda/envs/nero_mujoco4` Conda 环境，可用 `bash run_mujoco.sh <脚本及参数>` 自动选择该环境。五木块任务的新版动力学复算保存在 `build/mujoco4_upgrade/current_task/`，历史记录按各自报告的 `mujoco_version` 区分。

**当前开发方向：独立参数化挥鞭轨迹生成器 + CEM 自动优化。** 已停止原 CSV/C 轨迹微调。参数化 V1 已完成独立轨迹、完整动力学和评价接口，基本动作无越限/碰臂/桌边干涉，尚未命中木块；CEM/CMA-ES 尚未实现或运行。配置、命令和回放见 [参数化挥鞭 V1](docs/PARAMETRIC_WHIP_V1.md)，历史准备方案见 [参数化挥鞭计划](docs/PARAMETRIC_WHIP_PLAN.md)。

**旧实验已归档：** 脚本、配置和历史报告集中到 [archive/legacy_whip](archive/legacy_whip/README.md)；重复中间输出已裁剪。原始 CSV、代表性 A/B/C、候选 3 及小台消融对照保留。清单、备份与回归结果见 [清理报告](cleanup_reports/20261029/REPORT.md)。

**任务判定保持不变：** 默认仍要求木块实际脱离顶面支撑并持续离台，旧“接触”或 5 mm 位移通过记录不能视为离台成功。定义见 [单次离台任务](docs/WHIP_KNOCKOFF.md)。

**范围：** 不接 CAN、不调用 pyAgxArm、不控制真机。复用你 2026-10-15 已完成的 `nero_kinematics/08-01~08-04`，不改动旧代码。这是 **模型转换 + 仿真接口的第一版**，不宣称已经对真实 NERO 做动力学标定。

**任务目标：** 使用棉绳、尼龙绳、布条三类柔性物体，完成抽打及双臂甩绳包绕、将目标从直接抓取范围外拉回。最新抽打木块为 `60 × 60 × 60 mm`、105.46875 g，保持原密度；套取仍为 `80 × 80 × 80 mm`、250 g。已加入原生伺服控制、材料配置、六个场景生成器、脚本任务和失败检查；任务原型与物理标定的状态需分别验收。修改范围与参数依据见 [仿真计划](docs/SIMULATION_PLAN.md)，具体命令和限制见 [运行与验收](docs/RUNNING_TASKS.md)。

**当前布局：** 支架侧装双臂：二轴中心高于桌面 58.5 cm，两底座安装中心间距 20 cm，顶部相机高于桌面 63 cm。默认脚本的旧命中、套取及扰动复测记录见 [历史任务进展](docs/TASK_PROGRESS.md)，不能作为新约束下的首次前甩或离台成功证据。完整数值收敛和实物标定尚未通过。

**历史位移判据（已被离台目标替代）：** 5 mm 水平净位移仅在显式 `--whip-goal displacement` 比较模式下使用。默认目标是单次离台，旧“命中”或位移通过记录均不能视为离台成功。速度覆盖单独标记为仿真试验。详见[运行说明](docs/RUNNING_TASKS.md)。

已准备好模型时，在项目根目录运行 `conda activate /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4`，再执行 `python run_task.py`，即可打开默认尼龙绳抽打可视化；检查双臂静止保持用 `python run_demo.py --mode hold --duration 10`。无桌面环境加 `--headless`。抽打默认采用 20 cm 固定垫台和 84.5 cm 绳长，这些是可调仿真参数。

## 1. 目录建议

**窗口示教：** 执行 `python teach_whip.py --output-dir build/demonstrations/my_whip`，双击 TCP 绿色手柄后按住 Ctrl＋鼠标右键拖动，左臂自动求逆解跟随；也可用右侧 Control 滑块设置姿态。Space 记录，Enter 导出。再用 `python run_task.py --demonstration build/demonstrations/my_whip/demo.json` 进行绳索物理回放。操作和训练边界见 [示教录制说明](docs/DEMONSTRATIONS.md)。

**上位机示教：** `import_nero_csv.py` 可导入 `timestamp,j0..j6,gripper` CSV，显式指定左右臂、毫秒/秒和角度单位；预检越限与碰撞后使用相同回放入口。原始录制保留，限位内派生轨迹单独标记，详见[CSV 导入说明](docs/DEMONSTRATIONS.md)。

用户右臂 `rope.csv` 的限位内副本已完成物理复现；初次未命中，八组残差候选中找到一组有效命中，再通过两次小扰动复测。原样录制存在四号关节越限，不能将调整后的命中当作原样执行结果。数据副本位于 `data/demonstrations/`，证据和命令见 [CSV 验证结果](archive/legacy_whip/docs/NERO_CSV_RESULTS.md)。

```text
~/Workspace/rope/
├── nero_kinematics/            # 之前 FK / Jacobian / IK，不动
├── open_nero/                  # 官方双臂描述仓库，克隆后生成
└── nero_mujoco/               # 解压本项目到此
    ├── prepare_urdf.py
    ├── check_model.py
    ├── run_demo.py
    ├── control.py              # 原生伺服、模型配置与异常检查
    ├── build_scene.py          # 机器人、柔性体和立方体场景生成
    ├── rope_model.py
    ├── run_task.py
    ├── configs/                # 机器人、场景及三类材料 JSON 参数
    ├── tasks/                  # 抽打、套取动作与判定
    ├── validate_physics.py
    ├── validate_tasks.py
    ├── search_actions.py
    ├── render_task.py
    ├── tests/
    ├── requirements.txt
    ├── docs/SIMULATION_PLAN.md # 分阶段任务计划与材料参数依据
    └── build/                  # 自动生成，不能手改回源模型
```

## 2. 环境（Ubuntu）

```bash
conda activate /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4
python -m pip install -r requirements.txt
python -m pytest -q
```

项目固定使用 MuJoCo 4.0.0 和 Python 3.11 及以上版本。首次安装运行 `bash build/mujoco4_upgrade/upgrade.sh`。也可用 `bash run_mujoco.sh run_task.py --headless` 直接选择项目环境。`mujoco` Python 包运行无需 ROS2，但打开窗口需要桌面显示环境。

## 3. 下载官方双臂模型

```bash
cd ~/Workspace/rope
git clone --recurse-submodules https://github.com/agilexrobotics/open_nero.git
cd open_nero
git submodule update --init --recursive
```

⚠️ **官方 `open_nero` 默认分支为 `master`。** 官方 `dual_nero.urdf` 包含 `.dae` / ROS `package://` 路径 / 一处绝对开发者相机路径，因此不建议未经检查直接加载。

若你已有本地完整 Open Nero 仓库，跳过 clone，不要覆盖。

## 4. 转换双臂 URDF

```bash
cd ~/Workspace/rope/nero_mujoco
python prepare_urdf.py --open-nero ~/Workspace/rope/open_nero
```

如果自动查找 `nero/meshes` 失败，但你已有旧仓库的模型文件：

```bash
python prepare_urdf.py \
  --open-nero ~/Workspace/rope/open_nero \
  --nero-mesh-root ~/Workspace/rope/nero_kinematics/agx_arm_urdf/nero/meshes
```

生成 `build/dual_nero_mujoco.urdf`、`build/assets/*.stl`、`build/build_report.json`。

处理原则：**保留官方两臂关节、安装变换、惯性与 STL 碰撞模型**；临时移除 DAE visual（由 collision 模型作低保真显示）；将非手臂的 DAE collision 近似为简单 box 并在报告中逐条记录；手臂缺失碰撞 STL 则中止，不静默替代。由此构建的是 **低保真起步模型**，不能直接用于精确接触力、绳索碰撞或真实力矩预测。

## 5. MuJoCo 模型导入检查

```bash
python check_model.py --model build/dual_nero_mujoco.urdf --export-mjcf build/dual_nero_compiled.xml
```

检查是否加载成功、左/右各 7 个关节、qpos/dof 映射、link7 世界位姿、有限的动力学结果；同时可选导出 MJCF。若 MuJoCo 报 mesh/inertia/关节错误，**先修建模问题，不要强行将其视为有效动力学模型**。导出的 MJCF 仍需进一步补充控制器、碰撞过滤、材料和 site 才适合任务训练。

## 6. 双臂仿真演示（无真机连接）

以下入口使用已修复的原生伺服控制。零位、位置扰动和速度扰动保持已通过 10 秒测试；这不代表绳索任务已通过验收。

零位保持（先运行）：

```bash
python run_demo.py --mode hold --duration 5
```

小幅关节正弦（仅当 hold、关节/碰撞检查通过后）：

```bash
python run_demo.py --mode sine --duration 6 --amplitude-deg 2 --frequency 0.15
```

无图形界面服务器/CI 环境：

```bash
python run_demo.py --mode hold --duration 3 --headless
```

运行写入 `build/demo.csv` 和同名 JSON 验收报告，包括 14 个关节实测/期望角和左右 `grasp` site 坐标。当前使用原生位置伺服、速度反馈及模型前馈，配合 `implicitfast` 积分；前馈包含在执行器限幅内。旧版显式施力控制及错误标作 TCP 的 `link7` 日志已替换。**这不是 NERO MIT/SDK 硬件控制模式，也不验证真实扭矩能力。** 默认 20 N·m 仿真限幅是演示参数，不是厂家电机数据。所有首次运动只应在仿真执行。

## 7. 通过标准与后续工作

阶段 0 的验收项目（尚未全部通过）：

1. 双臂 URDF 可以加载且关节 `left_joint1..7`, `right_joint1..7` 全部存在；
2. 打印两个末端坐标及关节限位；
3. 零位保持无明显数值发散；
4. 正弦轨迹能运行且有 CSV；
5. 旧 08-02 FK 输出和新仿真单臂变换结果进行坐标系对齐后比较（**单臂 base frame 与双臂 world frame 不可直接数值对比**）。

已加入工具 site、分组控制、三类柔性模型及两项任务原型。分阶段门槛见 [验收标准](docs/SIMULATION_PLAN.md#分阶段修改与验收)，当前实测布局的证据在 `build/verification/measured_mount/`。旧布局的抽打与已包绕回拉诊断保留在 `build/verification/continuation/`，不能直接作为新布局验收。不得将模型内部一致性测试当作真机标定。

## 已知限制

- 旧版曾复现约 171° 偏差和初始凸包穿透；当前通过有记录的装配碰撞排除和原生伺服修复基础保持。直接打开原始 URDF 不会获得此控制循环。
- 当前已覆盖转换、扰动恢复、材料质量、场景重置、任务判定及短绳加载—卸载测试。任务成功、完整数值收敛与真实参数标定仍是独立门槛。
- 相机已移到固定支架顶部，腕部相机负载已移除；任务当前使用已抓持端点约束，未完成摩擦抓持和自主抓绳验收。
- 使用的碰撞模型来自厂家 STL，但并未进行高精度 contact 参数标定。非机械臂部分的 box 碰撞是临时代用品。

## 模型来源
- https://github.com/agilexrobotics/open_nero
- https://github.com/agilexrobotics/agx_arm_urdf
- https://mujoco.readthedocs.io/en/latest/XMLreference.html

首次前甩诊断与独立时序实验见 [FIRST_FORWARD_STRIKE.md](archive/legacy_whip/docs/FIRST_FORWARD_STRIKE.md)。已保存名义条件下的首次远端前甩命中；属于顶边擦击，邻近时序试验未命中，尚未获得稳定命中或更好的离台效果。原场景及套取案例保持不变。

桌边专项核查与 A/B/C 对照见 [TABLE_EDGE_INTERFERENCE.md](archive/legacy_whip/docs/TABLE_EDGE_INTERFERENCE.md)。上轮名义命中伴随桌边强接触；新的 C 在完整碰撞下消除了桌边有效接触，主前挥参考保持原样，首次前甩命中仍未完成。独立配置为 `archive/legacy_whip/configs/whip_table_edge.json`。

工具轴朝向的小角度动力学对照见 [WHIP_TOOL_AIM.md](archive/legacy_whip/docs/WHIP_TOOL_AIM.md)。夹爪几何前伸轴为 +Z，但当前绳柄点约束不锁定出绳方向。1.5° 绕基座转向使首甩远端距离约改善 2.1%，仍未命中，原 C 未替换。
