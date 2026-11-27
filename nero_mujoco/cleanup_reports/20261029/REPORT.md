# NERO 旧挥鞭实验清理报告

已完成安全清理；未修改旧轨迹、MuJoCo 物理参数或控制器参数，未实现新优化器。保留核心仿真入口和全部测试，将旧实验入口移出项目根目录。清理前后均为 **178 passed、0 skipped**。

## 1. 备份与清理边界

Git 无法使用：`.git` 是空的只读目录，`git status --short` 返回“不是 git 仓库”。因此没有把任何文件视为已提交、无用户修改或可随意删除。

独立完整备份：`/tmp/nero_cleanup_20261029/project_before.tar`，3,602,810,880 字节。备份内 4,620 个普通文件的 SHA-256 均与清理前清单一致。元数据见 [backup.json](backup.json)，完整清理前清单见 [before_inventory.json](before_inventory.json)。每次删除/移动前还核对当前文件哈希，保护扫描后发生的修改。

只按审阅清单逐文件删除；没有执行 `git clean`、未筛选的递归删除、模型重建或参数调整。源代码与未知文件没有被归入永久删除清单。`/tmp` 不是永久归档位置；备份保留在项目外且与项目位于同一磁盘，项目缩小不代表整个磁盘已经释放相同空间。

## 2. 删除与归档清单

完整删除清单：[deleted_files.txt](deleted_files.txt)，共 **2,270 个文件，2,861,787,864 字节**。逐文件分类、哈希、生成证据及保留理由见 [file_plan.json](file_plan.json)，依赖图和配置/路径字面量见 [dependencies_before.json](dependencies_before.json)。

| 从工作项目移除的生成物 | 数量 |
|---|---:|
| 中间轨迹/状态 CSV | 237 |
| 重复运行报告、参数快照等 JSON | 1,075 |
| 重复实验场景 XML | 559 |
| 重复仿真状态 NPZ | 337 |
| 逐点接触等压缩日志 GZ | 59 |
| 完全相同的 HTML 渲染副本 | 3 |

XML 删除仅限旧实验输出目录中的独立生成快照，**未删除核心 URDF、MJCF、网格资产或 `build/scenes/`**。删除依据是运行报告/manifest schema、生成逻辑和输入依赖闭包，而非文件名。被删文件均可按备份恢复。

另外 **30 个文件仅迁移，不是销毁**：16 个旧实验 Python 模块、6 个实验配置、8 份历史报告，集中到 [archive/legacy_whip](../../archive/legacy_whip/README.md)。完整源/目标映射见 [archived_files.tsv](archived_files.tsv)。

16 个模块为：`aim_whip`、`analyze_aim_whip`、`analyze_table_edge`、`analyze_candidate3`、`diagnose_candidate3`、`diagnose_forward_strike`、`first_forward_experiment`、`lower_whip`、`optimize_knockoff`、`refine_demonstration`、`report_target_layout`、`resize_whip_target`、`run_aim_experiment`、`search_target_layout`、`table_edge_experiment`、`table_edge_layout`。这些模块有相互导入、测试依赖或通用函数，因此没有当作无依赖死代码删除。

三份 HTML 经完整 SHA-256 相同后去重，文档改用保留版本：

- `whip_lower_tcp/original_reference.html` → `whip_60mm/csv_reference.html`。
- `first_forward/first_forward_hit.html` → `table_edge/previous_candidate_interference.html`。
- `first_forward/baseline.html` → `table_edge/A_original.html`。

以上 HTML 路径均相对 `build/verification/`。

## 3. 保留的研究资料

完整逐文件清单：[retained_references.tsv](retained_references.tsv)。为保持哈希、测试和回放，代表场景继续保留原路径：

| 参考资料 | 保留位置 |
|---|---|
| 原始录制及来源元数据 | `data/demonstrations/nero_right_rope.csv`、`.json` |
| 所有已有示教，含可能人工录制内容 | `build/demonstrations/`，不删 |
| 原 C 与原固定目标 | `build/verification/table_edge/final/C_selected/` |
| A/B 完整碰撞与禁桌面对照 | 同目录 `A_original/`、`B_original_no_table/` |
| 名义命中的强桌边干涉案例 | 同目录 `A_previous_candidate/` |
| 候选 3 原始搜索记录 | `build/verification/target_layout_search/candidate_03/` |
| 候选 3 完整/禁小台对照及高频状态 | `build/verification/candidate3_diagnostic/`，完整保留 |
| 原首次前甩对照 | `build/verification/first_forward/final/{baseline,selected}/` |
| CSV、60 mm 木块、下压代表性参考 | `nero_csv/lateral_search/joint2_m008/`、`whip_60mm/verified/csv_reference/`、`whip_lower_tcp/{baseline,pitch_03}/` |
| 朝向对照代表 | `whip_aim/final/base_fixed_1.5/` 和 `whip_aim/diagnostics/` |
| 原断言使用的可选对照、示教输入及网格 | 按依赖闭包保留，见 `dependencies_before.json` |

表中最后四行简写的实验路径相对 `build/verification/`。必要汇总、异常审计、历史源码快照保留，未把旧命中、禁碰试验或有越限案例晋升为成功基线。

## 4. 暂留或可能废弃的文件

完整清单：[uncertain_files.tsv](uncertain_files.tsv)。清理前分类为 A 114、B 335、C 2,270、D 1,901，合计 4,620；这是对清理前文件的分类，新增清理报告不在该基数中。

- `run_demo_backup.py`：未被导入，但 Git 不可用且来源/用途未知，保留原字节。
- `build/continuation/`、`build/verification/continuation/`、`task_progress/` 及旧 `build/search*`：混有双臂套取、布局、校验或旧脚本资料，本轮不能将其整体判为废弃单臂实验，暂留。
- 无逐运行输入证据的组级 HTML、PNG、JSONL、日志：不凭名称删除。其中部分在历史报告中有参考价值，后续可按具体输入关系继续归并。
- `.omx/`、`.codex/`、`.agents/`、`.aws/`、空 Git 元数据及用户配置：不在实验清理范围内；Python/pytest 缓存保留，测试会重新生成。

历史汇总 JSON 仍保留已裁剪中间文件的溯源路径，不作为当前运行输入。相应 Markdown 的失效文件链接已改为明确的历史裁剪说明；旧全量绘图若需要这些中间文件，先从备份恢复。

## 5. 文件数与空间

| 指标 | 清理前 | 清理后 |
|---|---:|---:|
| 文件数，含隐藏文件和缓存 | 4,620 | 2,402 |
| 全项目逻辑文件字节 | 3,593,291,294 | 738,088,287 |
| 逻辑大小（GiB） | 3.3465 | 0.6874 |

净减少 **2,855,203,007 字节（79.46%）**；删除量与净变化不同，因为归档包入口、审计清单和验证日志是新增文件。统计包含清理报告自身，采用逐文件大小求和；不是稀疏文件或块分配口径。清理前 `du -sh .` 约 3.4G；清理后块分配为 745,185,280 字节。备份另存项目外，占同一磁盘约 3.60 GB，未计入项目缩减。精确统计见 [summary.json](summary.json)。

## 6. 引用修改与回归

引用修改详见 [execution.json](execution.json) 和 [逐行差异](reference_changes.diff)：

- 10 份测试文件的旧模块导入改为 `archive.legacy_whip.*`，配置路径改为 `archive/legacy_whip/configs/`；全部测试函数和断言保留。
- 归档模块之间的导入显式更新；项目根路径取 `control.ROOT`，源码哈希按迁移后文件位置计算，避免归档目录被误当根目录。
- README、运行说明、参数化方案和历史报告链接更新；归档入口使用 `python -m archive.legacy_whip.<模块>`，无 `sys.path` 注入或兼容包装。
- 6 份迁移配置内容逐字节不变；`run_task.py`、`RopePhysics`、控制器、FK/IK、轨迹插值、场景定义、安全检查及模型资产保持原字节。详细校验见 [preservation.json](preservation.json)。

| 验证 | 结果 |
|---|---|
| 清理前后 `python -m pytest -q` | 均 178 passed，0 skipped |
| 测试静态约束 | 120 个测试函数保留，406 条断言 AST 完全一致 |
| 核心源文件、配置、模型、资产、原 CSV 等 | 93 个选定关键文件哈希不变；其余非计划修改亦无异常 |
| `check_model.py --model build/dual_nero_mujoco.urdf` | 双臂关节映射、模型导入、10 秒原生伺服保持通过；最大误差约 2.461e-10 rad |
| `run_demo.py --mode hold --duration 3 --headless` | passed，峰值误差约 6.05e-13° |
| 0.25 秒原 C 接口/碰撞烟测 | 1,250 步对应 1,250 次 `RopePhysics.apply`；555 个正力绳桌接触样本，4,772 个木块—小台接触点样本 |
| 碰撞与支撑 | 绳索对桌面/小台/木块碰撞掩码均启用，木块初始受小台支撑 |
| 候选 3 `replay_task.py --check` | 450 帧保存状态成功加载；未重新跑动力学或打开 GUI |
| 静态/入口检查 | 66 个 Python 文件编译通过，15 个归档 CLI `--help` 通过；当前核心代码不导入归档实验包 |
| Lint / typecheck | 仓库未配置对应工具，本轮未新增依赖；以编译、导入检查及回归补充 |

烟测不是完整挥动约束验收或真实硬件验证。核心测试未删除，未放宽成功标准、限位、穿透、安全检查或控制限幅。验证证据见本目录 `test_results.json`、`model_check.txt`、`hold.json`、`scene_smoke_checks.json`、`replay_check.txt`、`static_checks.json`。

清理采用明确分开的 [计划写作](PLAN.md) / [复核](REVIEW.md) 阶段。原生审阅子代理因当前账号不支持所配置模型未能运行；本报告不声称独立代理或 OMX 共识批准。已完成死输出清理、精确重复渲染去重和引用修复；没有额外命名/架构重构。原有显式失败记录和受测回放兼容分支保留，无新增吞错 fallback。

## 7. 新参数化方案可复用接口

| 需求 | 可直接复用的模块/接口 | 仍需后续开发 |
|---|---|---|
| 参数化任务空间轨迹 | `tasks/common.py:smoothstep`；`demonstrations.py:reference_slopes/sample_reference/validate_path`；MuJoCo site FK | 关键姿态到完整参考、6 维参数契约与阶段时序 |
| 连续 IK | `tasks/common.py:ik_position`，支持位置和单工具轴方向；MuJoCo Jacobian | 上一解热启动、肘部偏好/限位裕量与跳支拒绝，不等同完整姿态 IK |
| MuJoCo 轨迹执行 | `run_task.py:run_scene`、`tasks/whip.py:target_at`、`RobotController.apply`、`step_checked`、快照与 demonstration 格式 | 适配新生成器输出，不改变物理或力矩参数 |
| 绳索状态与约束采集 | `RopePhysics`、`EnvironmentRecorder`、`TargetSearchRecorder`、`ForwardStrikeMonitor` | 动态阶段边界、有符号有效水平冲量与更轻量批量指标 |
| 木块击落判定 | `tasks/whip.py:PedestalMonitor/outcome` | 保留支撑丢失持续时间、绳索因果性和数值有效性门槛 |
| 表面距离/轨迹包络 | 归档 `aim_whip.capsule_box_distance`、`first_forward_experiment.peak_reference_acceleration`、`optimize_knockoff.stroke_kinematics` | 新生成器需要时再作小范围公共接口整理；本轮未拆分或删除 |
| CEM 评估调度 | `search_actions.py` 的进程隔离模式、`run_scene` 报告/种子、NumPy；`validate_tasks.py` 的轨迹收敛比较 | 采样/精英更新、检查点、可行性优先排序；现有项目没有 CEM 实现 |

接口设计继续以 [PARAMETRIC_WHIP_PLAN.md](../../docs/PARAMETRIC_WHIP_PLAN.md) 为参考。本轮结束于已验证的清理状态，没有继续修补旧轨迹或开始优化。

## 按文件恢复

先恢复到项目外暂存目录，再核对清单和哈希，避免覆盖后续新开发：

```bash
mkdir -p /tmp/nero_cleanup_restore
# 示例：恢复某一个已删除文件到暂存树，具体路径取 deleted_files.txt
# tar -xf /tmp/nero_cleanup_20261029/project_before.tar \
#   -C /tmp/nero_cleanup_restore nero_mujoco/build/verification/某案例/run.npz
```

备份包含全部清理前内容，并非只有删除文件；`before_inventory.json` 保留原始校验值。备份没有被删除或自动回写项目。
