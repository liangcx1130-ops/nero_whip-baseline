# 实测布局下的任务推进

**最新目标：单次挥动离台。** 已实现顶面支撑、旋转包围盒、连续离台时间和单次阶段的检查。下文接触/位移次数仍为历史指标，不代表离台成功。优化记录见 [单次离台任务](WHIP_KNOCKOFF.md)。

**最新尺寸复跑：** 抽打改为 60 mm、105.46875 g，套取仍为 80 mm、250 g。四组原动作均有效但未离台；最大位移 13.204 mm，回归 120 项通过。详见 [60 mm 验证结果](../archive/legacy_whip/docs/WHIP_60MM_RESULTS.md)。以下原尺寸报告保留历史含义。

**末端下压：** 小台仍高 20 cm。原右臂参考加肩部俯仰偏移后，实际末端可下降约 2.2 cm 并碰块，但首次接触仍为回扫、最大位移 3.431 mm；更大的两档俯仰下压未命中。此版本已单独导出，未当作比原基线更好的动作。详见 [下压验证](../archive/legacy_whip/docs/WHIP_DOWNWARD_TCP.md)。

**历史位移阶段（2026-10-27）：** 当时采用接触后水平净位移 5 mm 的阈值，现仅保留为 `--whip-goal displacement` 比较模式。当前默认采用单次离台标准，以下历史次数不等于离台通过。运行方法见 [运行与验收](RUNNING_TASKS.md)。

历史位移阶段测试了原速度及 2%、5%、10%、20% 提速，并补测三组 5% 提速的对准修正。原速度净位移约 5.99 mm，通过当时的位移标准；其余未达到该标准或未通过穿透检查。当时回归 98 项通过，详见 [位移与提速结果](../archive/legacy_whip/docs/WHIP_DISPLACEMENT_RESULTS.md)。

本轮保留侧装双臂和顶部相机，移除腕部相机；安装尺寸仍为二轴高于桌面 58.5 cm、底座安装中心距 20 cm、相机高于桌面 63 cm。以下均为离线脚本原型，不是实物标定结果。

用户后来提供右臂上位机 `rope.csv`。已加入完整采样轨迹导入，原始数据因四号关节越限被拒绝；限位内副本可完整执行，但在原木块位置未命中。后续八组有限残差候选中，一组数值有效并命中，两次小扰动复测也命中，共 3/3，属于修改后的动作。最新代码回归 80 项通过，尚未训练网络。此结果与下面的左臂脚本成功基线分别记录，详见 [Nero CSV 验证](../archive/legacy_whip/docs/NERO_CSV_RESULTS.md)。

## 抽打

原先 20×20 cm 的垫台顶面在木块前方突出 6 cm，绳子先撞垫台边缘。将支撑面改为 10×10 cm 后，保持 20 cm 高度和 84.5 cm 绳长，已经恢复真实绳块命中。木块仍为独立自由刚体，未绑定到支撑柱。

| 验证 | 分段／步长 | 结果 |
|---|---|---|
| 棉绳、尼龙绳、布带各 3 次 ±0.1° 扰动 | 20 mm／0.2 ms | 9 次均数值有效并命中 |
| 尼龙绳 20 次 ±0.1° 扰动 | 20 mm／0.2 ms | 20 次均数值有效并命中 |
| 尼龙绳减半步长、减半分段 | 完整动作 | 三种分辨率均命中，标量差异在门槛内；三维绳形仍未收敛 |

减半步长的绳形最大差异约 41 mm，减半分段约 57 mm，超过 10 mm 门槛。重复命中不能代替数值收敛或真实材料标定。木块位移很小，当前结果证明接触命中，未证明强力击飞。

证据：[三材料复测](../build/verification/task_progress/whip_repeat/summary.json)、[尼龙绳 20 次试验](../build/verification/task_progress/whip_nylon_20/summary.json)、[收敛检查](../build/verification/task_progress/whip_convergence/convergence.json)。

## 开放 U 形套取

起姿改为身体前方的自然悬链线，避免绳子从支架后方甩出。双手始终各持一端；通过前甩、收拢下放、回拉操作，依靠真实接触移动木块。生成器支持独立的捕获前伸距离，及可选的降腕收紧阶段；不改变木块绑定关系和成功阈值。

40 mm 探索模型已从未包绕状态完成完整任务：初始目标在直接抓取范围外，甩出后产生接触，回拉具有指向机器人的接触冲量，最终候选抓取位置通过 IK 和碰撞检查。一次零扰动及三次 ±0.1° 扰动复测均通过。

最初同一动作在 20 mm 模型中滑脱，木块只回到约 0.78 m。新增“先降腕收紧，再低位回拉”后，夹绳端点在正式回拉时保持在桌面以上约 5～7 cm，低于木块 8 cm 的上沿，避免从上面提走绳子。该动作已设为默认套取基线，绳长为 1.5 m。

| 20 mm／0.2 ms 验证 | 样本 | 结果 |
|---|---|---|
| 尼龙绳 | 零扰动 1 次，±0.1° 初始关节扰动 2 次 | 3 次均有效回拉，目标 x 从 0.90 m 到约 0.340 m |
| 棉绳 | 零扰动 1 次 | 有效回拉，最终 x 约 0.342 m |
| 布带 | 零扰动 1 次 | 有效回拉，最终 x 约 0.349 m |

上述均从未包绕起姿开始，目标初始不可直接抓取；结束时通过候选抓取位置 IK 与机器人碰撞检查，且没有机器人直接碰块。小样本检查不能当作每种材料的稳定成功率；尚未完成套取每组 20 次扰动或套取完整收敛验收。

动作优化主要针对尼龙绳，其余材料复用同一动作；当前样本数和优化预算不同，不据此比较材料优劣。

尼龙绳标准证据：[零扰动](../build/verification/task_progress/retrieve_lower_fine_0/run.json)、[扰动 1](../build/verification/task_progress/retrieve_lower_fine_1/run.json)、[扰动 2](../build/verification/task_progress/retrieve_standard_nylon_2/run.json)。另有[棉绳](../build/verification/task_progress/retrieve_standard_cotton_0/run.json)和[布带](../build/verification/task_progress/retrieve_standard_cloth_0/run.json)结果。

证据保留在 [`build/verification/task_progress/`](../build/verification/task_progress)。可查看[标准尼龙绳套取回放](../build/verification/task_progress/retrieve_standard_success.html)和[抽打回放](../build/verification/task_progress/whip_success.html)。较早的[粗模型回放](../build/verification/task_progress/retrieve_coarse_success.html)只对应其自身配置。当前尚未宣称完整数值收敛或整套项目验收完成。

## 运行与限制

```bash
conda activate nero_env
python run_task.py --task whip --material nylon
python run_task.py --task retrieve --material nylon
```

使用 `cotton` 或 `cloth` 切换材料；无桌面环境加 `--headless`。该控制器是脚本基线，尚未接入视觉反馈或 IRP 学习。端点约束是理想抓持，真实摩擦抓持与材料参数仍待标定。

抓持附近的碰撞排除以 8 cm 为目标，但按整绳段向上取整，实际长度可多出不足一段；材料目标值和实际值都保存在快照中。细化时该近似也需继续检查，不能把当前成功当作已经完成物理精度验证。

## 验证文件隔离

收敛试验现在将生成模型放在输出目录的 `models/` 内，运行报告和冻结快照单独保存，并在开始时固定场景配置，避免与批量试验共用可覆盖的模型文件。相关回归检查也确保短时冒烟不能被标为完整任务验收。

脚本基线验证当轮的完整回归为 45 项通过；当时六个默认模型与对应成功试验的物理参数数组核对一致，套取记录的运行源码哈希对应当轮版本。机器可读结果见 [summary.json](../build/verification/task_progress/summary.json)，测试日志见 [pytest.txt](../build/verification/task_progress/pytest.txt)。后续示教功能与最新回归另见上面的 CSV 验证，旧报告仍对应自己的冻结场景及源码哈希。桌面交互窗口未做人工验收，已生成 EGL 离屏回放。
