# 60 mm 木块：保持原动作的抽打复跑

> 历史参考：旧轨迹实验已停止，部分中间输出已裁剪；代表性案例与恢复说明见 [归档索引](../README.md)。以下结论保留其原实验语境。

## 条件变更

仅抽打木块改为 60×60×60 mm，保持原 80 mm、250 g 木块的密度：

`新质量 = 0.25 × (0.06 / 0.08)³ = 0.10546875 kg`。

密度仍为 488.28125 kg/m³，箱体自动计算的三个主惯量均为 0.00006328125 kg·m²。木块底面仍高于大桌面 20 cm，中心高 23 cm，顶面高 26 cm。水平位置不变；小台仍为 100×100 mm 顶面、200 mm 高。

尼龙绳仍长 845 mm、直径 8 mm、总质量 31.265 g、43 段。绳索刚度、阻尼、摩擦、接触参数、抓持约束、0.2 ms 步长及求解器不变。复跑逐组保留原关节轨迹、时长、控制器和限幅，没有重新优化动作。

`configs/scene.json` 的公共木块参数仍为 80 mm、250 g，仅在 `whip` 中添加尺寸和质量覆盖。套取生成模型的质量、惯量、碰撞尺寸、摩擦、初始状态、抓持约束和执行器限幅与变更前一致，已通过回归比较。

## 验证结果

沿用一次挥动离台标准：绳子造成接触、无机械臂直接碰块、准备阶段无有效碰块，木块离开顶面支撑并持续离台至少 0.2 s。空间判据仍由实际木块几何计算，不以接触或 5 mm 位移替代离台。

| 固定动作 | 原 80 mm 最大水平位移 | 新 60 mm 最大水平位移 | 原速度／力矩上限 | 新试验结果 |
|---|---:|---:|---|---|
| 右臂 CSV 派生参考 | 5.988 mm | **13.204 mm** | 5 rad/s、20 N·m | 有效，未离台 |
| 低位斜上挥 | 7.831 mm | **2.209 mm** | 8 rad/s、40 N·m | 有效，未离台 |
| 高速候选 | 9.500 mm | **11.875 mm** | 12 rad/s、80 N·m | 有效，未离台 |
| 默认左臂脚本 | 未作对应旧尺寸比较 | **0.033 mm** | 5 rad/s、20 N·m | 有效，未离台 |

四组完整试验均没有离台，持续离台时间均为 0。各组初始和动作开始时均在小台上，准备阶段接触冲量为 0，没有机械臂直接碰块。不同动作沿用不同限幅；较高限幅仍为未验证真机能力的仿真对照值。这是四条固定动作各一次零扰动复核，不是随机重复成功率评估。

## 初始支撑标记修正

首轮发现，60 mm 木块初始恰好贴合台顶时，NativeCCD 未生成零深度接触，导致初始支撑标记为假。已仅在 `t=0` 对未旋转、完整位于台面范围内、底面与台顶相差不超过 1 nm 的几何放置补充识别；后续动态支撑仍按实际接触判断。

未增加初始穿透、改变接触参数或放宽离台标准。修正后重新执行四组仿真，全部保存的 `qpos` 与首轮逐帧、逐位相同。首轮报告单独保留，不覆盖原 80 mm 报告。最新回归 **120 项通过**，保存状态回放检查通过；本轮没有执行 PPO 训练。

## 证据与运行

- 汇总：`build/verification/whip_60mm/summary.json`。
- 最终报告及状态：`build/verification/whip_60mm/verified/<动作名>/run.json`、`.npz`、`.scene.xml`。
- 测试：`build/verification/whip_60mm/pytest.txt`。
- 首轮：`build/verification/whip_60mm/first_pass_summary.json`。

旧冻结场景不会自动变成 60 mm；`archive/legacy_whip/resize_whip_target.py` 用于从冻结抽打场景生成同密度目标副本，保留动作与绳索初态。旧示教、CSV 和原模型均未覆盖。

在项目根目录查看位移最大的右臂试验：

```bash
conda activate nero_env
python replay_task.py \
  --report build/verification/whip_60mm/verified/csv_reference/run.json --loop
```

便携动画：`build/verification/whip_60mm/csv_reference.html`。它展示本轮未离台结果，不是任务成功视频。

重新执行相同物理试验并保存到新目录：

```bash
python run_task.py \
  --scene build/verification/whip_60mm/verified/csv_reference/run.scene.xml \
  --duration 11.6 --headless --record-frames \
  --output build/runs/whip_60mm_recheck.json
```
