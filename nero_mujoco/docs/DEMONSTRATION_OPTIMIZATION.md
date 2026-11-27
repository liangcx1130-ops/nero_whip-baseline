# 保留 Nero 示教流程的挥鞭优化

目标：在不移动目标、不改变材料、绳长、碰撞、步长或执行器限幅的条件下，保留原始 `rope.csv` 的举手、后拉、前挥顺序，搜索首次前甩命中。允许修改初始绳形；仅在 t=0 设置绳形，之后连续积分，不重置绳索。

## 实验计划

1. 冻结原始 CSV 和 V1 全碰撞场景；所有候选另存，源文件做 SHA256 检查。
2. 维持 1.5 倍动作速度。原始录制约 0–6 s 举手、6–7 s 后拉、7–8.6 s 前挥；首次前甩验收窗口固定为原始时间 7–9 s，除以 1.5 转换到仿真时间。此分段是轨迹识别的操作定义。
3. 原始 J4 越限最多 0.03899 rad。派生参考将该关节最低值修正到模型下限内 0.01 rad，记录改动，不修改模型范围。
4. 原始编码器保持/量化导致 1.5 倍参考峰值速度达 5.392 rad/s，超过原 5 rad/s 限制。以原始时间 20 ms 重采样 PCHIP，保留首末姿及总时长；每个候选记录对全部原始采样的重建误差，超过 0.03 rad 拒绝。
5. 以示教为中心，原始 6 s 前不加入搜索残差；之后平滑加入有限 J1/J2/J3/J5/J6 偏置及 J2 相位调整。初始绳索为零速度、零轴向应变直线，角度从世界 +Y 向 +X 在 0–90° 内变化。
6. 每个候选先通过参考限位、5 rad/s 速度和机器人路径碰撞预检，再运行原生有界伺服及绳索动力学。测量远端绳段到木块的表面距离，用原生步长实际接触、方向和首次回向锁存判定命中。
7. 先比较绳形和少量方向种子，再围绕优选做有界随机细化。保留全部失败；最终候选复跑并做小扰动检查。若未命中，交付最近的有效候选及明确差距，不宣称成功。

## 验证与运行

```bash
python -m pytest -q tests/test_optimize_nero_demonstration.py
python optimize_nero_demonstration.py \
  --output-dir build/demonstration_optimization/search_01 --budget 32 --workers 4
```

`summary.json` 按分数列出候选；每个目录保存参数、原始/派生参考、冻结场景、报告和回放状态。首次前甩命中与击落分开报告。绳臂、小台、桌棱接触和实际软限位越界另列；默认清洁命中不允许前三类接触，实际越界超过 0.01 rad 不晋升。该容差只是诊断筛选，不是硬件限位验证。

测量 CSV 使用原项目已建立的控制方式：PD、速度参考、重力/科氏力补偿，关闭位置二次差分加速度前馈；不改变伺服增益和力矩上限。原始姿态驱动回放与控制器执行派生动作分别保存，不混作同一实验。

材料和抓持尚未实物标定；仿真优化结果不能作为真实机器人执行许可。

## 本轮结果

已执行 32 个搜索候选、8 个准备段间隙探针、4 个局部/扰动试验和 1 次最终独立复跑，共 45 次评价，40 次完整数值有效。32 个搜索候选中仅 1 个观察到首次前甩远端接触，未得到无干涉命中。该候选三次名义运行的 qpos、qvel、时间戳逐位一致；两次 ±0.1° 初态扰动中一次接触、一次未接触，不能宣称稳定成功。

最终候选仍有夹爪基座/桌棱接触，冲量约 0.001599 N·s，木块水平位移约 0.055 mm，未击落。保持阶段顺序不意味着关节动作完全相同：七关节 RMS 偏差约 6.30°，最大约 28.73°；完整 TCP 偏差和阶段对比见图。

结果和完整限制见 [实验报告](../build/demonstration_optimization/REPORT.md)、[示教对比图](../build/demonstration_optimization/final_contact_candidate/comparison.png)及[离线动画](../build/demonstration_optimization/final_contact_candidate/playback.html)。原搜索代码已另存；最终复跑使用收紧后的全部环境接触审计。全量回归 242 项通过，模型导入检查及 3 秒 headless hold 通过。

```bash
python replay_task.py --report build/demonstration_optimization/final_contact_candidate/run.json --speed 1 --loop

# 独立重新求解同一候选；必须使用新输出目录
python optimize_nero_demonstration.py --theta .5 .08 0 0 0 .15 75 \
  --output-dir build/demonstration_optimization/my_repeat
```

`repair_demonstration_clearance.py` 另做准备段腕/肩脉冲探针，最终候选未采用这些失败修正。从 CSV 首姿启动本轮物理实验，不添加原姿态预览额外的 4 秒过渡前缀。
