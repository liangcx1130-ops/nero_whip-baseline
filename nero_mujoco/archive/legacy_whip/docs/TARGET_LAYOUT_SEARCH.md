# 固定 C 动作的目标位置搜索

> 历史参考：旧轨迹实验已停止，部分中间输出已裁剪；代表性案例与恢复说明见 [归档索引](../README.md)。以下结论保留其原实验语境。

本轮不修改关节动作、TCP 或末端朝向。原始 C 为
`build/verification/table_edge/final/C_selected/run.scene.xml`，动作在同目录的
`run.scene.json` 中；独立配置同时冻结 XML 和 manifest 的 SHA-256。
XML 哈希本身不能区分 A 与 C 的参考关节轨迹。

**结论：没有建立无异常干涉的成功基线。** 搜索在大桌面上进行，木块和小台仅同步水平平移，保持尺寸、质量、材质、高度、初始绳形、碰撞及控制器参数不变。
129 个实测远端轨迹种子经位置去重得到 4 个候选，均完成原步长下的完整 9 秒仿真。没有继续扩大搜索范围。

候选 3 的木块中心为世界 `(1.026590, -0.575792, 0.680000) m`。
5.9170 s 时 `rope_geom_33` 发生符合原方向/回向锁存判据的首次前甩接触，
接触前速度约 `(0.03852, 4.36815, 0.77733) m/s`，累计合格远端法向冲量
`0.01058970 N·s`。这是以横向速度为主的接触。

该候选仍被否决：

- 5.9154 s，绳段 30 已接触小台，比木块接触早 1.6 ms；该脉冲峰值法向力约 14.97 N。
- 原 C 的绳索碰臂未消除：首次有效接触在约 2.7466 s，绳段 5 与右夹爪基座。
- 2.8894 s，`right_joint4` 实际为 -1.02131434 rad，超过下限 -1.01 rad 约 0.01131434 rad。

其他三个候选也发生窗口内绳块接触，但接触入射 X 速度为负，且先接触小台。
上述不能当作动态成功基线或离台成功。
所有候选在 3.1 s 前的非木块保存状态与原 C 逐位相同，目标平移没有消除这些前置问题。
原 C 的新旧 qpos/qvel 保存状态逐位一致，测量没有改变动力学。

完整候选坐标、接触速度/绳段/冲量、否决理由、三维轨迹图与回放见：

- [完整报告](../../../build/verification/target_layout_search/REPORT.md)
- [机器可读汇总](../../../build/verification/target_layout_search/summary.json)
- [接触审计](../../../build/verification/target_layout_search/contact_audit.json)
- [不变量核对](../../../build/verification/target_layout_search/invariant_audit.json)
- [三维轨迹与候选图](../../../build/verification/target_layout_search/trajectory_and_candidates.png)
- [候选 3 诊断回放，非成功基线](../../../build/verification/target_layout_search/rejected_candidate_03_replay.html)

`baseline/run.distal.npz` 和 `first_forward_distal.csv.gz` 保存首次前甩远端段
32–42 的轴起点、中心、轴终点三维位置及材料点速度，2 ms 采样。
接触力与实际关节限位在原生 0.2 ms 步长观察；速度由接触前状态和 Jacobian 得到。
胶囊轴点不是整个胶囊表面，轨迹投影也不是接触证明。

复现搜索必须指定新目录，以保留已有数据：

```bash
conda activate nero_env
python -m archive.legacy_whip.search_target_layout \
  --experiment-config archive/legacy_whip/configs/whip_target_layout.json \
  --output-dir build/verification/target_layout_rerun
python -m archive.legacy_whip.report_target_layout build/verification/target_layout_rerun
```

查看诊断候选保存状态，不重新求解动力学：

```bash
python replay_task.py \
  --report build/verification/target_layout_search/candidate_03/run.json \
  --speed 0.25 --loop
```

验收结果为当前有限、受桌面支撑的搜索域内无可行候选，不能推断所有目标布置均不可行。
未引入 PPO、CMA-ES 或 CEM；未开始下一阶段轨迹优化。完整回归 176 项通过，相关定向回归 31 项通过。
