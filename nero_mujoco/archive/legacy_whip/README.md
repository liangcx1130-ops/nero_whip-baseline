# 旧挥鞭实验归档

旧 CSV/C 轨迹修补与目标位置搜索已停止。本目录保留历史实现、可复用算法和研究证据，不作为新参数化开发的默认入口。部分重复输出已经裁剪；完整清单、备份和验证见 [清理报告](../../cleanup_reports/20261029/REPORT.md)。

## 结构与调用

- 本目录的 16 个 Python 模块：下压、单关节时序、A/B/C、夹爪朝向、旧离台搜索、目标位置搜索及诊断。
- `configs/`：6 份旧实验配置，内容不变。
- `docs/`：8 份原实验报告；原始结论和判据保持历史语境。
- 所有原有测试仍在根目录 `tests/`，只更新导入与配置路径，没有删除断言或增加跳过。

在项目根目录使用模块入口，避免把归档目录误当项目根目录：

```bash
python -m archive.legacy_whip.diagnose_candidate3 --help
python -m archive.legacy_whip.analyze_candidate3 build/verification/candidate3_diagnostic
```

复用函数也使用明确命名空间，例如：

```python
from archive.legacy_whip.aim_whip import capsule_box_distance
from archive.legacy_whip.first_forward_experiment import peak_reference_acceleration
from archive.legacy_whip.optimize_knockoff import stroke_kinematics
```

这些函数仍受原测试覆盖。本轮没有为迁移而拆分算法、增加兼容包装或修改物理/控制参数。

## 必要参考资料

| 资料 | 保留位置 |
|---|---|
| 原始右臂录制及来源元数据 | `data/demonstrations/nero_right_rope.csv`、`.json` |
| 原始 C、固定目标 | `build/verification/table_edge/final/C_selected/` |
| A/B 桌面干涉对照 | 同目录的 `A_original/`、`B_original_no_table/` |
| 上轮名义命中的桌边异常 | 同目录的 `A_previous_candidate/` |
| 候选 3 原搜索记录 | `build/verification/target_layout_search/candidate_03/` |
| 候选 3 完整碰撞/禁小台对照 | `build/verification/candidate3_diagnostic/` |
| 下压、朝向和 CSV 代表案例 | 详见清理报告的保留表 |

代表性场景继续保留原路径，以维护配置哈希、回放和测试。候选 3 的 MuJoCo 回放命令仍然有效：

```bash
python replay_task.py \
  --report build/verification/candidate3_diagnostic/full_collision/run.json \
  --speed 0.25 --loop
```

汇总 JSON 中被裁剪结果的路径仅作为历史溯源；旧绘图程序若需要这些全部中间数据，先从清理备份恢复所列文件。禁碰对照始终只是诊断，不可用于正式验收。
