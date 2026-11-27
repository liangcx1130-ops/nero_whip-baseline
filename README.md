# NERO 双臂甩鞭抽木块实验基线仓库

本仓库采用**单仓库双目录**结构，将主仿真工程与五木块物理机制/消融实验分开管理、统一打基线版本：

- `nero_mujoco/`：NERO 双臂 MuJoCo 4.0 仿真工程（场景生成、控制、五木块抽打任务、短时冲击搜索基线 `build/stacked_impulse_01/` 及核心模型资产 `build/assets/`）。
- `stacked_release_experiment/`：五木块独立抽出机制与消融实验（初速度扫频、有限脉宽冲击、木块间摩擦 `μ=0.2` 对比、上层直接碰撞消融、目标载荷提取 `target_load.npz` 与 A/B 组 `Fy=0` 对照 `friction_020/fy_ablation/`）。

## 体积与排除说明

为保持仓库轻量可复现，`.conda/`、`.venv-mujoco4/`、`build/` 中间搜索目录以及大体积逐帧轨迹（`run.npz`）和离线动画（`playback.html`、`playback.gif`）未纳入 Git；依赖清单见 `nero_mujoco/environment.yml` 与 `nero_mujoco/requirements.txt`。

## 日常更新同步

在原工作目录修改代码或新增实验后，可运行根目录脚本同步到本仓库再提交：

```bash
bash sync_baseline.sh
git status
```
