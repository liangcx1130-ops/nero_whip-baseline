"""Present the verified local-search result and its physical limitations."""
import importlib.util
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from replay_task import load_recording

OUT = Path(__file__).resolve().parent


def main():
    verification = json.loads((OUT/'verification.json').read_text())
    assert verification['full_episode_verified'] and all(verification['source_preserved'].values())
    checks = {row['name']:row for row in verification['checks']}
    selected = checks['selected']
    fine = checks['half_step']
    control = checks['control_forces']
    folder = OUT/'selected'
    model, positions, times, report = load_recording(folder/'run.json')
    assert report['mujoco_version'] == '4.0.0'
    spec = importlib.util.spec_from_file_location('short_impact_renderer',ROOT/'build/original_max_speed_01/render_wide.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.render(folder/'run.scene.xml',folder/'run.npz',folder/'playback.html',stride=2)
    status = '已通过本轮快速抽离判据' if selected['fast_ejected'] else '尚未通过本轮快速抽离判据'
    html = (folder/'playback.html').read_text().replace(
        'Saved-state playback; pregrasped prototype, not a task-success certificate',
        'MuJoCo 4.0 · 五木块／红色为第3块 · 原速回放<br>'
        f'命中后200 ms内最大水平位移 {selected["early_displacement_m"]*100:.2f} cm，峰值速度 {selected["early_peak_speed_m_s"]:.3f} m/s<br>'+status)
    (folder/'playback.html').write_text(html)
    first = report['stack_hit_audit']['blocks']['3']['first_contact']['time_s']
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.85, 0., .75]
    camera.distance = 1.15
    camera.azimuth = 135
    camera.elevation = -15
    with mujoco.Renderer(model,height=540,width=720) as render:
        for name, timestamp in [('first_contact',first),('after_200ms',first+.2)]:
            i = int(np.argmin(abs(times-timestamp)))
            data.qpos[:] = positions[i]
            mujoco.mj_forward(model,data)
            render.update_scene(data,camera=camera)
            (folder/(name+'.png')).write_bytes(renderer.png_bytes(render.render()))
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\n'
    launcher += 'ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"\n'
    launcher += 'export MUJOCO_GL=glfw\n'
    launcher += 'exec bash "$ROOT/run_mujoco.sh" replay_task.py --report "$ROOT/build/stacked_impulse_01/selected/run.json" --speed 1 --loop\n'
    (OUT/'open_mujoco.sh').write_text(launcher)
    (OUT/'open_mujoco.sh').chmod(0o755)
    parameters = selected['parameters']
    report_text = f'''# 第三块木块短时冲击优化

## 本轮范围

在 MuJoCo 4.0.0、Conda 环境 nero_mujoco4 中比较9组局部候选，随后进行两代CEM，每代6组、2个精英。搜索窗口截止6.35秒，优选候选另行完成全时长动力学复算。

本轮将快速抽离定义为首次受力接触后200毫秒内，第三块在接近原层高度时脱离原堆叠柱，水平速度至少0.3 m/s，并连续50毫秒没有其他木块接触。剩余木块稳定回落未纳入本轮评分。

## 原始基线与优选候选

| 指标 | 原始基线 | 优选候选 | 步长减半复核 |
|---|---|---|---|
| 200毫秒内最大水平位移 | {control['early_displacement_m']*100:.3f} cm | {selected['early_displacement_m']*100:.3f} cm | {fine['early_displacement_m']*100:.3f} cm |
| 200毫秒内峰值水平速度 | {control['early_peak_speed_m_s']:.3f} m/s | {selected['early_peak_speed_m_s']:.3f} m/s | {fine['early_peak_speed_m_s']:.3f} m/s |
| 快速抽离 | {control['fast_ejected']} | {selected['fast_ejected']} | {fine['fast_ejected']} |
| 通过本轮碰撞与目标层筛选 | {control['feasible']} | {selected['feasible']} | {fine['feasible']} |

## 优选参数

- 一轴前甩抬升量 {parameters['lift_deg']:.4f}°。
- 四轴增加的正向延续量 {parameters['wrist_deg']:.4f}°，5.35至5.70秒渐入，5.90至6.30秒渐退。
- 前甩局部时间偏移 {parameters['advance_s']*1000:.3f} ms，5秒附近渐入并在6.30秒前恢复。
- 初始绳形方位角 {parameters['azimuth_deg']:.2f}°，弯曲量 {parameters['bend_deg']:.2f}°。
- 绳子质量倍率 {parameters['mass_factor']:.4f}，均匀附加质量模型。木块每块5厘米、61.04克。

## 验证及边界

优选候选已完成全时长复算，并用0.1毫秒步长复核早期效果。力冲量与动量变化的闭合误差见 verification.json。原始模型、轨迹和历史结果的哈希校验均通过。

{status}。受力诊断采用接触法向与切向分解，完整原生步积分保存在 run.json，1毫秒采样曲线保存在 impact.csv。

实际木材摩擦及绳子刚度、阻尼尚未经过实物标定。

## 回放

```bash
bash {OUT/'open_mujoco.sh'}
```
'''
    (OUT/'REPORT.md').write_text(report_text)
    print('Presentation ready',folder/'playback.html',flush=True)


if __name__ == '__main__':
    main()
