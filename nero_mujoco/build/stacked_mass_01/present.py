"""Show a matched weighted-rope trial without labeling tower collapse as clean ejection."""
import importlib.util
import json
from pathlib import Path
import mujoco
import numpy as np
from replay_task import load_recording

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FOLDER = OUT/'selected'


def main():
    comparison = json.loads((OUT/'comparison.json').read_text())
    assert comparison['selected_repeat_saved_qpos_max_error'] < 1e-10
    model,positions,times,report = load_recording(FOLDER/'run.json')
    assert report['numerically_valid'] and report['completed'] and report['stacked_target_hit_success']
    assert not report['stacked_target_ejected_success']
    spec = importlib.util.spec_from_file_location('weighted_stack_renderer',ROOT/'build/original_max_speed_01/render_wide.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.render(FOLDER/'run.scene.xml',FOLDER/'run.npz',FOLDER/'playback.html',stride=2)
    html = (FOLDER/'playback.html').read_text().replace(
        'Saved-state playback; pregrasped prototype, not a task-success certificate',
        '绳子质量1.25倍／39.08 g · 使用原关节目标轨迹 · 红色为第3块 · 原速回放<br>'
        '先命中第3块，后续牵拉伴随整体倒塌；第3块最终落桌，最大水平位移24.05 cm<br>'
        '本轮尚未实现干净的瞬时击飞，另有轻微绳臂接触')
    button = '<button onclick="i=Math.min(frames.length-1,Math.round(5.50/dt));running=false;button.textContent=\'Play\';show();">定位命中前</button>'
    html = html.replace('<input id="seek"',button+'<input id="seek"')
    (FOLDER/'playback.html').write_text(html)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.82,-.04,.70]
    camera.distance = 1.05
    camera.azimuth = 135
    camera.elevation = -20
    with mujoco.Renderer(model,height=540,width=720) as render:
        i = int(np.argmin(abs(times-6.50)))
        data.qpos[:] = positions[i]
        mujoco.mj_forward(model,data)
        render.update_scene(data,camera=camera)
        (FOLDER/'removal_process.png').write_bytes(renderer.png_bytes(render.render()))
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nexport MUJOCO_GL=glfw\n'
    launcher += 'exec /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4/bin/python '+str(ROOT/'replay_task.py')
    launcher += ' --report '+str(FOLDER/'run.json')+' --speed 1 --loop\n'
    p = OUT/'open_mujoco.sh'
    p.write_text(launcher)
    p.chmod(0o755)
    print('Weighted-rope replay prepared. Clean instantaneous ejection remains unachieved.',flush=True)

if __name__ == '__main__':
    main()
