"""Render a synchronized side-by-side view from the two saved simulations."""
import base64
import json

import mujoco
import numpy as np

from compare import OUTPUT
from build.original_max_speed_01.render_wide import png_bytes
from replay_task import load_recording

ROOT = OUTPUT / 'upper_contact'


def main():
    cases = [load_recording(ROOT / name / 'run.json') for name in ('original', 'excluded')]
    hit = cases[0][3]['stack_hit_audit']['blocks']['3']['first_contact']['time_s']
    end = min(times[-1] for _, _, times, _ in cases)
    original_times = cases[0][2]
    times_to_show = original_times[(original_times >= hit - .12) & (original_times <= end)][::2]
    images_by_case = []
    for model, states, times, _ in cases:
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = [.82, 0., .69]
        camera.distance = 1.12
        camera.azimuth = 135
        camera.elevation = -17
        frames = []
        with mujoco.Renderer(model, height=320, width=448) as renderer:
            for t in times_to_show:
                data.qpos[:] = states[np.argmin(abs(times - t))]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frames.append('data:image/png;base64,' + base64.b64encode(
                    png_bytes(renderer.render())).decode('ascii'))
        images_by_case.append(frames)
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>上层木块接触对照</title>
<style>
body{margin:24px;font:16px system-ui;background:#18212b;color:#fff}
main{max-width:960px;margin:auto}.views{display:grid;grid-template-columns:1fr 1fr;gap:12px}
figure{margin:0}figcaption{padding:0 0 8px}img{width:100%;display:block}
.controls{display:flex;gap:12px;align-items:center;margin-top:12px}input{flex:1}
</style>
<main><h1>上层木块接触对照</h1>
<div class="views"><figure><figcaption>原仿真</figcaption><img id="original" alt="原仿真画面"></figure>
<figure><figcaption>关闭绳索与第 4、5 块碰撞</figcaption><img id="excluded" alt="关闭上层碰撞后的仿真画面"></figure></div>
<div class="controls"><button id="toggle">播放</button><input type="range" id="seek" min="0" value="0" aria-label="回放进度">
<output id="clock"></output></div></main>
"""
    frames = json.dumps(images_by_case, separators=(',', ':'))
    times_ms = json.dumps(np.round(1000 * (times_to_show - hit), 1).tolist())
    page += f'<script>const frames={frames};const timeMs={times_ms};'
    page += """
const seek = document.querySelector('#seek');
const toggle = document.querySelector('#toggle');
const views = [document.querySelector('#original'), document.querySelector('#excluded')];
const clock = document.querySelector('#clock');
let playing = false;
let index = 0;
seek.max = timeMs.length - 1;
function show() {
  views.forEach((view, i) => { view.src = frames[i][index]; });
  seek.value = index;
  clock.value = '相对首击 ' + timeMs[index].toFixed(0) + ' ms';
}
toggle.addEventListener('click', () => { playing = !playing; toggle.textContent = playing ? '暂停' : '播放'; });
seek.addEventListener('input', () => { index = Number(seek.value); show(); });
setInterval(() => { if (playing) { index = (index + 1) % timeMs.length; show(); } }, 40);
show();
</script></html>"""
    (ROOT / 'playback.html').write_text(page, encoding='utf-8')


if __name__ == '__main__':
    main()
