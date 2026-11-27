"""Render saved perturbation trials against a common first-hit clock."""
import base64
import json

import mujoco
import numpy as np

from contact_timing_sweep import DEST
from build.original_max_speed_01.render_wide import png_bytes
from replay_task import load_recording

OFFSETS = (-2, 0, 2)
PLAYBACK_MS = list(range(-40, 1201, 20))


def frames_for_case(folder, fallback_time):
    model, positions, times, report = load_recording(folder / 'run.json')
    hit = report['timing_study'].get('first_hit_s')
    anchor = hit if hit is not None else fallback_time
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.82, 0., .70]
    camera.distance = 1.06
    camera.azimuth = 135
    camera.elevation = -17
    frames = []
    with mujoco.Renderer(model, height=300, width=380) as renderer:
        for relative_ms in PLAYBACK_MS:
            time = anchor + relative_ms / 1000
            data.qpos[:] = positions[np.argmin(abs(times-time))]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            frames.append('data:image/png;base64,' + base64.b64encode(
                png_bytes(renderer.render())).decode('ascii'))
    return frames, hit is not None


def main():
    baseline = json.loads((DEST / 'x+0mm' / 'run.json').read_text())
    cases = [frames_for_case(DEST / f'x{offset:+d}mm',
                             baseline['timing_study']['first_hit_s']) for offset in OFFSETS]
    headers = [f'X 偏移 {offset:+d} mm' + ('（未命中）' if not hit else '')
               for offset, (_, hit) in zip(OFFSETS, cases)]
    figures = ''.join(f'<figure><figcaption>{label}</figcaption><img alt="{label}场景"></figure>'
                      for label in headers)
    data = json.dumps([frames for frames, _ in cases], separators=(',', ':'))
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>首次命中对齐回放</title>
<style>
body{margin:24px;font:16px system-ui;background:#18212b;color:#fff}
main{max-width:1140px;margin:auto}.views{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
figure{margin:0}figcaption{padding-bottom:8px}img{width:100%;display:block}
.controls{display:flex;gap:12px;align-items:center;margin-top:12px}input{flex:1}
</style>
<main><h1>首次命中对齐回放</h1>
<div class="views">""" + figures + """</div>
<div class="controls"><button id="play">播放</button>
<input type="range" id="seek" min="0" value="2" aria-label="回放进度"><output id="time"></output></div>
<p>0 ms 为各组首次击中第 3 块。画面取自最近的 20 ms 存档，播放为四分之一原速。</p></main>
"""
    html += f'<script>const frames={data};const timeMs={json.dumps(PLAYBACK_MS)};'
    html += """
const seek = document.querySelector('#seek');
const button = document.querySelector('#play');
const views = [...document.querySelectorAll('figure img')];
const label = document.querySelector('#time');
let playing = false;
let index = 2;
seek.max = timeMs.length - 1;
function show() {
  views.forEach((view, i) => { view.src = frames[i][index]; });
  seek.value = index;
  label.value = timeMs[index] + ' ms';
}
button.addEventListener('click', () => {
  playing = !playing;
  button.textContent = playing ? '暂停' : '播放';
});
seek.addEventListener('input', () => { index = Number(seek.value); show(); });
setInterval(() => { if (playing) { index = (index + 1) % timeMs.length; show(); } }, 80);
show();
</script></html>"""
    (DEST / 'playback.html').write_text(html, encoding='utf-8')


if __name__ == '__main__':
    main()
