#!/usr/bin/env python3
"""Render saved task states to a portable HTML animation without extra packages."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import zlib

import mujoco
import numpy as np

from build_scene import read_scene_manifest


def png_bytes(rgb):
    height, width, _ = rgb.shape
    def chunk(kind, payload):
        return struct.pack('!I', len(payload)) + kind + payload + struct.pack('!I', zlib.crc32(kind + payload) & 0xffffffff)
    scan = b''.join(b'\0' + row.tobytes() for row in np.asarray(rgb, dtype=np.uint8))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(scan)) + chunk(b'IEND', b'')


def render(scene, recording, output, stride=5):
    scene, recording, output = Path(scene), Path(recording), Path(output)
    read_scene_manifest(scene)
    frames = np.load(recording, allow_pickle=False)
    if str(frames['scene_xml_sha256']) != hashlib.sha256(scene.read_bytes()).hexdigest():
        raise ValueError('Recording belongs to a different generated scene')
    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    data = mujoco.MjData(model)
    images = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(model, height=360, width=640) as renderer:
        for index, qpos in enumerate(frames['qpos'][::stride]):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera='overview')
            png = png_bytes(renderer.render())
            if index == 0:
                output.with_suffix('.png').write_bytes(png)
            images.append('data:image/png;base64,' + base64.b64encode(png).decode())
    if not images:
        raise ValueError('Recording has no frames')
    label = 'Saved-state playback; pregrasped prototype, not a task-success certificate'
    html = '<!doctype html><meta charset="utf-8"><title>NERO task playback</title><style>body{background:#18212b;color:white;font:16px sans-serif;margin:24px}img{max-width:100%}input{width:640px;max-width:100%}</style>'
    html += f'<p>{label}</p><img id="view"><p><button id="play">Pause</button> <span id="time"></span></p><input id="seek" type="range" min="0" max="{len(images)-1}" value="0">'
    html += '<script>const frames=' + json.dumps(images) + ';let i=0,running=true;const view=document.getElementById("view"),seek=document.getElementById("seek"),clock=document.getElementById("time"),button=document.getElementById("play");'
    html += f'const dt={float(frames["timestep_s"])*stride};function show(){{view.src=frames[i];seek.value=i;clock.textContent=(i*dt).toFixed(2)+" s";}}'
    html += 'button.onclick=()=>{running=!running;button.textContent=running?"Pause":"Play";};seek.oninput=()=>{i=+seek.value;show();};show();setInterval(()=>{if(running){i=(i+1)%frames.length;show();}},dt*1000);</script>'
    output.write_text(html, encoding='utf-8')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=5)
    args = parser.parse_args()
    if args.stride <= 0:
        parser.error('stride must be positive')
    render(args.scene, args.recording, args.output, args.stride)


if __name__ == '__main__':
    main()
