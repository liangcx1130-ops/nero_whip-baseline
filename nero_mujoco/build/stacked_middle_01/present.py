"""Verify the selected middle-layer hit and prepare its replay."""
import hashlib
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
    summary = json.loads((OUT/'summary.json').read_text())
    assert summary['status'] == 'complete'
    assert all(summary['source_preserved'].values())
    model,positions,times,report = load_recording(FOLDER/'run.json')
    assert report['numerically_valid'] and report['completed'] and report['stacked_target_hit_success']
    settings = report['parameter_snapshot']['stacked_whip']
    assert settings['target_index'] == 3 and len(settings['blocks']) == 5
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key('initial').id)
    mujoco.mj_forward(model,data)
    for block in settings['blocks']:
        assert model.jnt_type[model.joint(block['joint']).id] == mujoco.mjtJoint.mjJNT_FREE
        np.testing.assert_allclose(data.geom_xpos[model.geom(block['geom']).id],block['initial_center_m'],atol=1e-12)
        np.testing.assert_allclose(model.body_mass[model.body(block['body']).id],.06103515625,atol=1e-14)
    audit = report['stack_hit_audit']
    target = audit['blocks']['3']['first_contact']
    assert target['in_original_stack_region']
    contacted = sorted([(int(layer),record['first_contact']['time_s'])
        for layer,record in audit['blocks'].items() if record['first_contact'] is not None],key=lambda row:row[1])
    assert contacted[0][0] == 3
    assert not audit['direct_robot_block_impulses_ns']
    assert audit['table_edge_contact']['normal_impulse_ns'] == 0.
    with np.load(OUT/'lift_06/run.npz') as previous:
        np.testing.assert_array_equal(times,previous['times_s'])
        repeated_error = float(np.max(abs(positions-previous['qpos'])))
        assert repeated_error < 1e-10
    verification = dict(valid_complete_target_hit=True,target_index=3,target_first_contact=target,
        ordered_first_rope_contacts=contacted,replicated_saved_qpos_max_difference=repeated_error,
        source_preserved=summary['source_preserved'],stack_stability_evaluated=False,
        implementation_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'stacked_whip.py',ROOT/'tasks/stacked_whip.py')})
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    spec = importlib.util.spec_from_file_location('stacked_middle_renderer',ROOT/'build/original_max_speed_01/render_wide.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    renderer.render(FOLDER/'run.scene.xml',FOLDER/'run.npz',FOLDER/'playback.html',stride=2)
    html = (FOLDER/'playback.html').read_text().replace(
        'Saved-state playback; pregrasped prototype, not a task-success certificate',
        '五块5×5×5 cm木块竖直堆叠 · 红色为自底向上第3块 · 原速回放<br>'
        '前甩额外抬升6° · 约5.586秒先命中第3块 · 后续也接触第4、2、1块 · 本轮仅验收命中')
    button = '<button onclick="i=Math.min(frames.length-1,Math.round(5.50/dt));running=false;button.textContent=\'Play\';show();">定位命中前</button>'
    html = html.replace('<input id="seek"',button+'<input id="seek"')
    (FOLDER/'playback.html').write_text(html)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.9,0.,.75]
    camera.distance = .85
    camera.azimuth = 135
    camera.elevation = -15
    with mujoco.Renderer(model,height=540,width=720) as render:
        i = int(np.argmin(abs(times-5.58)))
        data.qpos[:] = positions[i]
        mujoco.mj_forward(model,data)
        render.update_scene(data,camera=camera)
        (FOLDER/'before_middle_hit.png').write_bytes(renderer.png_bytes(render.render()))
    launcher = '#!/usr/bin/env bash\nset -euo pipefail\nexport MUJOCO_GL=glfw\n'
    launcher += 'exec /home/email/Workspace/rope/nero_mujoco/.conda/envs/nero_mujoco4/bin/python '+str(ROOT/'replay_task.py')
    launcher += ' --report '+str(FOLDER/'run.json')+' --speed 1 --loop\n'
    p = OUT/'open_mujoco.sh'
    p.write_text(launcher)
    p.chmod(0o755)
    print(json.dumps(verification,indent=2),flush=True)

if __name__ == '__main__':
    main()
