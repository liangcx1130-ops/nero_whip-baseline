import hashlib
import json
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from stacked_whip import build_stacked_scene
from tasks.stacked_whip import StackHitMonitor


@pytest.fixture
def source(tmp_path):
    path = tmp_path/'source.xml'
    path.write_text('''<mujoco>
      <option timestep=".0002" integrator="implicitfast"/>
      <worldbody>
        <geom name="table" type="box" pos=".9 0 .42" size="1 1 .03"/>
        <geom name="target_pedestal" type="box" pos=".9 0 .55" size=".05 .05 .1"/>
        <body name="cube" pos=".9 0 .675"><freejoint name="cube_free"/>
          <geom name="cube_geom" type="box" size=".025 .025 .025" mass=".06103515625"/>
          <site name="cube_center"/>
        </body>
        <body name="rope_0" pos=".929 0 .775"><freejoint name="rope_free"/>
          <geom name="rope_geom_0" type="sphere" size=".005" mass=".001"/>
        </body>
      </worldbody>
      <keyframe><key name="initial"/></keyframe>
    </mujoco>''')
    manifest = dict(xml_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), asset_sha256={},
        scene=dict(cube_size_m=.05, cube_position_m=[.9, 0., .675],
            whip=dict(demonstration_times_s=[0., 1.], strike_start_s=0.,
                      first_forward_window_s=[0., 1.])),
        waypoints=dict(demonstration=[]), rope=dict(mass_kg=.001),
        material=dict(name='nylon', linear_density_kg_m=.001, length_m=1.,
                      diameter_m=.01, axial_rigidity_n=300., axial_damping_ns_m=6.))
    path.with_suffix('.json').write_text(json.dumps(manifest))
    return path


def test_stack_has_five_free_blocks_and_preserves_rope(source, tmp_path):
    original = mujoco.MjModel.from_xml_path(str(source))
    before = source.read_bytes()
    scene, manifest = build_stacked_scene(source, tmp_path/'candidate.json')
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    mujoco.mj_forward(model, data)
    blocks = manifest['stacked_whip']['blocks']
    assert len(blocks) == 5
    assert blocks[2]['geom'] == 'cube_geom'
    for layer, block in enumerate(blocks, 1):
        joint = model.joint(block['joint']).id
        assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        assert data.geom_xpos[model.geom(block['geom']).id] == pytest.approx([.9, 0., .65+(layer-.5)*.05])
        assert model.body_mass[model.body(block['body']).id] == pytest.approx(.06103515625)
    old_q = original.jnt_qposadr[original.joint('rope_free').id]
    new_q = model.jnt_qposadr[model.joint('rope_free').id]
    np.testing.assert_array_equal(model.key_qpos[0, new_q:new_q+7], original.key_qpos[0, old_q:old_q+7])
    assert source.read_bytes() == before


@pytest.mark.parametrize('layer', [1, 3])
def test_force_hit_is_assigned_to_the_selected_block(source, tmp_path, layer):
    scene, manifest = build_stacked_scene(source, tmp_path/'candidate.json')
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    rope_q = model.jnt_qposadr[model.joint('rope_free').id]
    rope_v = model.jnt_dofadr[model.joint('rope_free').id]
    data.qpos[rope_q+2] = .65+(layer-.5)*.05
    data.qvel[rope_v] = -1.
    mujoco.mj_forward(model, data)
    observer = StackHitMonitor(model, data, manifest, None,
        SimpleNamespace(geoms=[model.geom('rope_geom_0').id]), tmp_path/'run.json')
    for step in range(100):
        qpos, qvel = data.qpos.copy(), data.qvel.copy()
        mujoco.mj_step(model, data)
        observer.update(data, qpos, qvel, None, step)
    mujoco.mj_forward(model, data)
    report = dict(task_success=False, outcome='legacy', numerically_valid=True, completed=True)
    observer.finish(data, report)
    assert observer.records[layer]['normal_impulse_ns'] > 1e-4
    assert report['stacked_target_hit_success'] is (layer == 3)
    assert report['stack_hit_audit']['remaining_stack_stability_evaluated'] is False


@pytest.mark.parametrize('index', [0, 6])
def test_invalid_layer_is_rejected(source, tmp_path, index):
    with pytest.raises(ValueError, match='1 through 5'):
        build_stacked_scene(source, tmp_path/'candidate.json', target_index=index)


@pytest.mark.parametrize('factor', [1.5, 2., 3.])
def test_added_mass_scales_rope_inertia_and_keeps_blocks_and_geometry(source, tmp_path, factor):
    tree = ET.parse(source)
    rope = tree.getroot().find(".//body[@name='rope_0']")
    child = ET.SubElement(rope, 'body', name='rope_1', pos='.1 0 0')
    ET.SubElement(child, 'joint', name='rope_bend_1', type='ball', armature='.000001', damping='.00008')
    ET.SubElement(child, 'geom', name='rope_geom_1', type='sphere', size='.005', mass='.0005')
    tree.write(source)
    manifest = json.loads(source.with_suffix('.json').read_text())
    manifest['xml_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest['material']['linear_density_kg_m'] = .0015
    manifest['rope']['mass_kg'] = .0015
    source.with_suffix('.json').write_text(json.dumps(manifest))
    original = mujoco.MjModel.from_xml_path(str(source))
    scene, updated = build_stacked_scene(source, tmp_path/'candidate.json', rope_mass_factor=factor)
    model = mujoco.MjModel.from_xml_path(str(scene))
    for name in ('rope_0', 'rope_1'):
        a, b = original.body(name).id, model.body(name).id
        np.testing.assert_allclose(model.body_mass[b], original.body_mass[a]*factor)
        np.testing.assert_allclose(model.body_inertia[b], original.body_inertia[a]*factor)
    for name in ('rope_geom_0', 'rope_geom_1'):
        np.testing.assert_array_equal(model.geom_size[model.geom(name).id], original.geom_size[original.geom(name).id])
    old_v = original.jnt_dofadr[original.joint('rope_bend_1').id]
    new_v = model.jnt_dofadr[model.joint('rope_bend_1').id]
    np.testing.assert_allclose(model.dof_armature[new_v:new_v+3], original.dof_armature[old_v:old_v+3]*factor)
    np.testing.assert_array_equal(model.dof_damping[new_v:new_v+3], original.dof_damping[old_v:old_v+3])
    for block in updated['stacked_whip']['blocks']:
        assert model.body_mass[model.body(block['body']).id] == pytest.approx(.06103515625)
    assert updated['material']['linear_density_kg_m'] == pytest.approx(.0015*factor)
    assert updated['rope']['mass_kg'] == pytest.approx(.0015*factor)
    assert updated['material']['axial_rigidity_n'] == 300.
    assert updated['material']['axial_damping_ns_m'] == 6.


@pytest.mark.parametrize('factor', [0., -1., float('nan'), float('inf')])
def test_invalid_mass_factor_is_rejected(source, tmp_path, factor):
    with pytest.raises(ValueError, match='mass factor'):
        build_stacked_scene(source, tmp_path/'candidate.json', rope_mass_factor=factor)
