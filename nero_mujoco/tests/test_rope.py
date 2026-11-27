from pathlib import Path
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from build_scene import build_scene, read_scene_manifest, snapshot_scene
from control import contact_pairs, RobotController
from rope_model import RopePhysics, load_material
from run_task import evaluate_initial_reach
from tasks import retrieve, whip
from tasks.common import reach_bound

SOURCE = Path(__file__).resolve().parents[1] / 'build/dual_nero_mujoco.urdf'


@pytest.mark.parametrize('name,expected', [('cotton', .026), ('nylon', .074), ('cloth', .038)])
def test_reference_mass(name, expected):
    material = load_material(name)
    assert material['linear_density_kg_m'] * material['length_m'] == pytest.approx(expected)
    assert material['sources'] and material['assumptions']


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
@pytest.mark.parametrize('task', ['whip', 'retrieve'])
@pytest.mark.parametrize('name', ['cotton', 'nylon', 'cloth'])
def test_scene_reset_mass_and_grasp_boundaries(tmp_path, task, name):
    output = build_scene(task, name, SOURCE, tmp_path / f'{task}_{name}.xml', segment_length=.04, timestep=.0005)
    model = mujoco.MjModel.from_xml_path(str(output))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    assert not contact_pairs(model, data)
    manifest = json.loads(output.with_suffix('.json').read_text())
    physics = RopePhysics(model, manifest['material'])
    assert model.body_mass[physics.body_ids].sum() == pytest.approx(manifest['material']['linear_density_kg_m'] * manifest['material']['length_m'])
    assert model.nu == 18  # 14 arm joints + 4 fingers; frame camera is fixed.
    for aid in range(model.nu):
        joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[aid, 0])
        assert not joint_name.startswith(('cube', 'rope'))
    root = ET.parse(output).getroot()
    constraints = root.findall('equality/connect')
    assert len(constraints) == (2 if task == 'retrieve' else 1)
    assert all('cube' not in str(c.attrib) for c in constraints)
    if name == 'cloth':
        assert all(model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in physics.geoms)
        assert model.geom_size[physics.geoms[0], 1] * 2 == pytest.approx(.035)
    else:
        assert any(model.jnt_stiffness[j] > 0 for j in range(model.njnt) if
                   (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or '').startswith('rope_stretch_'))
    original = data.qpos.copy()
    data.qpos[:] += .001
    mujoco.mj_resetDataKeyframe(model, data, 0)
    assert np.array_equal(data.qpos, original)
    manifest = json.loads(output.with_suffix('.json').read_text())
    assert evaluate_initial_reach(manifest)


def test_task_success_cannot_be_inferred_from_proximity():
    config = json.loads((SOURCE.parents[1] / 'configs/scene.json').read_text())
    metrics = {'post_action_rope_cube_impulse_ns': 0., 'robot_cube_contacts': 0,
               'initial_outside_reach_bound': True, 'initial_rope_before_target': True,
               'post_action_contact_time_s': 0., 'pulling_impulse_ns': 0.,
               'final_grasp_ik_feasible': True}
    assert not whip.outcome(metrics, config)[0]
    assert not retrieve.outcome(metrics, config)[0]
    metrics.update(robot_cube_contacts=0, post_action_contact_time_s=1., pulling_impulse_ns=1., initial_rope_before_target=False)
    assert retrieve.outcome(metrics, config) == (False, 'precast_initial_rope')
    metrics['post_action_rope_cube_impulse_ns'] = .1
    metrics['robot_cube_contacts'] = 1
    assert not whip.outcome(metrics, config)[0]


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_refinement_preserves_axial_material_and_grip_extent(tmp_path):
    for ds in [.04, .02]:
        output = build_scene('retrieve', 'nylon', SOURCE, tmp_path / f'rope_{ds}.xml', segment_length=ds)
        model = mujoco.MjModel.from_xml_path(str(output))
        manifest = json.loads(output.with_suffix('.json').read_text())
        length = manifest['rope']['segment_length_m']
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'rope_stretch_1')
        assert model.jnt_stiffness[jid] * length == pytest.approx(300)
        assert model.dof_damping[model.jnt_dofadr[jid]] * length == pytest.approx(.12)
        target = manifest['material']['grasp_exclusion_length_m']
        actual = manifest['rope']['grasp_exclusion_length_m']
        assert target == pytest.approx(.08)
        assert target <= actual + 1e-12 < target + length + 1e-12


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_scene_integrity_rejects_changed_xml_and_mesh_reference(tmp_path):
    output = build_scene('whip', 'nylon', SOURCE, tmp_path / 'scene.xml', segment_length=.04)
    manifest = read_scene_manifest(output)
    assert manifest['asset_sha256']
    original = output.read_bytes()
    output.write_bytes(original + b'\n')
    with pytest.raises(ValueError, match='XML'):
        read_scene_manifest(output)
    output.write_bytes(original)
    filename = next(iter(manifest['asset_sha256']))
    manifest['asset_sha256'][filename] = '0' * 64
    output.with_suffix('.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='mesh changed'):
        read_scene_manifest(output)


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_run_snapshot_survives_source_regeneration(tmp_path):
    original = build_scene('whip', 'nylon', SOURCE, tmp_path / 'source/scene.xml', segment_length=.04)
    frozen, manifest = snapshot_scene(original, tmp_path / 'runs/trial.json')
    first = mujoco.MjModel.from_xml_path(str(original))
    second = mujoco.MjModel.from_xml_path(str(frozen))
    assert np.array_equal(first.body_mass, second.body_mass)
    original.write_bytes(original.read_bytes() + b'\n')
    assert read_scene_manifest(frozen)['xml_sha256'] == manifest['xml_sha256']


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_initial_rope_intersection_rejected_before_scene_is_written(tmp_path):
    config = json.loads((SOURCE.parents[1] / 'configs/scene.json').read_text())
    config['whip']['initial_shape'] = 'hanging'
    config['whip']['rope_length_m'] = 2.
    output = tmp_path / 'invalid.xml'
    with pytest.raises(ValueError, match='Initial scene penetration'):
        build_scene('whip', 'nylon', SOURCE, output, scene_config=config)
    assert not output.exists()


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_ribbon_roll_preserves_centerline_mass_and_rotates_width(tmp_path):
    config = json.loads((SOURCE.parents[1] / 'configs/scene.json').read_text())
    models = []
    for roll in [0., np.pi / 2]:
        config['whip']['ribbon_initial_roll_rad'] = roll
        output = build_scene('whip', 'cloth', SOURCE, tmp_path / f'roll_{roll}.xml', scene_config=config)
        model = mujoco.MjModel.from_xml_path(str(output))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        physics = RopePhysics(model, read_scene_manifest(output)['material'])
        models.append((model.body_mass[physics.body_ids], data.geom_xpos[physics.geoms].copy(),
                       data.geom_xmat[physics.geoms[0]].reshape(3, 3)[:, 1].copy()))
    assert np.allclose(models[0][0], models[1][0])
    assert np.allclose(models[0][1], models[1][1])
    assert models[0][2] @ models[1][2] == pytest.approx(0., abs=1e-10)


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_first_joint_bound_contains_grasp_for_joint_limit_samples(tmp_path):
    output = build_scene('whip', 'nylon', SOURCE, tmp_path / 'bound.xml')
    model = mujoco.MjModel.from_xml_path(str(output))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(73)
    for side in ('left', 'right'):
        center, radius = reach_bound(model, side)
        joints = [model.joint(f'{side}_joint{i}').id for i in range(1, 8)]
        sid = model.site(f'{side}_grasp').id
        assert radius < .8
        for _ in range(200):
            data.qpos[model.jnt_qposadr[joints]] = rng.uniform(model.jnt_range[joints, 0], model.jnt_range[joints, 1])
            mujoco.mj_kinematics(model, data)
            assert np.linalg.norm(data.site_xpos[sid] - center) <= radius + 1e-12
        # Even the complete cube's bounding sphere remains outside this upper bound.
        assert np.linalg.norm(np.array([.9, 0., .49]) - center) - np.sqrt(3) * .04 > radius


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_joint_transition_reaches_both_grasp_goals_within_speed_budget(tmp_path):
    config = json.loads((SOURCE.parents[1] / 'configs/scene.json').read_text())
    config['retrieve']['throw_path_interpolation'] = 'joint'
    capture_start = config['retrieve']['throw_start_s'] + config['retrieve']['throw_duration_s'] + .1
    config['retrieve'].update(capture_start_s=capture_start, capture_duration_s=.5,
                              capture_forward_displacement_m=.35, pull_start_s=capture_start + .6)
    if 'lower_start_s' in config['retrieve']:
        config['retrieve']['lower_start_s'] = capture_start + .6
        config['retrieve']['pull_start_s'] = capture_start + .7 + config['retrieve']['lower_duration_s']
    output = build_scene('retrieve', 'nylon', SOURCE, tmp_path / 'joint_path.xml', scene_config=config)
    manifest = read_scene_manifest(output)
    model = mujoco.MjModel.from_xml_path(str(output))
    data = mujoco.MjData(model)
    controller = RobotController(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    initial_grasps = {side: data.site_xpos[model.site(f'{side}_grasp').id].copy() for side in ['left', 'right']}
    parameters = config['retrieve']
    times = np.linspace(parameters['throw_start_s'], parameters['throw_start_s'] + parameters['throw_duration_s'], 1001)
    targets = np.array([retrieve.target_at(t, None, None, config, manifest['waypoints']) for t in times])
    speed = np.abs(np.diff(targets[:, controller.arm_indices], axis=0) / np.diff(times)[:, None])
    assert speed.max() < config['maximum_arm_speed_rad_s']
    data.qpos[controller.qids] = targets[-1]
    mujoco.mj_kinematics(model, data)
    for side, sign in [('left', 1), ('right', -1)]:
        goal = initial_grasps[side] + [parameters['forward_displacement_m'], -sign * parameters['throw_inward_m'], parameters['throw_lift_m']]
        assert np.linalg.norm(data.site_xpos[model.site(f'{side}_grasp').id] - goal) < config['ik_position_tolerance_m']
    data.qpos[controller.qids] = manifest['waypoints']['capture'][-1]
    mujoco.mj_kinematics(model, data)
    for side in ['left', 'right']:
        assert abs(data.site_xpos[model.site(f'{side}_grasp').id, 0] - initial_grasps[side][0] - .35) < config['ik_position_tolerance_m']
    if 'lower_start_s' in parameters:
        cube_top = config['cube_position_m'][2] + config['cube_size_m'] / 2
        for time in np.linspace(parameters['pull_start_s'], parameters['pull_start_s'] + parameters['pull_duration_s'], 51):
            data.qpos[controller.qids] = retrieve.target_at(time, None, None, config, manifest['waypoints'])
            mujoco.mj_kinematics(model, data)
            assert all(data.site_xpos[model.site(f'{side}_grasp').id, 2] < cube_top for side in ['left', 'right'])


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare official robot assets')
def test_pedestal_supports_free_cube_and_mounting_uses_same_table_reference(tmp_path):
    config = json.loads((SOURCE.parents[1] / 'configs/scene.json').read_text())
    original_cube = list(config['cube_position_m'])
    config['whip']['pedestal_height_m'] = .15
    output = build_scene('whip', 'nylon', SOURCE, tmp_path / 'pedestal.xml', scene_config=config)
    model = mujoco.MjModel.from_xml_path(str(output))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    pedestal = model.geom('target_pedestal').id
    cube = model.geom('cube_geom').id
    assert model.geom_bodyid[pedestal] == 0
    assert model.geom_contype[pedestal] != 0
    assert data.geom_xpos[cube, 2] - model.geom_size[cube, 2] == pytest.approx(data.geom_xpos[pedestal, 2] + model.geom_size[pedestal, 2])
    assert model.jnt_type[model.joint('cube_free').id] == mujoco.mjtJoint.mjJNT_FREE
    assert config['cube_position_m'] == original_cube
    config['table_top_m'] += .1
    with pytest.raises(ValueError, match='tabletop'):
        build_scene('whip', 'nylon', SOURCE, tmp_path / 'wrong_datum.xml', scene_config=config)
