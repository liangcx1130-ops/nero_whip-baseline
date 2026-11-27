import hashlib
from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from clearance_first_whip import coupled_reference, downward, generate_candidate, posture
from demonstrations import reference_slopes, sample_reference
from import_nero_csv import read_nero_csv


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'build/parametric_whip/v1_final/run.scene.xml'
CSV = ROOT/'data/demonstrations/nero_right_rope.csv'


def settings(**changes):
    return dict(dict(tilt_deg=0., inward_m=0., prepare_lift_m=0., forward_lift_m=0.,
                     layout_deg=45., bend_deg=0.), **changes)


@pytest.fixture
def source():
    if not SOURCE.exists():
        pytest.skip('Frozen full-collision V1 scene required')
    model = mujoco.MjModel.from_xml_path(str(SOURCE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids = model.jnt_qposadr[joints]
    times, raw, _ = read_nero_csv(CSV)
    return model, data, qids, times, raw


def test_actual_raw_finish_is_downward_but_previous_yaw_residual_is_not(source):
    model, data, qids, _, raw = source
    data.qpos[qids] = raw[-1]
    mujoco.mj_kinematics(model, data)
    original = posture(model, data)
    assert downward(original)
    assert original['joint1_deg'] == pytest.approx(62.372, abs=.001)
    assert original['upper_arm_elevation_deg'] == pytest.approx(-27.614, abs=.001)
    data.qpos[qids[0]] += .5
    data.qpos[qids[1]] += .08
    mujoco.mj_kinematics(model, data)
    previous = posture(model, data)
    assert previous['shoulder_tcp_elevation_deg'] > 0.
    assert not downward(previous)


@pytest.mark.parametrize('changes', [
    dict(upper_arm_elevation_deg=0.),
    dict(shoulder_tcp_elevation_deg=-2.),
    dict(tool_elevation_deg=0.),
    dict(joint1_deg=0.),
])
def test_joint_angle_band_alone_or_downward_tool_alone_cannot_pass(changes):
    metrics = dict(joint1_deg=62., upper_arm_elevation_deg=-25.,
                   shoulder_tcp_elevation_deg=-25., tool_elevation_deg=-25.)
    metrics.update(changes)
    assert not downward(metrics)


def test_zero_correction_preserves_the_reference_and_downward_tail_exactly(source):
    model, _, _, original_times, raw = source
    times = np.array([0., 2., 4., 6., 7., 8., 9., 10., original_times[-1]])
    slopes = reference_slopes(raw, original_times)
    recorded = np.array([sample_reference(raw, original_times, t, 'pchip', slopes) for t in times])
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    recorded[:, 3] = np.maximum(recorded[:, 3], model.jnt_range[joints[3], 0]+.01)
    path, audit = coupled_reference(model, times, recorded, settings())
    np.testing.assert_array_equal(path, recorded)
    np.testing.assert_array_equal(path[times >= 9.], recorded[times >= 9.])
    assert audit['terminal_reference_exactly_restored']
    assert audit['terminal_reference_downward']


def test_invalid_reference_finish_is_rejected_even_with_zero_correction(source):
    model, _, _, original_times, raw = source
    times = np.linspace(0., original_times[-1], 7)
    recorded = np.tile(raw[-1], (len(times), 1))
    recorded[0] = raw[0]
    recorded[-1, 0] += .5
    with pytest.raises(ValueError, match='not obliquely downward'):
        coupled_reference(model, times, recorded, settings())


@pytest.mark.parametrize('changes', [dict(tilt_deg=76.), dict(tilt_deg=float('nan')),
                                    dict(bend_deg=61.), dict(layout_deg=-1.),
                                    dict(shoulder_clearance_rad=-.31)])
def test_generate_rejects_invalid_parameters_before_writing(tmp_path, changes):
    output = tmp_path/'candidate'
    with pytest.raises(ValueError):
        generate_candidate(settings(**changes), output)
    assert not output.exists()


def test_early_shoulder_only_correction_survives_until_return_envelope(source):
    model, _, _, original_times, raw = source
    times = np.unique(np.r_[np.arange(0., original_times[-1], .02), original_times[-1]])
    slopes = reference_slopes(raw, original_times)
    recorded = np.array([sample_reference(raw, original_times, t, 'pchip', slopes) for t in times])
    joint4 = model.joint('right_joint4').id
    recorded[:, 3] = np.maximum(recorded[:, 3], model.jnt_range[joint4, 0]+.01)
    path, audit = coupled_reference(model, times, recorded, settings(shoulder_clearance_rad=-.1))
    early = (times >= 2.) & (times <= 3.)
    assert np.all(path[early, 1]-recorded[early, 1] < -.08)
    np.testing.assert_array_equal(path[times >= 9.], recorded[times >= 9.])
    assert audit['terminal_reference_exactly_restored']
    assert audit['terminal_reference_downward']
    np.testing.assert_array_equal(recorded[:, 1], np.array([
        sample_reference(raw, original_times, t, 'pchip', slopes)[1] for t in times]))


@pytest.mark.parametrize('count', [2, 3, 4])
def test_short_reference_smoothing_retains_shape_and_terminal_pose(source, count):
    model, _, _, original_times, raw = source
    times = np.linspace(0., original_times[-1], count)
    slopes = reference_slopes(raw, original_times)
    recorded = np.array([sample_reference(raw, original_times, t, 'pchip', slopes) for t in times])
    joint4 = model.joint('right_joint4').id
    recorded[:, 3] = np.maximum(recorded[:, 3], model.jnt_range[joint4, 0]+.01)
    path, audit = coupled_reference(model, times, recorded, settings(shoulder_clearance_rad=-.1))
    assert path.shape == recorded.shape
    assert np.all(np.isfinite(path))
    np.testing.assert_array_equal(path[times >= 9.], recorded[times >= 9.])
    assert audit['terminal_reference_downward']
    if count > 2:
        assert np.min(path[:, 1]-recorded[:, 1]) < 0.


@pytest.mark.parametrize('bend', [0., 30.])
def test_coupled_candidate_restores_recorded_finish_and_preserves_physics(source, tmp_path, bend):
    old, _, qids, _, raw = source
    protected = [CSV, SOURCE, SOURCE.with_suffix('.json')]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    directory = tmp_path/'candidate'
    scene, audit = generate_candidate(settings(tilt_deg=45., bend_deg=bend), directory)
    model = mujoco.MjModel.from_xml_path(str(scene))
    for field in ('body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_size',
                  'geom_contype', 'geom_conaffinity', 'geom_friction', 'eq_data',
                  'jnt_range', 'jnt_stiffness', 'dof_damping', 'actuator_forcerange'):
        np.testing.assert_array_equal(getattr(model, field), getattr(old, field))
    assert model.opt.timestep == old.opt.timestep
    reference = np.load(directory/'reference.npz', allow_pickle=False)
    source_times = reference['resampled_source_times_s']
    np.testing.assert_array_equal(reference['times_s'], source_times/1.5)
    np.testing.assert_array_equal(reference['positions_rad'][-1], raw[-1])
    assert audit['terminal_reference_exactly_restored']
    assert audit['terminal_reference_downward']
    assert audit['initial_rope_layout']['bend_deg'] == bend
    assert hashes == [hashlib.sha256(p.read_bytes()).hexdigest() for p in protected]
    read_scene_manifest(scene)
    retained = (directory/'candidate.json').read_bytes()
    with pytest.raises(FileExistsError):
        generate_candidate(settings(tilt_deg=45., bend_deg=bend), directory)
    assert (directory/'candidate.json').read_bytes() == retained
