import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from demonstrations import load_demonstration, prepare_demonstration_scene, reference_peak_speeds
from archive.legacy_whip.optimize_knockoff import make_stroke, make_recoil, stroke_kinematics


ROOT = Path(__file__).resolve().parents[1]
RECORDED = ROOT / 'build/demonstrations/nero_rope_right_gravity/demo.json'
HIT = ROOT / 'build/verification/nero_csv/lateral_search/joint2_m008/demo.json'


def test_torque_probe_uses_curved_path_not_just_its_endpoints():
    path = np.array([[0., 0.], [.1, .2], [.2, .3], [.3, .2], [.4, 0.]])
    samples = list(stroke_kinematics(path, 1.))
    slower = list(stroke_kinematics(path, 2.))
    assert np.array([s[0] for s in samples])[::2] == pytest.approx(path)
    assert max(abs(s[1][1]) for s in samples) > 0  # Endpoint-only probe would miss this motion.
    for (q, v, a), (q2, v2, a2) in zip(samples, slower):
        assert q2 == pytest.approx(q)
        assert v2 == pytest.approx(v / 2)
        assert a2 == pytest.approx(a / 4)


@pytest.mark.skipif(not RECORDED.exists(), reason='Import recorded trajectory and robot meshes')
def test_ik_retarget_preserves_recorded_prefix_and_physical_task(tmp_path):
    original, source, _ = load_demonstration(RECORDED)
    before = source.read_bytes()
    path, duration = make_stroke(RECORDED, tmp_path, 1.245, .3)
    obj, changed_source, manifest = load_demonstration(path, 8.)
    keep = np.asarray(original['times_s']) <= 5.8
    assert np.asarray(obj['positions_rad'])[:sum(keep)] == pytest.approx(np.asarray(original['positions_rad'])[keep])
    assert obj['times_s'][:sum(keep)] == pytest.approx(np.asarray(original['times_s'])[keep])
    assert duration == pytest.approx(obj['times_s'][-1] + 3.)
    a, b = mujoco.MjModel.from_xml_path(str(source)), mujoco.MjModel.from_xml_path(str(changed_source))
    assert a.geom_size[a.geom('cube_geom').id] == pytest.approx(b.geom_size[b.geom('cube_geom').id])
    assert a.geom_size[a.geom('target_pedestal').id] == pytest.approx(b.geom_size[b.geom('target_pedestal').id])
    assert a.actuator_forcerange == pytest.approx(b.actuator_forcerange)
    assert obj['retargeting']['inactive_left_arm_parked']
    assert source.read_bytes() == before
    assert manifest['scene']['whip']['holding_arm'] == 'right'
    assert not obj['validation']['trained']
    assert obj['swing_count'] == 1


@pytest.mark.skipif(not HIT.exists(), reason='Generate right-arm hit reference')
def test_recoil_appends_without_changing_parent_and_passes_preflight(tmp_path):
    parent, _, _ = load_demonstration(HIT)
    before = HIT.read_bytes()
    path, duration = make_recoil(HIT, tmp_path, .9, .18)
    obj, _, _ = load_demonstration(path, 8.)
    n = len(parent['times_s'])
    assert obj['positions_rad'][:n] == parent['positions_rad']
    assert obj['times_s'][:n] == parent['times_s']
    assert obj['times_s'][n] == pytest.approx(parent['times_s'][-1] + .9)
    assert duration == pytest.approx(obj['times_s'][-1] + 3.)
    assert not obj['recoil']['cube_binding']
    assert obj['swing_count'] == 2  # Historical comparison only; not eligible for the new task.
    assert reference_peak_speeds(np.asarray(obj['positions_rad']), np.asarray(obj['times_s']), 'pchip').max() <= 8.
    prepare_demonstration_scene(path, tmp_path / 'derived', maximum_arm_speed=8.)
    assert HIT.read_bytes() == before


@pytest.mark.skipif(not HIT.exists(), reason='Generate right-arm hit reference')
def test_demonstration_action_window_rejects_invalid_start(tmp_path):
    obj, source, _ = load_demonstration(HIT)
    obj['source_scene'] = str(source)
    obj['action_start_s'] = obj['times_s'][-1] + 1.
    path = tmp_path / 'bad_start.json'
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match='Action start'):
        load_demonstration(path)
