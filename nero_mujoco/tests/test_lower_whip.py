import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from archive.legacy_whip.lower_whip import lower_whip


SOURCE = Path(__file__).resolve().parents[1] / 'build/verification/whip_60mm/verified/csv_reference/run.scene.xml'


@pytest.mark.skipif(not SOURCE.exists(), reason='Generate the 60 mm right-arm baseline')
def test_lowered_tcp_preserves_preparation_clock_and_physical_parameters(tmp_path):
    original_bytes = SOURCE.read_bytes(), SOURCE.with_suffix('.json').read_bytes()
    original = read_scene_manifest(SOURCE)
    output = lower_whip(SOURCE, tmp_path / 'lower.json', .04)
    changed = read_scene_manifest(output)
    info = changed['tcp_lowering']
    before = np.asarray(info['original_tcp_positions_m'])
    after = np.asarray(info['lowered_tcp_positions_m'])
    assert info['maximum_position_error_m'] <= .0001
    assert after[:, :2] == pytest.approx(before[:, :2], abs=.0001)
    assert after[-1, 2] == pytest.approx(before[-1, 2] - .04, abs=.0001)
    assert info['initial_pose_unchanged'] and info['swing_count'] == 1
    assert changed['scene'] == original['scene']
    assert changed['material'] == original['material']
    times = np.asarray(original['scene']['whip']['demonstration_times_s'])
    prefix = times <= times[-1] * .76
    assert np.asarray(changed['waypoints']['demonstration'])[prefix] == pytest.approx(
        np.asarray(original['waypoints']['demonstration'])[prefix])
    a, b = [mujoco.MjModel.from_xml_path(str(path)) for path in (SOURCE, output)]
    for field in ['body_mass', 'body_inertia', 'geom_size', 'geom_friction', 'geom_solref',
                  'geom_solimp', 'eq_data', 'actuator_forcerange', 'actuator_gainprm', 'key_qpos']:
        assert np.array_equal(getattr(a, field), getattr(b, field))
    assert original_bytes == (SOURCE.read_bytes(), SOURCE.with_suffix('.json').read_bytes())


@pytest.mark.skipif(not SOURCE.exists(), reason='Generate the 60 mm right-arm baseline')
@pytest.mark.parametrize('drop,start,end', [(0., .76, .9), (-.01, .76, .9),
                                         (float('nan'), .76, .9), (.04, .9, .76), (.04, .76, 1.1)])
def test_invalid_lowering_settings_are_rejected(tmp_path, drop, start, end):
    with pytest.raises(ValueError, match='positive finite drop'):
        lower_whip(SOURCE, tmp_path / 'bad.json', drop, start, end)
    assert not (tmp_path / 'bad.scene.xml').exists()
