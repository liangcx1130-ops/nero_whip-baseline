import json

import numpy as np
import pytest

import archive.legacy_whip.refine_demonstration as refinement
@pytest.mark.parametrize('joint2_offset', [0., -.04])
def test_residual_candidate_preserves_start_and_records_each_change(tmp_path, monkeypatch, joint2_offset):
    original = tmp_path / 'original.json'
    original.write_text('original bytes preserved')
    source = tmp_path / 'source.xml'
    obj = {'positions_rad': [[0.] * 7] * 3, 'times_s': [0., 7., 10.]}
    monkeypatch.setattr(refinement, 'load_demonstration', lambda _: (obj.copy(), source, {}))
    monkeypatch.setattr(refinement, 'prepare_demonstration_scene', lambda *args: source)
    monkeypatch.setattr(refinement, 'run_scene', lambda *args, **kwargs: {
        'numerically_valid': True, 'completed': True, 'task_success': False, 'outcome': 'miss',
        'metrics': {'minimum_rope_cube_center_distance_m': .2}})
    directory = tmp_path / 'candidate'
    result = refinement.candidate((original, directory, .75, .35, joint2_offset))
    saved = json.loads((directory / 'demo.json').read_text())
    assert saved['positions_rad'][0] == [0.] * 7
    assert saved['positions_rad'][-1] == pytest.approx([.35, joint2_offset, 0., 0., 0., 0., 0.])
    assert saved['times_s'] == pytest.approx([0., 5.25, 7.5])
    assert not saved['validation']['trained']
    assert result['valid'] and not result['task_success']
    assert result['score'] == pytest.approx(.2)
    assert original.read_text() == 'original bytes preserved'


def test_invalid_residual_candidate_is_kept_as_failure(tmp_path, monkeypatch):
    def reject(_):
        raise ValueError('Joint speed limit')
    monkeypatch.setattr(refinement, 'load_demonstration', reject)
    result = refinement.candidate((tmp_path / 'demo.json', tmp_path / 'candidate', .75, .35))
    assert not result['valid'] and not result['task_success']
    assert result['outcome'] == 'Joint speed limit'
    assert result['score'] == 2000.


def test_displacement_reward_and_speed_settings_reach_physics_run(tmp_path, monkeypatch):
    original = tmp_path / 'original.json'; original.write_text('unchanged')
    obj = {'positions_rad': [[0.] * 7] * 3, 'times_s': [0., 7., 10.]}
    monkeypatch.setattr(refinement, 'load_demonstration', lambda _: (obj.copy(), tmp_path / 'source.xml', {}))
    monkeypatch.setattr(refinement, 'prepare_demonstration_scene', lambda *args: tmp_path / 'source.xml')
    calls = []
    def run(*args, **kwargs):
        calls.append(kwargs)
        displacement = .006 if len(calls) == 1 else .02
        return {'numerically_valid': True, 'completed': True, 'task_success': True, 'outcome': 'displaced',
                'metrics': {'minimum_rope_cube_center_distance_m': .04,
                            'cube_post_contact_horizontal_displacement_m': displacement}}
    monkeypatch.setattr(refinement, 'run_scene', run)
    settings = {'speed_factor': 1.05, 'maximum_arm_speed': 6., 'minimum_displacement': .005, 'duration': 11.6}
    first = refinement.candidate((original, tmp_path / 'first', .72, .5, -.06, settings))
    second = refinement.candidate((original, tmp_path / 'second', .72, .5, -.05, settings))
    assert calls[0] == dict(settings, record_frames=True)
    assert second['score'] < first['score']
