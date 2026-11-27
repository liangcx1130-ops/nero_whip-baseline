import json
from pathlib import Path

import numpy as np
import pytest

from build_scene import validate_action_timing
from tasks import retrieve, whip


def test_retrieve_lowering_phase_is_continuous_before_pull():
    config = {'retrieve': {'prepare_start_s': 0., 'prepare_duration_s': 1.,
                          'throw_start_s': 1., 'throw_duration_s': 1.,
                          'capture_start_s': 2.5, 'capture_duration_s': .5,
                          'pull_start_s': 3.5, 'pull_duration_s': 1.}}
    validate_action_timing(config, 'retrieve')
    paths = {name: np.array([[i], [i + 1.]]) for i, name in enumerate(['prepare', 'throw', 'capture', 'pull'])}
    for boundary in [1., 2.5, 3.5]:
        before = retrieve.target_at(boundary - 1e-7, None, None, config, paths)
        after = retrieve.target_at(boundary + 1e-7, None, None, config, paths)
        assert np.allclose(before, after, atol=1e-10)
    assert retrieve.target_at(2.75, None, None, config, paths) == pytest.approx([2.5])


def test_wrist_lowering_has_its_own_continuous_path_before_pull():
    config = {'retrieve': {'prepare_start_s': 0., 'prepare_duration_s': 1.,
                          'throw_start_s': 1., 'throw_duration_s': 1.,
                          'capture_start_s': 2., 'capture_duration_s': .5,
                          'lower_start_s': 2.5, 'lower_duration_s': .5,
                          'pull_start_s': 3., 'pull_duration_s': 1.}}
    validate_action_timing(config, 'retrieve')
    paths = {name: [[i], [i + 1.]] for i, name in enumerate(['prepare', 'throw', 'capture', 'lower', 'pull'])}
    for boundary in [2.5, 3.]:
        before = retrieve.target_at(boundary - 1e-7, None, None, config, paths)
        after = retrieve.target_at(boundary + 1e-7, None, None, config, paths)
        assert np.allclose(before, after, atol=1e-10)
    assert retrieve.target_at(2.75, None, None, config, paths) == pytest.approx([3.5])


def test_whip_launch_and_recovery_are_continuous():
    config = {'whip': {'prepare_start_s': 0., 'prepare_duration_s': 1.,
                      'launch_start_s': 1., 'launch_duration_s': .5,
                      'strike_start_s': 2., 'strike_duration_s': .5}}
    validate_action_timing(config, 'whip')
    paths = {'prepare': [[0.], [1.]], 'launch': [[1.], [2.]],
             'strike': [[2.], [3.]], 'recover': [[3.], [2.], [1.], [0.]]}
    for boundary in [1., 2., 3.5]:
        before = whip.target_at(boundary - 1e-7, None, None, config, paths)
        after = whip.target_at(boundary + 1e-7, None, None, config, paths)
        assert np.allclose(before, after, atol=1e-10)
    assert whip.target_at(6., None, None, config, paths) == pytest.approx([0.])


@pytest.mark.parametrize('field,value', [('throw_start_s', .1), ('pull_duration_s', 0.), ('pull_start_s', float('nan'))])
def test_invalid_phase_times_are_rejected(field, value):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/scene.json').read_text())
    config['retrieve'][field] = value
    with pytest.raises(ValueError, match='non-overlapping'):
        validate_action_timing(config, 'retrieve')
