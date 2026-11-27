"""First-swing scoring excludes return contacts and later interference."""
from types import SimpleNamespace

import numpy as np
import pytest

import first_swing_whip as swing


def event(time=5., impulse=.01, eligible=True, distal=False):
    return dict(time_s=time, normal_impulse_ns=impulse,
                eligible_first_forward=eligible, distal=distal)


def test_return_cube_contacts_cannot_improve_contact_or_impulse():
    metrics = dict(contact_events=[event(5.5, 100., False), event(5.6, 10., True)])
    result = swing.summarize_phase(metrics, [4.6, 6.8], 5.4, [], .0001)
    assert not result['contact_success']
    assert result['forward_impulse_ns'] == 0.


def test_first_forward_middle_segment_is_contact_goal():
    result = swing.summarize_phase(dict(contact_events=[event()]), [4.6, 6.8], 5.4,
        [(4., 'rope_robot', .001), (5.1, 'rope_table', 100.), (5.6, 'rope_table', 1000.)], .0001)
    assert result['contact_success']
    assert result['contact']['distal'] is False
    assert result['interference_before_contact_ns'] == {'rope_robot': .001}
    assert result['interference_during_first_swing_ns'] == {'rope_robot': .001, 'rope_table': 100.}


def test_return_environment_has_no_effect_on_first_swing_miss():
    result = swing.summarize_phase(dict(contact_events=[]), [4.6, 6.8], 5.4,
        [(5.5, 'rope_robot', 50.), (6., 'rope_table', 80.)], .0001)
    assert result['interference_before_contact_ns'] == {}
    assert not result['contact_success']


def test_subthreshold_contacts_cannot_hide_interference_before_real_contact():
    metrics = dict(contact_events=[event(4.9, 1e-8), event(5.2)])
    result = swing.summarize_phase(metrics, [4.6, 6.8], 5.4,
        [(5.1, 'rope_table_edge', .01)], .0001)
    assert result['contact']['time_s'] == 5.2
    assert result['interference_before_contact_ns'] == {'rope_table_edge': .01}


def test_pre_action_target_manipulation_is_interference():
    result = swing.summarize_phase(dict(contact_events=[event()], pre_action_rope_cube_impulse_ns=.1),
                                  [4.6, 6.8], 5.4, [], .0001)
    assert result['interference_before_contact_ns'] == {'pre_action_cube_contact': .1}


def test_front_first_return_is_irreversible(monkeypatch):
    monkeypatch.setattr(swing.cem.CEMRecorder, 'update', lambda *args: None)
    recorder = object.__new__(swing.FirstSwingRecorder)
    recorder.model = SimpleNamespace(opt=SimpleNamespace(timestep=.0002), geom_size=np.array([[.03]*3]))
    recorder.window = [4.6, 6.8]
    recorder.first_return = None
    recorder.front_maximum = -np.inf
    recorder.cube = 0
    recorder.environment = []
    recorder.sample_every = 2
    recorder.progress = SimpleNamespace(geoms=[1], direction=np.array([1., 0., 0.]))
    data = SimpleNamespace(time=5., geom_xpos=np.array([[.9, 0., .68], [.8, 0., .7]]), contact=[])
    for time, position in [(5., .8), (5.1, 1.), (5.2, .994), (5.3, 1.1)]:
        data.time = time
        data.geom_xpos[1, 0] = position
        recorder.update(data, None, None, None, 1)
    assert recorder.first_return == pytest.approx(5.2-.0002)


def test_screen_parameters_fit_physical_family():
    samples = swing.screen()
    assert len(samples) == 12
    for sample in samples:
        base, forward, early = swing.parameters(sample)
        swing.cem.validate_parameters(base)
        swing.cem.validate_forward_correction(forward)
        swing.cem.validate_backswing_correction(early)


def test_actual_contact_ranks_above_geometric_return_proximity():
    common = dict(valid=True, hard_constraints_passed=True, first_swing_interference_ns={})
    hit = dict(common, first_swing_contact=True, first_swing_gap_m=.01)
    miss = dict(common, first_swing_contact=False, first_swing_gap_m=-.2)
    assert swing.rank(hit) < swing.rank(miss)


def test_expanded_samples_and_clock_are_bounded_and_monotone():
    samples = swing.screen(expanded=True)
    assert len(samples) == 12
    for sample in samples:
        base, forward, early = swing.parameters(sample, expanded=True)
        swing.cem.validate_parameters(base)
        assert base[7] == 0.
        swing.cem.validate_search_extent(.4, sample[4])
    times = np.linspace(0., 10.5, 10001)
    weight = swing.cem.ease((times-6.2)/1.2)*(1-swing.cem.ease((times-8.5)/1.2))
    assert np.min(np.diff(times+.5*weight)) > 0.


@pytest.mark.parametrize('corridor,advance', [(.24, None), (.46, None),
    (float('nan'), None), (.4, .51), (.4, float('inf'))])
def test_invalid_search_extent_fails_before_writing(tmp_path, corridor, advance):
    output = tmp_path/'invalid_extent'
    with pytest.raises(ValueError):
        swing.cem.generate_candidate([0., 0., 0., 0., 0., 7.8, 1.2, 0.], output,
            tcp_corridor_m=corridor, phase_advance_source_s=advance)
    assert not output.exists()
