from types import SimpleNamespace

import numpy as np
import pytest

from repair_demonstration_clearance import ClearanceObserver, preparation_pulse


def test_preparation_correction_returns_to_original_before_main_forward():
    times = np.array([0., 1., 2., 3.8, 5., 6., 6.8, 7., 10.])
    raw = np.zeros((len(times), 7))
    q = preparation_pulse(raw, times, .3, -.2)
    np.testing.assert_allclose(q[times >= 6.8], raw[times >= 6.8], atol=1e-15, rtol=0.)
    np.testing.assert_array_equal(q[times <= 1.], raw[times <= 1.])
    assert q[4, 5] == pytest.approx(.3)
    assert q[3, 1] == pytest.approx(-.2)
    np.testing.assert_array_equal(q[:, [0, 2, 3, 4, 6]], 0.)
    np.testing.assert_array_equal(raw, 0.)


@pytest.mark.parametrize('wrist,shoulder', [(1.11, 0.), (.2, -.31), (-.1, 0.), (float('nan'), 0.)])
def test_preparation_bounds_are_enforced(wrist, shoulder):
    with pytest.raises(ValueError, match='bounds'):
        preparation_pulse(np.zeros((3, 7)), np.array([0., 4., 7.]), wrist, shoulder)


@pytest.mark.parametrize('category,time,expected', [
    ('rope_table_during_forward', 4.9, False),
    ('rope_table_during_forward', 5.5, True),
    ('rope_other_environment', 4.9, False),
    ('rope_robot', 2., False),
])
def test_clean_contact_rejects_prior_environment_interference(category, time, expected):
    observer = object.__new__(ClearanceObserver)
    observer.model = SimpleNamespace(opt=SimpleNamespace(timestep=.0002))
    observer.sample_every = 50
    observer.minimum_gap = .01
    observer.closest = None
    observer.maximum_limit_excess = 0.
    observer.contact_counts = {category:1}
    observer.first_contacts = {category:dict(time_s=time)}
    observer.window = [4.6, 6.]
    report = dict(metrics=dict(first_forward_contact=dict(time_s=5.4)))
    observer.finish(None, report)
    assert report['search_measurements']['clean_before_first_hit'] is expected
