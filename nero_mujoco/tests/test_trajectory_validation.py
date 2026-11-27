import numpy as np
import json
from pathlib import Path
import pytest

from validate_tasks import compare_trajectories, convergence
from build_scene import read_scene_manifest


def test_shape_validation_detects_error_hidden_by_same_forward_envelope(tmp_path):
    paths = []
    for name, count, error in [('base', 3, 0.), ('fine', 5, 0.), ('wrong', 5, .05)]:
        coordinates = np.linspace(0, 1, count)
        shapes = np.zeros((3, count, 3))
        shapes[:, :, 0] = coordinates
        shapes[:, :, 1] = error * np.sin(coordinates * np.pi)
        path = tmp_path / f'{name}.npz'
        np.savez(path, times_s=[0, .1, .2], material_s=coordinates,
                 rope_positions_m=shapes, cube_positions_m=np.zeros((3, 3)))
        paths.append(path)
    assert compare_trajectories(paths[0], paths[1])['passed']
    result = compare_trajectories(paths[0], paths[2])
    assert not result['passed']
    assert result['maximum_rope_point_error_m'] > .04


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / 'build/dual_nero_mujoco.urdf').exists(), reason='Prepare official robot assets')
def test_convergence_keeps_scene_manifests_separate_from_run_reports(tmp_path):
    result = convergence('whip', 'nylon', .04, .1, .001, tmp_path)
    assert not result['passed']  # Short verification cannot certify a full task.
    for tag in ['base', 'half_dt', 'half_ds']:
        manifest = read_scene_manifest(tmp_path / 'models' / f'{tag}.xml')
        report = json.loads((tmp_path / f'{tag}.json').read_text())
        assert manifest['xml_sha256'] == report['source_scene_xml_sha256']
        assert report['numerically_valid'] and report['completed']
        read_scene_manifest(tmp_path / f'{tag}.scene.xml')
