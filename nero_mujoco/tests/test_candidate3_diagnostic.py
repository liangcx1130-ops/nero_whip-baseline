import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from archive.legacy_whip.diagnose_candidate3 import CANDIDATE, disable_pedestal, point_state
from archive.legacy_whip.search_target_layout import digest
from archive.legacy_whip.table_edge_experiment import collision_matrix


@pytest.mark.skipif(not CANDIDATE.exists(), reason='Frozen candidate 3 required')
def test_ablation_changes_only_rope_pedestal_masks_and_cannot_overwrite(tmp_path):
    hashes = [digest(p) for p in (CANDIDATE, CANDIDATE.with_suffix('.json'))]
    target = disable_pedestal(CANDIDATE, tmp_path / 'diagnostic.json')
    a, b = [mujoco.MjModel.from_xml_path(str(p)) for p in (CANDIDATE, target)]
    delta = collision_matrix(a) != collision_matrix(b)
    pedestal = a.geom('target_pedestal').id
    rope = [g for g in range(a.ngeom) if a.geom(g).name.startswith('rope_geom_')]
    assert delta.sum() == 2 * len(rope)
    assert delta[rope, pedestal].all() and delta[pedestal, rope].all()
    for field in ('body_mass', 'body_inertia', 'body_pos', 'geom_pos', 'geom_size',
                  'geom_friction', 'geom_solref', 'geom_solimp', 'key_qpos',
                  'eq_data', 'jnt_range', 'actuator_forcerange', 'exclude_signature'):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    original, changed = [read_scene_manifest(p) for p in (CANDIDATE, target)]
    assert original['waypoints'] == changed['waypoints']
    assert changed['diagnostic_only']
    assert hashes == [digest(p) for p in (CANDIDATE, CANDIDATE.with_suffix('.json'))]
    with pytest.raises(ValueError, match='new independent'):
        disable_pedestal(CANDIDATE, tmp_path / 'diagnostic.json')
    with pytest.raises(ValueError, match='new independent'):
        disable_pedestal(CANDIDATE, CANDIDATE)


def test_material_point_velocity_includes_rotation_without_mutating_state():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><freejoint/><geom name="segment" type="capsule" size=".01 .1"/></body>
    </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    data.qvel[:] = [1., 2., 3., 0., 0., 4.]
    mujoco.mj_forward(model, data)
    before = data.qpos.copy(), data.qvel.copy()
    result = point_state(model, data, model.geom('segment').id, np.array([.1, 0., 0.]))
    np.testing.assert_allclose(result['velocity_m_s'], [1., 2.4, 3.])
    np.testing.assert_allclose(np.linalg.norm(result['direction']), 1.)
    np.testing.assert_array_equal(data.qpos, before[0])
    np.testing.assert_array_equal(data.qvel, before[1])
