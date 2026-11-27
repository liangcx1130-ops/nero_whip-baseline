import copy
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import build_scene, read_scene_manifest
from archive.legacy_whip.resize_whip_target import resize_whip_target


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'build/verification/nero_csv/lateral_search/joint2_m008/run.scene.xml'
SOURCE = ROOT / 'build/dual_nero_mujoco.urdf'


@pytest.mark.skipif(not FROZEN.exists(), reason='Generate frozen right-arm reference')
def test_resize_preserves_action_rope_limits_support_and_original(tmp_path):
    before = FROZEN.read_bytes(), FROZEN.with_suffix('.json').read_bytes()
    a = mujoco.MjModel.from_xml_path(str(FROZEN))
    old = read_scene_manifest(FROZEN)
    output = resize_whip_target(FROZEN, tmp_path / 'small.json')
    b = mujoco.MjModel.from_xml_path(str(output))
    new = read_scene_manifest(output)
    cube, geom = a.body('cube').id, a.geom('cube_geom').id
    assert b.body_mass[cube] == pytest.approx(.10546875)
    assert b.body_inertia[cube] == pytest.approx(np.full(3, .00006328125))
    assert b.geom_size[geom] == pytest.approx(np.full(3, .03))
    assert new['target_resize']['density_kg_m3'] == pytest.approx(.25 / .08**3)
    bodies = np.arange(a.nbody) != cube
    geoms = np.arange(a.ngeom) != geom
    assert b.body_mass[bodies] == pytest.approx(a.body_mass[bodies])
    assert b.body_inertia[bodies] == pytest.approx(a.body_inertia[bodies])
    assert b.geom_size[geoms] == pytest.approx(a.geom_size[geoms])
    for field in ['geom_friction', 'geom_solref', 'geom_solimp', 'actuator_forcerange', 'eq_data']:
        assert getattr(b, field) == pytest.approx(getattr(a, field))
    assert b.opt.timestep == a.opt.timestep
    q = a.jnt_qposadr[a.joint('cube_free').id]
    mask = np.arange(a.nq) != q + 2
    assert b.key_qpos[:, mask] == pytest.approx(a.key_qpos[:, mask])
    assert b.key_qpos[0, q + 2] - .03 == pytest.approx(.65)
    assert new['waypoints'] == old['waypoints']
    assert new['material'] == old['material']
    assert before == (FROZEN.read_bytes(), FROZEN.with_suffix('.json').read_bytes())


@pytest.mark.skipif(not SOURCE.exists(), reason='Prepare robot assets')
def test_task_local_cube_settings_leave_retrieve_model_unchanged(tmp_path):
    config = json.loads((ROOT / 'configs/scene.json').read_text())
    original = copy.deepcopy(config)
    legacy = copy.deepcopy(config)
    legacy['whip'].pop('cube_size_m')
    legacy['whip'].pop('cube_mass_kg')
    paths = [build_scene('retrieve', 'nylon', output=tmp_path / f'retrieve{i}.xml', scene_config=c)
             for i, c in enumerate((legacy, config))]
    a, b = [mujoco.MjModel.from_xml_path(str(p)) for p in paths]
    for field in ['body_mass', 'body_inertia', 'geom_size', 'geom_friction', 'key_qpos', 'actuator_forcerange', 'eq_data']:
        assert getattr(b, field) == pytest.approx(getattr(a, field))
    assert b.body_mass[b.body('cube').id] == pytest.approx(.25)
    assert b.geom_size[b.geom('cube_geom').id] == pytest.approx([.04] * 3)
    path = build_scene('whip', 'nylon', output=tmp_path / 'whip.xml', scene_config=config)
    m = mujoco.MjModel.from_xml_path(str(path))
    assert m.body_mass[m.body('cube').id] == pytest.approx(.10546875)
    assert m.geom_size[m.geom('cube_geom').id] == pytest.approx([.03] * 3)
    assert config == original
