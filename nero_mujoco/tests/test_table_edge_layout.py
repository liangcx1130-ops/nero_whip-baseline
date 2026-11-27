from pathlib import Path
import mujoco
import numpy as np
import pytest
from archive.legacy_whip.table_edge_layout import initial_layout
from archive.legacy_whip.table_edge_experiment import ORIGINAL
from build_scene import read_scene_manifest


@pytest.mark.parametrize('angle',[-1.,91.,float('nan')])
def test_invalid_initial_layout_angle_is_rejected(tmp_path,angle):
    with pytest.raises(ValueError,match='angle'):
        initial_layout(ORIGINAL,tmp_path/'bad',angle)


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen right-arm reference required')
def test_layout_changes_only_initial_rope_state_with_no_runtime_reset(tmp_path):
    before=ORIGINAL.read_bytes(),ORIGINAL.with_suffix('.json').read_bytes()
    scene=initial_layout(ORIGINAL,tmp_path/'layout',30.)
    a,b=[mujoco.MjModel.from_xml_path(str(p)) for p in [ORIGINAL,scene]]
    for field in ['body_mass','body_inertia','body_pos','body_quat','geom_size','geom_friction',
                  'geom_solref','geom_solimp','dof_damping','jnt_stiffness','geom_contype',
                  'geom_conaffinity','eq_data','actuator_forcerange']:
        assert np.array_equal(getattr(a,field),getattr(b,field))
    assert read_scene_manifest(scene)['waypoints']==read_scene_manifest(ORIGINAL)['waypoints']
    robot_qids=[a.jnt_qposadr[i] for i in range(a.njnt) if not a.joint(i).name.startswith('rope_') and a.jnt_type[i] in (2,3)]
    assert np.array_equal(a.key_qpos[:,robot_qids],b.key_qpos[:,robot_qids])
    cube=a.jnt_qposadr[a.joint('cube_free').id]
    assert np.array_equal(a.key_qpos[:,cube:cube+7],b.key_qpos[:,cube:cube+7])
    assert read_scene_manifest(scene)['initial_rope_layout']['mid_simulation_state_reset'] is False
    assert before==(ORIGINAL.read_bytes(),ORIGINAL.with_suffix('.json').read_bytes())
