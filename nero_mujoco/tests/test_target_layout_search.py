import copy
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import pytest

from build_scene import read_scene_manifest
from archive.legacy_whip.search_target_layout import evaluate, propose, relocate

SOURCE = Path(__file__).resolve().parents[1]/'build/verification/table_edge/final/C_selected/run.scene.xml'


@pytest.mark.skipif(not SOURCE.exists(), reason='Frozen original C required')
def test_translation_preserves_motion_physics_and_every_other_state(tmp_path):
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,SOURCE.with_suffix('.json'))]
    new = relocate(SOURCE,tmp_path/'candidate',[1.02,-.7,.68])
    old_manifest,new_manifest = [read_scene_manifest(p) for p in (SOURCE,new)]
    assert old_manifest['waypoints'] == new_manifest['waypoints']
    assert old_manifest['material'] == new_manifest['material']
    assert old_manifest['scene']['whip'] == new_manifest['scene']['whip']
    a,b = [mujoco.MjModel.from_xml_path(str(p)) for p in (SOURCE,new)]
    for field in ['body_mass','body_inertia','geom_size','geom_friction','geom_solref',
                  'geom_solimp','geom_contype','geom_conaffinity','eq_data','eq_obj1id',
                  'eq_obj2id','jnt_range','jnt_stiffness','dof_damping','actuator_forcerange',
                  'actuator_gainprm','actuator_biasprm','exclude_signature']:
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
    assert a.opt.timestep == b.opt.timestep
    assert a.opt.integrator == b.opt.integrator and a.opt.solver == b.opt.solver
    for field, index in [('body_pos',a.body('cube').id),('geom_pos',a.geom('target_pedestal').id)]:
        x,y = getattr(a,field).copy(),getattr(b,field).copy()
        np.testing.assert_allclose(y[index]-x[index],[.12,-.7,0.],atol=1e-15)
        y[index] = x[index]
        np.testing.assert_array_equal(x,y)
    adr = a.jnt_qposadr[a.joint('cube_free').id]
    for field in ['qpos0','key_qpos']:
        x,y = getattr(a,field).copy(),getattr(b,field).copy()
        np.testing.assert_allclose(y[...,adr:adr+3]-x[...,adr:adr+3],[[.12,-.7,0.]] if x.ndim==2 else [.12,-.7,0.],atol=1e-15)
        y[...,adr:adr+3] = x[...,adr:adr+3]
        np.testing.assert_array_equal(x,y)
    assert before == [hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE,SOURCE.with_suffix('.json'))]
    with pytest.raises(ValueError,match='new independent'):
        relocate(SOURCE,tmp_path/'candidate',[1.,0.,.68])
    with pytest.raises(ValueError,match='vertical'):
        relocate(SOURCE,tmp_path/'floating',[1.,0.,.8])


def nominal_report():
    return dict(metrics=dict(first_forward_contact=dict(pre_contact_velocity_world_m_s=[3.,1.,0.]),
        first_forward_hit=True, first_forward_distal_normal_impulse_ns=.01,
        first_forward_normal_impulse_ns=.01, robot_cube_contacts=0,
        first_forward_window_s=[5.2,6.35],contact_events=[]),
        target_search_safety=dict(maximum_joint_limit_violation_rad=0.,first_joint_limit_violation=None,
            forbidden_contact_episodes=[],abnormal_nonrope_contacts=[]),
        completed=True,numerically_valid=True,first_forward_hit_success=True,report_path='test')


@pytest.mark.parametrize('failure',['limit','arm','robot','early','incomplete','no_hit'])
def test_raw_hit_cannot_override_safety(failure):
    r=nominal_report()
    assert evaluate(copy.deepcopy(r))['feasible']
    if failure=='limit':r['target_search_safety']['maximum_joint_limit_violation_rad']=.00001
    if failure=='arm':r['target_search_safety']['forbidden_contact_episodes']=[dict(category='robot_arm')]
    if failure=='robot':r['metrics']['robot_cube_contacts']=1
    if failure=='early':r['metrics']['contact_events']=[dict(time_s=5.1)]
    if failure=='incomplete':r['completed']=False
    if failure=='no_hit':r['metrics']['first_forward_hit']=False
    assert not evaluate(r)['feasible']


@pytest.mark.skipif(not SOURCE.exists(), reason='Frozen original C required')
def test_proposals_remain_supported_fast_forward_and_bounded():
    model=mujoco.MjModel.from_xml_path(str(SOURCE))
    states=dict(time_s=np.array([5.5]),segment_indices=np.array([42]),
        positions_m=np.array([[[[1.,-.7,.68],[1.,-1.2,.68],[1.,-.5,.9]]]]),
        velocities_m_s=np.array([[[[3.,2.,0.],[4.,1.,0.],[4.,1.,0.]]]]))
    settings=dict(maximum_candidates=2,table_edge_margin_m=.02,minimum_speed_m_s=2.,
        minimum_forward_speed_m_s=.1,minimum_horizontal_fraction=.6,downstream_offset_m=.012,candidate_spacing_m=.065)
    candidates,policy=propose(states,read_scene_manifest(SOURCE),model,settings)
    assert len(candidates)==1
    assert candidates[0]['seed_point']==0
    assert policy['raw_seed_count']==1
