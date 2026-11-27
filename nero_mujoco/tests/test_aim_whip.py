import math
from pathlib import Path
import mujoco
import numpy as np
import pytest

from archive.legacy_whip.aim_whip import SOURCE,audit_tool,angle_degrees,rotate_toward,capsule_box_distance,generate
from archive.legacy_whip.analyze_table_edge import capsule_box_gaps
from build_scene import read_scene_manifest


def test_shortest_axis_rotation_is_capped_and_handles_antipodal_direction():
    axis=np.array([0.,0.,1.]);target=np.array([1.,0.,0.])
    rotated=rotate_toward(axis,target,math.radians(9))
    assert angle_degrees(rotated,target)==pytest.approx(81.)
    assert np.linalg.norm(rotated)==pytest.approx(1.)
    assert np.array_equal(rotate_toward(axis,target,0.),axis)
    assert angle_degrees(rotate_toward(axis,-axis,math.radians(5)),-axis)==pytest.approx(175.)


def test_capsule_obb_distance_agrees_with_independent_convex_solver():
    rng=np.random.default_rng(12);n=80
    centers=rng.normal(size=(n,3));axes=rng.normal(size=(n,3));axes/=np.linalg.norm(axes,axis=1)[:,None]
    lengths=rng.uniform(.01,.3,n);radii=rng.uniform(.001,.01,n)
    rotation,_=np.linalg.qr(rng.normal(size=(3,3)));center=np.array([.2,-.1,.3]);half=np.array([.03,.05,.08])
    expected=capsule_box_gaps((centers-center)@rotation,axes@rotation,lengths,radii,np.zeros(3),half)
    actual,points=capsule_box_distance(centers,axes,lengths,radii,center,rotation,half)
    assert actual==pytest.approx(expected,abs=1e-8)
    assert np.all(np.linalg.norm(points-centers,axis=1)<=lengths+1e-10)


@pytest.mark.skipif(not SOURCE.exists(),reason='Preserved edge-clear C is required')
def test_tool_axis_is_geometric_z_not_the_jaw_translation_axis():
    audit=audit_tool()
    assert audit['tool_forward_axis']=='+Z'
    assert audit['grasp_offset_in_gripper_base_m']==pytest.approx([0.,0.,.1358],abs=1e-10)
    assert not audit['point_grasp_has_orientation_lock']
    for item in audit['fingers'].values():
        assert abs(item['axis_in_gripper_base'][1])==pytest.approx(1.,abs=1e-6)
    assert audit['equalities'][0]['type']==int(mujoco.mjtEq.mjEQ_CONNECT)


@pytest.mark.skipif(not SOURCE.exists(),reason='Preserved edge-clear C is required')
def test_zero_angle_is_an_exact_control_and_preserves_physics_and_initial_state(tmp_path):
    original=SOURCE.read_bytes(),SOURCE.with_suffix('.json').read_bytes()
    scene=generate(SOURCE,tmp_path/'control',0.)
    old,new=[read_scene_manifest(p) for p in [SOURCE,scene]]
    assert old['waypoints']==new['waypoints']
    assert old['material']==new['material']
    a,b=[mujoco.MjModel.from_xml_path(str(p)) for p in [SOURCE,scene]]
    for field in ['body_mass','body_inertia','geom_size','geom_friction','geom_solref','geom_solimp',
                  'geom_contype','geom_conaffinity','eq_data','eq_type','key_qpos','actuator_forcerange']:
        assert np.array_equal(getattr(a,field),getattr(b,field))
    assert original==(SOURCE.read_bytes(),SOURCE.with_suffix('.json').read_bytes())


@pytest.mark.parametrize('angle,family',[(-1.,'tcp_fixed'),(16.,'tcp_fixed'),(float('nan'),'tcp_fixed'),(3.,'unknown')])
def test_invalid_scan_settings_do_not_generate_a_model(tmp_path,angle,family):
    with pytest.raises(ValueError):generate(SOURCE,tmp_path/'bad',angle,family)
    assert not (tmp_path/'bad.scene.xml').exists()


@pytest.mark.skipif(not SOURCE.exists(),reason='Preserved edge-clear C is required')
def test_nonzero_aiming_preserves_preparation_and_bounds_position_change(tmp_path):
    scene=generate(SOURCE,tmp_path/'aimed',3.,'base_fixed')
    old,new=[read_scene_manifest(p) for p in [SOURCE,scene]]
    times=np.array(old['scene']['whip']['demonstration_times_s']);mask=times<=5.2
    for key in ['demonstration','demonstration_slopes']:
        assert np.array_equal(np.array(old['waypoints'][key])[mask],np.array(new['waypoints'][key])[mask])
    info=new['orientation_aiming']
    assert info['maximum_position_ik_error_m']<=.001
    assert info['maximum_axis_ik_error_rad']<=.003
    assert info['maximum_reference_tcp_change_at_nodes_m']<=2*.1358*math.sin(math.radians(3.)/2)+.001
    assert old['scene']['whip']['demonstration_times_s']==new['scene']['whip']['demonstration_times_s']
    assert old['material']==new['material']


@pytest.mark.skipif(not SOURCE.exists(),reason='Preserved edge-clear C is required')
def test_experiment_rejects_tampered_trajectory_manifest(tmp_path):
    import json
    from archive.legacy_whip.run_aim_experiment import run,ROOT
    config=json.loads((ROOT/'archive/legacy_whip/configs/whip_tool_aim_comparison.json').read_text())
    config['source_manifest_sha256']='0'*64
    path=tmp_path/'tampered.json';path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match='C source changed'):run(path,tmp_path/'out',1)
    assert not (tmp_path/'out').exists()
