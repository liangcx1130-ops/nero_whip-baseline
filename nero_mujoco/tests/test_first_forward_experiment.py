from pathlib import Path
import mujoco
import numpy as np
import pytest
from archive.legacy_whip.first_forward_experiment import generate
from build_scene import read_scene_manifest
from control import RobotController

SOURCE=Path(__file__).resolve().parents[1]/'build/verification/whip_lower_tcp/baseline/run.scene.xml'


@pytest.mark.skipif(not SOURCE.exists(),reason='Generate frozen right-arm baseline')
@pytest.mark.parametrize('mode,joint,offset,start,end',[('offset',2,-.1,5.2,6.05),('advance',2,.45,4.6,5.3)])
def test_single_parameter_residual_preserves_physics_other_joints_and_preparation(tmp_path,mode,joint,offset,start,end):
    before=SOURCE.read_bytes(),SOURCE.with_suffix('.json').read_bytes()
    scene=generate(SOURCE,tmp_path/'candidate',joint,offset,start,end,mode)
    old,new=[read_scene_manifest(p) for p in [SOURCE,scene]]
    a,b=[mujoco.MjModel.from_xml_path(str(p)) for p in [SOURCE,scene]]
    for field in ['body_mass','body_inertia','geom_size','geom_friction','geom_solref','geom_solimp',
                  'eq_data','jnt_range','dof_damping','jnt_stiffness','actuator_forcerange','key_qpos']:
        assert np.array_equal(getattr(a,field),getattr(b,field))
    assert a.opt.timestep==b.opt.timestep
    assert a.opt.solver==b.opt.solver and a.opt.iterations==b.opt.iterations
    assert old['material']==new['material']
    assert old['scene']['whip']['demonstration_times_s']==new['scene']['whip']['demonstration_times_s']
    qa,qb=[np.array(x['waypoints']['demonstration']) for x in [old,new]]
    c=RobotController(a);index=c.joints.index(a.joint('right_joint2').id)
    mask=np.arange(qa.shape[1])!=index
    assert np.array_equal(qa[:,mask],qb[:,mask])
    prefix=np.array(old['scene']['whip']['demonstration_times_s'])<=start
    assert np.array_equal(qa[prefix],qb[prefix])
    assert new['first_forward_experiment']['candidate_reference_peak_acceleration_rad_s2'] <= new['first_forward_experiment']['baseline_reference_peak_acceleration_rad_s2']+1e-6
    assert before==(SOURCE.read_bytes(),SOURCE.with_suffix('.json').read_bytes())


def test_analytic_pchip_acceleration_envelope():
    from archive.legacy_whip.first_forward_experiment import peak_reference_acceleration
    # A straight two-point reference is linear, with no acceleration.
    assert peak_reference_acceleration(np.array([[0.],[1.]]),np.array([0.,1.]))==pytest.approx(0.)


@pytest.mark.skipif(not SOURCE.exists(),reason='Generate frozen baseline')
def test_selected_experiment_config_reconstructs_validated_reference(tmp_path):
    import json,hashlib
    config=json.loads((Path(__file__).resolve().parents[1]/'archive/legacy_whip/configs/whip_first_forward.json').read_text())
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==config['source_scene_sha256']
    motion=config['motion']
    path=generate(SOURCE,tmp_path/'selected',motion['joint'],motion['offset'],motion['start_s'],
                  motion['end_s'],motion['mode'],evaluation=config['evaluation'])
    original=SOURCE.parents[2]/'first_forward/advance_0.4525/candidate.scene.json'
    # The saved successful run is optional; numerical reference generation remains checked above.
    if original.exists():
        assert read_scene_manifest(path)['waypoints']==json.loads(original.read_text())['waypoints']
