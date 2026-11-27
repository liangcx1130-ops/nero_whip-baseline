from pathlib import Path
import json
import mujoco
import numpy as np
import pytest

from environment_diagnostics import box_edges, point_edges, capsule_edge_clearances, EnvironmentRecorder
from archive.legacy_whip.table_edge_experiment import diagnostic_without_rope_table, collision_matrix, ORIGINAL
from build_scene import read_scene_manifest
from run_task import run_scene


def test_capsule_finite_edge_gap_is_exact_for_interior_endpoint_and_crossing():
    centers=np.zeros((3,3));axes=np.tile([1.,0.,0.],(3,1))
    half=np.full(3,.5);radii=np.full(3,.1)
    starts=np.array([[0,.3,-1],[2,0,-1],[0,0,-1.]])
    ends=starts+[0,0,2.]
    gaps=capsule_edge_clearances(centers,axes,half,radii,starts,ends)
    assert gaps[0]==pytest.approx([.2,1.4,-.1],abs=1e-9)


def test_box_edges_identify_top_rear_and_side_without_infinite_edge_extension():
    starts,ends,names=box_edges(np.array([.85,0,.42]),np.array([1.1,1.1,.03]))
    assert len(names)==12
    gap,index=point_edges(np.array([-.25,.2,.45]),starts,ends)
    assert gap==pytest.approx(0.,abs=1e-12)
    assert names[index]=='y_edge_x-1_z+1'
    gap,_=point_edges(np.array([-.25,2.,.45]),starts,ends)
    assert gap==pytest.approx(.9)


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen original right-arm reference required')
def test_diagnostic_only_disables_exact_rope_table_pair_family(tmp_path):
    before=ORIGINAL.read_bytes(),ORIGINAL.with_suffix('.json').read_bytes()
    output=diagnostic_without_rope_table(ORIGINAL,tmp_path/'disabled')
    a,b=[mujoco.MjModel.from_xml_path(str(p)) for p in [ORIGINAL,output]]
    wanted=collision_matrix(a)
    table=a.geom('table').id
    rope=[i for i in range(a.ngeom) if a.geom(i).name.startswith('rope_geom_')]
    wanted[rope,table]=False;wanted[table,rope]=False
    assert np.array_equal(collision_matrix(b),wanted)
    for field in ['body_mass','body_inertia','geom_size','geom_friction','geom_solref','geom_solimp',
                  'actuator_forcerange','eq_data','key_qpos']:
        assert np.array_equal(getattr(a,field),getattr(b,field))
    assert read_scene_manifest(output)['diagnostic_only']
    assert read_scene_manifest(output)['waypoints']==read_scene_manifest(ORIGINAL)['waypoints']
    assert before==(ORIGINAL.read_bytes(),ORIGINAL.with_suffix('.json').read_bytes())


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen original right-arm reference required')
def test_observer_does_not_change_dynamics_and_records_synchronized_targets(tmp_path):
    reports=[]
    for name,factory in [('plain',None),('observed',EnvironmentRecorder)]:
        reports.append(run_scene(ORIGINAL,tmp_path/name/'run.json',duration=.025,record_frames=True,
                                 whip_goal='forward_hit',observer_factory=factory))
    a,b=[np.load(tmp_path/name/'run.npz') for name in ['plain','observed']]
    assert np.array_equal(a['qpos'],b['qpos'])
    assert np.array_equal(a['qvel'],b['qvel'])
    state=np.load(tmp_path/'observed/run.environment.npz')
    assert state['time'][0]==pytest.approx(0.,abs=1e-12)
    assert np.array_equal(state['target_q'][0],state['actual_q'][0])
    assert state['actual_tcp'][0]==pytest.approx(state['planned_tcp'][0],abs=1e-12)
    from archive.legacy_whip.analyze_table_edge import summarize
    summary=summarize(tmp_path/'observed/run.json')
    assert not summary['full_critical_window_observed']
    assert not summary['layer_1_success']
    assert not summary['layer_2_success']


def test_capsule_box_clearance_handles_finite_box_and_overlap_indicator():
    from archive.legacy_whip.analyze_table_edge import capsule_box_gaps
    centers=np.array([[0.,0.,2.],[2.,0.,0.],[0.,0.,0.]])
    axes=np.tile([1.,0.,0.],(3,1))
    gaps=capsule_box_gaps(centers,axes,np.full(3,.5),np.full(3,.1),np.zeros(3),np.ones(3))
    assert gaps==pytest.approx([.9,.4,-.1],abs=1e-8)


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen original right-arm reference required')
def test_preparation_repair_preserves_initial_pose_main_cast_and_all_physics(tmp_path):
    from archive.legacy_whip.table_edge_experiment import preparation_residual
    source_bytes=ORIGINAL.read_bytes(),ORIGINAL.with_suffix('.json').read_bytes()
    result=preparation_residual(ORIGINAL,tmp_path/'repair',2,-.3)
    old,new=[read_scene_manifest(p) for p in [ORIGINAL,result]]
    a,b=[mujoco.MjModel.from_xml_path(str(p)) for p in [ORIGINAL,result]]
    for field in ['geom_contype','geom_conaffinity','geom_size','body_mass','body_inertia',
                  'geom_friction','geom_solref','geom_solimp','dof_damping','jnt_stiffness',
                  'eq_data','actuator_forcerange','key_qpos']:
        assert np.array_equal(getattr(a,field),getattr(b,field))
    assert a.opt.timestep==b.opt.timestep
    times=np.array(old['scene']['whip']['demonstration_times_s'])
    for key in ['demonstration','demonstration_slopes']:
        qa,qb=[np.array(m['waypoints'][key]) for m in [old,new]]
        assert np.array_equal(qa[times>=5.2],qb[times>=5.2])
    assert new['table_edge_repair']['initial_pose_unchanged']
    assert old['material']==new['material']
    assert source_bytes==(ORIGINAL.read_bytes(),ORIGINAL.with_suffix('.json').read_bytes())


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen original right-arm reference required')
def test_preparation_repair_rejects_modifying_main_acceleration(tmp_path):
    from archive.legacy_whip.table_edge_experiment import preparation_residual
    with pytest.raises(ValueError,match='end before'):
        preparation_residual(ORIGINAL,tmp_path/'bad',2,-.3,fall=(4.35,5.3))


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen original right-arm reference required')
def test_diagnostic_collision_experiment_cannot_claim_task_success(tmp_path,monkeypatch):
    from tasks import whip
    source=diagnostic_without_rope_table(ORIGINAL,tmp_path/'disabled')
    monkeypatch.setattr(whip,'outcome',lambda metrics,config:(True,'would_have_succeeded'))
    report=run_scene(source,tmp_path/'run.json',duration=.001,whip_goal='forward_hit')
    assert report['diagnostic_only']
    assert not report['eligible_as_final_result']
    assert not report['task_success']
    assert not report['first_forward_hit_success']
    assert not report['knock_off_success']


@pytest.mark.skipif(not ORIGINAL.exists(),reason='Frozen original right-arm reference required')
def test_independent_config_reconstructs_the_selected_edge_clearance_reference(tmp_path):
    import hashlib
    from archive.legacy_whip.table_edge_experiment import preparation_residual,ROOT
    config=json.loads((ROOT/'archive/legacy_whip/configs/whip_table_edge.json').read_text())
    source=ROOT/config['source_scene']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==config['source_scene_sha256']
    repair=config['preparation_repair']
    scene=preparation_residual(source,tmp_path/'configured',repair['joint'],repair['offset_rad'],
                              tuple(repair['rise_s']),tuple(repair['fall_s']))
    reference=ROOT/'build/verification/table_edge/C_late_fade465/candidate.scene.xml'
    if reference.exists():
        assert read_scene_manifest(scene)['waypoints']==read_scene_manifest(reference)['waypoints']


def test_phase_marker_uses_main_cast_peak_instead_of_preparatory_return_peak():
    from archive.legacy_whip.analyze_table_edge import phase_boundaries
    t=np.arange(0.,7.,.002)
    # An earlier preparatory transient has a larger speed than the main cast.
    vx=-np.exp(-((t-4.4)/.12)**2)+5*np.exp(-((t-4.95)/.04)**2)+np.exp(-((t-5.75)/.12)**2)
    tcp=np.c_[np.cumsum(vx)*.002,np.zeros_like(t),np.ones_like(t)]
    phases=phase_boundaries(t,tcp)
    assert phases['peak_tcp_speed_s']==pytest.approx(5.75,abs=.01)
    assert phases['backswing_end_s']<5.2
