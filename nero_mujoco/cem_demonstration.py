#!/usr/bin/env python3
"""Reproducible, feasibility-first CEM around the accepted offline demonstration."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from archive.legacy_whip.aim_whip import capsule_box_distance
from clearance_first_whip import ClearanceRecorder, downward, posture, solve_soft_pose
from demonstration_rope_layout import apply_layout
from demonstrations import reference_slopes, sample_reference
from optimize_nero_demonstration import CSV, SOURCE, SPEED, ease, generate, write_json
from run_task import run_scene
from rear_clearance import sample_rear_clearance, sample_table_perimeter
from tasks.forward_strike import ForwardStrikeMonitor

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'build/clearance_first/selected_downward'
NAMES = ('edge_lift_m', 'preparation_horizontal_m', 'aim_yaw_rad', 'preparation_tool_roll_rad',
         'j4_extension_deg', 'j4_start_source_s', 'j4_duration_source_s', 'joint2_advance_source_s')
BOUNDS = np.array([[0., .24], [-.08, .20], [-.2, .6], [-.4, .4],
                   [0., 20.], [6.4, 8.4], [.6, 1.8], [-.16, .25]])
CENTER = np.array([.02, 0., .10, 0., 10., 8.2, 1.0, -.1])
INITIAL_STD = np.array([.04, .05, .14, .07, 5., .4, .3, .08])
WINDOW = [7./SPEED, 10.2/SPEED]
EVALUATOR_VERSION = 'full-native-table-perimeter-robot-first-v3'


def validate_parameters(theta):
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (8,) or not np.all(np.isfinite(theta)) or np.any(theta < BOUNDS[:, 0]) or np.any(theta > BOUNDS[:, 1]):
        raise ValueError('Need eight finite CEM parameters within declared bounds')
    return theta


def validate_preparation(start, rise, horizontal_axis='x'):
    if not (np.isfinite(start) and np.isfinite(rise) and 0. <= start <= 6.2 and rise >= .5 and horizontal_axis in ('x','y')):
        raise ValueError('Invalid preparation phase envelope')


def _validate_phase_correction(correction, earliest, latest):
    if correction is None:
        return
    angles = np.asarray(correction['joint_offsets_deg'], dtype=float)
    timing = np.array([correction[k] for k in ('start_s','rise_s','hold_s','fall_s')], dtype=float)
    if (angles.shape != (7,) or not np.all(np.isfinite(angles)) or np.any(np.abs(angles)>20.)
            or not np.all(np.isfinite(timing)) or timing[0]<earliest
            or timing[1]<.5 or timing[2]<0. or timing[3]<.5 or timing.sum()>latest):
        raise ValueError('Invalid independent forward correction')


def validate_forward_correction(correction):
    _validate_phase_correction(correction,6.2,9.8)


def validate_backswing_correction(correction):
    _validate_phase_correction(correction,4.5,8.4)


def _phase_correction_reference(times, correction):
    if correction is None:
        return np.zeros((len(times),7))
    start,rise,hold,fall = [correction[k] for k in ('start_s','rise_s','hold_s','fall_s')]
    weight = ease((times-start)/rise)*(1-ease((times-start-rise-hold)/fall))
    return weight[:,None]*np.radians(correction['joint_offsets_deg'])


def forward_correction_reference(times, correction):
    validate_forward_correction(correction)
    return _phase_correction_reference(times,correction)


def validate_search_extent(tcp_corridor_m, phase_advance_source_s):
    if not np.isfinite(tcp_corridor_m) or not .25 <= tcp_corridor_m <= .45:
        raise ValueError('TCP search corridor must be within .25 to .45 m')
    if phase_advance_source_s is not None and (
            not np.isfinite(phase_advance_source_s) or not -.16 <= phase_advance_source_s <= .5):
        raise ValueError('J2 source advance must be within -.16 to .5 s')


def transform_reference(model, times, recorded, theta, preparation_start=6.2, preparation_rise=.9, horizontal_axis='x', forward_correction=None, backswing_correction=None, tcp_corridor_m=.25, phase_advance_source_s=None):
    theta = validate_parameters(theta)
    validate_preparation(preparation_start,preparation_rise,horizontal_axis)
    validate_forward_correction(forward_correction)
    validate_backswing_correction(backswing_correction)
    validate_search_extent(tcp_corridor_m,phase_advance_source_s)
    frozen_until = min(6.2,preparation_start)
    with np.load(BASE/'reference.npz', allow_pickle=False) as frozen:
        if not np.array_equal(times, frozen['resampled_source_times_s']):
            raise ValueError('Frozen accepted trajectory timestamps differ')
        base = frozen['positions_rad'].copy()
    lift, forward_shift, yaw, wrist, amplitude, start, duration, advance = theta
    if phase_advance_source_s is not None:
        advance = float(phase_advance_source_s)
    path = base.copy()
    # Delay/advance J2 only, keeping forward J1 motion independent of descent.
    # The wide quintic rise keeps warped source time strictly increasing. Absolute
    # duration, solver dt and 1.5x motion scaling remain unchanged.
    phase = ease((times-6.2)/1.2)*(1-ease((times-8.5)/1.2))
    if advance:
        slopes = reference_slopes(base, times)
        path[:,1] = [sample_reference(base, times, t+advance*w, 'pchip', slopes)[1]
                     for t,w in zip(times, phase)]
    clearance_reference = path.copy()
    aim = ease((times-6.2)/1.8)*(1-ease((times-8.4)/1.6))
    path[:, 0] += yaw*aim
    wrist_weight = ease((times-preparation_start)/preparation_rise)*(1-ease((times-7.8)/1.2))
    path[:, 3] += math.radians(amplitude)*ease((times-start)/duration)
    ids = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qids, dofs = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    initial = data.qpos.copy(); sid = model.site('right_grasp').id
    corridor = ease((times-preparation_start)/preparation_rise)*(1-ease((times-8.8)/1.))
    correction = np.zeros_like(path); previous = np.zeros(7)
    height_targets = np.full(len(path), np.nan)
    position_targets = np.full_like(path[:,:3], np.nan)
    orientation_targets = np.full((len(path),3,3),np.nan)
    if lift or forward_shift or wrist:
        for i,w in enumerate(corridor):
            if not w:
                continue
            data.qpos[:] = initial; data.qpos[qids] = clearance_reference[i]
            mujoco.mj_kinematics(model, data)
            accepted_z = float(data.site_xpos[sid, 2])
            data.qpos[qids] = path[i]; mujoco.mj_kinematics(model, data)
            position = data.site_xpos[sid].copy()
            position[0 if horizontal_axis == 'x' else 1] += forward_shift*w
            position[2] += lift*w
            position[2] += w*ease(lift/.02)*(accepted_z-data.site_xpos[sid, 2])
            height_targets[i] = position[2]
            position_targets[i] = position
            axis = data.site_xmat[sid].reshape(3,3)[:,2].copy()
            if lift or forward_shift:
                data.qpos[qids] += previous
                positioned = solve_soft_pose(model,data,qids,dofs,sid,position,axis,path[i])
            else:
                positioned = path[i].copy()
            # The roll target is relative to the achieved position-IK pose,
            # avoiding an unreachable original full orientation at a raised TCP.
            # Keep only position-IK memory; accumulating roll here would apply
            # the requested rotation again at every reference sample.
            previous = positioned-path[i]
            data.qpos[qids] = positioned; mujoco.mj_kinematics(model,data)
            rotation = data.site_xmat[sid].reshape(3,3).copy()
            angle = wrist*wrist_weight[i]
            cosine,sine = math.cos(angle),math.sin(angle)
            goal_rotation = rotation@np.array([[cosine,-sine,0.],[sine,cosine,0.],[0.,0.,1.]])
            orientation_targets[i] = goal_rotation
            if angle:
                achieved_position = data.site_xpos[sid].copy()
                solved = solve_soft_pose(model,data,qids,dofs,sid,achieved_position,
                    goal_rotation[:,2],positioned,orientation_goal=goal_rotation)
            else:
                solved = positioned
            correction[i] = solved-path[i]
        width = 11 if preparation_start < 6.2 else 21
        for _ in range(2):
            for j in range(7):
                correction[:, j] = np.convolve(correction[:, j], np.ones(width)/width, mode='same')
        if preparation_start < 6.2:
            support = ease((times-preparation_start)/.3)*(1-ease((times-9.5)/.3))
            correction *= support[:,None]
        else:
            correction *= corridor[:,None]
        path += correction
    # Independent joint-space pulse permits shoulder/elbow redundancy without
    # forcing a Cartesian translation at the original tool orientation.
    path += forward_correction_reference(times,forward_correction)
    path += _phase_correction_reference(times,backswing_correction)
    # This replaces the old exact-J4-end pin locally; the accepted file and
    # legacy generator keep their original semantics.
    limits = model.jnt_range[ids]
    if np.any(path < limits[:, 0]) or np.any(path > limits[:, 1]):
        raise ValueError('CEM correction exceeds original joint position limits')
    if not np.array_equal(path[times <= frozen_until], base[times <= frozen_until]):
        raise ValueError('CEM changed the frozen preparation prefix')
    max_tcp = 0.; height_error = 0.; position_error = 0.; rotation_error = 0.; core_rotation_error = 0.
    core_height_changes = []; core_forward_changes = []
    for i,(old,new) in enumerate(zip(base,path)):
        data.qpos[qids] = old; mujoco.mj_kinematics(model, data)
        position = data.site_xpos[sid].copy()
        data.qpos[qids] = new; mujoco.mj_kinematics(model, data)
        max_tcp = max(max_tcp, float(np.linalg.norm(position-data.site_xpos[sid])))
        if np.isfinite(height_targets[i]):
            height_error = max(height_error, abs(float(data.site_xpos[sid,2])-height_targets[i]))
            position_error = max(position_error,float(np.linalg.norm(data.site_xpos[sid]-position_targets[i])))
            relative = orientation_targets[i]@data.site_xmat[sid].reshape(3,3).T
            angle_error = math.acos(float(np.clip((np.trace(relative)-1)/2,-1.,1.)))
            rotation_error = max(rotation_error,angle_error)
            if 6. <= times[i] <= 7.5:
                core_rotation_error = max(core_rotation_error,angle_error)
        if 7. <= times[i] <= 7.9:
            core_height_changes.append(float(data.site_xpos[sid,2]-position[2]))
            core_forward_changes.append(float(data.site_xpos[sid,0]-position[0]))
    if max_tcp > tcp_corridor_m:
        raise ValueError(f'CEM correction changes accepted TCP corridor by more than {tcp_corridor_m:g} m')
    terminal = posture(model, data)
    if not downward(terminal):
        raise ValueError('J4 extension violates downward finish')
    return path, dict(cem_parameters=dict(zip(NAMES,map(float,theta))),
        accepted_reference_sha256=hashlib.sha256((BASE/'reference.npz').read_bytes()).hexdigest(),
        preparation_bitwise_preserved_before_source_s=frozen_until,
        preparation_start_source_s=preparation_start, preparation_rise_source_s=preparation_rise,
        preparation_horizontal_axis=horizontal_axis,
        independent_forward_correction=forward_correction,
        independent_backswing_correction=backswing_correction,
        accepted_joint_rms_change_rad=float(np.sqrt(np.mean((path-base)**2))),
        maximum_accepted_tcp_change_m=max_tcp,
        accepted_tcp_corridor_m=tcp_corridor_m,
        joint2_source_advance_s=float(advance),
        maximum_smoothed_clearance_height_error_m=height_error,
        maximum_smoothed_clearance_position_error_m=position_error,
        maximum_smoothed_tool_rotation_error_deg=math.degrees(rotation_error),
        maximum_preparation_core_tool_rotation_error_deg=math.degrees(core_rotation_error),
        preparation_ik_orientation='position/axis IK then full tool-roll IK',
        clearance_core_actual_forward_change_range_m=[min(core_forward_changes),max(core_forward_changes)],
        clearance_core_actual_height_change_range_m=[min(core_height_changes),max(core_height_changes)],
        terminal_reference=terminal,
        terminal_reference_downward=True, j4_extension_is_dynamic_reference=True,
        phase_adjustment='J2 only; monotone warped source time; absolute duration fixed')


def generate_candidate(theta, directory, layout_deg=45., bend_deg=40., preparation_start=6.2, preparation_rise=.9, horizontal_axis='x', forward_correction=None, backswing_correction=None, tcp_corridor_m=.25, phase_advance_source_s=None):
    theta = validate_parameters(theta)
    validate_preparation(preparation_start,preparation_rise,horizontal_axis)
    validate_forward_correction(forward_correction)
    validate_backswing_correction(backswing_correction)
    validate_search_extent(tcp_corridor_m,phase_advance_source_s)
    if not (0 <= layout_deg <= 90 and -60 <= bend_deg <= 60):
        raise ValueError('Initial rope shape outside validated bounds')
    scene, audit = generate([0., 0., 0., 0., 0., 0., layout_deg], directory,
        reference_transform=lambda m,t,q:transform_reference(m,t,q,theta,preparation_start,preparation_rise,horizontal_axis,forward_correction,backswing_correction,tcp_corridor_m,phase_advance_source_s),
        layout_transform=lambda m,d,f:apply_layout(m,d,f,layout_deg,bend_deg))
    manifest = json.loads(scene.with_suffix('.json').read_text())
    manifest['scene']['whip']['first_forward_window_s'] = WINDOW
    # Same duration for every candidate; allow time to verify persistent departure.
    manifest['scene']['duration_s'] = manifest['scene']['whip']['demonstration_times_s'][-1]+2.
    manifest['demonstration_optimization']['first_forward_window_s'] = WINDOW
    audit['first_forward_window_s'] = WINDOW
    audit['phases_source_s'] = dict(lift=[0.,6.], backswing=[6.,7.], forward=[7.,8.6],
        follow_through=[float(theta[5]),float(theta[5]+theta[6])],
        observation=[float(manifest['scene']['whip']['demonstration_times_s'][-1]*SPEED),
                     float(manifest['scene']['duration_s']*SPEED)])
    manifest['demonstration_optimization']['phases_source_s'] = audit['phases_source_s']
    write_json(scene.with_suffix('.json'), manifest)
    write_json(Path(directory)/'candidate.json', audit)
    return scene, audit


class CEMRecorder(ClearanceRecorder):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.collision_audit_end = self.duration
        self.progress = ForwardStrikeMonitor(model, physics.geoms, manifest['scene']['whip'], {})
        self.outgoing_gap = None
        self.jacobian = np.zeros((3, model.nv))
        self.rear_minimum_clearance = None
        self.rear_low_material_time = 0.
        self.rear_first_exit = None
        self.rear_crossing_clearance = None
        self.rear_ids = np.array(sorted(self.rope))
        self.rear_scope = [manifest['demonstration_optimization'].get('preparation_start_source_s',6.2)/SPEED,8./SPEED]
        self.perimeter_scope = [self.rear_scope[0],self.window[1]]
        self.perimeter_states = {name:dict(minimum_outside_clearance_m=None,
            minimum_crossing_clearance_m=None,below_margin_material_fraction_time_s=0.)
            for name in ('x_min','x_max','y_min','y_max')}
        self.native_edge_faces = {}

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        time = float(data.time)-self.model.opt.timestep
        for index,contact in enumerate(data.contact):
            a,b = int(contact.geom1),int(contact.geom2)
            if self.table not in (a,b) or (b if a == self.table else a) not in self.rope:
                continue
            center = data.geom_xpos[self.table]; half = self.model.geom_size[self.table]
            distances = np.array([abs(contact.pos[0]-(center[0]-half[0])),
                abs(contact.pos[0]-(center[0]+half[0])),abs(contact.pos[1]-(center[1]-half[1])),
                abs(contact.pos[1]-(center[1]+half[1]))])
            if np.min(distances) >= .012:
                continue
            mujoco.mj_contactForce(self.model,data,index,self.force)
            if self.force[0] < .001:
                continue
            names = ('x_min','x_max','y_min','y_max'); face = names[int(np.argmin(distances))]
            event = self.native_edge_faces.setdefault(face,dict(normal_impulse_ns=0.,                first_contact=dict(time_s=time,position_world_m=contact.pos.tolist(),                    rope_geom=self.model.geom(b if a == self.table else a).name,                    near_faces=[name for name,distance in zip(names,distances) if distance < .012])))
            event['normal_impulse_ns'] += float(self.force[0])*self.model.opt.timestep
        if step % self.sample_every == 0 and self.perimeter_scope[0] <= time <= self.perimeter_scope[1]:
            ids = self.rear_ids
            faces = sample_table_perimeter(data.geom_xpos[ids],
                data.geom_xmat[ids].reshape(-1,3,3)[:,:,2],self.model.geom_size[ids,1],
                self.model.geom_size[ids,0],data.geom_xpos[self.table],self.model.geom_size[self.table])['faces']
            for name,sampled in faces.items():
                state = self.perimeter_states[name]
                for key in ('minimum_outside_clearance_m','minimum_crossing_clearance_m'):
                    value = sampled[key]
                    if value is not None:
                        state[key] = value if state[key] is None else min(state[key],value)
                state['below_margin_material_fraction_time_s'] += sampled['below_margin_fraction']*self.sample_every*self.model.opt.timestep
            if time <= self.rear_scope[1]:
                sampled = faces['x_min']; gap = sampled['minimum_outside_clearance_m']
                if gap is not None:
                    self.rear_minimum_clearance = gap if self.rear_minimum_clearance is None else min(self.rear_minimum_clearance,gap)
                    self.rear_low_material_time += sampled['below_margin_fraction']*self.sample_every*self.model.opt.timestep
                    if self.rear_first_exit is None:
                        self.rear_first_exit = dict(time_s=time,minimum_surface_clearance_m=gap)
                crossing = sampled['minimum_crossing_clearance_m']
                if crossing is not None:
                    self.rear_crossing_clearance = crossing if self.rear_crossing_clearance is None else min(self.rear_crossing_clearance,crossing)
        if not self.window[0] <= time <= self.window[1]:
            return
        monitor = self.progress
        monitor.update_progress(data.geom_xpos[monitor.geoms]@monitor.direction,
            float(data.geom_xpos[self.cube]@monitor.direction)-self.model.geom_size[self.cube]@abs(monitor.direction)-.2)
        if step % self.sample_every:
            return
        eligible = []
        for i in range(monitor.first_distal,len(monitor.geoms)):
            if monitor.return_latched[i]:
                continue
            geom = monitor.geoms[i]
            mujoco.mj_jac(self.model,data,self.jacobian,None,data.geom_xpos[geom],self.model.geom_bodyid[geom])
            if (self.jacobian@pre_qvel)@monitor.direction > .01:
                eligible.append(geom)
        if not eligible:
            return
        ids = np.array(eligible)
        gaps,_ = capsule_box_distance(data.geom_xpos[ids],
            data.geom_xmat[ids].reshape(-1,3,3)[:,:,2],self.model.geom_size[ids,1],
            self.model.geom_size[ids,0],data.geom_xpos[self.cube],
            data.geom_xmat[self.cube].reshape(3,3),self.model.geom_size[self.cube])
        gap = float(np.min(gaps))
        self.outgoing_gap = gap if self.outgoing_gap is None else min(self.outgoing_gap,gap)

    def finish(self, data, report):
        super().finish(data,report)
        report['clearance_stage']['collision_audit_end_s'] = self.collision_audit_end
        report['clearance_stage']['scope'] = 'Full episode: robot, table edge, environment; tabletop forbidden during forward window'
        report['search_measurements']['minimum_outgoing_distal_gap_m'] = self.outgoing_gap
        report['rear_clearance_state'] = dict(minimum_all_rope_surface_clearance_m=self.rear_minimum_clearance,
            minimum_crossing_surface_clearance_m=self.rear_crossing_clearance,
            below_margin_material_fraction_time_s=self.rear_low_material_time,first_material_exit=self.rear_first_exit,
            scope_s=self.rear_scope,sampling_s=self.sample_every*self.model.opt.timestep,
            scope='All rope capsule centerlines, finite rear face; native collisions remain authoritative')
        report['table_perimeter_state'] = dict(faces=self.perimeter_states,
            scope_s=self.perimeter_scope,sampling_s=self.sample_every*self.model.opt.timestep,
            native_edge_faces=self.native_edge_faces,
            face_weighted_below_margin_time_s=sum(face['below_margin_material_fraction_time_s'] for face in self.perimeter_states.values()),
            scope='All rope and four finite faces; face-weighted time can count corners twice; native collisions authoritative')


def rank_result(result):
    """Native hard validity, robot clearance, then perimeter/target performance."""
    if not result.get('valid',False):
        return (3.,0.,0.,result.get('violation',100.),0.,0.,0.)
    if not result.get('hard_constraints_passed',True):
        return (2.,0.,0.,result['violation'],result.get('outgoing_gap_m',3.),0.,0.)
    if not result.get('feasible',False):
        impulses = result.get('impulses_ns',{})
        robot = float(impulses.get('rope_robot',0.) > 0.)
        edge = float(impulses.get('rope_table_edge',0.) > 0.)
        return (1.,robot,edge,result['violation'],result.get('outgoing_gap_m',3.),0.,0.)
    return (0.,-float(result['knock_off']),-float(result['first_forward_hit']),
            result['outgoing_gap_m']-min(result['departure_progress'],2.)*.1
            -min(result['first_forward_impulse_ns'],1.)*.1,result['reference_rms_rad'],0.,0.)


def evaluate(job, candidate_generator=None, observer_factory=None):
    theta, directory, layout, bend, perturbation, seed, *preparation = job
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError('Choose a new CEM candidate directory')
    try:
        generator = generate_candidate if candidate_generator is None else candidate_generator
        scene,audit = generator(theta,directory,layout,bend,*preparation)
        recorder = CEMRecorder if observer_factory is None else observer_factory
        report = run_scene(scene,directory/'run.json',headless=True,record_frames=True,
            whip_goal='forward_hit',observer_factory=recorder,perturbation_deg=perturbation,seed=seed)
        stage = report['clearance_stage']; metrics = report['metrics']; measured = report['search_measurements']
        limits = measured['maximum_actual_joint_limit_excess_rad']
        valid = bool(report['completed'] and report['numerically_valid'] and not report.get('diagnostic_only',False))
        hard = bool(stage['terminal_downward'] and limits <= .01 and not metrics['robot_cube_contacts']
                    and not metrics['robot_nonrope_penetration_checks']
                    and metrics['peak_arm_speed_rad_s'] <= report['parameter_snapshot']['scene']['maximum_arm_speed_rad_s']+.01)
        impulses = stage['forbidden_normal_impulses_ns']
        rear = report.get('rear_clearance_state',{})
        faces = report.get('table_perimeter_state',{}).get('faces',{})
        if faces:
            geometry_cost = sum(2*face['below_margin_material_fraction_time_s']
                +2*max(0.,.015-face['minimum_outside_clearance_m'])
                if face['minimum_outside_clearance_m'] is not None else 0. for face in faces.values())
        else:
            gap = rear.get('minimum_all_rope_surface_clearance_m')
            geometry_cost = 2*rear.get('below_margin_material_fraction_time_s',0.)
            if gap is not None:
                geometry_cost += 2*max(0.,.015-gap)
        violation = float(sum(np.log1p(v) for v in impulses.values())+geometry_cost
            +10*max(0.,limits-.01)+int(not hard))
        gap = measured['minimum_outgoing_distal_gap_m']
        feasible = bool(valid and hard and not impulses)
        result = dict(directory=str(directory.resolve()),parameters=list(map(float,theta)),layout_deg=layout,bend_deg=bend,
            valid=valid,hard_constraints_passed=hard,feasible=feasible,violation=violation,
            impulses_ns=impulses,rear_clearance_state=rear,
            table_perimeter_state=report.get('table_perimeter_state',{}),
            first_forward_hit=bool(report['first_forward_hit_success']),
            knock_off=bool(report['first_forward_hit_success'] and report['knock_off_success']),
            promoted=bool(feasible and report['first_forward_hit_success'] and report['knock_off_success']),
            outgoing_gap_m=float(gap) if gap is not None else 3.,
            first_forward_impulse_ns=metrics['first_forward_distal_normal_impulse_ns'],
            departure_progress=metrics['cube_max_departure_progress'],
            reference_rms_rad=audit['accepted_joint_rms_change_rad'],terminal_downward=stage['terminal_downward'],
            cube_off_pedestal_duration_s=metrics.get('cube_off_pedestal_duration_s',0.),
            cube_has_pedestal_top_support=metrics.get('cube_has_pedestal_top_support',True),
            outcome=report['outcome'],wall_time_s=report['wall_time_s'])
    except (ValueError,RuntimeError,OSError) as exc:
        result = dict(directory=str(directory.resolve()),parameters=list(map(float,theta)),layout_deg=layout,bend_deg=bend,
            valid=False,feasible=False,promoted=False,violation=100.,outcome=str(exc))
    directory.mkdir(parents=True,exist_ok=True)
    result['score_version'] = EVALUATOR_VERSION
    result['rank'] = list(rank_result(result))
    write_json(directory/'result.json',result)
    return result


def update_distribution(mean, std, elites, smoothing=.65):
    elites = np.asarray(elites,dtype=float)
    next_mean = np.clip((1-smoothing)*mean+smoothing*elites.mean(axis=0),BOUNDS[:,0],BOUNDS[:,1])
    floor = .04*(BOUNDS[:,1]-BOUNDS[:,0])
    next_std = np.maximum(floor,np.sqrt((1-smoothing)*std**2+smoothing*elites.var(axis=0)))
    return next_mean,next_std


def search(output, population=12, rounds=4, workers=4, seed=20261103, layout=45., bend=40., preparation_start=6.2, preparation_rise=.9, initial_mean=None, active_names=None, stop_on_feasible=False, horizontal_axis='x'):
    validate_preparation(preparation_start,preparation_rise,horizontal_axis)
    if population < 5 or rounds < 1 or workers < 1:
        raise ValueError('Need population>=5, rounds>=1 and workers>=1')
    validated_mean = None if initial_mean is None else validate_parameters(initial_mean).copy()
    if active_names is not None and (not active_names or not set(active_names) <= set(NAMES)):
        raise ValueError('Active parameters must be a nonempty subset of NAMES')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    protected = [CSV,SOURCE,SOURCE.with_suffix('.json'),BASE/'reference.npz',BASE/'run.json']
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    for source in (Path(__file__),ROOT/'clearance_first_whip.py',ROOT/'optimize_nero_demonstration.py',ROOT/'demonstration_rope_layout.py',ROOT/'rear_clearance.py'):
        (output/source.name).write_bytes(source.read_bytes())
    mean,std = CENTER.copy(),INITIAL_STD.copy()
    if preparation_start < 6.2:
        mean = np.array([.08,.08,0.,0.,10.,8.4,1.2,0.])
        std = np.array([.04,.035,.12,.20,5.,.3,.3,.05])
    if validated_mean is not None:
        mean = validated_mean
    active = np.array([active_names is None or name in active_names for name in NAMES])
    fixed = mean.copy(); std[~active] = 0.
    rng = np.random.default_rng(seed)
    results = []; history = []; elite_count = max(2,math.ceil(population*.2))
    write_json(output/'config.json',dict(seed=seed,population=population,rounds=rounds,workers=workers,
        score_version=EVALUATOR_VERSION,names=NAMES,bounds=BOUNDS.tolist(),layout_deg=layout,bend_deg=bend,protected_sha256=hashes,
        window_s=WINDOW,motion_speed=SPEED,preparation_start_source_s=preparation_start,
        preparation_rise_source_s=preparation_rise,horizontal_axis=horizontal_axis,initial_mean=mean.tolist(),initial_std=std.tolist(),
        active_names=[name for name,enabled in zip(NAMES,active) if enabled],
        stop_on_feasible=stop_on_feasible,ranking='lexicographic invalidity, full-episode clearance, knock-off, outgoing hit, outgoing gap'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(rounds):
            samples = np.clip(rng.normal(mean,std,(population,8)),BOUNDS[:,0],BOUNDS[:,1])
            samples[0] = mean
            if generation == 0:
                samples[1] = [0.,0.,0.,0.,0.,7.8,1.2,0.]  # exact accepted trajectory under the new common evaluator
                samples[2] = [0.,0.,0.,0.,15.,6.4,1.,0.]
                samples[3] = [0.,0.,0.,0.,20.,7.,.8,0.]
                if preparation_start < 6.2:
                    samples[2] = [.12,0.,0.,0.,10.,8.4,1.2,0.]
                    samples[3] = [.16,.16,0.,0.,10.,8.4,1.2,0.]
                    if population >= 9:
                        samples[4:9] = [[.20,0.,0.,-.2,10.,8.4,1.2,0.],
                            [.16,0.,0.,.2,10.,8.4,1.2,0.],
                            [.16,0.,0.,-.2,10.,8.4,1.2,0.],
                            [.20,0.,0.,.35,10.,8.4,1.2,0.],
                            [.20,0.,0.,-.35,10.,8.4,1.2,0.]]
            else:
                samples[1] = min(results,key=lambda r:(rank_result(r),r['directory']))['parameters']
            samples[:,~active] = fixed[~active]
            jobs = [(p,output/f'g{generation:02d}_{i:02d}',layout,bend,0.,seed,preparation_start,preparation_rise,horizontal_axis) for i,p in enumerate(samples)]
            generation_results = list(pool.map(evaluate,jobs))
            results.extend(generation_results)
            ordered = sorted(generation_results,key=lambda r:(rank_result(r),r['directory']))
            usable = [r for r in ordered if r['valid']]
            if usable:
                feasible_elites = [r for r in usable if r['feasible']]
                robot_clean = [r for r in usable if r.get('hard_constraints_passed',True)
                    and not r.get('impulses_ns',{}).get('rope_robot',0.)]
                selected = feasible_elites or robot_clean or usable
                elites = np.array([r['parameters'] for r in selected[:elite_count]])
                mean,std = update_distribution(mean,std,elites)
            else:
                # No valid samples: spread search rather than shrink around failures.
                std = np.minimum(std*1.3,(BOUNDS[:,1]-BOUNDS[:,0])*.5)
            mean[~active] = fixed[~active]; std[~active] = 0.
            best = min(results,key=lambda r:(rank_result(r),r['directory']))
            history.append(dict(generation=generation,mean=mean.tolist(),std=std.tolist(),valid=len(usable),
                feasible=sum(r['feasible'] for r in generation_results),best=best))
            write_json(output/'summary.json',dict(history=history,results=results,best=best))
            print(json.dumps(history[-1]),flush=True)
            if stop_on_feasible and best['feasible']:
                break
    preserved = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()}
    if not all(preserved.values()):
        raise RuntimeError('Protected input changed during CEM search')
    write_json(output/'summary.json',dict(history=history,results=results,best=best,source_preserved=preserved))
    return best


def screen_shapes(output, workers=6, seed=20261103):
    """Compare shape families using common trajectories; never average families."""
    if workers < 1:
        raise ValueError('Workers must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'cem_demonstration.py').write_bytes(Path(__file__).read_bytes())
    vectors = [[0.,0.,0.,0.,0.,7.8,1.2,0.], [0.,0.,0.,0.,15.,6.4,1.,0.]]
    reused = [ROOT/'build/cem_demonstration/pilot_02/g00_01/result.json',
              ROOT/'build/cem_demonstration/pilot_02/g00_02/result.json']
    jobs = []; results = []
    for layout in (15.,45.,75.):
        for bend in (-40.,40.):
            for i,vector in enumerate(vectors):
                if layout == 45. and bend == 40. and reused[i].exists():
                    result = json.loads(reused[i].read_text())
                    if result.get('score_version') == EVALUATOR_VERSION and np.array_equal(result['parameters'],vector):
                        results.append(result); continue
                directory = output/f'layout_{layout:g}_bend_{bend:g}_seed_{i}'
                jobs.append((vector,directory,layout,bend,0.,seed))
    write_json(output/'config.json',dict(kind='controlled initial-shape screen',vectors=vectors,
        families=[[a,b] for a in (15.,45.,75.) for b in (-40.,40.)],
        reused_results=[r['directory'] for r in results],new_rollouts=len(jobs),seed=seed))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate,jobs):
            results.append(result)
            write_json(output/'summary.json',dict(results=results,best=min(results,key=rank_result)))
            print(json.dumps(result),flush=True)
    return min(results,key=rank_result)


def screen_timing(output, workers=6, seed=20261103):
    """Controlled, monotone J2 descent-delay screen with optional late J4 finish."""
    if workers < 1:
        raise ValueError('Workers must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'cem_demonstration.py').write_bytes(Path(__file__).read_bytes())
    vectors = [[0.,0.,0.,0.,amp,8.4,1.2,-delay]
               for delay in (.05,.1,.15) for amp in (0.,10.)]
    write_json(output/'config.json',dict(kind='J2-only descent-delay screen',vectors=vectors,
        layout_deg=45.,bend_deg=40.,seed=seed))
    jobs = [(v,output/f'candidate_{i:02d}',45.,40.,0.,seed) for i,v in enumerate(vectors)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate,jobs):
            results.append(result)
            write_json(output/'summary.json',dict(results=results,best=min(results,key=rank_result)))
            print(json.dumps(result),flush=True)
    return min(results,key=rank_result)


def screen_forward_clearance(output, workers=6, seed=20261103):
    """Shift along the inward +X normal of the first observed rear table edge."""
    if workers < 1:
        raise ValueError('Workers must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'cem_demonstration.py').write_bytes(Path(__file__).read_bytes())
    vectors = [[lift,forward,0.,0.,10.,8.4,1.2,0.]
               for forward in (.05,.1,.15) for lift in (0.,.06)]
    write_json(output/'config.json',dict(kind='rear-edge normal X clearance screen',vectors=vectors,
        layout_deg=45.,bend_deg=40.,seed=seed))
    jobs = [(v,output/f'candidate_{i:02d}',45.,40.,0.,seed) for i,v in enumerate(vectors)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate,jobs):
            results.append(result)
            write_json(output/'summary.json',dict(results=results,best=min(results,key=rank_result)))
            print(json.dumps(result),flush=True)
    return min(results,key=rank_result)


def screen_preparation(output, workers=9, seed=20261103):
    """Alter the end of the lift before the rope exits the rear boundary."""
    if workers < 1:
        raise ValueError('Workers must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/'cem_demonstration.py').write_bytes(Path(__file__).read_bytes())
    vectors = [[lift,forward,0.,0.,10.,8.4,1.2,0.]
               for forward in (0.,.08,.16) for lift in (0.,.08,.16)]
    write_json(output/'config.json',dict(kind='late lift and backswing preparation screen',vectors=vectors,
        preparation_start_source_s=4.5,preparation_rise_source_s=1.5,layout_deg=45.,bend_deg=40.,seed=seed))
    jobs = [(v,output/f'candidate_{i:02d}',45.,40.,0.,seed,4.5,1.5) for i,v in enumerate(vectors)]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate,jobs):
            results.append(result)
            write_json(output/'summary.json',dict(results=results,best=min(results,key=rank_result)))
            print(json.dumps(result),flush=True)
    return min(results,key=rank_result)


def screen_prepared_routing(output, workers=9, seed=20261107):
    """Test side-normal Y corrections and independent forward-oriented rope shapes."""
    if workers < 1:
        raise ValueError('Workers must be positive')
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    for source in (Path(__file__),ROOT/'clearance_first_whip.py',ROOT/'rear_clearance.py'):
        (output/source.name).write_bytes(source.read_bytes())
    controls = [(45.,40.,shift) for shift in (0.,.04,.08,.12,.16)]
    controls += [(75.,40.,0.),(75.,-40.,0.),(90.,0.,0.),(90.,-40.,0.)]
    vectors = [[.16,shift,0.,-.2,10.,8.4,1.2,0.] for layout,bend,shift in controls]
    write_json(output/'config.json',dict(kind='prepared side routing and initial-shape controls',        score_version=EVALUATOR_VERSION,controls=controls,vectors=vectors,        preparation_start_source_s=4.5,preparation_rise_source_s=1.5,horizontal_axis='y',seed=seed))
    jobs = [(v,output/f'candidate_{i:02d}',layout,bend,0.,seed,4.5,1.5,'y')
            for i,(v,(layout,bend,shift)) in enumerate(zip(vectors,controls))]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(evaluate,jobs):
            results.append(result)
            write_json(output/'summary.json',dict(results=results,best=min(results,key=rank_result)))
            print(json.dumps(result),flush=True)
    return min(results,key=rank_result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--population',type=int,default=12)
    parser.add_argument('--rounds',type=int,default=4)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=20261103)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--screen-shapes',action='store_true',help='Compare six fixed shape families using two common trajectories')
    modes.add_argument('--screen-timing',action='store_true',help='Compare six J2-delay/late-J4 combinations')
    modes.add_argument('--screen-prepared-routing',action='store_true',help='Compare inward Y shifts and initial rope families after lifting')
    modes.add_argument('--screen-preparation',action='store_true',help='Compare nine late-lift/backswing corrections')
    parser.add_argument('--preparation-start',type=float,default=6.2)
    parser.add_argument('--preparation-rise',type=float,default=.9)
    parser.add_argument('--horizontal-axis',choices=['x','y'],default='x')
    parser.add_argument('--mean',type=float,nargs=8)
    parser.add_argument('--active',nargs='+',choices=NAMES)
    parser.add_argument('--stop-on-feasible',action='store_true')
    modes.add_argument('--screen-forward-clearance',action='store_true',help='Compare rear-edge normal X clearance shifts')
    parser.add_argument('--layout-deg',type=float,default=45.)
    parser.add_argument('--bend-deg',type=float,default=40.)
    args = parser.parse_args()
    if args.screen_shapes:
        screen_shapes(args.output_dir,args.workers,args.seed)
    elif args.screen_timing:
        screen_timing(args.output_dir,args.workers,args.seed)
    elif args.screen_forward_clearance:
        screen_forward_clearance(args.output_dir,args.workers,args.seed)
    elif args.screen_preparation:
        screen_preparation(args.output_dir,args.workers,args.seed)
    elif args.screen_prepared_routing:
        screen_prepared_routing(args.output_dir,args.workers,args.seed)
    else:
        search(args.output_dir,args.population,args.rounds,args.workers,args.seed,args.layout_deg,args.bend_deg,args.preparation_start,args.preparation_rise,args.mean,args.active,args.stop_on_feasible,args.horizontal_axis)
