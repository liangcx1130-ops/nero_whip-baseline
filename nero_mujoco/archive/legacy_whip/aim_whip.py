#!/usr/bin/env python3
"""Bounded tool-axis aiming experiments around the frozen, edge-clear C motion."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene
from control import ROOT, RobotController
from demonstrations import reference_slopes, validate_path
from environment_diagnostics import EnvironmentRecorder, object_velocity
from archive.legacy_whip.first_forward_experiment import peak_reference_acceleration
from run_task import run_scene


SOURCE = ROOT/'build/verification/table_edge/final/C_selected/run.scene.xml'


def angle_degrees(a, b):
    a,b=np.asarray(a),np.asarray(b)
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return None if norm<1e-12 else float(np.degrees(np.arccos(np.clip(a@b/norm,-1.,1.))))


def rotate_toward(axis, target, radians):
    """Shortest rotation of a unit tool axis, capped before reaching the target."""
    a=np.asarray(axis,dtype=float);a=a/np.linalg.norm(a)
    b=np.asarray(target,dtype=float);b=b/np.linalg.norm(b)
    cosine=float(np.clip(a@b,-1.,1.));theta=math.acos(cosine)
    if theta<1e-10 or radians==0:return a.copy()
    tangent=b-cosine*a
    if np.linalg.norm(tangent)<1e-10:
        tangent=np.eye(3)[np.argmin(abs(a))];tangent-=a*(tangent@a)
    tangent/=np.linalg.norm(tangent)
    amount=min(float(radians),theta)
    return math.cos(amount)*a+math.sin(amount)*tangent


def capsule_box_distance(centers, axes, half_lengths, radii, box_center, box_rotation, box_half):
    """Exact capsule/OBB non-overlap distance and closest capsule-axis point.

    Box-face crossings partition the segment into <=7 quadratic intervals.
    Negative output means overlap; its magnitude is not penetration depth.
    """
    starts=centers-axes*half_lengths[:,None]
    displacement=2*axes*half_lengths[:,None]
    a=(starts-box_center)@box_rotation
    u=displacement@box_rotation
    breaks=np.divide(np.r_[box_half,-box_half][None,:]-np.tile(a,(1,2)),np.tile(u,(1,2)),
                     out=np.zeros((len(a),6)),where=abs(np.tile(u,(1,2)))>1e-14)
    bounds=np.sort(np.clip(np.c_[np.zeros(len(a)),breaks,np.ones(len(a))],0.,1.),axis=1)
    low,high=bounds[:,:-1],bounds[:,1:]
    mid=a[:,None,:]+((low+high)*.5)[...,None]*u[:,None,:]
    side=np.where(mid>box_half,box_half,np.where(mid < -box_half,-box_half,0.))
    active=abs(mid)>box_half
    denominator=np.sum(u[:,None,:]**2*active,axis=-1)
    numerator=np.sum(u[:,None,:]*(a[:,None,:]-side)*active,axis=-1)
    optimum=np.divide(-numerator,denominator,out=low.copy(),where=denominator>1e-25)
    optimum=np.clip(optimum,low,high)
    p=a[:,None,:]+optimum[...,None]*u[:,None,:]
    squared=np.sum((p-np.clip(p,-box_half,box_half))**2,axis=-1)
    indices=np.argmin(squared,axis=1);rows=np.arange(len(a))
    t=optimum[rows,indices]
    closest=starts+t[:,None]*displacement
    return np.sqrt(squared[rows,indices])-radii,closest


def audit_tool(source=SOURCE):
    m=mujoco.MjModel.from_xml_path(str(Path(source).resolve()));d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,m.key('initial').id);mujoco.mj_forward(m,d)
    sid=m.site('right_grasp').id;body=m.site_bodyid[sid]
    base=m.body('right_gripper_base').id
    rotation=d.xmat[base].reshape(3,3)
    displacement=rotation.T@(d.site_xpos[sid]-d.xpos[base])
    axis=int(np.argmax(abs(displacement)));sign=float(np.sign(displacement[axis]))
    if axis!=2 or sign!=1 or np.linalg.norm(displacement[:2])>1e-9:
        raise ValueError('Tool geometry changed; re-audit before assuming the +Z axis')
    fingers={}
    for name in ['right_gripper_joint1','right_gripper_joint2']:
        joint=m.joint(name).id
        fingers[name]=dict(axis_in_gripper_base=(rotation.T@d.xaxis[joint]).tolist(),
                           joint_range=m.jnt_range[joint].tolist())
    constraint=m.equality('right_grasp_constraint').id
    if m.eq_type[constraint]!=mujoco.mjtEq.mjEQ_CONNECT:
        raise ValueError('Grasp boundary changed; this point-constraint experiment must be re-audited')
    equality_rows=int(np.count_nonzero(d.efc_type==mujoco.mjtConstraint.mjCNSTR_EQUALITY))
    eq=[dict(name=m.equality(i).name,type=int(m.eq_type[i]),object_type=int(m.eq_objtype[i])) for i in range(m.neq)]
    return dict(source=str(Path(source).resolve()),grasp_parent=m.body(body).name,
        grasp_offset_in_gripper_base_m=displacement.tolist(),tool_forward_axis='+Z',axis_index=axis,
        axis_basis='Base-to-grasp displacement, consistent with finger-tip plane; jaw translation is lateral',
        fingers=fingers,equalities=eq,equality_rows_at_initial_state=equality_rows,point_grasp_has_orientation_lock=False,
        limitation='Tool +Z is an anatomical approach axis, not a proven whip-launch axis; connect constrains position only.')


def solve_axis_pose(model,data,qids,dofs,sid,base,position,axis_goal,preferred,family):
    joints=[model.joint(f'right_joint{i}').id for i in range(1,8)]
    lower,upper=model.jnt_range[joints].T
    jp=np.zeros((3,model.nv));jr=np.zeros_like(jp)
    for _ in range(350):
        mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
        axis=data.site_xmat[sid].reshape(3,3)[:,2]
        point=data.site_xpos[sid] if family=='tcp_fixed' else data.xpos[base]
        error_p=position-point
        cross=np.cross(axis,axis_goal);sine=np.linalg.norm(cross)
        angle=math.acos(float(np.clip(axis@axis_goal,-1.,1.)))
        error_r=cross*(angle/sine) if sine>1e-12 else np.zeros(3)
        if np.linalg.norm(error_p)<1e-4 and angle<.001:
            return data.qpos[qids].copy(),float(np.linalg.norm(error_p)),angle
        if family=='tcp_fixed':mujoco.mj_jacSite(model,data,jp,jr,sid)
        else:mujoco.mj_jac(model,data,jp,jr,point,base)
        jac=np.vstack((jp[:,dofs],.12*(np.eye(3)-np.outer(axis,axis))@jr[:,dofs]))
        residual=np.r_[error_p,.12*error_r]
        inverse=jac.T@np.linalg.solve(jac@jac.T+1e-6*np.eye(6),np.eye(6))
        nullspace=np.eye(7)-np.linalg.pinv(jac,rcond=1e-6)@jac
        delta=inverse@residual+.01*nullspace@(preferred-data.qpos[qids])
        data.qpos[qids]=np.clip(data.qpos[qids]+np.clip(delta,-.035,.035),lower+1e-7,upper-1e-7)
    raise ValueError(f'Axis IK failed: position {np.linalg.norm(error_p):.6f}m, angle {math.degrees(angle):.3f}deg')


def generate(source,output,degrees,family='tcp_fixed',rise=(5.25,5.85),fall=(6.05,6.35)):
    if family not in ('tcp_fixed','base_fixed') or not np.isfinite(degrees) or not 0<=degrees<=15:
        raise ValueError('Need tcp_fixed/base_fixed and a finite 0..15 degree cap')
    if not 5.2<rise[0]<rise[1]<=fall[0]<fall[1]:
        raise ValueError('Aiming must start after the preserved preparation and use ordered ramps')
    audit_tool(source)
    original=read_scene_manifest(source)
    if original.get('diagnostic_only'):raise ValueError('Use the full-collision C reference')
    m=mujoco.MjModel.from_xml_path(str(Path(source).resolve()));d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,m.key('initial').id);initial=d.qpos.copy();c=RobotController(m)
    joints=[m.joint(f'right_joint{i}').id for i in range(1,8)]
    ids=np.array([c.joints.index(j) for j in joints]);qids=m.jnt_qposadr[joints];dofs=m.jnt_dofadr[joints]
    sid=m.site('right_grasp').id;base=m.body('right_gripper_base').id
    times=np.array(original['scene']['whip']['demonstration_times_s']);old=np.array(original['waypoints']['demonstration']);path=old.copy()
    cube=np.array(original['scene']['cube_position_m'])
    def ease(a,b):
        u=np.clip((times-a)/(b-a),0,1);return u**3*(10-15*u+6*u*u)
    weights=ease(*rise)*(1-ease(*fall));position_errors=[];angle_errors=[];tcp_changes=[]
    for i,(q,w) in enumerate(zip(old,weights)):
        if w==0 or degrees==0:continue
        d.qpos[:]=initial;d.qpos[c.qids]=q;mujoco.mj_kinematics(m,d)
        tcp=d.site_xpos[sid].copy();axis=d.site_xmat[sid].reshape(3,3)[:,2].copy()
        target_axis=rotate_toward(axis,cube-tcp,math.radians(degrees)*w)
        target_position=(tcp if family=='tcp_fixed' else d.xpos[base]).copy()
        if i>0:d.qpos[qids]+=path[i-1,ids]-old[i-1,ids]
        pose,error,angular=solve_axis_pose(m,d,qids,dofs,sid,base,target_position,target_axis,q[ids],family)
        if abs(pose-q[ids]).max()>.45:raise ValueError('Aiming requires more than 0.45 rad local joint residual')
        path[i,ids]=pose;position_errors.append(error);angle_errors.append(angular)
        tcp_changes.append(float(np.linalg.norm(d.site_xpos[sid]-tcp)))
    # Smooth only the IK residual; retain the recorded motion and timestamps.
    # The same fixed five-tap filter is used for every angle, never the source CSV.
    if degrees>0:
        kernel=np.array([1.,4.,6.,4.,1.])/16
        residual=path-old
        for col in ids:
            path[:,col]=old[:,col]+np.convolve(residual[:,col],kernel,mode='same')
        path[weights==0]=old[weights==0]
        position_errors=[];angle_errors=[];tcp_changes=[]
        for q,changed,w in zip(old,path,weights):
            if w==0:continue
            d.qpos[:]=initial;d.qpos[c.qids]=q;mujoco.mj_kinematics(m,d)
            original_tcp=d.site_xpos[sid].copy();axis=d.site_xmat[sid].reshape(3,3)[:,2].copy()
            target_axis=rotate_toward(axis,cube-original_tcp,math.radians(degrees)*w)
            target_pos=(original_tcp if family=='tcp_fixed' else d.xpos[base]).copy()
            d.qpos[c.qids]=changed;mujoco.mj_kinematics(m,d)
            actual_pos=d.site_xpos[sid] if family=='tcp_fixed' else d.xpos[base]
            position_errors.append(float(np.linalg.norm(actual_pos-target_pos)))
            angle_errors.append(math.radians(angle_degrees(d.site_xmat[sid].reshape(3,3)[:,2],target_axis)))
            tcp_changes.append(float(np.linalg.norm(d.site_xpos[sid]-original_tcp)))
        if max(position_errors)>1e-3 or max(angle_errors)>.003:
            raise ValueError(f'Smoothed residual exceeds pose bounds: {max(position_errors):.6f}m, {math.degrees(max(angle_errors)):.3f}deg')
    d.qpos[:]=initial
    validate_path(m,d,qids,path[:,ids],times,original['scene']['maximum_arm_speed_rad_s'],'right','pchip')
    slopes=reference_slopes(path,times);unchanged=times<=5.2
    if not np.array_equal(path[unchanged],old[unchanged]) or not np.array_equal(slopes[unchanged],np.array(original['waypoints']['demonstration_slopes'])[unchanged]):
        raise ValueError('Aiming changed the protected C preparation')
    old_acc=peak_reference_acceleration(old[:,c.arm_indices],times);new_acc=peak_reference_acceleration(path[:,c.arm_indices],times)
    if new_acc>old_acc+1e-6:raise ValueError('Aiming exceeded the original acceleration envelope')
    if Path(output).resolve().with_suffix('.scene.xml')==Path(source).resolve():raise ValueError('Preserve the source scene')
    scene,manifest=snapshot_scene(source,output)
    manifest['waypoints']['demonstration']=path.tolist();manifest['waypoints']['demonstration_slopes']=slopes.tolist()
    manifest['preserved_C_preparation']=original.get('table_edge_repair',{})
    if 'table_edge_repair' in manifest:
        manifest['table_edge_repair']=dict(manifest['table_edge_repair'],first_cast_reference_unchanged_after_s=None,
                                          protected_preparation_until_s=5.2)
    manifest['orientation_aiming']=dict(parent=str(Path(source).resolve()),source_sha256=original['xml_sha256'],
        source_manifest_sha256=hashlib.sha256(Path(source).with_suffix('.json').read_bytes()).hexdigest(),
        residual_smoothing_samples=5,maximum_allowed_pose_error_m=.001,
        degrees=degrees,family=family,tool_axis='+Z',rise_s=list(rise),fall_s=list(fall),
        protected_preparation_until_s=5.2,maximum_position_ik_error_m=max(position_errors,default=0.),
        maximum_axis_ik_error_rad=max(angle_errors,default=0.),maximum_reference_tcp_change_at_nodes_m=max(tcp_changes,default=0.),
        maximum_joint_residual_rad=float(abs(path-old).max()),time_scale=1.,physics_changed=False,
        initial_rope_state_changed=False,trained=False,source_module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    scene.with_suffix('.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return scene


class AimRecorder(EnvironmentRecorder):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cube=self.model.geom('cube_geom').id
        self.joints=[self.model.joint(f'right_joint{i}').id for i in range(1,8)]
        self.first_distal=math.floor(.75*len(self.geoms));self.maximum_progress=np.full(len(self.geoms),-np.inf)
        self.returned=np.zeros(len(self.geoms),bool);self.closest=None;self.closest_window=None
        self.curves=[];self.limits={'preparation':0.,'first_forward':0.,'later':0.}

    def update(self,data,pre_qpos,pre_qvel,target,step):
        super().update(data,pre_qpos,pre_qvel,target,step)
        time=max(0.,float(data.time)-self.model.opt.timestep)
        low,high=self.model.jnt_range[self.joints].T
        violation=max(0.,float(np.maximum(low-pre_qpos[self.qids],pre_qpos[self.qids]-high).max()))
        phase='preparation' if time<5.2 else 'first_forward' if time<=6.35 else 'later'
        self.limits[phase]=max(self.limits[phase],violation)
        if 5.2<=time<=6.35:
            centers=data.geom_xpos[self.geoms];axes=data.geom_xmat[self.geoms].reshape(-1,3,3)[:,:,2]
            cube=data.geom_xpos[self.cube];R=data.geom_xmat[self.cube].reshape(3,3)
            gaps,points=capsule_box_distance(centers,axes,self.model.geom_size[self.geoms,1],
                self.model.geom_size[self.geoms,0],cube,R,self.model.geom_size[self.cube])
            entered=centers[:,0]>=cube[0]-self.model.geom_size[self.cube,0]-.2
            self.maximum_progress[entered]=np.maximum(self.maximum_progress[entered],centers[entered,0])
            self.returned|=centers[:,0]<self.maximum_progress-.005
            velocities=[]
            for gid,point in zip(self.geoms,points):
                vel=np.empty(6);mujoco.mj_objectVelocity(self.model,data,mujoco.mjtObj.mjOBJ_GEOM,int(gid),vel,0)
                velocities.append(vel[3:]+np.cross(vel[:3],point-data.geom_xpos[gid]))
            velocities=np.asarray(velocities)
            allowed=(np.arange(len(self.geoms))>=self.first_distal)&(~self.returned)&(velocities[:,0]>.01)
            distal=np.arange(len(self.geoms))>=self.first_distal
            index=int(np.argmin(np.where(allowed,gaps,np.inf)))
            window_index=int(np.argmin(np.where(distal,gaps,np.inf)))
            if self.closest_window is None or gaps[window_index]<self.closest_window['gap_m']:
                self.closest_window=dict(time_s=time,segment=window_index,gap_m=float(gaps[window_index]))
            if allowed[index] and (self.closest is None or gaps[index]<self.closest['gap_m']):
                self.closest=dict(time_s=time,segment=index,gap_m=float(gaps[index]),axis_point_world_m=points[index].tolist(),
                    velocity_world_m_s=velocities[index].tolist(),rope_center_world_m=centers[index].tolist())
            self.curves.append([time,float(gaps[window_index]),float(gaps[index]) if allowed[index] else np.nan])
        if step%self.sample_every==0:
            self.samples[-1].update(tool_axes=data.site_xmat[self.tcp].reshape(3,3).copy(),
                planned_tool_axes=self.target_data.site_xmat[self.tcp].reshape(3,3).copy(),
                tcp_velocity=object_velocity(self.model,data,mujoco.mjtObj.mjOBJ_SITE,self.tcp),
                cube_center=data.geom_xpos[self.cube].copy(),cube_rotation=data.geom_xmat[self.cube].reshape(3,3).copy())

    def finish(self,data,report):
        super().finish(data,report)
        result=dict(first_distal_segment=self.first_distal,first_forward_closest_distal=self.closest,
            first_window_closest_distal=self.closest_window,actual_joint_limit_overshoot_rad=self.limits,
            geometric_region_entered_first_forward=bool(self.closest and self.closest['gap_m']<=0.),
            distance_sampling_s=self.model.opt.timestep,
            note='Capsule surface to actual moving/rotating cube; overlap is not proof of effective impact. Native impulse is evaluated separately.')
        path=self.output.with_suffix('.aim.json');path.write_text(json.dumps(result,indent=2)+'\n')
        np.savez_compressed(self.output.with_suffix('.aim.npz'),curves=np.asarray(self.curves))
        report['orientation_diagnostics']=str(path.resolve())


def run_trial(source,directory,degrees=0.,family='tcp_fixed'):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    try:
        scene=generate(source,directory/'candidate',degrees,family)
        r=run_scene(scene,directory/'run.json',duration=9.,record_frames=True,whip_goal='forward_hit',observer_factory=AimRecorder)
        r['aim_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (directory/'run.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        return dict(directory=str(directory),degrees=degrees,family=family,completed=r['completed'],numerically_valid=r['numerically_valid'],first_forward_hit=r['metrics']['first_forward_hit'])
    except (ValueError,RuntimeError) as exc:
        result=dict(directory=str(directory),degrees=degrees,family=family,completed=False,numerically_valid=False,error=str(exc))
        (directory/'preflight_failure.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',type=Path,default=SOURCE);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--degrees',type=float,default=0.);parser.add_argument('--family',choices=['tcp_fixed','base_fixed'],default='tcp_fixed')
    args=parser.parse_args();print(json.dumps(run_trial(args.scene,args.output_dir,args.degrees,args.family),indent=2))
