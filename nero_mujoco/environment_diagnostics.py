"""Passive native-step environment contact and synchronized robot measurements."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np


PHASES = [('initial_raise', 0., 4.4), ('backswing', 4.4, 5.2),
          ('forward_acceleration', 5.2, 5.9), ('arm_braking', 5.9, 6.2),
          ('first_cast_tail', 6.2, 6.35), ('later_recoil', 6.35, float('inf'))]


def phase_at(time):
    return next(name for name, start, end in PHASES if start <= time < end)


def box_edges(center, half):
    """Twelve finite box edges; names identify the physical boundary."""
    starts, ends, names = [], [], []
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        for a in (-1, 1):
            for b in (-1, 1):
                p, q = np.asarray(center).copy(), np.asarray(center).copy()
                for point in (p, q):
                    point[others[0]] += a * half[others[0]]
                    point[others[1]] += b * half[others[1]]
                p[axis] -= half[axis]; q[axis] += half[axis]
                starts.append(p); ends.append(q)
                names.append(f'{"xyz"[axis]}_edge_{"xyz"[others[0]]}{a:+d}_{"xyz"[others[1]]}{b:+d}')
    return np.array(starts), np.array(ends), names


def point_edges(point, starts, ends):
    edge = ends - starts
    u = np.clip(np.sum((point - starts) * edge, axis=-1) / np.sum(edge * edge, axis=-1), 0., 1.)
    distance = np.linalg.norm(point - starts - u[:, None] * edge, axis=-1)
    i = int(np.argmin(distance))
    return float(distance[i]), i


def capsule_edge_clearances(centers, axes, half_lengths, radii, starts, ends):
    """Exact capsule/finite-edge distance via clamped convex segment distances.

    Minimize the convex squared distance in the capsule-axis parameter. Thirty-five
    bisections of its monotone derivative also handle parallel/degenerate axes.
    Returned distances are to zero-radius table edges, minus capsule radii.
    """
    a = centers[:, None, :] - axes[:, None, :] * half_lengths[:, None, None]
    u = 2 * axes[:, None, :] * half_lengths[:, None, None]
    b, v = starts[None, :, :], (ends-starts)[None, :, :]
    vv = np.sum(v*v, axis=-1)
    low = np.zeros((len(centers), len(starts))); high = np.ones_like(low)
    for _ in range(35):
        t = (low+high)*.5
        point = a+t[..., None]*u
        s = np.clip(np.sum((point-b)*v, axis=-1)/vv, 0., 1.)
        gradient = np.sum((point-b-s[..., None]*v)*u, axis=-1)
        low = np.where(gradient < 0, t, low)
        high = np.where(gradient >= 0, t, high)
    point = a+((low+high)*.5)[..., None]*u
    s = np.clip(np.sum((point-b)*v, axis=-1)/vv, 0., 1.)
    return np.linalg.norm(point-b-s[..., None]*v, axis=-1)-radii[:, None]


def object_velocity(model, data, kind, identifier):
    value = np.empty(6)
    mujoco.mj_objectVelocity(model, data, kind, identifier, value, 0)
    return value[3:].copy()


class EnvironmentRecorder:
    """Observer only: does not change model, state, targets, controls or forces."""
    def __init__(self, model, data, manifest, controller, physics, output):
        self.model, self.controller = model, controller
        self.manifest = manifest
        self.output = Path(output)
        self.geoms = np.asarray(physics.geoms)
        self.segment = {int(g): i for i, g in enumerate(self.geoms)}
        self.table = model.geom('table').id
        self.center = data.geom_xpos[self.table].copy()
        self.half = model.geom_size[self.table].copy()
        if not np.allclose(data.geom_xmat[self.table].reshape(3,3), np.eye(3)):
            raise ValueError('Table-edge recorder requires the existing axis-aligned table')
        self.starts, self.ends, self.edge_names = box_edges(self.center, self.half)
        self.holder = manifest['scene']['whip'].get('holding_arm', 'right')
        self.tcp = model.site(f'{self.holder}_grasp').id
        self.tip = model.site('rope_end').id
        self.start = model.site('rope_start').id
        self.elbow = model.joint(f'{self.holder}_joint4').id
        joints = [model.joint(f'{self.holder}_joint{i}').id for i in range(1,8)]
        self.indices = np.array([controller.joints.index(j) for j in joints])
        self.qids = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.target_data = mujoco.MjData(model)
        self.events, self.active = [], {}
        self.first_raw = {}
        self.force_threshold = .001
        self.edge_band = float(2*model.geom_size[self.geoms,0].max())
        self.stream = gzip.open(self.output.with_suffix('.environment_contacts.csv.gz'), 'wt', newline='')
        self.writer = csv.writer(self.stream)
        self.writer.writerow(['time_s','phase','environment','segment','edge','x','y','z',
            'normal_n','tangent_n','force_x','force_y','force_z','distance_m','edge_distance_m',
            'tip_x','tip_y','tip_z','tip_vx','tip_vy','tip_vz','environment_body','environment_geom_id'])
        self.samples = []
        self.minimum_gap = {name: float('inf') for name,_,_ in PHASES}
        self.gap_witness = {}
        self.sample_every = max(1, round(.002/model.opt.timestep))

    def state(self, data):
        return dict(tip_position_m=data.site_xpos[self.tip].copy().tolist(),
                    tip_velocity_m_s=object_velocity(self.model,data,mujoco.mjtObj.mjOBJ_SITE,self.tip).tolist())

    def update(self, data, pre_qpos, pre_qvel, target, step):
        model = self.model
        time = max(0., float(data.time)-model.opt.timestep)
        phase = phase_at(time)
        state = None
        for index, contact in enumerate(data.contact):
            first, second = int(contact.geom1), int(contact.geom2)
            if (first in self.segment) == (second in self.segment):
                continue
            rope, other = (first,second) if first in self.segment else (second,first)
            body_name = model.body(int(model.geom_bodyid[other])).name
            name = model.geom(other).name or f'{body_name}:geom_{other}'
            if name=='cube_geom':
                continue
            force = np.empty(6); mujoco.mj_contactForce(model,data,index,force)
            if force[0] <= 0:
                continue
            if state is None: state = self.state(data)
            segment = self.segment[rope]
            edge_distance, edge_id = point_edges(contact.pos,self.starts,self.ends)
            edge = self.edge_names[edge_id] if other==self.table and edge_distance<=self.edge_band else ''
            label = 'large_table_edge' if edge else 'large_table_top_or_side' if other==self.table else 'pedestal' if name=='target_pedestal' else 'support' if name.startswith('support_') else 'robot_arm' if body_name.startswith(('left_', 'right_')) else 'robot_base' if body_name=='base_link' else 'other_environment'
            tangent = float(np.linalg.norm(force[1:3]))
            world_force = contact.frame.reshape(3,3).T @ force[:3]
            if second != rope: world_force = -world_force
            event = dict(time_s=time,phase=phase,environment=name,category=label,
                         environment_body=body_name,environment_geom_id=other,
                         segment_index=segment,edge=edge,position_world_m=contact.pos.tolist(),
                         normal_force_n=float(force[0]),tangential_force_n=tangent,
                         world_force_on_rope_n=world_force.tolist(),
                         edge_distance_m=edge_distance,**state)
            self.first_raw.setdefault(name,event)
            self.writer.writerow([time,phase,name,segment,edge,*contact.pos,float(force[0]),tangent,
                                  *world_force,float(contact.dist),edge_distance,
                                  *state['tip_position_m'],*state['tip_velocity_m_s'],body_name,other])
            if force[0] < self.force_threshold:
                continue
            key=(other,segment,edge)
            previous=self.active.get(key)
            if previous is None or time-previous['last_time_s']>.002:
                previous=dict(event,start_s=time,last_time_s=time,normal_impulse_ns=0.,
                              tangential_impulse_ns=0.,maximum_normal_force_n=0.,
                              maximum_tangential_force_n=0.,last_state=state,release_state=None)
                self.events.append(previous);self.active[key]=previous
            previous['last_time_s']=time
            previous['last_state']=state
            previous['normal_impulse_ns']+=float(force[0])*model.opt.timestep
            previous['tangential_impulse_ns']+=tangent*model.opt.timestep
            previous['maximum_normal_force_n']=max(previous['maximum_normal_force_n'],float(force[0]))
            previous['maximum_tangential_force_n']=max(previous['maximum_tangential_force_n'],tangent)
        for key,event in list(self.active.items()):
            if time-event['last_time_s']>.002:
                if state is None:state=self.state(data)
                event['release_state']=dict(time_s=time,**state)
                del self.active[key]
        if step % self.sample_every:
            return
        if state is None:state=self.state(data)
        self.target_data.qpos[:]=pre_qpos
        self.target_data.qpos[self.controller.qids]=target
        mujoco.mj_kinematics(model,self.target_data)
        actual=data.site_xpos[self.tcp].copy()
        planned=self.target_data.site_xpos[self.tcp].copy()
        axes=data.geom_xmat[self.geoms].reshape(-1,3,3)[:,:,2]
        gaps=capsule_edge_clearances(data.geom_xpos[self.geoms],axes,
            model.geom_size[self.geoms,1],model.geom_size[self.geoms,0],self.starts,self.ends)
        flat=int(np.argmin(gaps));seg,edge_id=np.unravel_index(flat,gaps.shape)
        minimum=float(gaps[seg,edge_id])
        if minimum<self.minimum_gap[phase]:
            self.minimum_gap[phase]=minimum
            self.gap_witness[phase]=dict(time_s=time,segment=int(seg),edge=self.edge_names[edge_id],gap_m=minimum)
        self.samples.append(dict(time=time,target_q=target[self.indices].copy(),actual_q=pre_qpos[self.qids].copy(),
            actual_qvel=pre_qvel[self.dofs].copy(),actual_torque=data.actuator_force[self.controller.aids[self.indices]].copy(),
            actual_tcp=actual,planned_tcp=planned,actual_elbow=data.xanchor[self.elbow].copy(),
            planned_elbow=self.target_data.xanchor[self.elbow].copy(),
            rope_positions=data.geom_xpos[self.geoms].copy(),rope_start=data.site_xpos[self.start].copy(),
            tip=np.array(state['tip_position_m']),tip_velocity=np.array(state['tip_velocity_m_s']),
            edge_gap=minimum,rope_axes=axes.copy()))

    def finish(self, data, report):
        self.stream.close()
        for event in self.events:
            event['duration_s']=event['last_time_s']-event['start_s']+self.model.opt.timestep
        edge=[e for e in self.events if e['category']=='large_table_edge']
        critical=[e for e in edge if e['start_s']<=6.35 and e['last_time_s']>=0.]
        sampled={key:np.array([s[key] for s in self.samples]) for key in self.samples[0]} if self.samples else {}
        np.savez_compressed(self.output.with_suffix('.environment.npz'),**sampled)
        summary=dict(phases=[dict(name=n,start_s=a,end_s=b if np.isfinite(b) else report['sim_time_s']) for n,a,b in PHASES],
            phase_note='Measured-reference intervals inherited from the original right-arm CSV; not automatic phase discovery',
            table_center_m=self.center.tolist(),table_half_size_m=self.half.tolist(),
            effective_normal_force_threshold_n=self.force_threshold,edge_band_m=self.edge_band,
            event_gap_tolerance_s=.002,contact_sampling_s=self.model.opt.timestep,trajectory_sampling_s=.002,
            first_raw_contacts=self.first_raw,contact_episodes=self.events,
            edge_episode_count_critical=len(critical),edge_segment_count_critical=len({e['segment_index'] for e in critical}),
            first_edge_contact_s=min((e['start_s'] for e in critical),default=None),
            maximum_edge_normal_force_n=max((e['maximum_normal_force_n'] for e in critical),default=0.),
            maximum_edge_tangential_force_n=max((e['maximum_tangential_force_n'] for e in critical),default=0.),
            minimum_edge_gap_by_phase_m={k:v if np.isfinite(v) else None for k,v in self.minimum_gap.items()},
            minimum_edge_gap_witness=self.gap_witness,
            actual_tcp_maximum_height_m=float(sampled['actual_tcp'][:,2].max()) if sampled else None,
            maximum_tcp_tracking_error_m=float(np.linalg.norm(sampled['actual_tcp']-sampled['planned_tcp'],axis=1).max()) if sampled else None,
            elbow_reference='axis 4 center, world coordinates',
            interpretation='Edge force confirms contact, not sticking by itself. A/B changes all rope-table interactions; inspect earlier flat contacts before attributing causality to the edge alone.')
        path=self.output.with_suffix('.environment.json')
        path.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        report['environment_diagnostics']=dict(summary=str(path.resolve()),states=str(self.output.with_suffix('.environment.npz').resolve()),contacts=str(self.output.with_suffix('.environment_contacts.csv.gz').resolve()))
