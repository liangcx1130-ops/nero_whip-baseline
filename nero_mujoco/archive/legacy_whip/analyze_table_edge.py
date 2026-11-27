#!/usr/bin/env python3
"""Evidence summaries and A/B/C plots from native contacts and saved trajectories."""
from __future__ import annotations
import argparse
import base64
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def phase_boundaries(times, tcp):
    """Operational phase times from measured TCP speed and rearward X turning.

    Bounds are defined on the main-motion interval [4, 6.5] s of this recording.
    They are measurements under this definition, not semantic CSV annotations.
    """
    if len(times)<2 or not np.any((times>=4.)&(times<=6.5)):
        return dict(available=False,reason='Main movement interval was not observed')
    velocity=np.gradient(tcp,times,axis=0)
    speed=np.linalg.norm(velocity,axis=1)
    main=np.flatnonzero((times>=4.)&(times<=6.5))
    core=main[(times[main]>=5.2)&(times[main]<=6.35)]
    peak_window=core if len(core) else main
    peak=int(peak_window[np.argmax(speed[peak_window])])
    before=main[main<=peak]
    rear=int(before[np.argmin(tcp[before,0])])
    backward=before[(before<=rear)&(velocity[before,0]<-.05)]
    begin=int(backward[0]) if len(backward) else rear
    settle=None
    for i in main[main>peak]:
        end=int(np.searchsorted(times,times[i]+.05))
        if end<len(times) and np.all(speed[i:end]<.05*speed[peak]):
            settle=float(times[i]);break
    return dict(initial_raise_end_s=float(times[begin]),backswing_start_s=float(times[begin]),
        backswing_end_s=float(times[rear]),forward_start_s=float(times[rear]),
        peak_tcp_speed_s=float(times[peak]),arm_braking_start_s=float(times[peak]),
        arm_settled_s=settle,peak_tcp_speed_m_s=float(speed[peak]),
        definition='Rearward X speed <-0.05m/s; rear X minimum before the core first-cast speed peak (5.2--6.35s); settle below 5% of that peak for 50ms. Not a claim of monotonic acceleration.')


def capsule_box_gaps(centers, axes, half_lengths, radii, center, half):
    """Exact non-overlap capsule/box separation; negative means overlap only.

    If an axis enters the solid, -radius is an overlap indicator, not the full
    signed penetration depth. Contact.dist is the native penetration evidence.
    """
    a=centers-axes*half_lengths[...,None]
    u=2*axes*half_lengths[...,None]
    low=np.zeros(centers.shape[:-1]);high=np.ones_like(low)
    for _ in range(32):
        t=(low+high)*.5;point=a+t[...,None]*u
        nearest=np.clip(point,center-half,center+half)
        derivative=np.sum((point-nearest)*u,axis=-1)
        low=np.where(derivative<0,t,low);high=np.where(derivative>=0,t,high)
    point=a+((low+high)*.5)[...,None]*u
    return np.linalg.norm(point-np.clip(point,center-half,center+half),axis=-1)-radii


def vector_state(states,index):
    v=states['tip_velocity'][index];speed=float(np.linalg.norm(v))
    return dict(time_s=float(states['time'][index]),tip_position_m=states['tip'][index].tolist(),
                tip_velocity_m_s=v.tolist(),tip_speed_m_s=speed,
                direction_world=(v/speed).tolist() if speed else [0.,0.,0.])


def summarize(report_path):
    report_path=Path(report_path);r=json.loads(report_path.read_text())
    e=json.loads(report_path.with_suffix('.environment.json').read_text())
    f=np.load(report_path.with_suffix('.environment.npz'),allow_pickle=False)
    dt=r['parameter_snapshot']['scene']['timestep_s']
    contacts={}
    with gzip.open(report_path.with_suffix('.environment_contacts.csv.gz'),'rt') as stream:
        for row in csv.DictReader(stream):
            if not row['edge'] or float(row['normal_n'])<e['effective_normal_force_threshold_n'] or float(row['time_s'])>6.35:
                continue
            step=round(float(row['time_s'])/dt)
            item=contacts.setdefault(step,dict(time_s=float(row['time_s']),normal_n=0.,tangent_n=0.,segments=set(),edges=set(),first=row))
            item['normal_n']+=float(row['normal_n']);item['tangent_n']+=float(row['tangent_n'])
            item['segments'].add(int(row['segment']));item['edges'].add(row['edge'])
    groups=[]
    for step in sorted(contacts):
        item=contacts[step]
        if not groups or step-groups[-1][-1][0]>round(.002/dt):groups.append([])
        groups[-1].append((step,item))
    episodes=[]
    for group in groups:
        begin,end=group[0][1]['time_s'],group[-1][1]['time_s']
        before=max(0,int(np.searchsorted(f['time'],begin-.002,side='right'))-1)
        after=min(len(f['time'])-1,int(np.searchsorted(f['time'],end+.002)))
        first=group[0][1]['first']
        episodes.append(dict(start_s=begin,end_s=end,elapsed_span_s=end-begin+dt,active_contact_duration_s=len(group)*dt,
            segments=sorted(set().union(*(item['segments'] for _,item in group))),
            edges=sorted(set().union(*(item['edges'] for _,item in group))),
            first_contact_position_world_m=[float(first[x]) for x in ['x','y','z']],
            maximum_summed_normal_force_n=max(item['normal_n'] for _,item in group),
            maximum_summed_tangential_force_n=max(item['tangent_n'] for _,item in group),
            normal_impulse_ns=sum(item['normal_n']*dt for _,item in group),
            tangential_impulse_ns=sum(item['tangent_n']*dt for _,item in group),
            before=vector_state(f,before),after_release=vector_state(f,after)))
    t=f['time'];mask=(t>=5.2)&(t<=6.35)
    candidates=mask.copy();maximum=-np.inf;returned=False
    cube=np.array(r['parameter_snapshot']['scene']['cube_position_m'])
    size=r['parameter_snapshot']['scene']['cube_size_m']
    for i in np.flatnonzero(mask):
        if f['tip'][i,0]>=cube[0]-size/2-.2:maximum=max(maximum,f['tip'][i,0])
        returned |= f['tip'][i,0]<maximum-.005
        candidates[i]=not returned and f['tip_velocity'][i,0]>.01
    speeds=np.linalg.norm(f['tip_velocity'],axis=1)
    crossings=[]
    for i in range(1,len(t)):
        if mask[i] and f['tip'][i-1,0]<cube[0]<=f['tip'][i,0]:
            u=(cube[0]-f['tip'][i-1,0])/(f['tip'][i,0]-f['tip'][i-1,0])
            p=f['tip'][i-1]+u*(f['tip'][i]-f['tip'][i-1])
            crossings.append(dict(time_s=float(t[i-1]+u*(t[i]-t[i-1])),position_world_m=p.tolist(),
                height_above_cube_top_m=float(p[2]-cube[2]-size/2),
                lateral_distance_from_cube_face_m=float(max(abs(p[1]-cube[1])-size/2,0))))
            break
    material=r['parameter_snapshot']['material'];n=f['rope_positions'].shape[1]
    length=material['length_m']/n
    gaps=capsule_box_gaps(f['rope_positions'],f['rope_axes'],np.full(n,length/2),np.full(n,material['diameter_m']/2),
                          np.array(e['table_center_m']),np.array(e['table_half_size_m']))
    before=t<=6.35
    edge_gap=float(f['edge_gap'][before].min())
    full_critical_window=bool(r['sim_time_s']>=6.35-dt)
    layer1=bool(full_critical_window and r['numerically_valid'] and r['completed'] and not r.get('diagnostic_only',False)
                and not episodes and edge_gap>0.)
    summary=dict(planned_phase_boundaries=phase_boundaries(t,f['planned_tcp']),
        actual_phase_boundaries=phase_boundaries(t,f['actual_tcp']),
        report=str(report_path.resolve()),completed=r['completed'],numerically_valid=r['numerically_valid'],
        diagnostic_only=r.get('diagnostic_only',False),full_critical_window_observed=full_critical_window,
        edge_contact_episodes=episodes,
        effective_edge_contact_count=len(episodes),
        preparation_edge_contact_count=sum(event['start_s']<5.2 for event in episodes),
        preparation_edge_active_contact_duration_s=sum(item['time_s']<5.2 for item in contacts.values())*dt,
        per_segment_edge_episode_count=e['edge_episode_count_critical'],
        first_edge_contact_s=episodes[0]['start_s'] if episodes else None,
        edge_active_contact_duration_s=len(contacts)*dt,
        maximum_edge_point_normal_force_n=e['maximum_edge_normal_force_n'],
        maximum_edge_summed_normal_force_n=max((x['normal_n'] for x in contacts.values()),default=0.),
        maximum_edge_summed_tangential_force_n=max((x['tangent_n'] for x in contacts.values()),default=0.),
        minimum_edge_gap_critical_m=edge_gap,minimum_table_gap_critical_m=float(gaps[before].min()),
        first_forward_tip_maximum_speed_m_s=float(speeds[candidates].max()) if candidates.any() else None,
        first_forward_tip_plane_crossing=crossings[0] if crossings else None,
        first_forward_hit=r['metrics']['first_forward_hit'],
        first_forward_contact=r['metrics']['first_forward_contact'],
        actual_tcp_maximum_height_m=float(f['actual_tcp'][:,2].max()),
        planned_tcp_maximum_height_m=float(f['planned_tcp'][:,2].max()),
        maximum_tcp_tracking_error_m=e['maximum_tcp_tracking_error_m'],
        planned_tcp_first_window_height_range_m=[float(f['planned_tcp'][mask,2].min()),float(f['planned_tcp'][mask,2].max())] if mask.any() else None,
        actual_tcp_first_window_height_range_m=[float(f['actual_tcp'][mask,2].min()),float(f['actual_tcp'][mask,2].max())] if mask.any() else None,
        planned_elbow_first_window_height_range_m=[float(f['planned_elbow'][mask,2].min()),float(f['planned_elbow'][mask,2].max())] if mask.any() else None,
        actual_elbow_first_window_height_range_m=[float(f['actual_elbow'][mask,2].min()),float(f['actual_elbow'][mask,2].max())] if mask.any() else None,
        cube_peak_horizontal_speed_m_s=r['metrics']['cube_peak_horizontal_speed_m_s'],
        knock_off_success=r.get('knock_off_success',False),
        peak_arm_speed_rad_s=r['metrics']['peak_arm_speed_rad_s'],
        peak_arm_acceleration_rad_s2=r['metrics']['peak_arm_acceleration_rad_s2'],
        peak_arm_torque_nm=r['metrics']['peak_arm_torque_nm'],
        robot_nonrope_penetration_checks=r['metrics']['robot_nonrope_penetration_checks'],
        layer_1_success=layer1,layer_2_success=bool(layer1 and r['first_forward_hit_success']),
        contact_definition='Global edge episodes merge contact frames separated by <=2ms, Fn >=1mN per contact; native raw contacts are also preserved. Geometric edge gaps sampled at 2ms; forces at 0.2ms.',
        table_gap_note='Whole-table contact can be intended planar support; edge clearance is a separate quantity. Disabled B geometry cannot pass layer 1.')
    count=max(1,int(round(r['sim_time_s']/dt)))
    normal=np.zeros(count);tangent=np.zeros(count)
    for step,item in contacts.items():
        if step<count:normal[step]=item['normal_n'];tangent[step]=item['tangent_n']
    np.savez_compressed(report_path.with_suffix('.edge_force.npz'),time_s=np.arange(count)*dt,normal_n=normal,tangent_n=tangent)
    report_path.with_suffix('.analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


def plot_comparison(reports,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    summaries={name:summarize(path) for name,path in reports.items()}
    fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
    colors=['#2469aa','#aa7799','#e46a26','#218755']
    for (name,path),color in zip(reports.items(),colors):
        f=np.load(Path(path).with_suffix('.environment.npz'));t=f['time'];critical=t<=6.35
        axes[0,0].plot(f['actual_tcp'][critical,0],f['actual_tcp'][critical,2],color=color,linestyle='--',label=name+' TCP')
        start=summaries[name]['planned_phase_boundaries']['forward_start_s']
        preparation=critical&(t<start);forward=critical&(t>=start)
        axes[0,0].plot(f['tip'][preparation,0],f['tip'][preparation,2],color=color,linestyle=':',alpha=.5,label=name+' prep tip')
        axes[0,0].plot(f['tip'][forward,0],f['tip'][forward,2],color=color,label=name+' first-cast tip')
        axes[0,1].plot(f['tip'][preparation,0],f['tip'][preparation,1],color=color,linestyle=':',alpha=.5,label=name+' prep tip')
        axes[0,1].plot(f['tip'][forward,0],f['tip'][forward,1],color=color,label=name+' first-cast tip')
        axes[1,0].plot(t,f['planned_tcp'][:,2],color=color,linestyle='--',label=name+' target TCP')
        axes[1,0].plot(t,f['actual_tcp'][:,2],color=color,label=name+' actual TCP')
        axes[1,1].plot(t,f['edge_gap'],color=color,label=name+' capsule-edge gap')
        s=summaries[name]
        if s['edge_contact_episodes']:
            p=s['edge_contact_episodes'][0]['first_contact_position_world_m']
            axes[0,0].scatter(p[0],p[2],s=100,marker='x',color=color,label=name+' edge contact')
            axes[0,1].scatter(p[0],p[1],s=100,marker='x',color=color)
        env=json.loads(Path(path).with_suffix('.environment.json').read_text())
        edge_events=[x for x in env['contact_episodes'] if x['category']=='large_table_edge' and x['start_s']<=6.35]
        if edge_events:
            worst=max(edge_events,key=lambda x:x['maximum_normal_force_n'])
            point=worst['position_world_m']
            axes[0,0].scatter(point[0],point[2],s=65,marker='D',color=color,label=name+' peak edge event')
            axes[0,1].scatter(point[0],point[1],s=65,marker='D',color=color)
        if s['first_forward_contact']:
            p=s['first_forward_contact']['position_world_m']
            axes[0,0].scatter(p[0],p[2],s=100,marker='*',color=color)
    e=json.loads(Path(next(iter(reports.values()))).with_suffix('.environment.json').read_text())
    center,half=np.array(e['table_center_m']),np.array(e['table_half_size_m'])
    axes[0,0].add_patch(Rectangle((center[0]-half[0],center[2]-half[2]),2*half[0],2*half[2],color='gray',alpha=.25,label='table'))
    axes[0,0].add_patch(Rectangle((.87,.65),.06,.06,color='black',alpha=.5,label='cube'))
    axes[0,1].add_patch(Rectangle((center[0]-half[0],center[1]-half[1]),2*half[0],2*half[1],fill=False,color='gray',linestyle=':',label='table perimeter'))
    axes[0,1].add_patch(Rectangle((.87,-.03),.06,.06,color='black',alpha=.5))
    axes[1,1].axhline(0,color='black',linestyle=':')
    for ax,title,x,y in zip(axes.flat,['Side view: preparation + first cast','Top view and table rim','TCP target versus actual','Minimum capsule-to-table-edge gap'],['world X (m)','world X (m)','time (s)','time (s)'],['world Z (m)','world Y (m)','world Z (m)','gap (m)']):
        ax.set(title=title,xlabel=x,ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=7)
    for ax in axes[1]:ax.axvspan(5.2,6.35,color='green',alpha=.08)
    fig.savefig(output/'comparison.png',dpi=170);fig.savefig(output/'comparison.svg');plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(13,11),sharex=True,constrained_layout=True)
    for (name,path),color in zip(reports.items(),colors):
        f=np.load(Path(path).with_suffix('.environment.npz'));t=f['time']
        axes[0].plot(t,f['tip'][:,2],color=color,label=name+' tip Z')
        axes[1].plot(t,f['tip_velocity'][:,0],color=color,label=name+' tip vx')
        axes[2].plot(t,f['actual_elbow'][:,2],color=color,label=name+' elbow Z')
        error=np.rad2deg(abs(f['target_q']-f['actual_q']).max(axis=1))
        axes[3].plot(t,error,color=color,label=name+' joint error')
        for event in summaries[name]['edge_contact_episodes']:
            for ax in axes:ax.axvspan(event['start_s'],event['end_s'],color=color,alpha=.12)
    for ax,y in zip(axes,['world Z (m)','vx (m/s)','world Z (m)','max error (deg)']):
        ax.set_ylabel(y);ax.legend(fontsize=7);ax.grid(alpha=.2)
    axes[-1].set_xlabel('time (s)');fig.savefig(output/'timeline.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True,constrained_layout=True)
    for (name,path),color in zip(reports.items(),colors):
        f=np.load(Path(path).with_suffix('.environment.npz'));forces=np.load(Path(path).with_suffix('.edge_force.npz'));t=f['time']
        axes[0].plot(forces['time_s'],forces['normal_n'],color=color,label=name+' edge normal sum')
        axes[0].plot(forces['time_s'],forces['tangent_n'],color=color,linestyle=':',label=name+' edge tangent sum')
        axes[1].plot(t,f['target_q'][:,1],color=color,linestyle='--',label=name+' target joint2')
        axes[1].plot(t,f['actual_q'][:,1],color=color,label=name+' actual joint2')
        axes[2].plot(t,abs(f['actual_torque']).max(axis=1),color=color,label=name+' max arm torque')
    for ax,y in zip(axes,['force (N)','angle (rad)','torque (Nm)']):
        ax.set_ylabel(y);ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[2].axhline(20,color='gray',linestyle=':');axes[2].set_xlabel('time (s)')
    fig.savefig(output/'forces_and_joints.png',dpi=170);plt.close(fig)
    (output/'comparison.json').write_text(json.dumps(summaries,indent=2)+'\n')
    html='<!doctype html><meta charset="utf-8"><title>NERO table-edge A/B/C</title><h1>桌边干涉 A/B/C 对照</h1><p>B 仅用于诊断，不能作为最终任务结果。虚拟桌边间隙与实际接触力分别报告。绿色区间为首次主挥动；叉号为桌边接触，星号为首次前甩命中。</p>'
    for name in ['comparison.png','timeline.png','forces_and_joints.png']:
        html+='<img style="width:100%;max-width:1400px" src="data:image/png;base64,'+base64.b64encode((output/name).read_bytes()).decode()+'">'
    html+='<pre>'+json.dumps(summaries,ensure_ascii=False,indent=2)+'</pre>'
    (output/'diagnostics.html').write_text(html)
    return summaries

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(summarize(args.report),indent=2))
