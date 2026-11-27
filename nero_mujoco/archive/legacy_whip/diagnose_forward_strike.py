#!/usr/bin/env python3
"""Compare frozen first-cast trajectories; plots are measurements, not hit labels."""
from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path
import mujoco
import numpy as np
from control import RobotController
from tasks.whip import target_at


def analyze(report):
    report=Path(report)
    obj=json.loads(report.read_text())
    scene=Path(obj['scene_path']); manifest=obj['parameter_snapshot']
    f=np.load(report.with_suffix('.npz'),allow_pickle=False)
    t=f['diagnostic_times_s'];p=f['diagnostic_positions_m']
    if len(t)<2:raise ValueError('Need a new run with 2ms diagnostic recording')
    model=mujoco.MjModel.from_xml_path(str(scene));data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key('initial').id)
    controller=RobotController(model);initial=data.qpos[controller.qids].copy()
    sid=model.site(f"{manifest['scene']['whip'].get('holding_arm','right')}_grasp").id
    waypoints={k:np.array(v) for k,v in manifest['waypoints'].items()}
    planned=[]
    for time in t:
        data.qpos[controller.qids]=target_at(time,initial,controller.arm_indices,manifest['scene'],waypoints)
        mujoco.mj_kinematics(model,data);planned.append(data.site_xpos[sid].copy())
    planned=np.array(planned);velocity=np.gradient(p,t,axis=0)
    window=obj['metrics']['first_forward_window_s'];mask=(t>=window[0])&(t<=window[1])
    center=np.array(manifest['scene']['cube_position_m']);half=manifest['scene']['cube_size_m']/2
    count=manifest['rope']['segments'];first=obj['metrics']['distal_first_segment']
    # columns: TCP, rope_start, segment centers 0..N-1, rope_end.
    distal=p[mask,2+first:];distance=np.linalg.norm(np.maximum(abs(distal-center)-half,0),axis=2)
    i,j=np.unravel_index(np.argmin(distance),distance.shape)
    eligible_distance=distance.copy()
    maximum=np.full(distal.shape[1],-np.inf)
    returned=np.zeros(distal.shape[1],dtype=bool)
    for k,points in enumerate(distal):
        entered=points[:,0]>=center[0]-half-.2
        maximum[entered]=np.maximum(maximum[entered],points[entered,0])
        returned |= points[:,0]<maximum-.005
        eligible_distance[k,returned|(velocity[mask][k,2+first:,0]<=.01)]=np.inf
    fi,fj=np.unravel_index(np.argmin(eligible_distance),eligible_distance.shape)
    planar=np.linalg.norm(np.maximum(abs(distal[:,:,:2]-center[:2])-half,0),axis=2)
    ii,jj=np.unravel_index(np.argmin(planar),planar.shape)
    near=distal[ii,jj]
    crossings=[]
    for column in list(range(first+2,count+2))+[count+2]:
        for k in range(1,len(t)):
            if not window[0]<=t[k]<=window[1]:continue
            a,b=p[k-1,column],p[k,column]
            if a[0]<center[0]<=b[0]:
                u=(center[0]-a[0])/(b[0]-a[0]);point=a+u*(b-a)
                crossings.append(dict(segment_index=column-2 if column<count+2 else 'tip',
                    time_s=float(t[k-1]+u*(t[k]-t[k-1])),position_world_m=point.tolist(),
                    height_above_cube_top_m=float(point[2]-center[2]-half),
                    lateral_clearance_m=float(max(abs(point[1]-center[1])-half,0)),
                    velocity_world_m_s=velocity[k,column].tolist()))
                break
    # PCHIP acceleration is affine on each interval: extrema at endpoints.
    q=waypoints['demonstration'];times=np.array(manifest['scene']['whip']['demonstration_times_s'])
    v=waypoints['demonstration_slopes'];h=np.diff(times)[:,None]
    a=2*q[:-1]-2*q[1:]+h*(v[:-1]+v[1:]);b=-3*q[:-1]+3*q[1:]-h*(2*v[:-1]+v[1:])
    accel=np.maximum(abs(2*b/h**2),abs((6*a+2*b)/h**2))
    result=dict(report=str(report.resolve()),cube_center_world_m=center.tolist(),cube_size_m=half*2,
        cube_bottom_world_m=float(center[2]-half),cube_top_world_m=float(center[2]+half),
        maximum_tcp_tracking_error_m=float(np.linalg.norm(p[:,0]-planned,axis=1).max()),
        first_forward_window_s=window,first_positive_x_crossings=crossings,
        closest_distal_center_to_cube=dict(time_s=float(t[mask][i]),recording_column=int(j+first+2),
            position_world_m=distal[i,j].tolist(),distance_to_cube_aabb_m=float(distance[i,j])),
        first_forward_positive_closest_distal=dict(time_s=float(t[mask][fi]),recording_column=int(fj+first+2),
            position_world_m=distal[fi,fj].tolist(),distance_to_cube_aabb_m=float(eligible_distance[fi,fj]) if np.isfinite(eligible_distance[fi,fj]) else None),
        closest_distal_planar_approach=dict(time_s=float(t[mask][ii]),recording_column=int(jj+first+2),
            position_world_m=near.tolist(),planar_distance_to_cube_aabb_m=float(planar[ii,jj]),
            height_above_cube_top_m=float(near[2]-center[2]-half)),
        reference_peak_acceleration_rad_s2=float(accel[:,controller.arm_indices].max()),
        reference_peak_acceleration_by_arm_joint_rad_s2=accel[:,controller.arm_indices].max(axis=0).tolist(),
        measurements_note='2ms trajectory samples and linear interpolation; center distances omit capsule radius; hit truth uses physics contacts at 0.2ms',
        first_forward_hit=obj['metrics']['first_forward_hit'],first_contact=obj['metrics']['first_force_contact'],
        first_forward_contact=obj['metrics']['first_forward_contact'],
        first_forward_normal_impulse_ns=obj['metrics']['first_forward_normal_impulse_ns'],
        only_return_contact=obj['metrics']['only_return_contact'],
        cube_peak_horizontal_speed_m_s=obj['metrics']['cube_peak_horizontal_speed_m_s'])
    return result,(t,p,planned,velocity,obj)


def comparison(baseline,candidate,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    entries=[analyze(p) for p in [baseline,candidate]]
    summaries={label:entry[0] for label,entry in zip(['baseline','adjusted'],entries)}
    (output/'comparison.json').write_text(json.dumps(summaries,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    colors=['#2664aa','#d96b20']
    for label,(summary,(t,p,planned,v,obj)),color in zip(summaries,entries,colors):
        start,end=summary['first_forward_window_s'];mask=(t>=start)&(t<=end)
        tcp,tip=p[mask,0],p[mask,-1];first=obj['metrics']['distal_first_segment']
        axes[0,0].plot(tcp[:,0],tcp[:,2],color=color,linestyle='--',label=label+' TCP')
        axes[0,0].plot(tip[:,0],tip[:,2],color=color,label=label+' tip')
        axes[0,1].plot(tip[:,0],tip[:,1],color=color,label=label+' tip')
        for column in range(first+2,p.shape[1]-1,3):
            axes[0,0].plot(p[mask,column,0],p[mask,column,2],color=color,alpha=.15)
            axes[0,1].plot(p[mask,column,0],p[mask,column,1],color=color,alpha=.15)
        axes[1,0].plot(t[mask],p[mask,0,2],color=color,linestyle='--',label=label+' TCP')
        axes[1,0].plot(t[mask],p[mask,-1,2],color=color,label=label+' tip')
        axes[1,1].plot(t[mask],v[mask,-1,0],color=color,label=label+' tip vx')
        axes[1,1].plot(t[mask],np.linalg.norm(v[mask,-1],axis=1),color=color,linestyle=':',label=label+' tip speed')
        event=summary['first_forward_contact']
        if event:
            point=event['position_world_m']
            axes[0,0].scatter(point[0],point[2],color=color,marker='*',s=140,zorder=6,label=label+' impact')
            axes[0,1].scatter(point[0],point[1],color=color,marker='*',s=140,zorder=6,label=label+' impact')
            for ax in axes[1]:ax.axvline(event['time_s'],color=color,alpha=.6)
        for ev in obj['metrics'].get('contact_events',[summary['first_contact']]):
            if ev and start<=ev['time_s']<=end:
                for ax in axes[1]:ax.axvline(ev['time_s'],color=color,linestyle='--',alpha=.6)
    c=np.array(entries[0][0]['cube_center_world_m']);h=entries[0][0]['cube_size_m']/2
    axes[0,0].add_patch(Rectangle((c[0]-h,c[2]-h),2*h,2*h,color='black',alpha=.5,label='cube'))
    axes[0,0].add_patch(Rectangle((c[0]-.05,.45),.1,.2,color='gray',alpha=.4,label='pedestal'))
    axes[0,1].add_patch(Rectangle((c[0]-h,c[1]-h),2*h,2*h,color='black',alpha=.5,label='cube'))
    axes[1,0].axhspan(c[2]-h,c[2]+h,color='gray',alpha=.2,label='cube vertical interval')
    for ax,title,x,y in zip(axes.flat,['Side view (first cast only)','Top view (first cast only)','Height / time','Tip velocity / time'],['world X (m)','world X (m)','time (s)','time (s)'],['world Z (m)','world Y (m)','world Z (m)','velocity (m/s)']):
        ax.set(title=title,xlabel=x,ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(output/'comparison.png',dpi=170);fig.savefig(output/'comparison.svg');plt.close(fig)
    # Full timeline makes later return contacts and the fixed first-cast window visible.
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True,constrained_layout=True)
    for label,(summary,(t,p,planned,v,obj)),color in zip(summaries,entries,colors):
        axes[0].plot(t,p[:,0,2],color=color,linestyle='--',label=label+' TCP')
        axes[0].plot(t,p[:,-1,2],color=color,label=label+' tip')
        axes[1].plot(t,v[:,-1,0],color=color,label=label+' tip vx')
        axes[2].plot(t,np.linalg.norm(v[:,-1],axis=1),color=color,label=label+' tip speed')
        events=obj['metrics'].get('contact_events',[summary['first_contact']])
        for i,event in enumerate(events):
            if event:
                for ax in axes:ax.axvline(event['time_s'],color=color,linestyle=':',alpha=.4,label=label+' contact' if i==0 else None)
    for ax in axes:
        ax.axvspan(*entries[0][0]['first_forward_window_s'],color='green',alpha=.1);ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[0].set_ylabel('world Z (m)');axes[1].set_ylabel('vx (m/s)');axes[2].set_ylabel('speed (m/s)');axes[2].set_xlabel('time (s)')
    fig.savefig(output/'timeline.png',dpi=170);plt.close(fig)
    html='<!doctype html><meta charset="utf-8"><title>NERO first forward strike diagnostics</title><h1>首次前甩诊断对照</h1><p>绿色窗口是首次主挥动；命中以物理接触、远端绳段及世界正 X 接触前速度共同判定。曲线为 2 ms 采样，接触判定为 0.2 ms。</p>'
    for filename in ['comparison.png','timeline.png']:
        html+='<img style="width:100%;max-width:1300px" src="data:image/png;base64,'+base64.b64encode((output/filename).read_bytes()).decode()+'">'
    html+='<pre>'+json.dumps(summaries,ensure_ascii=False,indent=2)+'</pre>'
    (output/'diagnostics.html').write_text(html)
    return summaries

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    a=parser.parse_args();comparison(a.baseline,a.candidate,a.output_dir)
