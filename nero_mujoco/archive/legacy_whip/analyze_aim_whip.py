#!/usr/bin/env python3
"""Compare real distal-rope geometry, tool heading and scoped anomaly gates."""
from __future__ import annotations
import argparse
import base64
import json
from pathlib import Path

import numpy as np
from archive.legacy_whip.aim_whip import angle_degrees
from archive.legacy_whip.analyze_table_edge import summarize as edge_summary


def angles(vectors,goals):
    norms=np.linalg.norm(vectors,axis=1)*np.linalg.norm(goals,axis=1)
    values=np.divide(np.sum(vectors*goals,axis=1),norms,out=np.zeros_like(norms),where=norms>1e-10)
    result=np.degrees(np.arccos(np.clip(values,-1,1)));result[norms<=1e-10]=np.nan
    return result


def summarize(path,baseline):
    path,baseline=Path(path),Path(baseline)
    r=json.loads(path.read_text());a=json.loads(path.with_suffix('.aim.json').read_text())
    e=json.loads(path.with_suffix('.environment.json').read_text());edge=edge_summary(path)
    f=np.load(path.with_suffix('.environment.npz'));b=np.load(baseline.with_suffix('.environment.npz'))
    n=min(len(f['time']),len(b['time']))
    if not np.allclose(f['time'][:n],b['time'][:n],atol=1e-10,rtol=0):raise ValueError('Unmatched simulation clocks')
    t=f['time'];mask=(t>=5.2)&(t<=6.35);common=(t[:n]>=5.2)&(t[:n]<=6.35)
    direction=f['cube_center']-f['actual_tcp']
    axis=f['tool_axes'][:,:,2]
    axis_angles=angles(axis,direction);velocity_angles=angles(f['tcp_velocity'],direction)
    tangent_angles=angles(f['rope_axes'][:,0,:],axis)
    fore_contacts=[event for event in e['contact_episodes'] if event['category']=='robot_arm' and event['start_s']<=6.35 and event['last_time_s']>=5.2]
    all_contacts=[event for event in e['contact_episodes'] if event['category']=='robot_arm']
    prep_contacts=[event for event in all_contacts if event['start_s']<5.2]
    limit=a['actual_joint_limit_overshoot_rad']['first_forward']
    no_anomaly=bool(r['completed'] and r['numerically_valid'] and edge['layer_1_success'] and not fore_contacts
                    and limit<=1e-6 and not r['metrics']['robot_nonrope_penetration_checks'] and not r['metrics']['robot_cube_contacts'])
    closest=a['first_forward_closest_distal']
    reference_delta=np.linalg.norm(f['planned_tcp'][:n]-b['planned_tcp'][:n],axis=1)
    actual_delta=np.linalg.norm(f['actual_tcp'][:n]-b['actual_tcp'][:n],axis=1)
    samples=[]
    for time in [5.2,5.4,5.6,5.8,6.,6.2]:
        i=int(np.argmin(abs(t-time)))
        samples.append(dict(time_s=float(t[i]),tcp_world_m=f['actual_tcp'][i].tolist(),
            cube_minus_tcp_world_m=direction[i].tolist(),goal_unit_world=(direction[i]/np.linalg.norm(direction[i])).tolist(),
            local_axis_world=f['tool_axes'][i].T.tolist(),
            tool_axis_target_angle_deg=float(axis_angles[i]),tcp_velocity_target_angle_deg=float(velocity_angles[i]),
            rope_root_tangent_tool_angle_deg=float(tangent_angles[i])))
    result=dict(report=str(path.resolve()),completed=r['completed'],numerically_valid=r['numerically_valid'],
        aiming=r['parameter_snapshot']['orientation_aiming'],
        closest_first_forward_distal=closest,closest_first_window_including_return=a['first_window_closest_distal'],
        minimum_first_forward_distal_gap_m=closest['gap_m'] if closest else None,
        geometric_collision_region_entered=a['geometric_region_entered_first_forward'],
        native_first_forward_hit=r['metrics']['first_forward_hit'],native_first_forward_contact=r['metrics']['first_forward_contact'],
        qualified_first_forward_hit=bool(no_anomaly and r['first_forward_hit_success']),
        forward_phase_no_anomaly=no_anomaly,whole_motion_no_anomaly=bool(no_anomaly and not all_contacts and max(a['actual_joint_limit_overshoot_rad'].values())<=1e-6),
        forward_robot_rope_contacts=fore_contacts,preparation_robot_rope_contact_episodes=len(prep_contacts),
        later_robot_rope_contact_episodes=sum(event['start_s']>6.35 for event in all_contacts),
        actual_joint_limit_overshoot_rad=a['actual_joint_limit_overshoot_rad'],
        edge_contact_episodes=edge['effective_edge_contact_count'],minimum_edge_gap_m=edge['minimum_edge_gap_critical_m'],
        maximum_reference_tcp_difference_m=float(reference_delta[common].max()) if common.any() else None,
        maximum_actual_tcp_difference_m=float(actual_delta[common].max()) if common.any() else None,
        mean_tool_axis_target_angle_deg=float(np.mean(axis_angles[mask])) if mask.any() else None,
        mean_rope_root_tangent_tool_angle_deg=float(np.mean(tangent_angles[mask])) if mask.any() else None,
        peak_arm_speed_rad_s=r['metrics']['peak_arm_speed_rad_s'],peak_arm_torque_nm=r['metrics']['peak_arm_torque_nm'],
        peak_arm_acceleration_rad_s2=r['metrics']['peak_arm_acceleration_rad_s2'],
        direction_samples=samples,scope='No-anomaly gate is for the first-forward experiment; unchanged C preparation still has recorded rope/arm contacts and soft-limit overshoot.')
    path.with_suffix('.aim.analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def compare(baseline,candidate,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    reports=[Path(baseline),Path(candidate)];summaries=[summarize(p,baseline) for p in reports]
    labels=['C baseline','aimed'];colors=['#2469aa','#e46a26']
    fig,axes=plt.subplots(2,2,figsize=(14,9),constrained_layout=True)
    for path,s,label,color in zip(reports,summaries,labels,colors):
        f=np.load(path.with_suffix('.environment.npz'));t=f['time'];mask=(t>=5.2)&(t<=6.35)
        segment=s['closest_first_forward_distal']['segment'] if s['closest_first_forward_distal'] else 32
        axes[0,0].plot(f['actual_tcp'][mask,0],f['actual_tcp'][mask,2],color=color,linestyle='--',label=label+' TCP')
        axes[0,0].plot(f['tip'][mask,0],f['tip'][mask,2],color=color,label=label+' tip')
        axes[0,1].plot(f['tip'][mask,0],f['tip'][mask,1],color=color,label=label+' tip')
        for j in range(32,43):
            axes[0,0].plot(f['rope_positions'][mask,j,0],f['rope_positions'][mask,j,2],color=color,alpha=.18)
            axes[0,1].plot(f['rope_positions'][mask,j,0],f['rope_positions'][mask,j,1],color=color,alpha=.18)
        event=s['closest_first_forward_distal']
        if event:
            point=event['axis_point_world_m']
            axes[0,0].scatter(point[0],point[2],color=color,marker='x',s=80,label=label+' closest distal axis point')
            axes[0,1].scatter(point[0],point[1],color=color,marker='x',s=80)
        for time in [5.4,5.8,6.0]:
            i=int(np.argmin(abs(t-time)));origin=f['actual_tcp'][i];v=.12*f['tool_axes'][i,:,2]
            for ax,second in [(axes[0,0],2),(axes[0,1],1)]:ax.arrow(origin[0],origin[second],v[0],v[second],color=color,width=.0015,head_width=.02,length_includes_head=True)
        curve=np.load(path.with_suffix('.aim.npz'))['curves']
        axes[1,0].plot(curve[:,0],curve[:,2],color=color,label=label+' first +X distal gap')
        axes[1,0].plot(curve[:,0],curve[:,1],color=color,linestyle=':',alpha=.5,label=label+' window incl. return')
        direction=f['cube_center']-f['actual_tcp']
        axes[1,1].plot(t[mask],angles(f['tool_axes'][:,:,2],direction)[mask],color=color,label=label+' +Z / target')
        axes[1,1].plot(t[mask],angles(f['tcp_velocity'],direction)[mask],color=color,linestyle='--',alpha=.7,label=label+' TCP velocity / target')
    axes[0,0].add_patch(Rectangle((.87,.65),.06,.06,color='black',alpha=.5,label='cube'))
    axes[0,0].add_patch(Rectangle((.85,.45),.1,.2,color='gray',alpha=.25,label='pedestal'))
    axes[0,1].add_patch(Rectangle((.87,-.03),.06,.06,color='black',alpha=.5,label='cube'))
    axes[1,0].axhline(0,color='black',linestyle=':')
    for ax,title,x,y in zip(axes.flat,['Side view; arrows = actual tool +Z','Top view: tip and distal segments','Actual capsule-to-cube distance','Tool heading versus motion direction'],['world X (m)','world X (m)','time (s)','time (s)'],['world Z (m)','world Y (m)','surface gap (m)','angle (deg)']):
        ax.set(title=title,xlabel=x,ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.savefig(output/'comparison.png',dpi=170);fig.savefig(output/'comparison.svg');plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,constrained_layout=True)
    for path,s,label,color in zip(reports,summaries,labels,colors):
        f=np.load(path.with_suffix('.environment.npz'));t=f['time']
        axes[0].plot(t,f['actual_tcp'][:,2],color=color,label=label+' actual TCP Z')
        axes[0].plot(t,f['planned_tcp'][:,2],color=color,linestyle='--',alpha=.6,label=label+' target TCP Z')
        axes[1].plot(t,angles(f['rope_axes'][:,0,:],f['tool_axes'][:,:,2]),color=color,label=label+' root tangent / tool +Z')
        axes[2].plot(t,np.rad2deg(abs(f['target_q']-f['actual_q']).max(axis=1)),color=color,label=label+' max joint tracking error')
        for e in s['forward_robot_rope_contacts']:
            for ax in axes:ax.axvspan(e['start_s'],e['last_time_s'],color='red',alpha=.3)
    for ax,y in zip(axes,['world Z (m)','angle (deg)','error (deg)']):ax.set_ylabel(y);ax.legend(fontsize=7);ax.grid(alpha=.2);ax.axvspan(5.2,6.35,color='green',alpha=.08)
    axes[-1].set_xlabel('time (s)');fig.savefig(output/'controls.png',dpi=170);plt.close(fig)
    result=dict(baseline=summaries[0],adjusted=summaries[1])
    (output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    html='<!doctype html><meta charset="utf-8"><title>NERO tool-axis aiming experiment</title><h1>末端朝向对照</h1><p>+Z 是工具前伸参考轴；点连接不锁定绳索方向。距离取实际胶囊至木块表面，首次前甩同时限制任务窗口和实际 +X 运动。原有蓄势异常与本轮前挥异常分别记录。</p>'
    if not summaries[1]['forward_phase_no_anomaly']:html+='<p style="color:#b00020">此候选存在前挥异常，不能作为合格改善。</p>'
    for name in ['comparison.png','controls.png']:
        html+='<img style="width:100%;max-width:1400px" src="data:image/png;base64,'+base64.b64encode((output/name).read_bytes()).decode()+'">'
    html+='<pre>'+json.dumps(result,ensure_ascii=False,indent=2)+'</pre>'; (output/'diagnostics.html').write_text(html)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True);parser.add_argument('--output-dir',type=Path,required=True)
    a=parser.parse_args();compare(a.baseline,a.candidate,a.output_dir)
