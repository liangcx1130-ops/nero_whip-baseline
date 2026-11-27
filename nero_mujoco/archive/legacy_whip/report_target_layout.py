#!/usr/bin/env python3
"""Create inspectable plots and a Chinese result note from a completed search."""
from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
from pathlib import Path

from control import ROOT

import numpy as np


def report(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    directory = Path(directory)
    summary = json.loads((directory/'summary.json').read_text())
    reference=np.load(directory/'baseline/run.npz',allow_pickle=False)
    import mujoco
    source=Path(summary['source_scene'])
    model=mujoco.MjModel.from_xml_path(str(source.resolve()))
    adr=model.jnt_qposadr[model.joint('cube_free').id]
    noncube=np.ones(model.nq,dtype=bool);noncube[adr:adr+7]=False
    historical=np.load(source.parent/'run.npz',allow_pickle=False)
    invariants=dict(source_preserved=summary['source_preserved'],
        passive_baseline_qpos_bitwise_equal=bool(np.array_equal(reference['qpos'],historical['qpos'])),
        passive_baseline_qvel_bitwise_equal=bool(np.array_equal(reference['qvel'],historical['qvel'])),
        candidate_audits=[])
    for result in summary['candidates']:
        frames=np.load(Path(result['report']).with_suffix('.npz'),allow_pickle=False)
        indices=np.flatnonzero(np.any(reference['qpos'][:,noncube]!=frames['qpos'][:,noncube],axis=1))
        invariants['candidate_audits'].append(dict(candidate_index=result['candidate_index'],
            first_noncube_qpos_divergence_s=float(frames['times_s'][indices[0]]) if len(indices) else None,
            preparation_saved_states_through_3_1s_bitwise_equal=bool(np.array_equal(
                reference['qpos'][reference['times_s']<3.1][:,noncube],frames['qpos'][frames['times_s']<3.1][:,noncube]))))
    (directory/'invariant_audit.json').write_text(json.dumps(invariants,indent=2)+'\n')
    states = np.load(directory/'baseline/run.distal.npz', allow_pickle=False)
    t,p,v = [states[k] for k in ['time_s','positions_m','velocities_m_s']]
    audit=[]
    for result in summary['candidates']:
        raw=json.loads(Path(result['report']).read_text())
        m=raw['metrics'];contact=m['first_phase_contact']
        episodes=[e for e in m['contact_events'] if 5.2<=e['time_s']<=6.35]
        audit.append(dict(candidate_index=result['candidate_index'],
            first_window_contact=contact,
            first_window_onset_speed_m_s=float(np.linalg.norm(contact['pre_contact_velocity_world_m_s'])) if contact else None,
            window_onset_episodes=episodes,
            episode_normal_impulse_ns=sum(e['normal_impulse_ns'] for e in episodes),
            episodes_fully_inside_window=all(e['last_time_s']<=6.35 for e in episodes),
            eligible_first_forward_distal_normal_impulse_ns=m['first_forward_distal_normal_impulse_ns'],
            feasible=result['feasible'],
            note='Window-onset episode impulse includes whole episodes; exact window sum only when all episodes fully inside. This does not override forward-direction, return-latch or safety rejection.'))
    (directory/'contact_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    with gzip.open(directory/'first_forward_distal.csv.gz','wt',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['time_s','segment_index','axis_point','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s','speed_m_s'])
        for i,time in enumerate(t):
            for j,segment in enumerate(states['segment_indices']):
                for k,label in enumerate(states['point_labels']):
                    writer.writerow([time,int(segment),label,*p[i,j,k],*v[i,j,k],np.linalg.norm(v[i,j,k])])
    fig = plt.figure(figsize=(14,10),constrained_layout=True)
    ax = fig.add_subplot(221,projection='3d')
    top = fig.add_subplot(222)
    speed_ax = fig.add_subplot(223)
    gap_ax = fig.add_subplot(224)
    for j,segment in enumerate(states['segment_indices']):
        color=plt.get_cmap('viridis')(j/(len(states['segment_indices'])-1))
        ax.plot(*p[:,j,1].T,color=color,alpha=.7)
        top.plot(p[:,j,1,0],p[:,j,1,1],color=color,alpha=.6,label=f'seg {segment}' if j%3==0 else None)
        speed_ax.plot(t,np.linalg.norm(v[:,j,1],axis=1),color=color,alpha=.7)
    def block(center, color, alpha):
        c=np.array(center);h=np.array([.03,.03,.03])
        corners=np.array([c+h*[i,j,k] for i in [-1,1] for j in [-1,1] for k in [-1,1]])
        faces=[[corners[i] for i in ids] for ids in [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]]
        ax.add_collection3d(Poly3DCollection(faces,facecolors=color,alpha=alpha))
        top.add_patch(plt.Rectangle(c[:2]-.03,.06,.06,facecolor=color,alpha=alpha))
    block([.9,0,.68],'black',.6)
    for result in summary['candidates']:
        color='green' if result['feasible'] else 'red' if result['raw_first_forward_hit'] else 'orange'
        c=result['center_world_m'];block(c,color,.25)
        top.text(c[0]+.035,c[1],str(result['candidate_index']),fontsize=8)
        contact=result['first_forward_contact']
        if contact:
            xyz=contact['position_world_m']
            ax.scatter(*xyz,color=color,marker='*',s=90)
            top.scatter(xyz[0],xyz[1],color=color,marker='*',s=60)
    e=np.load(directory/'baseline/run.environment.npz',allow_pickle=False)
    mask=e['time']<=6.35
    gap_ax.plot(e['time'][mask],e['edge_gap'][mask]*1000,label='C capsule/finite edge gap (sampled)')
    gap_ax.axhline(0,color='black',linestyle=':')
    gap_ax.set(xlabel='time (s)',ylabel='edge gap (mm)',title='Edge clearance does not certify arm clearance')
    ax.set(xlabel='world X (m)',ylabel='world Y (m)',zlabel='world Z (m)',title='Frozen C distal centers: 5.2--6.35s')
    top.set(xlabel='world X (m)',ylabel='world Y (m)',title='Supported layouts; star = native positive-force block contact')
    top.set_aspect('equal',adjustable='datalim');top.legend(fontsize=7)
    speed_ax.set(xlabel='time (s)',ylabel='speed (m/s)',title='Distal center material-point velocity, pre-solve Jacobian')
    for axis in [top,speed_ax,gap_ax]:axis.grid(alpha=.2)
    fig.savefig(directory/'trajectory_and_candidates.png',dpi=150)
    plt.close(fig)

    lines=['# 固定 C 动作的目标位置搜索结果','',
        '**成功基线：'+('已建立。' if summary['success_baseline'] else '未建立；没有可行候选。')+'**','',
        '原始 C 轨迹、初始绳形、物理参数与固定目标场景保持不变。独立场景仅将木块和小台同步水平平移；原高度不变，小台完整支撑在大桌面内，距桌边至少 20 mm。',
        '',f"搜索从远端 11 段的实测中心及两端轴点生成 {summary['search_policy']['raw_seed_count']} 个种子，经 65 mm 空间去重得到 {summary['tested_candidates']} 个候选；预算最多 {summary['maximum_candidates']} 个。每个候选均执行原步长 0.2 ms 的完整 9 秒 MuJoCo 仿真。",'',
        '候选筛选要求种子速度 ≥2 m/s、世界 X 速度 ≥0.1 m/s、水平速度比例 ≥0.6，轴点位于木块垂直内部 4 mm 余量内。排行使用水平受击面的估计法向接近速度；不是接触成功判据。',
        '', '有效命中沿用固定 5.2–6.35 s 窗口、世界 +X 入射与首次回向锁存、远端绳段 32–42 及累计法向冲量 ≥0.0001 N·s。实际接触按原生步长积分，碰撞前速度使用求解前速度和接触点 Jacobian；完整接触记录在每个 run.json 内。', '',
        '|候选|木块中心世界坐标 m|窗口内首次接触|接触段|接触前速度 m/s|合格前甩远端法向冲量 N·s|严格通过|',
        '|---|---|---|---|---|---|---|']
    for r,a in zip(summary['candidates'],audit):
        c=a['first_window_contact']; xyz=', '.join(f'{x:.5f}' for x in r['center_world_m'])
        onset = format(c['time_s'],'.4f')+' s' if c else '无'
        speed = format(a['first_window_onset_speed_m_s'],'.4f') if c else '—'
        lines.append(f"|{r['candidate_index']}|({xyz})|{onset}|{c['geom'] if c else '—'}|{speed}|{r['first_forward_distal_normal_impulse_ns']:.8f}|{'是' if r['feasible'] else '否'}|")
    lines += ['', '上表接触列列出窗口内实际绳块接触，即使该接触不满足正 X 入射或已回向。冲量列仅统计通过方向与首次回向门槛的远端接触；因此真实接触与该列为零可以同时成立。`contact_audit.json` 另存原始窗口接触脉冲及其冲量，不能把小台/碰臂后产生的接触升级为成功。', '', '## 否决证据','']
    for r in summary['candidates']:
        safety=json.loads(Path(r['report']).read_text())['target_search_safety']
        worst=safety['worst_joint_limit']
        lines.append(f"- 候选 {r['candidate_index']}：{', '.join(r['rejection_reasons'])}。")
        if worst:
            lines.append(f"  最大实际越限 {worst['violation_rad']:.8f} rad：{worst['joint']} 在 {worst['time_s']:.4f} s 达 {worst['actual_rad']:.8f}，范围 {worst['range_rad']}。")
        if safety['forbidden_contact_episodes']:
            first=safety['forbidden_contact_episodes'][0]
            lines.append(f"  首个禁止接触：{first['start_s']:.4f} s，rope_geom_{first['segment_index']} 与 {first['environment_body']}；该脉冲峰值 {first['maximum_normal_force_n']:.6f} N。")
        pedestal=[e for e in safety['forbidden_contact_episodes'] if e['category']=='pedestal']
        if pedestal:
            first=min(pedestal,key=lambda e:e['start_s'])
            lines.append(f"  首次撞小台：{first['start_s']:.4f} s，rope_geom_{first['segment_index']}，该脉冲峰值 {first['maximum_normal_force_n']:.6f} N。")
    lines += ['',
        '抓持附近的模型原有碰撞排除保持不变；未新增豁免。安全记录保守保留夹爪接触（包括双指内部接触），不单凭此项判定动作失败。限位记录也覆盖夹爪滑动关节（其单位为 m）；此处最大越限明确来自旋转关节 right_joint4，单位为 rad。决定性否决包括该旋转关节越限、绳索碰臂及先撞小台。正常蓄势桌面顶面支撑可以保留，首次主挥阶段桌面接触、桌棱、绳索碰臂、小台、支架及地面接触均不能用于制造成功。', '',
        '没有通过安全门槛的原始接触不构成无异常干涉的动态成功基线。本轮停止于测得的受支撑工作区与固定预算；没有扩大范围、改变动作或物理参数。该结果不是对任意目标布置均不可行的数学证明。', '',
        f"原 C 的新旧保存状态逐位一致：qpos={invariants['passive_baseline_qpos_bitwise_equal']}，qvel={invariants['passive_baseline_qvel_bitwise_equal']}。所有候选在 3.1 秒以前的非木块保存状态逐位一致：{all(x['preparation_saved_states_through_3_1s_bitwise_equal'] for x in invariants['candidate_audits'])}。该区间覆盖原有越限及首次碰臂事件；核对结果在 `invariant_audit.json`。", '',
        '## 数据与回放','',
        '- `experiment.json` / `archive/legacy_whip/configs/whip_target_layout.json`：独立配置，校验源 XML 与包含 C 关节参考的 manifest 两份 SHA-256。',
        '- `baseline/run.distal.npz`：时间、远端段编号、轴起点/中心/终点三维位置和材料点速度，2 ms 采样。',
        '- `first_forward_distal.csv.gz`：相同三维位置与速度的逐点 CSV 导出。',
        '- `candidate_*/target.scene.xml` / `.json`：目标位置场景；`run.json`：完整命中与安全结果；`run.npz`：保存状态回放。',
        '- `run.environment_contacts.csv.gz`：原生步长逐点环境接触；`run.environment.npz`：绳形、TCP、关节等同步状态。',
        '- `summary.json` / `results.json` / `proposals.json`：可机读的选择、否决与停止原因。',
        '- `trajectory_and_candidates.png`：实测三维远端轨迹、候选、速度与桌棱间隙。', '',
        '复现：', '', '```bash',
        'python -m archive.legacy_whip.search_target_layout --experiment-config archive/legacy_whip/configs/whip_target_layout.json --output-dir build/verification/target_layout_rerun',
        '```','']
    best=summary['best_feasible'] or summary['best_rejected_diagnostic']
    if best:
        label='最优可行候选' if best['feasible'] else '被拒绝的诊断回放候选（不是成功基线）'
        lines += [f"{label}：候选 {best['candidate_index']}。",'', '```bash',
            f"python replay_task.py --report {Path(best['report']).relative_to(ROOT)} --speed 0.25 --loop",'```','']
    note='\n'.join(lines)
    (directory/'REPORT.md').write_text(note)
    rows=''.join('<p>'+html.escape(line)+'</p>' for line in lines)
    (directory/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>NERO frozen C target search</title><style>body{max-width:1100px;margin:30px auto;font:16px sans-serif}img{width:100%}p{white-space:pre-wrap}</style><img src="trajectory_and_candidates.png">'+rows)
    return directory/'REPORT.md'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    print(report(parser.parse_args().directory))
