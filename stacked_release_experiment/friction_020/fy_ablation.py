"""A/B wrench replay in the 3D five-block (mu=0.2) scene: baseline vs Fy=0."""
import base64
import csv
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/email/Workspace/rope/nero_mujoco')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT))

from build.original_max_speed_01.render_wide import png_bytes
from capture_target_load import OUT as TARGET_ONLY
from replay_target_load import KEEP, SAMPLE_S, StackOutcome, make_stack_scene

DEST = HERE / 'fy_ablation'
PLAYBACK_MS = list(range(0, 1201, 20)) + [1500, 2000, 3000]


def verify_contact_friction(model, data, block_geoms, pedestal_geom, table_geom):
    """Check that wood-wood contacts use mu=0.2 while pedestal/table stay 0.5."""
    wood = set(block_geoms)
    for contact in data.contact:
        pair = set(map(int, contact.geom))
        if pair <= wood:
            expected = 0.2
        elif pair & wood and (pedestal_geom in pair or table_geom in pair):
            expected = 0.5
        else:
            continue
        if not np.allclose(contact.friction[:2], expected, rtol=0.0, atol=1e-12):
            raise AssertionError(
                f'Unexpected contact friction {contact.friction[:2]} for pair {pair}, expected {expected}'
            )


def run_replay(model, blocks, data_in, wrench_world, check_friction_every=50):
    """Run one 0.20 ms wrench replay and collect 1 ms aligned metrics + 20 ms poses."""
    timestep = float(data_in['timestep_s'])
    assert abs(model.opt.timestep - timestep) < 1e-12
    data = mujoco.MjData(model)
    joints = [model.joint(block['joint']).id for block in blocks]
    qpos_idx = model.jnt_qposadr[joints, None] + np.arange(7)
    qvel_idx = model.jnt_dofadr[joints, None] + np.arange(6)
    data.qpos[qpos_idx] = data_in['qpos']
    data.qvel[qvel_idx] = data_in['qvel']
    mujoco.mj_forward(model, data)

    geoms = [model.geom(block['geom']).id for block in blocks]
    pedestal_geom = model.geom('target_pedestal').id
    table_geom = model.geom('table').id
    initial = data.geom_xpos[geoms].copy()
    np.testing.assert_allclose(initial, data_in['qpos'][:, :3], rtol=0.0, atol=1e-10)
    verify_contact_friction(model, data, geoms, pedestal_geom, table_geom)

    outcome = StackOutcome(model, blocks, initial)
    target_body = model.body(blocks[2]['body']).id
    first_hit = float(data_in['time_s'][np.flatnonzero(data_in['normal_n'] >= 0.001)[0]])

    rows = []
    poses = []
    pose_times = []
    stride = round(SAMPLE_S / timestep)
    for step, (timestamp, wrench) in enumerate(zip(data_in['time_s'], wrench_world)):
        take_sample = step % stride == 0
        if take_sample:
            velocities = data.qvel[qvel_idx].copy()
            if step % (20 * stride) == 0:
                poses.append(data.qpos.copy())
                pose_times.append(float(timestamp))
        data.xfrc_applied[target_body] = wrench
        mujoco.mj_step(model, data)
        if step % check_friction_every == 0:
            verify_contact_friction(model, data, geoms, pedestal_geom, table_geom)
        if take_sample:
            row = outcome.sample(float(timestamp), data, velocities)
            # Extend with relative time, layer 1/2 diagnostics, and X/Y offsets
            centers = data.geom_xpos[geoms]
            rotations = data.geom_xmat[geoms].reshape(-1, 3, 3)
            tilt = np.rad2deg(np.arccos(np.clip(rotations[:, 2, 2], -1.0, 1.0)))
            drift_xy = (centers[:, :2] - initial[:, :2]) * 1000.0
            drift_norm = np.linalg.norm(drift_xy, axis=1)
            # Check layer2_on_1 support as well
            pair_2_on_1 = outcome.support_pairs[1]
            l2_on_1 = False
            cf = np.zeros(6)
            for ci, c in enumerate(data.contact):
                if frozenset(map(int, c.geom)) == pair_2_on_1 and abs(c.frame[2]) > 0.7:
                    mujoco.mj_contactForce(model, data, ci, cf)
                    if cf[0] > 0.001:
                        l2_on_1 = True
                        break
            row['rel_ms'] = (float(timestamp) - first_hit) * 1000.0
            row['layer2_on_1'] = l2_on_1
            for idx, layer in enumerate((1, 2, 3, 4, 5)):
                row[f'layer{layer}_dx_mm'] = float(drift_xy[idx, 0])
                row[f'layer{layer}_dy_mm'] = float(drift_xy[idx, 1])
                row[f'layer{layer}_dz_mm'] = float((centers[idx, 2] - initial[idx, 2]) * 1000.0)
                if layer in (1, 2):
                    row[f'layer{layer}_x_m'] = float(centers[idx, 0])
                    row[f'layer{layer}_y_m'] = float(centers[idx, 1])
                    row[f'layer{layer}_z_m'] = float(centers[idx, 2])
                    row[f'layer{layer}_drift_mm'] = float(drift_norm[idx])
                    row[f'layer{layer}_tilt_deg'] = float(tilt[idx])
            rows.append(row)

    assert np.all(data.warning.number == 0) and np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert np.all(data.xfrc_applied[np.arange(model.nbody) != target_body] == 0)

    final_window = rows[-round(0.5 / SAMPLE_S):]
    gap_window = rows[-round(0.2 / SAMPLE_S):]
    support_fraction = sum(row['pedestal_support'] for row in final_window) / len(final_window)
    l2_on_1_fraction = sum(row['layer2_on_1'] for row in final_window) / len(final_window)
    l4_on_2_fraction = sum(row['layer4_on_2'] for row in final_window) / len(final_window)
    l5_on_4_fraction = sum(row['layer5_on_4'] for row in final_window) / len(final_window)
    restacked = all(row['restack'] for row in final_window) and support_fraction >= 0.75

    last_fail = next((i for i in range(len(rows) - 1, -1, -1) if not rows[i]['extracted_geometry']), -1)
    first_sep_row = next((row for row in rows if row['extracted_geometry']), None)
    first_separation = first_sep_row['time_s'] if first_sep_row is not None else None
    sustained_start = rows[last_fail + 1]['time_s'] if last_fail + 1 < len(rows) else None

    layers = {}
    for layer in (1, 2, 3, 4, 5):
        earliest_tilt = next((row['time_s'] for row in rows if row[f'layer{layer}_tilt_deg'] > 5.0), None)
        earliest_drift = next((row['time_s'] for row in rows if row[f'layer{layer}_drift_mm'] > 5.0), None)
        layers[str(layer)] = dict(
            first_tilt_over_5deg_s=earliest_tilt,
            first_tilt_over_5deg_rel_ms=None if earliest_tilt is None else (earliest_tilt - first_hit) * 1000.0,
            first_drift_over_5mm_s=earliest_drift,
            first_drift_over_5mm_rel_ms=None if earliest_drift is None else (earliest_drift - first_hit) * 1000.0,
            peak_tilt_deg=max(row[f'layer{layer}_tilt_deg'] for row in rows),
            peak_drift_mm=max(row[f'layer{layer}_drift_mm'] for row in rows),
        )

    # Compute wrench impulse stats over key windows
    times = data_in['time_s']
    mask_all = times >= first_hit
    impulses = {}
    for label, span in [('50ms', 0.05), ('100ms', 0.10), ('200ms', 0.20), ('full', np.inf)]:
        m = (times >= first_hit) & (times - first_hit < span)
        w_sum = wrench_world[m].sum(axis=0) * timestep
        impulses[label] = dict(
            force_impulse_ns=w_sum[:3].tolist(),
            horizontal_impulse_norm_ns=float(np.linalg.norm(w_sum[:2])),
            angular_impulse_nms=w_sum[3:].tolist(),
        )

    summary = dict(
        timestep_s=timestep,
        start_time_s=float(times[0]),
        first_hit_time_s=first_hit,
        measured_rope_wrench_steps=len(times),
        initial_centers_m=initial.tolist(),
        expected_restack_z_m=outcome.rest_z.tolist(),
        wrench_impulses=impulses,
        first_horizontal_separation_s=first_separation,
        first_horizontal_separation_rel_ms=None if first_separation is None else (first_separation - first_hit) * 1000.0,
        first_horizontal_separation_sample=first_sep_row,
        sustained_separation_start_s=sustained_start,
        sustained_separation_start_rel_ms=None if sustained_start is None else (sustained_start - first_hit) * 1000.0,
        separated_last_200ms=all(row['extracted_geometry'] for row in gap_window),
        restacked_last_500ms=restacked,
        final_500ms_support_fractions=dict(
            pedestal_support=support_fraction,
            layer2_on_1=l2_on_1_fraction,
            layer4_on_2=l4_on_2_fraction,
            layer5_on_4=l5_on_4_fraction,
        ),
        layers=layers,
        final_sample=rows[-1],
    )
    return summary, rows, np.asarray(poses), np.asarray(pose_times)


def verify_group_a_matches_existing(summary_a, rows_a):
    """Verify exact numerical reproduction of target_only/replay_summary.json."""
    existing = json.loads((TARGET_ONLY / 'replay_summary.json').read_text())
    assert abs(summary_a['first_hit_time_s'] - existing['first_hit_time_s']) < 1e-12
    assert abs(summary_a['first_horizontal_separation_s'] - existing['first_horizontal_separation_s']) < 1e-12
    assert abs(summary_a['sustained_separation_start_s'] - existing['sustained_separation_start_s']) < 1e-12
    assert summary_a['separated_last_200ms'] == existing['separated_last_200ms']
    assert summary_a['restacked_last_500ms'] == existing['restacked_last_500ms']
    assert abs(summary_a['final_500ms_support_fractions']['pedestal_support'] - existing['pedestal_support_fraction']) < 1e-12
    for layer in ('4', '5'):
        for key in ('first_tilt_over_5deg_s', 'first_drift_over_5mm_s', 'peak_tilt_deg', 'peak_drift_mm'):
            np.testing.assert_allclose(
                summary_a['layers'][layer][key],
                existing['upper_layers'][layer][key],
                rtol=0.0, atol=1e-10,
            )
    for key, val in existing['final_sample'].items():
        if isinstance(val, bool):
            assert summary_a['final_sample'][key] == val
        else:
            np.testing.assert_allclose(summary_a['final_sample'][key], val, rtol=0.0, atol=1e-10)
    with (TARGET_ONLY / 'replay_trace.csv').open() as f:
        existing_rows = list(csv.DictReader(f))
    assert len(rows_a) == len(existing_rows)


def render_aligned_playback(model, poses_a, times_a, poses_b, times_b, first_hit, out_html):
    """Render synchronized side-by-side HTML playback of Group A and Group B."""
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.82, 0.03, 0.70]
    camera.distance = 0.72
    camera.azimuth = 135
    camera.elevation = -18

    frames_ab = [[], []]
    with mujoco.Renderer(model, height=360, width=480) as renderer:
        for rel_ms in PLAYBACK_MS:
            target_t = first_hit + rel_ms / 1000.0
            for idx, (poses, times) in enumerate(((poses_a, times_a), (poses_b, times_b))):
                i = int(np.argmin(np.abs(times - target_t)))
                data.qpos[:] = poses[i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frames_ab[idx].append(
                    'data:image/png;base64,' + base64.b64encode(png_bytes(renderer.render())).decode('ascii')
                )

    headers = ['A 组：原始三维力 + 三轴力矩 (μ=0.2)', 'B 组：去掉 Y 向外力 Fy=0 (μ=0.2)']
    figures = ''.join(
        f'<figure><figcaption>{label}</figcaption><img alt="{label}"></figure>' for label in headers
    )
    payload = json.dumps(frames_ab, separators=(',', ':'))
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>A/B 组对齐回放（原始载荷 vs 去掉 Y 向力）</title>
<style>
body{{margin:24px;font:16px system-ui;background:#18212b;color:#fff}}
main{{max-width:1040px;margin:auto}}.views{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}}
figure{{margin:0}}figcaption{{padding-bottom:8px;font-weight:600}}img{{width:100%;display:block;border-radius:6px}}
.controls{{display:flex;gap:12px;align-items:center;margin-top:14px}}input{{flex:1}}
</style>
<main><h1>A/B 组对齐回放（以首次接触 5.6464 s 为 0 ms）</h1>
<div class="views">{figures}</div>
<div class="controls"><button id="play">播放</button>
<input type="range" id="seek" min="0" value="0" aria-label="回放进度"><output id="time"></output></div>
<p>两组均在五木块独立场景（木块间摩擦 0.2，步长 0.20 ms）下从相同初始状态出发；B 组仅在每个时刻将第 3 块所受外力的 Y 分量置零。</p></main>
<script>const frames={payload};const timeMs={json.dumps(PLAYBACK_MS)};
const seek = document.querySelector('#seek');
const button = document.querySelector('#play');
const views = [...document.querySelectorAll('figure img')];
const label = document.querySelector('#time');
let playing = false;
let index = 0;
seek.max = timeMs.length - 1;
function show() {{
  views.forEach((view, i) => {{ view.src = frames[i][index]; }});
  seek.value = index;
  label.value = '+' + timeMs[index] + ' ms';
}}
button.addEventListener('click', () => {{
  playing = !playing;
  button.textContent = playing ? '暂停' : '播放';
}});
seek.addEventListener('input', () => {{ index = Number(seek.value); show(); }});
setInterval(() => {{ if (playing) {{ index = (index + 1) % timeMs.length; show(); }} }}, 120);
show();
</script></html>"""
    out_html.write_text(html, encoding='utf-8')


def snapshot_at(rows, rel_ms):
    idx = int(np.argmin([abs(r['rel_ms'] - rel_ms) for r in rows]))
    return rows[idx]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    with np.load(TARGET_ONLY / 'target_load.npz', allow_pickle=False) as archive:
        data_in = {k: archive[k].copy() for k in archive.files}

    model, blocks = make_stack_scene()
    wrench_a = data_in['wrench_world'].copy()
    wrench_b = wrench_a.copy()
    wrench_b[:, 1] = 0.0
    np.testing.assert_array_equal(wrench_b[:, [0, 2, 3, 4, 5]], wrench_a[:, [0, 2, 3, 4, 5]])
    assert np.all(wrench_b[:, 1] == 0.0)

    summary_a, rows_a, poses_a, times_a = run_replay(model, blocks, data_in, wrench_a)
    verify_group_a_matches_existing(summary_a, rows_a)

    summary_b, rows_b, poses_b, times_b = run_replay(model, blocks, data_in, wrench_b)

    # Save individual traces and poses
    for name, summary, rows, poses, ptimes in (
        ('group_a_baseline', summary_a, rows_a, poses_a, times_a),
        ('group_b_no_fy', summary_b, rows_b, poses_b, times_b),
    ):
        (DEST / f'{name}_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        with (DEST / f'{name}_trace.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(DEST / f'{name}_poses.npz', qpos=poses, times_s=ptimes)

    # Build aligned comparison CSV at 1 ms grid
    aligned_fields = [
        'time_s', 'rel_ms',
        'a_sep', 'b_sep',
        'a_l3_z_m', 'b_l3_z_m', 'a_l3_dz_mm', 'b_l3_dz_mm', 'a_l3_drift_mm', 'b_l3_drift_mm', 'a_l3_tilt_deg', 'b_l3_tilt_deg',
        'a_l4_drift_mm', 'b_l4_drift_mm', 'a_l4_tilt_deg', 'b_l4_tilt_deg', 'a_l4_z_m', 'b_l4_z_m',
        'a_l5_drift_mm', 'b_l5_drift_mm', 'a_l5_tilt_deg', 'b_l5_tilt_deg', 'a_l5_z_m', 'b_l5_z_m',
        'a_l4_on_2', 'b_l4_on_2', 'a_l5_on_4', 'b_l5_on_4', 'a_restack', 'b_restack',
    ]
    with (DEST / 'aligned_trace.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=aligned_fields)
        writer.writeheader()
        for ra, rb in zip(rows_a, rows_b):
            assert abs(ra['time_s'] - rb['time_s']) < 1e-12
            writer.writerow(dict(
                time_s=ra['time_s'], rel_ms=ra['rel_ms'],
                a_sep=ra['extracted_geometry'], b_sep=rb['extracted_geometry'],
                a_l3_z_m=ra['layer3_z_m'], b_l3_z_m=rb['layer3_z_m'],
                a_l3_dz_mm=ra['layer3_dz_mm'], b_l3_dz_mm=rb['layer3_dz_mm'],
                a_l3_drift_mm=ra['layer3_drift_mm'], b_l3_drift_mm=rb['layer3_drift_mm'],
                a_l3_tilt_deg=ra['layer3_tilt_deg'], b_l3_tilt_deg=rb['layer3_tilt_deg'],
                a_l4_drift_mm=ra['layer4_drift_mm'], b_l4_drift_mm=rb['layer4_drift_mm'],
                a_l4_tilt_deg=ra['layer4_tilt_deg'], b_l4_tilt_deg=rb['layer4_tilt_deg'],
                a_l4_z_m=ra['layer4_z_m'], b_l4_z_m=rb['layer4_z_m'],
                a_l5_drift_mm=ra['layer5_drift_mm'], b_l5_drift_mm=rb['layer5_drift_mm'],
                a_l5_tilt_deg=ra['layer5_tilt_deg'], b_l5_tilt_deg=rb['layer5_tilt_deg'],
                a_l5_z_m=ra['layer5_z_m'], b_l5_z_m=rb['layer5_z_m'],
                a_l4_on_2=ra['layer4_on_2'], b_l4_on_2=rb['layer4_on_2'],
                a_l5_on_4=ra['layer5_on_4'], b_l5_on_4=rb['layer5_on_4'],
                a_restack=ra['restack'], b_restack=rb['restack'],
            ))

    # Key aligned checkpoints
    checkpoints_ms = [0, 50, 65, 100, 150, 200, 250, 300, 400, 500, 613]
    for s in (summary_a, summary_b):
        if s['first_horizontal_separation_rel_ms'] is not None:
            checkpoints_ms.append(round(s['first_horizontal_separation_rel_ms'], 1))
    checkpoints_ms = sorted(set(checkpoints_ms))
    checkpoints = []
    for ms in checkpoints_ms:
        ra = snapshot_at(rows_a, ms)
        rb = snapshot_at(rows_b, ms)
        checkpoints.append(dict(rel_ms=ms, group_a=ra, group_b=rb))

    comparison = dict(
        baseline_reproduction_verified=True,
        group_a=summary_a,
        group_b=summary_b,
        checkpoints=checkpoints,
    )
    (DEST / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')

    render_aligned_playback(model, poses_a, times_a, poses_b, times_b,
                            summary_a['first_hit_time_s'], DEST / 'playback.html')

    # Print concise comparison summary
    for tag, s in (('A (baseline)', summary_a), ('B (Fy=0)', summary_b)):
        sep = s['first_horizontal_separation_sample']
        fin = s['final_sample']
        print(f'=== {tag} ===')
        print(f"  first_hit_s = {s['first_hit_time_s']:.4f}")
        print(f"  impulses_50ms  = {s['wrench_impulses']['50ms']['force_impulse_ns']}")
        print(f"  impulses_full  = {s['wrench_impulses']['full']['force_impulse_ns']}")
        for L in ('1', '2', '4', '5'):
            info = s['layers'][L]
            print(f"  L{L}: drift>5mm={info['first_drift_over_5mm_rel_ms']} ms, tilt>5deg={info['first_tilt_over_5deg_rel_ms']} ms, peak_drift={info['peak_drift_mm']:.2f} mm, peak_tilt={info['peak_tilt_deg']:.2f} deg")
        if sep is not None:
            print(f"  first_sep = +{s['first_horizontal_separation_rel_ms']:.1f} ms (sustained +{s['sustained_separation_start_rel_ms']:.1f} ms)")
            print(f"    at sep L3: z={sep['layer3_z_m']:.4f} m (dz={sep['layer3_dz_mm']:+.2f} mm), drift={sep['layer3_drift_mm']:.2f} mm (dx={sep['layer3_dx_mm']:+.2f}, dy={sep['layer3_dy_mm']:+.2f}), tilt={sep['layer3_tilt_deg']:.2f} deg, speed={sep['layer3_speed_m_s']:.3f} m/s")
            print(f"    at sep L4: z={sep['layer4_z_m']:.4f} m, drift={sep['layer4_drift_mm']:.2f} mm (dx={sep['layer4_dx_mm']:+.2f}, dy={sep['layer4_dy_mm']:+.2f}), tilt={sep['layer4_tilt_deg']:.2f} deg")
            print(f"    at sep L5: z={sep['layer5_z_m']:.4f} m, drift={sep['layer5_drift_mm']:.2f} mm (dx={sep['layer5_dx_mm']:+.2f}, dy={sep['layer5_dy_mm']:+.2f}), tilt={sep['layer5_tilt_deg']:.2f} deg")
        else:
            print("  first_sep = None (never separated)")
        print(f"  separated_last_200ms = {s['separated_last_200ms']}, restacked_last_500ms = {s['restacked_last_500ms']}")
        print(f"  final_500ms_support = {s['final_500ms_support_fractions']}")
        for L in (1, 2, 3, 4, 5):
            print(f"    final L{L}: pos=({fin[f'layer{L}_x_m']:.4f}, {fin[f'layer{L}_y_m']:.4f}, {fin[f'layer{L}_z_m']:.4f}), drift={fin[f'layer{L}_drift_mm']:.2f} mm, tilt={fin[f'layer{L}_tilt_deg']:.2f} deg")


if __name__ == '__main__':
    assert mujoco.__version__ == '4.0.0'
    main()
