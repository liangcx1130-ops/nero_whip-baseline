"""Isolated frozen-candidate pedestal ablation; never changes the C reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from control import ROOT
import shutil
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import read_scene_manifest, snapshot_scene
from run_task import run_scene
from archive.legacy_whip.search_target_layout import digest, evaluate, write_json
from archive.legacy_whip.table_edge_experiment import collision_matrix
from target_search_observer import TargetSearchRecorder


C = ROOT / 'build/verification/table_edge/final/C_selected/run.scene.xml'
CANDIDATE = ROOT / 'build/verification/target_layout_search/candidate_03/run.scene.xml'


def disable_pedestal(source, output):
    """Change only rope/pedestal mask pairs in an independent diagnostic scene."""
    source = Path(source)
    if Path(output).resolve() in (source.resolve(), source.resolve().with_suffix('.json')):
        raise ValueError('Use a new independent diagnostic output')
    target = Path(output).resolve().with_suffix('.scene.xml')
    if target.exists() or target.with_suffix('.json').exists() or target == source.resolve():
        raise ValueError('Use a new independent diagnostic output')
    original = mujoco.MjModel.from_xml_path(str(source.resolve()))
    if original.npair or not np.all(original.geom_contype == 1) or not np.all(original.geom_conaffinity == 1):
        raise ValueError('Expected frozen all-1 masks without explicit pairs')
    path, manifest = snapshot_scene(source, output)
    tree = ET.parse(path)
    for geom in tree.getroot().findall('.//geom'):
        name = geom.get('name', '')
        if name == 'target_pedestal':
            geom.set('contype', '4'); geom.set('conaffinity', '5')
        elif name.startswith('rope_geom_'):
            geom.set('contype', '2'); geom.set('conaffinity', '3')
    tree.write(path, encoding='utf-8', xml_declaration=True)
    changed = mujoco.MjModel.from_xml_path(str(path))
    rope = [g for g in range(original.ngeom) if original.geom(g).name.startswith('rope_geom_')]
    pedestal = original.geom('target_pedestal').id
    expected = collision_matrix(original)
    expected[rope, pedestal] = False
    expected[pedestal, rope] = False
    if not np.array_equal(collision_matrix(changed), expected):
        raise RuntimeError('Unexpected collision-mask pair change')
    manifest.update(xml_sha256=digest(path), diagnostic_only=True,
                    diagnostic_collision_filter=dict(
                        disabled_pairs=[[original.geom(g).name, 'target_pedestal'] for g in rope],
                        all_other_mask_pairs_verified_unchanged=True,
                        permanent_task_configuration=False))
    write_json(path.with_suffix('.json'), manifest)
    return path


def point_state(model, data, geom, point):
    jac = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jac, None, point, int(model.geom_bodyid[geom]))
    velocity = jac @ data.qvel
    speed = float(np.linalg.norm(velocity))
    return dict(position_m=point.tolist(), velocity_m_s=velocity.tolist(), speed_m_s=speed,
                direction=(velocity / speed).tolist() if speed > 1e-12 else [0., 0., 0.])


class ImpactRecorder(TargetSearchRecorder):
    """Native-step states use independent MjData; solver state stays untouched."""
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.pre = mujoco.MjData(model)
        self.post = mujoco.MjData(model)
        self.native = []
        self.arm_states = []
        self.impact_samples = []

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        m = self.model
        t = float(data.time) - m.opt.timestep
        self.arm_states.append((float(data.time), data.qpos[self.qids].copy(),
                                data.qvel[self.dofs].copy(), target[self.indices].copy()))
        if not 5.905 <= t <= 5.935:
            return
        self.pre.qpos[:] = pre_qpos; self.pre.qvel[:] = pre_qvel
        self.post.qpos[:] = data.qpos; self.post.qvel[:] = data.qvel
        mujoco.mj_forward(m, self.pre); mujoco.mj_forward(m, self.post)
        centers = []
        for g in self.geoms:
            centers.append([point_state(m, d, g, d.geom_xpos[g].copy()) for d in (self.pre, self.post)])
        self.native.append(dict(time_s=t, end_time_s=float(data.time), segments=centers,
                                pre_qpos=pre_qpos.tolist(), pre_qvel=pre_qvel.tolist(),
                                post_qpos=data.qpos.tolist(), post_qvel=data.qvel.tolist()))
        for i, c in enumerate(data.contact):
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.segment) == (b in self.segment):
                continue
            rope, other = (a, b) if a in self.segment else (b, a)
            if m.geom(other).name not in ('target_pedestal', 'cube_geom'):
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(m, data, i, force)
            # Compare the SAME material point, advected with its segment body.
            body = int(m.geom_bodyid[rope])
            local = self.pre.xmat[body].reshape(3, 3).T @ (c.pos - self.pre.xpos[body])
            after = self.post.xpos[body] + self.post.xmat[body].reshape(3, 3) @ local
            before_state = point_state(m, self.pre, rope, c.pos.copy())
            after_state = point_state(m, self.post, rope, after)
            v, w = [np.asarray(s['velocity_m_s']) for s in (before_state, after_state)]
            denom = np.linalg.norm(v) * np.linalg.norm(w)
            angle = float(np.rad2deg(np.arccos(np.clip(v @ w / denom, -1., 1.)))) if denom > 1e-12 else None
            self.impact_samples.append(dict(time_s=t, segment=self.segment[rope],
                environment=m.geom(other).name, normal_force_n=float(force[0]),
                before=before_state, after=after_state, direction_change_deg=angle))

    def finish(self, data, report):
        super().finish(data, report)
        write_json(self.output.with_suffix('.impact.json'), dict(
            native_step_s=self.model.opt.timestep, native_states=self.native,
            contact_material_points=self.impact_samples,
            timing='before=t, after=t+dt; same advected material point; centers separately for all segments'))
        t, q, v, target = zip(*self.arm_states)
        np.savez_compressed(self.output.with_suffix('.arm_native.npz'),
                            time_s=t, actual_q=q, actual_qvel=v, target_q=target,
                            joint_names=[f'right_joint{i}' for i in range(1, 8)])


def run(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Output exists; preserve earlier diagnostics')
    protected = [C, C.with_suffix('.json'), CANDIDATE, CANDIDATE.with_suffix('.json')]
    hashes = {str(p): digest(p) for p in protected}
    read_scene_manifest(C); read_scene_manifest(CANDIDATE)
    output.mkdir(parents=True)
    for name, source in [('original_C', C), ('candidate_03', CANDIDATE)]:
        snapshot_scene(source, output / 'frozen' / name / 'input.json')
        # Also preserve the exact original bytes; relative assets resolve via source provenance.
        for p in (source, source.with_suffix('.json')):
            shutil.copy2(p, output / 'frozen' / name / ('original' + p.suffix))
    reports = {}
    for label, disabled in [('full_collision', False), ('no_rope_pedestal_DIAGNOSTIC', True)]:
        destination = output / label
        scene = (disable_pedestal(CANDIDATE, destination / 'input.json') if disabled else
                 snapshot_scene(CANDIDATE, destination / 'input.json')[0])
        start = time.monotonic()
        report = run_scene(scene, destination / 'run.json', duration=9., headless=True,
                           record_frames=True, whip_goal='forward_hit', observer_factory=ImpactRecorder)
        reports[label] = dict(evaluate(report), wall_including_export_s=time.monotonic() - start,
                              wall_simulation_s=report['wall_time_s'], sim_time_s=report['sim_time_s'],
                              diagnostic_only=report.get('diagnostic_only', False))
        print(json.dumps(dict(label=label, **reports[label])), flush=True)
    preserved = {str(p): digest(p) == hashes[str(p)] for p in protected}
    write_json(output / 'summary.json', dict(protected_sha256=hashes, preserved=preserved, runs=reports,
        driver_sha256=digest(__file__), scope='Diagnostic comparison only; no motion/target optimization'))
    if not all(preserved.values()):
        raise RuntimeError('Protected input changed')
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    run(parser.parse_args().output_dir)
