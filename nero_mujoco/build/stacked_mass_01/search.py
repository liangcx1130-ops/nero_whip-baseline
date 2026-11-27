"""Mass-only rope comparisons with native target-ejection measurements."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from run_task import run_scene
from stacked_whip import build_stacked_scene, DEFAULT_SOURCE
from tasks.common import force_on_geom
from tasks.stacked_whip import StackHitMonitor

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


class EjectionAudit(StackHitMonitor):
    def __init__(self,*args):
        super().__init__(*args)
        self.output = Path(args[-1])
        block = self.blocks[self.target-1]
        self.target_geom = self.model.geom(block['geom']).id
        self.target_body = self.model.body(block['body']).id
        self.target_dof = self.model.jnt_dofadr[self.model.joint(block['joint']).id]
        self.origin = np.array(block['initial_center_m'])
        self.other_blocks = set(self.lookup)-{self.target_geom}
        self.maximum_distance = 0.
        self.maximum_speed = 0.
        self.maximum_clearance = -np.inf
        self.exit_start = None
        self.confirmed = None
        self.exit_event = None
        self.snapshots = []
        self.impact_force = np.zeros(6)
        self.windows = {str(t):dict(normal_impulse_ns=0.,net_impulse_world_ns=np.zeros(3)) for t in (.05,.1,.2)}

    def update(self,data,pre_qpos,pre_qvel,target,step):
        super().update(data,pre_qpos,pre_qvel,target,step)
        time = float(data.time)-self.model.opt.timestep
        if time < self.start:
            return
        position = data.geom_xpos[self.target_geom]
        velocity = data.qvel[self.target_dof:self.target_dof+3]
        speed = float(np.linalg.norm(velocity[:2]))
        distance = float(np.linalg.norm(position[:2]-self.origin[:2]))
        self.maximum_speed = max(self.maximum_speed,speed)
        self.maximum_distance = max(self.maximum_distance,distance)
        extent = abs(data.geom_xmat[self.target_geom].reshape(3,3))@self.model.geom_size[self.target_geom]
        clearance = float(np.max(abs(position[:2]-self.origin[:2])-extent[:2]-self.settings['block_size_m']/2))
        self.maximum_clearance = max(self.maximum_clearance,clearance)
        supported = False
        first = self.records[self.target]['first_contact']
        for index,contact in enumerate(data.contact):
            a,b = int(contact.geom1),int(contact.geom2)
            if self.target_geom not in (a,b):
                continue
            other = b if a == self.target_geom else a
            if other in self.other_blocks and contact.dist <= .0005:
                supported = True
            if other in self.rope and first is not None:
                mujoco.mj_contactForce(self.model,data,index,self.impact_force)
                world_force = force_on_geom(contact,self.impact_force,self.target_geom)
                for span,row in self.windows.items():
                    if time < first['time_s']+float(span):
                        row['normal_impulse_ns'] += max(0.,float(self.impact_force[0]))*self.model.opt.timestep
                        row['net_impulse_world_ns'] += world_force*self.model.opt.timestep
        hit = self.records[self.target]['in_place_impulse_ns'] >= self.settings['minimum_hit_impulse_ns']
        separated = clearance > .005 and not supported
        if self.confirmed is None:
            if not separated:
                self.exit_start = None
            elif self.exit_start is None and hit and position[2] >= self.origin[2]-.025 and speed >= .3:
                self.exit_start = time
                self.exit_event = dict(time_s=time,position_m=position.tolist(),horizontal_speed_m_s=speed,
                    horizontal_clearance_m=clearance,first_contact_s=first['time_s'])
                self.snapshots = [(time,pre_qpos.copy(),pre_qvel.copy())]
            elif self.exit_start is not None and time-self.exit_start >= .05:
                self.confirmed = time
                self.snapshots.append((time,pre_qpos.copy(),pre_qvel.copy()))

    def finish(self,data,report):
        super().finish(data,report)
        ejected = bool(self.confirmed is not None and report['stacked_target_hit_success'])
        report['stacked_target_ejected_success'] = ejected
        report['ejection_audit'] = dict(target_index=self.target,ejected=ejected,
            first_separation=self.exit_event,confirmed_time_s=self.confirmed,
            maximum_horizontal_displacement_m=self.maximum_distance,
            maximum_horizontal_speed_m_s=self.maximum_speed,maximum_horizontal_clearance_m=self.maximum_clearance,
            first_impact_windows_s={span:{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in row.items()}
                for span,row in self.windows.items()},
            criterion='Target contacted in original stack region, then clears original column by 5 mm with no other-block contact. '
                'At separation its center remains within 25 mm below original layer and horizontal speed is at least 0.3 m/s. '
                'Separation persists for at least 50 ms; remaining stack stability is not required.')
        report['task_variant'] = 'stacked_whip_target_ejection'
        report['success_criterion'] = 'selected_block_horizontal_ejection_near_original_layer'
        report['task_success'] = ejected
        if report['numerically_valid'] and report['completed']:
            report['outcome'] = 'target_block_ejected' if ejected else 'target_hit_not_ejected' if report['stacked_target_hit_success'] else report['outcome']
        np.savez_compressed(self.output.with_name('ejection_states.npz'),
            times_s=np.array([s[0] for s in self.snapshots]),qpos=np.array([s[1] for s in self.snapshots]),
            qvel=np.array([s[2] for s in self.snapshots]))


def run(factor, folder_name=None):
    folder = OUT/(folder_name or f'mass_{int(round(factor*100)):03d}')
    folder.mkdir(exist_ok=False)
    scene,manifest = build_stacked_scene(DEFAULT_SOURCE,folder/'candidate.json',3,6.,factor)
    model = mujoco.MjModel.from_xml_path(str(scene))
    rope_bodies = [i for i in range(model.nbody) if (model.body(i).name or '').startswith('rope_')]
    mass = float(model.body_mass[rope_bodies].sum())
    np.testing.assert_allclose(mass,.031265*factor,rtol=1e-12)
    print('Preflight',factor,mass,flush=True)
    report = run_scene(scene,folder/'run.json',headless=True,record_frames=True,
                       seed=20261109,observer_factory=EjectionAudit)
    result = dict(directory=str(folder),mass_factor=factor,rope_mass_kg=mass,
        valid=report['numerically_valid'],completed=report['completed'],hit=report['stacked_target_hit_success'],
        ejected=report['stacked_target_ejected_success'],outcome=report['outcome'],
        ejection=report['ejection_audit'],contacts=report['stack_hit_audit'],
        peak_arm_error_deg=report['metrics']['peak_arm_error_deg'])
    (folder/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Finished',factor,result['valid'],result['hit'],result['ejected'],
        result['ejection']['maximum_horizontal_displacement_m'],flush=True)
    return result


def main():
    protected = [ROOT/'build/stacked_middle_01/selected/run.scene.xml',
        ROOT/'build/stacked_middle_01/selected/run.scene.json',ROOT/'build/stacked_middle_01/selected/run.npz',
        DEFAULT_SOURCE,DEFAULT_SOURCE.with_suffix('.json'),ROOT/'AGENTS.md']
    hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    (OUT/'config.json').write_text(json.dumps(dict(mass_factors=[1.5,2.,3.],protected_sha256=hashes),indent=2)+'\n')
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(run,factor) for factor in (1.5,2.,3.)]):
            rows.append(future.result())
            (OUT/'summary.json').write_text(json.dumps(dict(status='running',results=rows),indent=2)+'\n')
    checks = {p:hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()}
    assert all(checks.values())
    (OUT/'summary.json').write_text(json.dumps(dict(status='complete',results=rows,source_preserved=checks),indent=2)+'\n')

if __name__ == '__main__':
    main()
