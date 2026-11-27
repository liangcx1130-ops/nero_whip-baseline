"""Force-based target-hit measurements for independently stacked wood blocks."""
from __future__ import annotations

import mujoco
import numpy as np


class StackHitMonitor:
    def __init__(self, model, data, manifest, controller, physics, output):
        self.model = model
        self.settings = manifest['stacked_whip']
        self.rope = set(map(int, physics.geoms))
        self.blocks = self.settings['blocks']
        self.lookup = {model.geom(b['geom']).id: b for b in self.blocks}
        self.target = self.settings['target_index']
        self.start = self.settings['action_start_s']
        self.force = np.zeros(6)
        self.jacobian = np.zeros((3, model.nv))
        self.records = {b['layer']: dict(first_contact=None, normal_impulse_ns=0.,
            in_place_impulse_ns=0., contact_time_s=0.) for b in self.blocks}
        self.robot_contacts = {}
        self.rope_robot_impulse_ns = 0.
        self.robot_table_impulse_ns = 0.
        self.table_edge = dict(normal_impulse_ns=0., first_time_s=None)
        self.pre_action_contacts = 0
        self.maximum_pre_action_drift_m = 0.
        self.table = model.geom('table').id

    def update(self, data, pre_qpos, pre_qvel, target, step):
        time = float(data.time)-self.model.opt.timestep
        if time < self.start:
            for geom, block in self.lookup.items():
                drift = float(np.linalg.norm(data.geom_xpos[geom]-block['initial_center_m']))
                self.maximum_pre_action_drift_m = max(self.maximum_pre_action_drift_m, drift)
        active = set()
        for index, contact in enumerate(data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            mujoco.mj_contactForce(self.model, data, index, self.force)
            normal = max(0., float(self.force[0]))
            if normal < .001:
                continue
            impulse = normal*self.model.opt.timestep
            if (a in self.rope) != (b in self.rope):
                other_rope_contact = b if a in self.rope else a
                body_name = self.model.body(int(self.model.geom_bodyid[other_rope_contact])).name or ''
                if body_name.startswith(('left_', 'right_')):
                    self.rope_robot_impulse_ns += impulse
            if self.table in (a, b):
                other_table_contact = b if a == self.table else a
                body_name = self.model.body(int(self.model.geom_bodyid[other_table_contact])).name or ''
                if body_name.startswith(('left_', 'right_')):
                    self.robot_table_impulse_ns += impulse
            if self.table in (a, b) and (a in self.rope or b in self.rope):
                distances = abs(abs(contact.pos[:2]-data.geom_xpos[self.table, :2])
                                -self.model.geom_size[self.table, :2])
                if float(np.min(distances)) < .012:
                    self.table_edge['normal_impulse_ns'] += impulse
                    if self.table_edge['first_time_s'] is None:
                        self.table_edge['first_time_s'] = time
            geom = a if a in self.lookup else b if b in self.lookup else None
            if geom is None:
                continue
            other = b if geom == a else a
            block = self.lookup[geom]
            layer = block['layer']
            if other not in self.rope:
                body = self.model.body(int(self.model.geom_bodyid[other])).name or ''
                if body.startswith(('left_', 'right_')):
                    self.robot_contacts[layer] = self.robot_contacts.get(layer, 0.)+impulse
                continue
            if time < self.start:
                self.pre_action_contacts += 1
                continue
            record = self.records[layer]
            active.add(layer)
            record['normal_impulse_ns'] += impulse
            delta = data.geom_xpos[geom]-block['initial_center_m']
            in_place = bool(np.linalg.norm(delta[:2]) <= self.settings['target_position_tolerance_m']
                            and abs(delta[2]) <= self.settings['target_position_tolerance_m'])
            if in_place:
                record['in_place_impulse_ns'] += impulse
            if record['first_contact'] is None:
                mujoco.mj_jac(self.model, data, self.jacobian, None, contact.pos,
                              int(self.model.geom_bodyid[other]))
                record['first_contact'] = dict(time_s=time, point_m=contact.pos.tolist(),
                    block_center_m=data.geom_xpos[geom].tolist(), in_original_stack_region=in_place,
                    rope_geom=self.model.geom(other).name,
                    pre_solve_rope_velocity_m_s=(self.jacobian@pre_qvel).tolist())
        for layer in active:
            self.records[layer]['contact_time_s'] += self.model.opt.timestep

    def finish(self, data, report):
        target_record = self.records[self.target]
        physical_hit = target_record['in_place_impulse_ns'] >= self.settings['minimum_hit_impulse_ns']
        success = bool(physical_hit and report['numerically_valid'] and report['completed']
                       and not self.robot_contacts and not self.pre_action_contacts)
        report['legacy_single_cube_evaluation'] = dict(task_success=report['task_success'],
            outcome=report['outcome'], knock_off_success=report.get('knock_off_success', False))
        final = []
        for geom, block in self.lookup.items():
            final.append(dict(layer=block['layer'], center_m=data.geom_xpos[geom].tolist(),
                tilt_deg=float(np.rad2deg(np.arccos(np.clip(
                    data.geom_xmat[geom].reshape(3, 3)[2, 2], -1., 1.))))))
        report['task_variant'] = 'stacked_whip_target_hit'
        report['success_criterion'] = 'rope_hit_selected_block_near_initial_stack_position'
        report['stacked_target_hit_success'] = success
        report['stack_hit_audit'] = dict(target_index=self.target, blocks=self.records,
            direct_robot_block_impulses_ns=self.robot_contacts,
            rope_robot_normal_impulse_ns=self.rope_robot_impulse_ns,
            robot_table_normal_impulse_ns=self.robot_table_impulse_ns,
            pre_action_rope_block_contact_steps=self.pre_action_contacts,
            maximum_pre_action_block_drift_m=self.maximum_pre_action_drift_m,
            table_edge_contact=self.table_edge, final_blocks=final,
            remaining_stack_stability_evaluated=False)
        report['task_success'] = success
        if report['numerically_valid'] and report['completed']:
            report['outcome'] = ('target_block_hit' if success else 'robot_hit_stack' if self.robot_contacts
                else 'preparatory_stack_contact' if self.pre_action_contacts else 'target_block_not_hit')
