"""Passive measurements and strict safety gates for frozen-motion target search."""
from __future__ import annotations

import math
import mujoco
import numpy as np

from environment_diagnostics import EnvironmentRecorder


class TargetSearchRecorder(EnvironmentRecorder):
    def __init__(self, model, data, manifest, controller, physics, output):
        super().__init__(model, data, manifest, controller, physics, output)
        self.window = manifest['scene']['whip']['first_forward_window_s']
        first = math.floor(len(self.geoms) * (1-manifest['scene']['whip']['distal_fraction']))
        self.distal = self.geoms[first:]
        self.segment_indices = np.arange(first, len(self.geoms))
        self.measurement_data = mujoco.MjData(model)
        self.jacobian = np.zeros((3, model.nv))
        self.distal_samples = []
        self.maximum_violation = 0.
        self.worst_limit = None
        self.first_limit = None
        self.limited = np.array([j for j in range(model.njnt)
            if model.jnt_limited[j] and model.joint(j).name.startswith(('left_', 'right_'))])
        self.abnormal_nonrope = []

    def update(self, data, pre_qpos, pre_qvel, target, step):
        super().update(data, pre_qpos, pre_qvel, target, step)
        model = self.model
        t = float(data.time)-model.opt.timestep
        # Observe integrated state at every native step, including both arms/grippers.
        q = data.qpos[model.jnt_qposadr[self.limited]]
        violation = np.maximum(model.jnt_range[self.limited, 0]-q,
                               q-model.jnt_range[self.limited, 1])
        i = int(np.argmax(violation))
        if violation[i] > 1e-9 and t <= self.window[1]:
            event = dict(time_s=float(data.time), joint=model.joint(int(self.limited[i])).name,
                         actual_rad=float(q[i]), range_rad=model.jnt_range[self.limited[i]].tolist(),
                         violation_rad=float(violation[i]))
            if self.first_limit is None:
                self.first_limit = event
            if violation[i] > self.maximum_violation:
                self.maximum_violation = float(violation[i]); self.worst_limit = event
        # Positive force robot/environment contact, including shallow contacts which
        # existing penetration checks intentionally do not classify as invalid.
        if t <= self.window[1]:
            for index, c in enumerate(data.contact):
                a, b = int(c.geom1), int(c.geom2)
                if a in self.segment or b in self.segment:
                    continue
                names = [model.body(int(model.geom_bodyid[g])).name for g in (a, b)]
                robot = [n.startswith(('left_', 'right_')) or n == 'base_link' for n in names]
                if not any(robot):
                    continue
                force = np.empty(6); mujoco.mj_contactForce(model, data, index, force)
                if force[0] >= self.force_threshold and len(self.abnormal_nonrope) < 100:
                    self.abnormal_nonrope.append(dict(time_s=t, bodies=names,
                        geom_ids=[a,b], normal_force_n=float(force[0])))
        if step % self.sample_every or not self.window[0] <= t <= self.window[1]:
            return
        d = self.measurement_data
        d.qpos[:] = pre_qpos
        mujoco.mj_forward(model, d)
        positions, velocities = [], []
        for g in self.distal:
            axis = d.geom_xmat[g].reshape(3,3)[:,2]
            points = d.geom_xpos[g] + np.array([[-1.], [0.], [1.]])*model.geom_size[g,1]*axis
            speeds = []
            for point in points:
                mujoco.mj_jac(model, d, self.jacobian, None, point, int(model.geom_bodyid[g]))
                speeds.append((self.jacobian @ pre_qvel).copy())
            positions.append(points); velocities.append(speeds)
        self.distal_samples.append((t, np.array(positions), np.array(velocities)))

    def finish(self, data, report):
        super().finish(data, report)
        samples = self.distal_samples
        np.savez_compressed(self.output.with_suffix('.distal.npz'),
            time_s=np.array([s[0] for s in samples]),
            positions_m=np.array([s[1] for s in samples]),
            velocities_m_s=np.array([s[2] for s in samples]),
            segment_indices=self.segment_indices,
            point_labels=np.array(['axis_start','center','axis_end']))
        # Flat tabletop support during preparation is inherited from C and allowed.
        # Every other effective rope/environment episode is retained and vetoed.
        forbidden = [e for e in self.events if e['start_s'] <= self.window[1]
            and e['category'] != 'large_table_top_or_side']
        # Table side/underside contacts during the cast are also forbidden.
        forbidden += [e for e in self.events if e['start_s'] <= self.window[1]
            and e['last_time_s'] >= self.window[0] and e['category'] == 'large_table_top_or_side']
        report['target_search_safety'] = dict(
            maximum_joint_limit_violation_rad=self.maximum_violation,
            first_joint_limit_violation=self.first_limit, worst_joint_limit=self.worst_limit,
            forbidden_contact_episodes=forbidden, abnormal_nonrope_contacts=self.abnormal_nonrope,
            critical_window_s=[0.,self.window[1]], native_step_s=self.model.opt.timestep,
            strict_safe=bool(not self.maximum_violation and not forbidden and not self.abnormal_nonrope),
            rule='No limit excursions >1e-9; no effective rope/arm, edge, pedestal, support, ground or unknown contacts; preparation flat-table support allowed; no robot/environment force contact. Fn >=1mN.')
