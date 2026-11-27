"""Read-only, phase-gated distal strike measurements; never applies forces."""
from __future__ import annotations

import math
import mujoco
import numpy as np


class ForwardStrikeMonitor:
    def __init__(self, model, geoms, settings, metrics):
        self.model, self.geoms, self.metrics = model, list(geoms), metrics
        self.window = settings.get('first_forward_window_s')
        direction = np.asarray(settings.get('strike_direction_world', [1., 0., 0.]), dtype=float)
        if direction.shape != (3,) or not np.all(np.isfinite(direction)) or np.linalg.norm(direction) == 0:
            raise ValueError('Strike direction must be a finite nonzero 3-vector')
        self.direction = direction / np.linalg.norm(direction)
        self.fraction = settings.get('distal_fraction', .25)
        if not 0 < self.fraction <= 1:
            raise ValueError('distal_fraction must be in (0, 1]')
        self.first_distal = math.floor(len(geoms) * (1 - self.fraction))
        if self.window is not None and (len(self.window) != 2 or not np.all(np.isfinite(self.window)) or not 0 <= self.window[0] < self.window[1]):
            raise ValueError('Need a finite increasing first-forward window')
        metrics.update(first_forward_evaluated=self.window is not None,
                       first_forward_window_s=self.window, strike_direction_world=self.direction.tolist(),
                       distal_first_segment=self.first_distal, first_forward_hit=False,
                       first_forward_contact=None, first_forward_any_segment_contact=None,
                       first_phase_contact=None,
                       first_force_contact=None, contact_events=[], first_forward_normal_impulse_ns=0.,
                       first_forward_distal_normal_impulse_ns=0., only_return_contact=False,
                       cube_peak_horizontal_speed_m_s=0.)
        self.seen_return = False
        self.last_event_times = np.full(len(geoms), -np.inf)
        self.segment_events = {}
        self.maximum_progress = np.full(len(geoms), -np.inf)
        self.return_latched = np.zeros(len(geoms), dtype=bool)
        self.cube = model.geom('cube_geom').id
        self.cube_body = model.geom_bodyid[self.cube]
        self.jac = np.zeros((3, model.nv))

    def update(self, data, pre_step_qvel, action_start=0.):
        """Call after mj_step; contacts and Jacobians describe its pre-integration pose.

        Impact approach velocity uses saved pre-solve qvel, never rebound qvel.
        Normal impulses integrate solver forces over dt. Window is absolute seconds.
        """
        dt = self.model.opt.timestep
        time = max(0., float(data.time) - dt)
        m = self.metrics
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.cube_body, velocity, 0)
        m['cube_peak_horizontal_speed_m_s'] = max(m['cube_peak_horizontal_speed_m_s'], float(np.linalg.norm(velocity[3:5])))
        if self.window is not None and self.window[0] <= time <= self.window[1]:
            cube_progress = float(data.geom_xpos[self.cube] @ self.direction)
            extent = float(self.model.geom_size[self.cube] @ abs(self.direction))
            self.update_progress(data.geom_xpos[self.geoms] @ self.direction,
                                 cube_progress - extent - .2)
        for i, contact in enumerate(data.contact):
            if self.cube not in (contact.geom1, contact.geom2) or time < action_start:
                continue
            other = contact.geom2 if contact.geom1 == self.cube else contact.geom1
            if other not in self.geoms:
                continue
            force = np.zeros(6)
            mujoco.mj_contactForce(self.model, data, i, force)
            if force[0] <= 0:
                continue
            segment = self.geoms.index(other)
            mujoco.mj_jac(self.model, data, self.jac, None, contact.pos, self.model.geom_bodyid[other])
            approach = self.jac @ pre_step_qvel
            self.observe(time, segment, contact.pos, approach, float(force[0]) * dt)

    def update_progress(self, progress, approach_plane):
        """Latch each segment's first return after entering the target approach corridor."""
        progress = np.asarray(progress)
        entered = progress >= approach_plane
        self.maximum_progress[entered] = np.maximum(self.maximum_progress[entered], progress[entered])
        self.return_latched |= progress < self.maximum_progress - .005

    def observe(self, time, segment, position, approach, normal_impulse):
        """Accumulate one solver contact sample (also usable for recorded events)."""
        if normal_impulse <= 0:
            return
        m = self.metrics
        projected = float(np.asarray(approach) @ self.direction)
        event = dict(time_s=float(time), segment_index=int(segment), geom=f'rope_geom_{segment}',
                     position_world_m=np.asarray(position).tolist(), height_world_m=float(position[2]),
                     pre_contact_velocity_world_m_s=np.asarray(approach).tolist(),
                     pre_contact_direction_speed_m_s=projected, distal=segment >= self.first_distal)
        in_window = self.window is not None and self.window[0] <= time <= self.window[1]
        if time - self.last_event_times[segment] > .002:
            eligible = bool(in_window and projected > .01 and not self.return_latched[segment])
            episode = dict(event, normal_impulse_ns=0., last_time_s=float(time),
                           eligible_first_forward=eligible)
            m['contact_events'].append(episode)
            self.segment_events[segment] = episode
        episode = self.segment_events[segment]
        episode['normal_impulse_ns'] += normal_impulse
        episode['last_time_s'] = float(time)
        self.last_event_times[segment] = time
        if m['first_force_contact'] is None:
            m['first_force_contact'] = event
        if self.window is None:
            return
        if time > self.window[1] or (in_window and (projected <= .01 or self.return_latched[segment])):
            self.seen_return = True
        if in_window and projected <= .01:
            self.return_latched[segment] = True
        if in_window and m['first_phase_contact'] is None:
            m['first_phase_contact'] = event
        # Classify at impact onset. Count its full normal impulse even if the
        # impact itself reverses the material-point velocity. Later episodes
        # cannot turn a return impact into a forward impact via rebound.
        if in_window and episode['eligible_first_forward']:
            m['first_forward_normal_impulse_ns'] += normal_impulse
            onset = {k: episode[k] for k in event}
            if m['first_forward_any_segment_contact'] is None:
                m['first_forward_any_segment_contact'] = onset
            if episode['distal']:
                m['first_forward_distal_normal_impulse_ns'] += normal_impulse
                if m['first_forward_contact'] is None:
                    m['first_forward_contact'] = onset
        m['only_return_contact'] = bool(self.seen_return and m['first_forward_any_segment_contact'] is None)

    def finalize(self, minimum_impulse=1e-4):
        m = self.metrics
        m['first_forward_hit'] = bool(m['first_forward_contact'] is not None and
                                      m['first_forward_distal_normal_impulse_ns'] >= minimum_impulse)
        return m['first_forward_hit']
