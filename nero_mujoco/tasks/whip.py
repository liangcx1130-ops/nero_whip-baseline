"""Whipping references and rope-caused departure from the target pedestal."""
from __future__ import annotations
import math
import numpy as np
from tasks.common import force_on_geom, sample_path, smoothstep


class PedestalMonitor:
    """Track loss of top support using the rotated cube's actual geometry."""
    def __init__(self, model, data, config, metrics):
        try:
            self.pedestal = model.geom('target_pedestal').id
            self.cube = model.geom('cube_geom').id
        except KeyError as exc:
            raise ValueError('Knock-off evaluation requires target_pedestal and cube_geom') from exc
        if not np.allclose(data.geom_xmat[self.pedestal].reshape(3, 3), np.eye(3)):
            raise ValueError('Knock-off evaluation currently requires an axis-aligned pedestal')
        self.center = data.geom_xpos[self.pedestal].copy()
        self.half = model.geom_size[self.pedestal].copy()
        self.cube_half = model.geom_size[self.cube].copy()
        self.top = float(self.center[2] + self.half[2])
        self.hold = config['whip'].get('off_pedestal_hold_s', .2)
        if not math.isfinite(self.hold) or self.hold <= 0:
            raise ValueError('Off-pedestal hold time must be positive and finite')
        self.since = None
        initial_support = self.has_top_support(data)
        metrics.update(cube_initially_on_pedestal=initial_support,
                       cube_has_pedestal_top_support=initial_support, cube_off_pedestal=False,
                       cube_off_pedestal_duration_s=0., cube_max_off_pedestal_duration_s=0.,
                       cube_first_off_pedestal_s=None, cube_pedestal_horizontal_clearance_m=0.,
                       cube_max_departure_progress=0., cube_max_post_contact_horizontal_displacement_m=0.,
                       pedestal_top_height_m=self.top, pedestal_half_size_xy_m=self.half[:2].tolist())

    def has_top_support(self, data):
        for contact in data.contact:
            if {contact.geom1, contact.geom2} != {self.cube, self.pedestal}:
                continue
            normal = force_on_geom(contact, [1, 0, 0, 0, 0, 0], self.cube)
            if contact.dist <= .001 and contact.pos[2] >= self.top - .003 and normal[2] > .5:
                return True
        # At an exact initial face touch, NativeCCD can omit the zero-depth
        # contact. Recognize only the unrotated, fully supported initial
        # placement within floating-point tolerance; ongoing support still
        # requires an actual contact. This does not change the physical model.
        if data.time == 0. and np.allclose(data.geom_xmat[self.cube].reshape(3, 3), np.eye(3), atol=1e-12, rtol=0):
            position = data.geom_xpos[self.cube]
            return bool(abs(position[2] - self.cube_half[2] - self.top) <= 1e-9
                        and np.all(abs(position[:2] - self.center[:2]) + self.cube_half[:2] <= self.half[:2] + 1e-9))
        return False

    def update(self, data, metrics):
        position = data.geom_xpos[self.cube]
        extent = abs(data.geom_xmat[self.cube].reshape(3, 3)) @ self.cube_half
        clearance = float(np.max(abs(position[:2] - self.center[:2]) - self.half[:2] - extent[:2]))
        supported = self.has_top_support(data)
        contact_position = metrics.get('cube_position_at_first_action_contact_m')
        causal = contact_position is not None
        off = bool(causal and not supported and
                   (clearance > .002 or position[2] < self.top - .5 * self.cube_half[2]))
        if off:
            if self.since is None:
                self.since = float(data.time)
                if metrics['cube_first_off_pedestal_s'] is None:
                    metrics['cube_first_off_pedestal_s'] = self.since
            elapsed = float(data.time) - self.since
        else:
            self.since, elapsed = None, 0.
        metrics.update(cube_has_pedestal_top_support=bool(supported), cube_off_pedestal=off,
                       cube_off_pedestal_duration_s=elapsed, cube_pedestal_horizontal_clearance_m=clearance)
        metrics['cube_max_off_pedestal_duration_s'] = max(metrics['cube_max_off_pedestal_duration_s'], elapsed)
        if causal:
            displacement = float(np.linalg.norm(position[:2] - np.asarray(contact_position)[:2]))
            progress = float(np.max(abs(position[:2] - self.center[:2]) / self.half[:2]))
            metrics['cube_max_post_contact_horizontal_displacement_m'] = max(
                metrics['cube_max_post_contact_horizontal_displacement_m'], displacement)
            metrics['cube_max_departure_progress'] = max(metrics['cube_max_departure_progress'], progress)


def search_score(metrics, success):
    if metrics.get('robot_cube_contacts', 0):
        return 1000.
    movement = metrics.get('cube_max_post_contact_horizontal_displacement_m',
                           metrics.get('cube_post_contact_horizontal_displacement_m', 0.))
    if 'cube_max_departure_progress' not in metrics:
        return (-10. if success else metrics['minimum_rope_cube_center_distance_m']) - movement
    return ((-10. if success else 0.) - min(metrics['cube_max_departure_progress'], 2.)
            - 5 * movement - .1 * min(metrics['post_action_rope_cube_impulse_ns'], 2.)
            + .001 * (metrics['minimum_rope_cube_center_distance_m'] or 0.))


def target_at(time, initial, arm_indices, config, waypoints=None):
    p = config['whip']
    time *= p.get('speed_factor', 1.)
    if p.get('motion_source') == 'demonstration':
        from demonstrations import sample_reference
        return sample_reference(waypoints['demonstration'], p['demonstration_times_s'], time,
                                p.get('demonstration_interpolation', 'quintic_stop_at_keyframes'),
                                waypoints.get('demonstration_slopes'))
    start, duration = p['strike_start_s'], p['strike_duration_s']
    if time < start:
        if 'launch_start_s' in p and time >= p['launch_start_s']:
            return sample_path(waypoints['launch'], smoothstep((time - p['launch_start_s']) / p['launch_duration_s']))
        return sample_path(waypoints['prepare'], smoothstep((time - p['prepare_start_s']) / p['prepare_duration_s']))
    if time < start + duration + 1:
        return sample_path(waypoints['strike'], smoothstep((time - start) / duration))
    return sample_path(waypoints['recover'], smoothstep((time - start - duration - 1) / 2))


def outcome(metrics, config):
    p = config['whip']
    displacement_goal = p.get('success_criterion', 'knock_off_pedestal') == 'final_horizontal_displacement_after_first_action_rope_contact'
    threshold = p.get('minimum_displacement_m', .005)
    if displacement_goal and (not math.isfinite(threshold) or threshold <= 0):
        raise ValueError('Whip displacement threshold must be positive and finite')
    if metrics['robot_cube_contacts']:
        return False, 'robot_hit_cube'
    if p.get('success_criterion') == 'first_forward_distal_hit':
        if metrics.get('pre_action_rope_cube_impulse_ns', 0.) >= p['minimum_impulse_ns']:
            return False, 'preparatory_rope_hit'
        success = metrics.get('first_forward_hit', False)
        return bool(success), 'first_forward_distal_hit' if success else 'no_first_forward_distal_hit'
    if metrics['post_action_rope_cube_impulse_ns'] < config['whip']['minimum_impulse_ns']:
        return False, 'no_rope_contact'
    if not displacement_goal:
        if metrics.get('pre_action_rope_cube_impulse_ns', 0.) >= p['minimum_impulse_ns']:
            return False, 'preparatory_rope_hit'
        success = (metrics.get('cube_initially_on_pedestal', False)
                   and metrics.get('cube_on_pedestal_at_action_start', True)
                   and metrics.get('cube_off_pedestal', False)
                   and metrics.get('cube_off_pedestal_duration_s', 0.) >= p.get('off_pedestal_hold_s', .2))
        return bool(success), 'knocked_off_pedestal' if success else 'cube_still_on_pedestal'
    displacement = metrics.get('cube_post_contact_horizontal_displacement_m', 0.)
    success = math.isfinite(displacement) and displacement >= threshold
    return bool(success), 'displaced' if success else 'insufficient_displacement'
