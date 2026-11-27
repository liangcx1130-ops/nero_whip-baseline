"""Open-U two-hand throw/pull baseline; the cube is never attached to the rope."""
from tasks.common import sample_path, smoothstep


def target_at(time, initial, arm_indices, config, waypoints):
    p = config['retrieve']
    if time < p['throw_start_s']:
        weight = smoothstep((time - p['prepare_start_s']) / p['prepare_duration_s'])
        return sample_path(waypoints['prepare'], weight)
    if time < p['pull_start_s']:
        if 'lower_start_s' in p and time >= p['lower_start_s']:
            weight = smoothstep((time - p['lower_start_s']) / p['lower_duration_s'])
            return sample_path(waypoints['lower'], weight)
        if 'capture_start_s' in p and time >= p['capture_start_s']:
            weight = smoothstep((time - p['capture_start_s']) / p['capture_duration_s'])
            return sample_path(waypoints['capture'], weight)
        weight = smoothstep((time - p['throw_start_s']) / p['throw_duration_s'])
        return sample_path(waypoints['throw'], weight)
    weight = smoothstep((time - p['pull_start_s']) / p['pull_duration_s'])
    return sample_path(waypoints['pull'], weight)


def outcome(metrics, config):
    if metrics['robot_cube_contacts']:
        return False, 'robot_hit_cube'
    if not metrics['initial_outside_reach_bound']:
        return False, 'invalid_initial_target'
    if not metrics['initial_rope_before_target']:
        return False, 'precast_initial_rope'
    if metrics['post_action_contact_time_s'] < config['retrieve']['minimum_contact_time_s']:
        return False, 'not_captured'
    if metrics['pulling_impulse_ns'] < config['retrieve'].get('minimum_pull_impulse_ns', .001):
        return False, 'no_verified_pull'
    if not metrics['final_grasp_ik_feasible']:
        return False, 'not_retrieved'
    return True, 'retrieved'
