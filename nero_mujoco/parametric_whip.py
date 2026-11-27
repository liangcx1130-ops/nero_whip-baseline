"""Independent six-parameter task-space whip references, with bounded local IK."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from build_scene import build_scene, read_scene_manifest
from control import ROOT, RobotController, load_robot_model
from demonstrations import reference_peak_speeds, reference_slopes, sample_reference, validate_path
from tasks.common import ik_position, smoothstep

PARAMETERS = ('A', 'dy', 'dz', 'T_forward', 'T_brake', 'phi_wrist')
DEFAULT_CONFIG = ROOT / 'configs/parametric_whip_v1.json'


class TrajectoryError(ValueError):
    def __init__(self, stage, reason):
        self.stage = stage
        super().__init__(f'{stage}: {reason}')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text())
    if config.get('schema_version') != 1 or config.get('arm') != 'right' or config.get('material') != 'nylon':
        raise ValueError('V1 supports a right-arm nylon whip only')
    for name in ('settle_s', 'prepare_s', 'backswing_s', 'observe_s', 'reference_step_s',
                 'joint_margin_rad', 'maximum_reference_acceleration_rad_s2',
                 'maximum_tracking_error_deg', 'measurement_step_s'):
        if not math.isfinite(config[name]) or config[name] <= 0:
            raise ValueError(f'Invalid positive configuration value: {name}')
    if not 0 < config['gripper_opening_m'] < .05 or not 0 < config['inverse_dynamics_cap_fraction'] <= 1:
        raise ValueError('Invalid gripper opening or inverse dynamics cap fraction')
    for name in PARAMETERS:
        bounds = np.asarray(config['bounds'][name], dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError(f'Invalid parameter bounds: {name}')
    if any(config['bounds'][name][0] <= 0 for name in ('A', 'T_forward', 'T_brake')):
        raise ValueError('Amplitude and motion times must have positive lower bounds')
    return config


def parameters(theta, config):
    if isinstance(theta, dict):
        if set(theta) != set(PARAMETERS):
            raise TrajectoryError('parameters', 'Expected exactly the six named parameters')
        theta = [theta[k] for k in PARAMETERS]
    try:
        values = np.asarray(theta, dtype=float)
    except (ValueError, TypeError) as exc:
        raise TrajectoryError('parameters', 'Expected six finite scalars') from exc
    if values.shape != (6,) or not np.isfinite(values).all():
        raise TrajectoryError('parameters', 'Expected six finite scalars')
    for name, value in zip(PARAMETERS, values):
        lower, upper = config['bounds'][name]
        if not lower <= value <= upper:
            raise TrajectoryError('parameters', f'{name}={value:g} outside [{lower}, {upper}]')
    return dict(zip(PARAMETERS, map(float, values)))


def phase_times(theta, config):
    ready = config['settle_s'] + config['prepare_s']
    forward = ready + config['backswing_s']
    brake = forward + theta['T_forward']
    hold = brake + theta['T_brake']
    return dict(settle_end=config['settle_s'], ready=ready, forward=forward,
                brake=brake, hold=hold, end=hold + config['observe_s'])


def cast_progress(time, forward, brake):
    """Integrated quintic velocity: zero acceleration at start, join and stop.

    Peak velocity is 2/(forward+brake); the forward/brake join never stops.
    """
    def integral(u):
        return 2.5*u**4 - 3*u**5 + u**6
    if time <= 0:
        return 0.
    if time < forward:
        return 2*forward/(forward+brake)*integral(time/forward)
    if time < forward+brake:
        u = (time-forward)/brake
        return forward/(forward+brake) + 2*brake/(forward+brake)*(u-integral(u))
    return 1.


def wrist_envelope(progress, phase):
    x = (progress - (.5+phase))/.25
    return (1-x*x)**3 if abs(x) < 1 else 0.


def wrist_arc(point, direction, neutral_axis, radius, progress, theta, config):
    """A tool-length arc gives wrist phase a REAL point-grasp boundary motion.

    Orientation-only null-space changes cannot excite a connect-constrained rope
    whose world grasp point is otherwise unchanged. The radius comes from the model.
    """
    angle = config['wrist_amplitude_rad']*wrist_envelope(progress, theta['phi_wrist'])
    if angle == 0.:
        return np.asarray(point).copy()
    axis = np.cross(neutral_axis, direction)
    if np.linalg.norm(axis) < 1e-8:
        axis = np.cross(neutral_axis, np.eye(3)[np.argmin(abs(neutral_axis))])
    axis /= np.linalg.norm(axis)
    rotated = (neutral_axis*np.cos(angle)+np.cross(axis, neutral_axis)*np.sin(angle)
               +axis*(axis@neutral_axis)*(1-np.cos(angle)))
    return point+radius*(rotated-neutral_axis)


def task_point(time, origin, direction, theta, config):
    phases = phase_times(theta, config)
    ready = np.asarray(origin) + [0., 0., config['prepare_lift_m']]
    rear = ready - theta['A']*direction + [0., theta['dy'], config['backswing_lift_m']]
    end = ready + theta['A']*direction + [0., theta['dy'], -config['end_drop_m']+theta['dz']]
    if time <= phases['settle_end']:
        return np.asarray(origin).copy()
    if time < phases['ready']:
        u = smoothstep((time-phases['settle_end'])/config['prepare_s'])
        return np.asarray(origin)*(1-u)+ready*u
    if time < phases['forward']:
        u = smoothstep((time-phases['ready'])/config['backswing_s'])
        return ready*(1-u)+rear*u
    u = cast_progress(time-phases['forward'], theta['T_forward'], theta['T_brake'])
    return rear*(1-u)+end*u


def create_initial_scene(config, output):
    """Create one fixed robot/hanging-rope initial state; no historical scenes read."""
    scene_config = json.loads((ROOT/'configs/scene.json').read_text())
    model = load_robot_model(ROOT/'build/dual_nero_mujoco.urdf')
    data = mujoco.MjData(model)
    for arm, angles in [('left', config['parked_left_rad']), ('right', config['right_ik_seed_rad'])]:
        joints = [model.joint(f'{arm}_joint{i}').id for i in range(1, 8)]
        data.qpos[model.jnt_qposadr[joints]] = angles
    try:
        right = ik_position(model, data, 'right', config['initial_tcp_world_m'], tolerance=1e-7)
    except ValueError as exc:
        raise TrajectoryError('initial_IK', str(exc)) from exc
    scene_config['initial_joint_angles_rad'] = dict(left=config['parked_left_rad'], right=right.tolist())
    scene_config['whip'].update(holding_arm='right', initial_shape='hanging',
        initial_joint_angles_rad=copy.deepcopy(scene_config['initial_joint_angles_rad']))
    # Supplying a newly generated constant joint reference bypasses the OLD scripted paths.
    try:
        scene = build_scene('whip', 'nylon', output=Path(output)/'initial.scene.xml',
            scene_config=scene_config, joint_trajectory=dict(times_s=[0., .1],
                positions_rad=[right.tolist(), right.tolist()], interpolation='pchip'))
    except ValueError as exc:
        raise TrajectoryError('initial_collision', str(exc)) from exc
    manifest = read_scene_manifest(scene)
    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    q = model.key_qpos[model.key('initial').id].copy()
    for arm in ('left', 'right'):
        for i in (1, 2):
            j = model.joint(f'{arm}_gripper_joint{i}').id
            sign = 1. if model.jnt_range[j, 1] > 0 else -1.
            q[model.jnt_qposadr[j]] = sign*config['gripper_opening_m']
    controller = RobotController(model)
    for j in controller.joints:
        value = q[model.jnt_qposadr[j]]
        if not model.jnt_range[j, 0] <= value <= model.jnt_range[j, 1]:
            raise TrajectoryError('initial_limits', f'{model.joint(int(j)).name} outside model limits')
    tree = ET.parse(scene)
    tree.getroot().find("keyframe/key[@name='initial']").set('qpos', ' '.join(map(str, q)))
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    manifest['xml_sha256'] = hashlib.sha256(scene.read_bytes()).hexdigest()
    initial_reference = q[controller.qids]
    manifest['waypoints'] = dict(demonstration=[initial_reference.tolist(), initial_reference.tolist()],
                                 demonstration_slopes=np.zeros((2, len(initial_reference))).tolist())
    manifest['initialization_policy'] = dict(origin='independent_initial_pose_IK',
        rope='zero-velocity vertical hanging at t=0, then full dynamics; never reset during motion',
        gripper_opening_m=config['gripper_opening_m'], inactive_arm='fixed interior parking pose')
    write_json(scene.with_suffix('.json'), manifest)
    return scene


def continuous_ik(model, data, point, preferred, axis_goal, config, guidance=1.):
    """Warm-started primary position IK with soft null-space posture/axis guidance."""
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qs, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    site = model.site('right_grasp').id
    lower = model.jnt_range[joints, 0]+config['joint_margin_rad']
    upper = model.jnt_range[joints, 1]-config['joint_margin_rad']
    ik_position(model, data, 'right', point, tolerance=1e-7)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(100):
        mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data)
        mujoco.mj_jacSite(model, data, jp, jr, site)
        j = jp[:, dofs]
        inverse = j.T @ np.linalg.solve(j@j.T+1e-7*np.eye(3), np.eye(3))
        null = np.eye(7)-inverse@j
        axis = data.site_xmat[site].reshape(3, 3)[:, 2]
        bias = .25*(preferred-data.qpos[qs])
        bias += guidance*config['wrist_axis_soft_weight']*jr[:, dofs].T@np.cross(axis, axis_goal)
        # A finite interior repulsion is guidance, while the margin remains a hard gate.
        bias += guidance*.0001*(1/np.maximum(data.qpos[qs]-lower, .02)**2-
                       1/np.maximum(upper-data.qpos[qs], .02)**2)
        delta = inverse@(point-data.site_xpos[site]) + null@bias
        if np.linalg.norm(delta) < 1e-5:
            break
        data.qpos[qs] = np.clip(data.qpos[qs]+np.clip(delta, -.025, .025), lower, upper)
    ik_position(model, data, 'right', point, tolerance=1e-7)
    q = data.qpos[qs].copy()
    if np.any(q < lower-1e-8) or np.any(q > upper+1e-8):
        raise ValueError('IK position solution violates the required interior joint margin')
    return q


def reference_acceleration(q, times):
    """Exact one-sided PCHIP acceleration envelope, including interior knots."""
    h = np.diff(times)[:, None]
    v = reference_slopes(q, times)
    a = 2*q[:-1]-2*q[1:]+h*(v[:-1]+v[1:])
    b = -3*q[:-1]+3*q[1:]-h*(2*v[:-1]+v[1:])
    return float(np.maximum(abs(2*b/h**2), abs((6*a+2*b)/h**2)).max())


def inverse_dynamics_budget(model, initial_qpos, qids, q, times, controller):
    """Robot-only inertial/gravity/damping estimate; contact loads require simulation."""
    slopes = reference_slopes(q, times)
    data = mujoco.MjData(model)
    data.qpos[:] = initial_qpos
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    dofs = model.jnt_dofadr[joints]
    aids = [controller.aids[controller.joints.index(j)] for j in joints]
    caps = np.max(abs(model.actuator_forcerange[aids]), axis=1)
    inverse = np.empty(model.nv)
    peak, fraction = 0., 0.
    # Check both one-sided accelerations at every PCHIP knot and every midpoint.
    for i, h in enumerate(np.diff(times)):
        a = 2*q[i]-2*q[i+1]+h*(slopes[i]+slopes[i+1])
        b = -3*q[i]+3*q[i+1]-h*(2*slopes[i]+slopes[i+1])
        for u in (0., .5, 1.):
            data.qpos[qids] = sample_reference(q, times, times[i]+u*h, 'pchip', slopes)
            data.qvel[:] = 0.; data.qacc[:] = 0.
            velocity = (3*a*u*u+2*b*u)/h+slopes[i]
            acceleration = (6*a*u+2*b)/h**2
            data.qvel[dofs] = velocity; data.qacc[dofs] = acceleration
            mujoco.mj_kinematics(model, data); mujoco.mj_comPos(model, data); mujoco.mj_comVel(model, data)
            mujoco.mj_rne(model, data, 1, inverse)
            torque = inverse[dofs]+model.dof_armature[dofs]*acceleration+model.dof_damping[dofs]*velocity
            peak = max(peak, float(abs(torque).max()))
            fraction = max(fraction, float((abs(torque)/caps).max()))
    return dict(peak_estimated_torque_nm=peak, maximum_cap_fraction=fraction,
                includes_contact_loads=False, note='A sampled preflight estimate, not a proof of loaded dynamic feasibility')


def generate(theta, output_dir, config=None):
    config = load_config() if config is None else copy.deepcopy(config)
    theta = parameters(theta, config)
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError('Use a new output directory; earlier runs are immutable')
    output.mkdir(parents=True)
    scene = create_initial_scene(config, output)
    manifest = read_scene_manifest(scene)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model); mujoco.mj_resetDataKeyframe(model, data, model.key('initial').id)
    mujoco.mj_forward(model, data)
    controller = RobotController(model)
    joints = [model.joint(f'right_joint{i}').id for i in range(1, 8)]
    qs = model.jnt_qposadr[joints]
    indices = [controller.joints.index(j) for j in joints]
    initial = data.qpos[controller.qids].copy()
    seed = data.qpos[qs].copy()
    if np.any(np.minimum(seed-model.jnt_range[joints, 0], model.jnt_range[joints, 1]-seed) < config['joint_margin_rad']):
        raise TrajectoryError('initial_limits', 'Initial arm pose lacks the configured joint margin')
    origin = data.site_xpos[model.site('right_grasp').id].copy()
    gripper_base = data.xpos[model.body('right_gripper_base').id].copy()
    tool_vector = origin-gripper_base
    tool_radius = float(np.linalg.norm(tool_vector))
    neutral_axis = tool_vector/tool_radius
    cube = data.geom_xpos[model.geom('cube_geom').id].copy()
    direction = cube-origin; direction[2] = 0.
    if np.linalg.norm(direction) < 1e-6:
        raise TrajectoryError('parameters', 'Target has no horizontal direction from the initial TCP')
    direction /= np.linalg.norm(direction)
    phases = phase_times(theta, config)
    times = np.unique(np.r_[np.arange(0., phases['end'], config['reference_step_s']), list(phases.values()), phases['end']])
    # Remove near-duplicate floating-point knots; keep all exact phase boundaries.
    times = np.array(sorted({round(float(t), 10) for t in times}))
    path, tcp, residuals = [], [], []
    minimum_clearance = math.inf
    for t in times:
        point = task_point(t, origin, direction, theta, config)
        preferred = seed.copy()
        u = (t-phases['forward'])/(theta['T_forward']+theta['T_brake'])
        point = wrist_arc(point, direction, neutral_axis, tool_radius, u, theta, config)
        preferred[5] += config['wrist_amplitude_rad']*wrist_envelope(u, theta['phi_wrist'])
        goal = cube-point; goal /= np.linalg.norm(goal)
        try:
            if t <= phases['settle_end']:
                data.qpos[qs] = seed
            else:
                previous = data.qpos[qs].copy()
                guidance = smoothstep((t-phases['settle_end'])/(config['prepare_s']+config['backswing_s']))
                continuous_ik(model, data, point, preferred, goal, config, guidance)
                if np.max(abs(data.qpos[qs]-previous)) > config['maximum_reference_joint_step_rad']:
                    raise ValueError('IK branch discontinuity / excessive joint step')
        except ValueError as exc:
            raise TrajectoryError('continuous_IK', f't={t:.4f}: {exc}') from exc
        mujoco.mj_forward(model, data)
        actual = data.site_xpos[model.site('right_grasp').id].copy()
        residuals.append(float(np.linalg.norm(actual-point)))
        clearance = np.linalg.norm(np.maximum(abs(actual-cube)-model.geom_size[model.geom('cube_geom').id], 0.))
        minimum_clearance = min(minimum_clearance, float(clearance))
        path.append(data.qpos[qs].copy()); tcp.append(point)
    q = np.array(path)
    if max(residuals) > config['maximum_tcp_ik_error_m']:
        raise TrajectoryError('continuous_IK', f'TCP residual {max(residuals):g}m')
    if minimum_clearance < config['minimum_tcp_cube_clearance_m']:
        raise TrajectoryError('TCP_clearance', f'TCP too close to block: {minimum_clearance:g}m')
    try:
        validate_path(model, data, qs, q, times, manifest['scene']['maximum_arm_speed_rad_s'], 'right', 'pchip')
    except ValueError as exc:
        raise TrajectoryError('path_preflight', str(exc)) from exc
    acceleration = reference_acceleration(q, times)
    if acceleration > config['maximum_reference_acceleration_rad_s2']:
        raise TrajectoryError('reference_acceleration', f'{acceleration:.3f} rad/s² exceeds conservative V1 budget')
    budget = inverse_dynamics_budget(model, model.key_qpos[model.key('initial').id], qs, q, times, controller)
    if budget['maximum_cap_fraction'] > config['inverse_dynamics_cap_fraction']:
        raise TrajectoryError('inverse_dynamics', f"Estimated cap fraction {budget['maximum_cap_fraction']:.3f} exceeds budget")
    full = np.tile(initial, (len(times), 1)); full[:, indices] = q
    manifest['waypoints'] = dict(demonstration=full.tolist(), demonstration_slopes=reference_slopes(full, times).tolist())
    manifest['scene']['duration_s'] = phases['end']
    manifest['scene']['whip'].update(motion_source='demonstration', demonstration_times_s=times.tolist(),
        demonstration_interpolation='pchip', strike_start_s=phases['forward'],
        strike_duration_s=phases['hold']-phases['forward'], speed_factor=1.,
        first_forward_window_s=[phases['forward'], phases['hold']+config['first_cast_tail_s']],
        strike_direction_world=direction.tolist(), distal_fraction=.25)
    manifest['parametric_whip'] = dict(version=1, theta=theta, config=config, phases=phases,
        direction_world=direction.tolist(), origin_tcp_world_m=origin.tolist(), no_csv_or_C_reference=True,
        wrist_motion=dict(tool_radius_m=tool_radius, neutral_tool_axis=neutral_axis.tolist(),
            policy='Model-length task-space arc plus soft wrist posture pulse; point-grasp boundary position changes with phase'),
        maximum_ik_error_m=max(residuals), minimum_tcp_cube_clearance_m=minimum_clearance,
        reference_peak_speed_rad_s=float(reference_peak_speeds(q, times, 'pchip').max()),
        reference_peak_acceleration_rad_s2=acceleration, joint_margin_rad=config['joint_margin_rad'],
        inverse_dynamics_preflight=budget,
        initial_state_sha256=hashlib.sha256(model.key_qpos[model.key('initial').id].tobytes()+np.zeros(model.nv).tobytes()).hexdigest())
    write_json(scene.with_suffix('.json'), manifest)
    np.savez_compressed(output/'reference.npz', time_s=times, right_q=q, desired_tcp_m=tcp,
                        direction_world=direction, initial_qpos=model.key_qpos[model.key('initial').id])
    write_json(output/'trajectory.json', manifest['parametric_whip'])
    return scene
