"""Check physical-model invariants, force accounting and local pose support."""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from control import RobotController
from clearance_first_whip import posture
from demonstrations import validate_reference
from replay_task import load_recording

OUT = Path(__file__).resolve().parent


def main():
    verification = json.loads((OUT/'verification.json').read_text())
    baseline,_,_,original = load_recording(ROOT/'build/conda_migration_01/current_task/run.json')
    model,positions,_,report = load_recording(OUT/'selected/run.json')
    for field in ('geom_size','geom_friction','geom_contype','geom_conaffinity',
                  'body_mass','body_inertia','body_pos','body_quat','jnt_range',
                  'jnt_stiffness','dof_damping','dof_armature','actuator_forcerange','key_qpos','key_qvel'):
        np.testing.assert_array_equal(getattr(model,field),getattr(baseline,field))
    controller = RobotController(model)
    path = np.asarray(report['parameter_snapshot']['waypoints']['demonstration'])
    previous = np.asarray(original['parameter_snapshot']['waypoints']['demonstration'])
    times = np.asarray(report['parameter_snapshot']['scene']['whip']['demonstration_times_s'])
    right = [controller.joints.index(model.joint(f'right_joint{i}').id) for i in range(1,8)]
    other = np.setdiff1d(np.arange(path.shape[1]),right)
    np.testing.assert_array_equal(path[:,other],previous[:,other])
    np.testing.assert_array_equal(path[times<=4.666666666666667],previous[times<=4.666666666666667])
    np.testing.assert_array_equal(path[times>=6.3],previous[times>=6.3])
    validate_reference(path,times,model.jnt_range[controller.joints],5.,'pchip')
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.key('initial').id)
    data.qpos[controller.qids] = path[-1]
    mujoco.mj_forward(model,data)
    terminal = posture(model,data)
    assert terminal['tool_elevation_deg'] < -10.
    data.qpos[:] = positions[-1]
    mujoco.mj_forward(model,data)
    actual_terminal = posture(model,data)
    assert actual_terminal['tool_elevation_deg'] < 0.
    summary = json.loads((OUT/'cem_summary.json').read_text())
    controls = json.loads((OUT/'control_forces/run.json').read_text())
    original_window = controls['short_impact_audit']['windows_s']['0.1']
    selected_window = report['short_impact_audit']['windows_s']['0.1']
    ratios = {}
    for name,window in [('control',original_window),('selected',selected_window)]:
        rope = np.asarray(window['rope_impulse'])[:2]
        net = np.asarray(window['momentum_change_ns'])[:2]
        friction = np.asarray(window['block_friction_impulse'])[:2]
        ratios[name] = dict(rope_horizontal_impulse_ns=float(np.linalg.norm(rope)),
            net_horizontal_momentum_change_ns=float(np.linalg.norm(net)),
            net_to_rope_impulse_magnitude_ratio=float(np.linalg.norm(net)/np.linalg.norm(rope)),
            opposing_friction_projection_ratio=float(-friction@rope/(rope@rope)))
    review = dict(physical_model_invariants_verified=True, preparation_and_finish_verified=True,
        terminal_reference_posture=terminal, terminal_actual_posture=actual_terminal,
        reference_limits_verified=True,
        impulse_diagnosis_100ms=ratios, search_trial_count=len(summary['results']),
        search_feasible_count=sum(row['feasible'] for row in summary['results']),
        search_fast_ejection_count=sum(row.get('fast_ejected',False) for row in summary['results']),
        verification=verification)
    (OUT/'review.json').write_text(json.dumps(review,indent=2)+'\n')
    print(json.dumps({k:v for k,v in review.items() if k!='verification'},indent=2))


if __name__ == '__main__':
    main()
