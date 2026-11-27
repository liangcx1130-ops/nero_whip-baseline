"""Verify mass-only changes and distinguish removal from the stricter flight metric."""
import json
from pathlib import Path
import mujoco
import numpy as np
from replay_task import load_recording

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BASE = ROOT/'build/stacked_middle_01/selected'


def main():
    summary = json.loads((OUT/'summary.json').read_text())
    assert summary['status'] == 'complete' and all(summary['source_preserved'].values())
    baseline,_,_,base_report = load_recording(BASE/'run.json')
    rope_bodies = np.array([i for i in range(baseline.nbody) if (baseline.body(i).name or '').startswith('rope_')])
    other_bodies = np.setdiff1d(np.arange(baseline.nbody),rope_bodies)
    rows = []
    for result in summary['results']:
        folder = Path(result['directory'])
        model,positions,times,report = load_recording(folder/'run.json')
        factor = result['mass_factor']
        for field in ('geom_size','geom_friction','geom_contype','geom_conaffinity','body_pos','body_quat',
                      'jnt_range','jnt_stiffness','dof_damping','actuator_forcerange','key_qpos','key_qvel'):
            np.testing.assert_array_equal(getattr(model,field),getattr(baseline,field))
        for field in ('body_mass','body_inertia'):
            np.testing.assert_array_equal(getattr(model,field)[other_bodies],getattr(baseline,field)[other_bodies])
            np.testing.assert_allclose(getattr(model,field)[rope_bodies],getattr(baseline,field)[rope_bodies]*factor,rtol=1e-12)
        expected_armature = baseline.dof_armature.copy()
        for j in range(baseline.njnt):
            if (baseline.joint(j).name or '').startswith('rope_bend_'):
                adr = baseline.jnt_dofadr[j]
                expected_armature[adr:adr+3] *= factor
        np.testing.assert_allclose(model.dof_armature,expected_armature,rtol=1e-12)
        manifest = report['parameter_snapshot']
        original = base_report['parameter_snapshot']
        assert manifest['waypoints'] == original['waypoints']
        for field in ('length_m','diameter_m','axial_rigidity_n','axial_damping_ns_m',
                      'bending_rigidity_nm2','angular_damping_nms','friction'):
            assert manifest['material'][field] == original['material'][field]
        data = mujoco.MjData(model)
        data.qpos[:] = positions[-1]
        mujoco.mj_forward(model,data)
        target = model.geom('cube_geom').id
        center = data.geom_xpos[target].copy()
        origin = np.array(manifest['stacked_whip']['blocks'][2]['initial_center_m'])
        extent = abs(data.geom_xmat[target].reshape(3,3))@model.geom_size[target]
        clearance = float(np.max(abs(center[:2]-origin[:2])-extent[:2]-.025))
        other_geoms = {model.geom(b['geom']).id for b in manifest['stacked_whip']['blocks'] if b['layer']!=3}
        touching = any(target in (c.geom1,c.geom2) and
            (c.geom2 if c.geom1 == target else c.geom1) in other_geoms and c.dist <= .0005 for c in data.contact)
        removed = bool(result['valid'] and result['completed'] and result['hit'] and clearance>.005 and not touching)
        contacts = result['contacts']['blocks']
        order = sorted([(int(k),v['first_contact']['time_s']) for k,v in contacts.items() if v['first_contact']],key=lambda x:x[1])
        row = dict(result,target_removed_from_stack=removed,target_final_center_m=center.tolist(),
            first_contact_layers=order,first_layer_contacted=order[0][0] if order else None,
            mass_only_change_verified=True)
        rows.append(row)
    selected,positions,times,report = load_recording(OUT/'selected/run.json')
    with np.load(OUT/'mass_125/run.npz') as first:
        np.testing.assert_array_equal(times,first['times_s'])
        error = float(np.max(abs(positions-first['qpos'])))
        assert error < 1e-10
    chosen = next(r for r in rows if abs(r['mass_factor']-1.25)<1e-12)
    assert chosen['target_removed_from_stack'] and chosen['first_layer_contacted'] == 3
    comparison = dict(results=sorted(rows,key=lambda x:x['mass_factor']),selected_for_review=chosen,
        strict_flight_successes=sum(r['ejected'] for r in rows),
        target_removed_cases=sum(r['target_removed_from_stack'] for r in rows),
        selected_repeat_saved_qpos_max_error=error,source_preserved=summary['source_preserved'],
        interpretation='Target removal and strict airborne ejection are separate measurements. '
            'The 1.25x case preserves first contact on layer three and removes it, '
            'but includes continued rope pulling and other-block collisions. '
            'The 50 ms unsupported-flight criterion was not achieved in this scan.')
    (OUT/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    print('Verified',len(rows),'mass cases. Removed cases',comparison['target_removed_cases'],
          'strict flight cases',comparison['strict_flight_successes'],'repeat error',error,flush=True)

if __name__ == '__main__':
    main()
