"""Export the first-hit-aligned comparison for the three stack placements."""
import csv
import json
from math import atan2, degrees

from contact_timing_sweep import DEST, BASELINE

OFFSETS = (-2, 0, 2)
FIELDS = (
    'offset_x_mm', 'first_hit_s', 'first_hit_layer', 'rope_hit_layer4_after_ms',
    'first_contact_duration_ms', 'contact_span_ms', 'layer3_minus_x_5mm_ms',
    'layer4_drift_5mm_ms', 'layer5_drift_5mm_ms',
    'layer4_tilt_5deg_ms', 'layer5_tilt_5deg_ms',
    'target_to_layer4_delay_ms', 'ejection', 'separated_final_200ms', 'restacked_final_500ms',
)


def main():
    baseline = json.loads((BASELINE / 'run.json').read_text())
    compact_rows = []
    summaries = []
    for offset in OFFSETS:
        folder = DEST / f'x{offset:+d}mm'
        full = json.loads((folder / 'run.json').read_text())
        assert full['numerically_valid'] and full['completed']
        assert full['effective_contact_friction']['wood_wood'] == [[.2, .2]]
        if offset == 0:
            for key in ('stack_hit_audit', 'ejection_audit', 'short_impact_audit'):
                assert baseline[key] == full[key], key
        audit = full['timing_study']
        stable = full['upper_contact_audit']
        hits = audit.get('contact_times_relative_ms', {})
        first = min((layer for layer in hits if hits[layer] is not None),
                    key=hits.get, default=None)
        starts = audit.get('starts_ms', {})
        target = starts.get('target_5mm_along_minus_x')
        layer4 = starts.get('layer4_5mm_horizontal')
        delay = layer4 - target if target is not None and layer4 is not None else None
        row = dict(offset_x_mm=offset, first_hit_s=audit.get('first_hit_s'),
                   first_hit_layer=first, rope_hit_layer4_after_ms=hits.get('4'),
                   first_contact_duration_ms=audit.get('first_effective_contact_duration_ms'),
                   contact_span_ms=audit.get('target_contact_span_ms'),
                   layer3_minus_x_5mm_ms=target, layer4_drift_5mm_ms=layer4,
                   layer5_drift_5mm_ms=starts.get('layer5_5mm_horizontal'),
                   layer4_tilt_5deg_ms=starts.get('layer4_5deg'),
                   layer5_tilt_5deg_ms=starts.get('layer5_5deg'),
                   target_to_layer4_delay_ms=delay,
                   ejection=full['stacked_target_ejected_success'],
                   separated_final_200ms=stable['separated_last_200ms'],
                   restacked_final_500ms=stable['restacked_last_500ms'])
        for ms, window in audit.get('windows', {}).items():
            jx, jy, _ = window['target_impulse_xyz_ns']
            x, y, _ = window['target_displacement_xyz_mm']
            row[f'j_minus_x_{ms}ms_ns'] = -jx
            row[f'j_plus_y_{ms}ms_ns'] = jy
            row[f'j_horizontal_angle_from_minus_x_{ms}ms_deg'] = degrees(atan2(jy, -jx))
            row[f'layer3_minus_x_{ms}ms_mm'] = -x
            row[f'layer3_plus_y_{ms}ms_mm'] = y
            row[f'layer3_tilt_{ms}ms_deg'] = window['target_tilt_deg']
        compact_rows.append(row)
        summaries.append(dict(**row, hit_geometry_mm=audit.get('hit_position_relative_to_target_center_mm'),
                              windows=audit.get('windows'), final_remaining=stable['final_sample']))
    fields = list(FIELDS)
    fields.extend(dict.fromkeys(key for row in compact_rows for key in row if key not in FIELDS))
    with (DEST / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(compact_rows)
    (DEST / 'comparison.json').write_text(json.dumps(summaries, indent=2) + '\n')
    for row in compact_rows:
        print(json.dumps(row))


if __name__ == '__main__':
    main()
