"""Measured mounting datums and explicitly approximate fixed support geometry."""
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


def apply_mounting(root, layout):
    table = float(layout['tabletop_z_m'])
    height = float(layout['second_axis_above_table_m'])
    separation = float(layout['base_separation_m'])
    camera_height = float(layout['camera_above_table_m'])
    if not all(math.isfinite(v) for v in (table, height, separation, camera_height)) or min(height, separation, camera_height) <= 0:
        raise ValueError('Mounting dimensions must be finite and positive')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    base = root.find(".//body[@name='base_link']")
    if base is None:
        raise ValueError('Mounting requires base_link')
    for side, sign in [('left', 1), ('right', -1)]:
        body = root.find(f".//body[@name='{side}_arm_base']")
        if body is None:
            raise ValueError(f'Missing {side} arm base')
        position = np.fromstring(body.get('pos', '0 0 0'), sep=' ')
        axis = model.joint(f'{side}_joint2').id
        offset = data.xanchor[axis, 2] - position[2]
        position[1] = sign * separation / 2
        position[2] = table + height - offset
        body.set('pos', ' '.join(map(str, position)))
    # Remove complete camera subtrees, including the old moving head-camera joint.
    names = {'left_camera_stand_link', 'right_camera_stand_link', 'top_camera_stand_Link'}
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == 'body' and child.get('name') in names:
                parent.remove(child)
    for geom in list(base.findall('geom')):
        base.remove(geom)
    # Fixed, coarse envelopes: dimensions below are assumptions, not photo metrology.
    ET.SubElement(base, 'geom', name='support_foot', type='box', pos=f'-.1 0 {table + .015}',
                  size='.15 .16 .015', rgba='.15 .17 .18 1')
    ET.SubElement(base, 'geom', name='support_column', type='box',
                  pos=f'-.1 0 {table + height / 2}', size=f'.06 .06 {height / 2}', rgba='.2 .22 .23 1')
    ET.SubElement(base, 'geom', name='support_torso', type='box',
                  pos=f'-.06 0 {table + height - .03}', size='.07 .08 .07', rgba='.65 .67 .67 1')
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for side in ['left', 'right']:
        ET.SubElement(contact, 'exclude', body1='base_link', body2=f'{side}_arm_base')
    camera = ET.SubElement(base, 'body', name='frame_camera', pos=f'0 0 {table + camera_height}')
    ET.SubElement(camera, 'geom', name='frame_camera_housing', type='box', size='.012525 .045 .0125',
                  mass='.072', rgba='.75 .77 .77 1')
    angle = math.radians(float(layout['camera_pitch_down_deg']))
    ET.SubElement(camera, 'camera', name='frame_rgb', pos='.013 0 0', fovy=str(layout['camera_fovy_deg']),
                  xyaxes=f'0 -1 0 {math.sin(angle)} 0 {math.cos(angle)}')
