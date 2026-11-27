import hashlib
import xml.etree.ElementTree as ET

import pytest

from prepare_urdf import ARM_JOINTS
from run_task import apply_arm_force_limit


def force_fixture(tmp_path):
    source = tmp_path / 'source.urdf'
    robot = ET.Element('robot')
    for name in ARM_JOINTS:
        joint = ET.SubElement(robot, 'joint', name=name)
        ET.SubElement(joint, 'limit', effort='100')
    ET.ElementTree(robot).write(source)
    scene = tmp_path / 'snapshot.xml'
    root = ET.Element('mujoco')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='cube', size='.04 .04 .04', friction='.5 .01 .001')
    actuators = ET.SubElement(root, 'actuator')
    for name in ARM_JOINTS:
        ET.SubElement(actuators, 'motor', joint=name, forcerange='-20 20')
    ET.SubElement(actuators, 'motor', joint='right_finger', forcerange='-10 10')
    ET.ElementTree(root).write(scene)
    manifest = {'source_urdf': str(source), 'robot_settings': {'arm': {'force_limit': 20.}}, 'scene': {}}
    return source, scene, manifest


def test_arm_override_changes_only_arm_caps_and_records_unvalidated_status(tmp_path):
    source, scene, manifest = force_fixture(tmp_path)
    before = source.read_bytes()
    geometry = ET.tostring(ET.parse(scene).getroot().find('worldbody'))
    apply_arm_force_limit(scene, manifest, 40.)
    root = ET.parse(scene).getroot()
    assert ET.tostring(root.find('worldbody')) == geometry
    for actuator in root.findall('actuator/*'):
        expected = '-40.0 40.0' if actuator.get('joint') in ARM_JOINTS else '-10 10'
        assert actuator.get('forcerange') == expected
    assert source.read_bytes() == before
    assert manifest['xml_sha256'] == hashlib.sha256(scene.read_bytes()).hexdigest()
    assert not manifest['arm_force_override']['hardware_validated']
    apply_arm_force_limit(scene, manifest, 30.)
    assert manifest['arm_force_override']['baseline_nm'] == 20.


@pytest.mark.parametrize('torque', [0., -1., float('inf'), float('nan'), 100.01])
def test_invalid_force_override_preserves_scene(tmp_path, torque):
    _, scene, manifest = force_fixture(tmp_path)
    before = scene.read_bytes()
    with pytest.raises(ValueError):
        apply_arm_force_limit(scene, manifest, torque)
    assert scene.read_bytes() == before
