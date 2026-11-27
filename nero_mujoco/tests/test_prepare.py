from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import pytest
from prepare_urdf import prepare, ARM_JOINTS


def make_fixture(root: Path):
    repo = root / "open_nero"
    src = repo / "open_nero_description/urdf/dual_nero.urdf"
    src.parent.mkdir(parents=True)
    mesh = root / "nero/meshes"
    mesh.mkdir(parents=True)
    (mesh / "link1.stl").write_bytes(b"fixture-stl-dummy")
    urdf = ET.Element("robot", name="dual_nero")
    link = ET.SubElement(urdf, "link", name="left_link1")
    vis = ET.SubElement(link, "visual")
    ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename="file:///unavailable/d435.dae")
    col = ET.SubElement(link, "collision")
    ET.SubElement(ET.SubElement(col, "geometry"), "mesh", filename="package://agx_arm_description/agx_arm_urdf/nero/meshes/link1.stl")
    base = ET.SubElement(urdf, "link", name="base_link")
    base_col = ET.SubElement(base, "collision")
    ET.SubElement(ET.SubElement(base_col, "geometry"), "mesh", filename="package://open_nero_description/meshes/base_link.dae")
    for name in ARM_JOINTS:
        ET.SubElement(urdf, "joint", name=name, type="revolute")
    ET.ElementTree(urdf).write(src)
    return repo, src, mesh


def test_prepare_collision_mesh_copy_and_visual_removal(tmp_path: Path):
    repo, src, mesh = make_fixture(tmp_path)
    output = tmp_path / "out" / "dual.urdf"
    result = prepare(src, repo, mesh, output)
    assert result["meshes_copied"] == 1
    assert result["visual_elements_removed"] == 1
    root = ET.parse(output).getroot()
    assert root.find("link/visual") is None
    out_mesh = root.find("link/collision/geometry/mesh")
    assert out_mesh is not None
    assert (output.parent / out_mesh.get("filename")).is_file()
    assert root.findall("link")[1].find("collision/geometry/box") is not None
    assert root.find("mujoco/compiler").get("strippath") == "false"


def test_missing_required_mesh_fails(tmp_path: Path):
    repo, src, mesh = make_fixture(tmp_path)
    (mesh / "link1.stl").unlink()
    with pytest.raises(FileNotFoundError):
        prepare(src, repo, mesh, tmp_path / "out" / "dual.urdf")


def test_missing_arm_joint_fails(tmp_path: Path):
    repo, src, mesh = make_fixture(tmp_path)
    tree = ET.parse(src)
    tree.getroot().remove(tree.getroot().find("joint"))
    tree.write(src)
    with pytest.raises(ValueError, match="Missing NERO joints"):
        prepare(src, repo, mesh, tmp_path / "out" / "dual.urdf")
