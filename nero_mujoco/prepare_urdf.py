#!/usr/bin/env python3
"""Build a MuJoCo-importable *collision-first* URDF from AgileX Open Nero.

This is intentionally a non-destructive conversion. The source URDF, meshes,
and the user's existing NERO kinematics code are NEVER modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ARM_JOINTS = [f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
DEFAULT_MODEL = Path("open_nero_description/urdf/dual_nero.urdf")


def find_nero_mesh_root(repo: Path, override: Path | None) -> Path:
    if override is not None:
        p = override.expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"--nero-mesh-root missing: {p}")
        return p
    options = [p for p in repo.rglob("nero/meshes") if p.is_dir()]
    if not options:
        previous = Path("~/Workspace/rope/nero_kinematics/agx_arm_urdf/nero/meshes").expanduser()
        if previous.is_dir():
            return previous.resolve()
        raise FileNotFoundError(
            "Cannot find nero/meshes. Did you clone with --recurse-submodules?\n"
            "Pass --nero-mesh-root path/to/agx_arm_urdf/nero/meshes."
        )
    # Prefer a path with STL collision meshes.
    return sorted(options, key=lambda p: (not (p / "link1.stl").exists(), len(str(p))))[0]


def resolve_mesh(uri: str, repo: Path, nero_mesh: Path) -> Path | None:
    prefix = "package://agx_arm_description/agx_arm_urdf/nero/meshes/"
    if uri.startswith(prefix):
        return nero_mesh / uri[len(prefix):]
    prefix2 = "package://open_nero_description/"
    if uri.startswith(prefix2):
        return repo / "open_nero_description" / uri[len(prefix2):]
    # Other package/file URIs will be removed with their visual elements.
    if uri.startswith(("package://", "file://")):
        return None
    p = Path(uri)
    return (repo / "open_nero_description" / "urdf" / p).resolve() if not p.is_absolute() else p


def is_robot_collision_link(name: str) -> bool:
    """Only actual NERO arm/gripper links require an original STL collision mesh.

    Camera mounts also contain ``left_``/``right_`` and ``link`` in their names.
    Classifying them as robot arm geometry incorrectly rejects the official
    Open Nero ``realsense_mid_stand.dae`` collision model.
    """
    return bool(re.fullmatch(
        r"(?:left|right)_(?:arm_base|link[1-7]|gripper_(?:flange|base|link[12]))",
        name,
    ))


def replace_with_placeholder(collision: ET.Element, link_name: str) -> None:
    geom = collision.find("geometry")
    if geom is None:
        raise ValueError(f"{link_name}: no <geometry> in collision")
    for node in list(geom):
        geom.remove(node)
    # Visualization-only, deliberately rough obstacles, NOT calibration models.
    dims = "0.28 0.28 0.12" if link_name == "base_link" else "0.04 0.04 0.06"
    ET.SubElement(geom, "box", {"size": dims})


def prepare(source: Path, repo: Path, nero_mesh: Path, out: Path) -> dict:
    repo, source, out = repo.resolve(), source.resolve(), out.resolve()
    tree = ET.parse(source)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError("Expected a URDF <robot> root")

    all_joints = {j.get("name") for j in root.findall("joint")}
    missing = [j for j in ARM_JOINTS if j not in all_joints]
    if missing:
        raise ValueError(f"Missing NERO joints: {missing}")

    out.parent.mkdir(parents=True, exist_ok=True)
    mesh_out = out.parent / "assets"
    mesh_out.mkdir(exist_ok=True)
    copied: dict[Path, str] = {}
    warnings: list[str] = []
    num_visual = 0
    for link in root.findall("link"):
        link_name = link.attrib["name"]
        # Phase-1 uses collision STL meshes as rendered geoms. Avoids DAE and
        # absolute developer-specific RealSense model paths in official URDF.
        for visual in link.findall("visual"):
            link.remove(visual)
            num_visual += 1
        for collision in link.findall("collision"):
            node = collision.find("geometry/mesh")
            if node is None:
                continue  # primitive boxes/capsules/etc retained unchanged
            uri = node.get("filename", "")
            src_mesh = resolve_mesh(uri, repo, nero_mesh)
            if src_mesh is None or src_mesh.suffix.lower() not in (".stl", ".obj", ".msh"):
                if is_robot_collision_link(link_name):
                    raise ValueError(f"Robot collision geometry is unsupported: {link_name} -> {uri}")
                replace_with_placeholder(collision, link_name)
                warnings.append(f"Approximate box for non-arm collision: {link_name} ({uri})")
                continue
            if not src_mesh.is_file():
                raise FileNotFoundError(
                    f"Missing required collision mesh for {link_name}: {src_mesh}\n"
                    "Check Open Nero submodules / your existing agx_arm_urdf checkout."
                )
            src_mesh = src_mesh.resolve()
            if src_mesh not in copied:
                hash_prefix = hashlib.sha256(str(src_mesh).encode()).hexdigest()[:10]
                new_name = f"{src_mesh.stem}_{hash_prefix}{src_mesh.suffix.lower()}"
                shutil.copy2(src_mesh, mesh_out / new_name)
                copied[src_mesh] = f"assets/{new_name}"
            node.set("filename", copied[src_mesh])

    # MuJoCo can parse these supported extensions inside a URDF robot tag.
    mujoco = root.find("mujoco")
    if mujoco is None:
        mujoco = ET.SubElement(root, "mujoco")
    compiler = mujoco.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mujoco, "compiler")
    compiler.attrib.update({"strippath": "false", "discardvisual": "false", "fusestatic": "false"})

    ET.indent(tree, space="  ")
    tree.write(out, encoding="utf-8", xml_declaration=True)
    result = {
        "source": str(source), "prepared_urdf": str(out),
        "arm_joint_names": ARM_JOINTS, "other_joints": sorted(all_joints - set(ARM_JOINTS)),
        "meshes_copied": len(copied), "visual_elements_removed": num_visual,
        "warnings": warnings,
    }
    (out.parent / "build_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--open-nero", type=Path, required=True,
                    help="Path to git checkout of agilexrobotics/open_nero")
    ap.add_argument("--input", type=Path, default=None,
                    help="Optional source dual-arm URDF. Default: <open-nero>/open_nero_description/urdf/dual_nero.urdf")
    ap.add_argument("--nero-mesh-root", type=Path, default=None,
                    help="Optional path to agx_arm_urdf/nero/meshes")
    ap.add_argument("--out", type=Path, default=Path("build/dual_nero_mujoco.urdf"))
    ap.add_argument("--export-mjcf", type=Path, default=None,
                    help="Also export the native-servo simulation model with documented collision exclusions")
    args = ap.parse_args()
    repo = args.open_nero.expanduser().resolve()
    if not repo.is_dir():
        ap.error(f"Open Nero checkout doesn't exist: {repo}")
    source = args.input.expanduser().resolve() if args.input else repo / DEFAULT_MODEL
    if not source.is_file():
        ap.error(f"URDF doesn't exist: {source}")
    mesh_root = find_nero_mesh_root(repo, args.nero_mesh_root)
    result = prepare(source, repo, mesh_root, args.out)
    print("Prepared:", result["prepared_urdf"])
    print("NERO arm joints:", len(result["arm_joint_names"]))
    print("Copied collision meshes:", result["meshes_copied"])
    print("Removed DAE visuals:", result["visual_elements_removed"])
    for warning in result["warnings"]:
        print("WARNING:", warning)
    if args.export_mjcf is not None:
        from control import load_robot_model
        import mujoco
        model = load_robot_model(args.out)
        args.export_mjcf.parent.mkdir(parents=True, exist_ok=True)
        mujoco.mj_saveLastXML(str(args.export_mjcf), model)
        print("Exported native-servo MJCF:", args.export_mjcf)
    print("Next: python check_model.py --model", result["prepared_urdf"])


if __name__ == "__main__":
    main()
