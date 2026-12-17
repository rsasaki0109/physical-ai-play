"""Export the Go2 and G1 models (walking G1, and Menagerie's G1 with hands) for the browser labs in docs/play/.

    python site_robots.py MENAGERIE RLGYM OUT

MuJoCo collides meshes through their convex hulls, so the physics model keeps only each
mesh's hull (the same collision shape, far fewer bytes). The look of the robot is a
separate, simplified copy of each visual mesh in its body's frame, drawn with three.js.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import struct

import fast_simplification
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

ROBOTS = {
    # name: (folder, scene file, model file)
    "go2": ("unitree_go2", "scene.xml", "go2.xml"),
    "g1": ("resources/robots/g1_description", "scene.xml", "g1_12dof.xml"),
    "g1hands": ("unitree_g1", "scene_with_hands.xml", "g1_with_hands.xml"),   # 5.6, from Menagerie
}


def write_stl(path, vertices, faces):
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    rows = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rows["n"], rows["v"] = normals, tri
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(faces)) + rows.tobytes())


def hull_model(source, scene, model_file, out):
    """Copy the robot's XML, pointing every mesh at the convex hull of its vertices."""
    model = mujoco.MjModel.from_xml_path(str(source / scene))
    out.mkdir(parents=True, exist_ok=True)
    text = (source / model_file).read_text()
    meshdir = re.search(r'meshdir="([^"]*)"', text).group(1)
    names = set()
    for i in range(model.nmesh):
        start, count = model.mesh_vertadr[i], model.mesh_vertnum[i]
        # Compiled vertices are centred on the mesh's own frame; put them back in the file's frame.
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.mesh_quat[i])
        vertices = model.mesh_vert[start:start + count].astype(float) @ rot.reshape(3, 3).T + model.mesh_pos[i]
        hull = ConvexHull(vertices)
        name = f"hull_{model.mesh(i).name}.stl"
        write_stl(out / name, vertices, hull.simplices)
        names.add(model.mesh(i).name)
    # point each <mesh name="X" file="..."/> at hull_X.stl in the same folder
    def swap(match):
        attrs = match.group(0)
        name = re.search(r'name="([^"]*)"', attrs)
        file = re.search(r'file="([^"]*)"', attrs).group(1)
        key = name.group(1) if name else Path(file).stem
        attrs = re.sub(r'file="[^"]*"', f'file="hull_{key}.stl"', attrs)
        return attrs if name else attrs.replace("<mesh", f'<mesh name="{key}"', 1)
    text = re.sub(r"<mesh\b[^>]*/>", swap, text)
    text = text.replace(f'meshdir="{meshdir}"', 'meshdir="."')
    (out / model_file).write_text(text)
    shutil.copy(source / scene, out / scene)
    return model


def visuals(model, faces_per_mesh):
    """Simplified visual meshes in their body's frame: one entry per visible mesh geom."""
    entries, blobs, offset = [], [], 0
    cache = {}
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_group[g] > 2:
            continue
        if model.geom_contype[g] and model.geom_rgba[g][3] > 0 and any(
                model.geom_bodyid[h] == model.geom_bodyid[g] and model.geom_dataid[h] == model.geom_dataid[g]
                and not model.geom_contype[h] for h in range(model.ngeom) if h != g):
            continue  # a collision copy of a mesh that is also drawn as a visual geom
        mesh = model.geom_dataid[g]
        if mesh not in cache:
            vs = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]].astype(np.float32)
            fs = model.mesh_face[model.mesh_faceadr[mesh]:][:model.mesh_facenum[mesh]].astype(np.int32)
            if len(fs) > faces_per_mesh:
                vs, fs = fast_simplification.simplify(vs, fs, target_reduction=1 - faces_per_mesh / len(fs))
            cache[mesh] = (np.asarray(vs, np.float32), np.asarray(fs, np.uint32))
        vs, fs = cache[mesh]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        body_vs = (vs @ rot.reshape(3, 3).T + model.geom_pos[g]).astype(np.float32)
        entries.append({"body": int(model.geom_bodyid[g]), "rgba": model.geom_rgba[g].round(3).tolist(),
                        "vert": [offset, len(body_vs)], "face": [offset + body_vs.nbytes, len(fs)]})
        blobs += [body_vs.tobytes(), fs.tobytes()]
        offset += body_vs.nbytes + fs.nbytes
    return entries, b"".join(blobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("menagerie", type=Path)
    parser.add_argument("rlgym", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--faces", type=int, default=1500, help="faces kept per visual mesh")
    args = parser.parse_args()
    for name, (folder, scene, model_file) in ROBOTS.items():
        source = (args.menagerie if folder.startswith("unitree_") else args.rlgym) / folder
        out = args.out / name
        model = hull_model(source, scene, model_file, out)
        entries, blob = visuals(model, args.faces)
        (out / "visual.bin").write_bytes(blob)
        (out / "visual.json").write_text(json.dumps({"geoms": entries}) + "\n")
        shutil.copy(source / "LICENSE" if (source / "LICENSE").exists() else source.parents[2] / "LICENSE", out / "LICENSE")
        size = sum(p.stat().st_size for p in out.iterdir())
        print(f"{name}: {len(entries)} visual geoms, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
