"""Export the maps and results the browser labs in docs/play/ start from.

    python site_maps.py sample-photos sample-hall OUT

Builds the room map (4.4) and the hall map (5.4) as map_drive.py does, then writes
thinned-out points, the scenes the planners use, and the photo positions.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from map_drive import build, floor_scene, read_ply  # noqa: E402
from scan_map import ScanMap  # noqa: E402

THIN_M = .03   # keep one point per 3 cm cube


def thin(points, colours, size=THIN_M):
    _, first = np.unique(np.floor(points / size).astype(np.int64), axis=0, return_index=True)
    return points[first], colours[first]


def write_points(path, points, colours):
    """int16 millimetres (x, y, z) then uint8 (r, g, b), one block after the other."""
    xyz = np.round(points * 1000).astype("<i2")
    rgb = np.round(colours * 255).astype(np.uint8)
    path.write_bytes(xyz.tobytes() + rgb.tobytes())
    return len(points)


def rounded(value, digits=4):
    return np.round(np.asarray(value, float), digits).tolist()


def room(photos, out, work):
    build(photos, work / "room", 20)
    points, colours = read_ply(work / "room/map.ply")
    rig = json.loads((work / "room/map.json").read_text())
    scene = floor_scene(points, rig)
    poses = np.array(rig["photo_poses"])
    start = np.array(rig["start_pose"])
    count = write_points(out / "room-points.bin", *thin(points, colours))
    (out / "room.json").write_text(json.dumps({
        "points": count, "floor_z_m": round(rig["floor_z_m"], 4), "camera": rig["camera"],
        "photo_xy": rounded(poses[:, :2, 3]), "photo_dir": rounded(poses[:, :3, 2]),
        "photo_z": rounded(poses[:, 2, 3]),
        "start": [*rounded(start[:2, 3]), round(math.atan2(start[1, 2], start[0, 2]), 4)],
        "goal_photo": 15, "scene": {**scene, "obstacles": rounded(scene["obstacles"], 3),
                                     "origin_m": rounded(scene["origin_m"])}}) + "\n")
    print(f"room: {count} points, {len(scene['obstacles'])} blocked boxes")


def hall(photos, out, work):
    build(photos, work / "hall", 0)
    scan = ScanMap(work / "hall")
    scenes = {}
    for name, radius, top in (("go2", .35, .45), ("g1", .3, 1.3)):
        scene = scan.scene(radius, top)
        scenes[name] = {**scene, "obstacles": rounded(scene["obstacles"], 3), "top_m": top}
    count = write_points(out / "hall-points.bin", *thin(scan.points, scan.colours))
    poses = np.array(scan.rig["photo_poses"])
    (out / "hall.json").write_text(json.dumps({
        "points": count, "origin_m": rounded(scan.origin), "photo_xy": rounded(scan.photo_xy),
        "photo_z": rounded(scan.to_level(poses[:, :3, 3])[:, 2]),
        "photo_dir": rounded(poses[:, :3, 2] @ scan.rotation.T),
        "scenes": scenes}) + "\n")
    print(f"hall: {count} points")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("room_photos", type=Path)
    parser.add_argument("hall_photos", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        room(args.room_photos, args.out, Path(work))
        hall(args.hall_photos, args.out, Path(work))
    shutil.copy(HERE.parents[1] / "gnss/examples/replay-result.json", args.out / "gnss-replay.json")
    for name in ("g1_walk_lstm.f32", "g1_walk_lstm.policy.json", "LICENSE.unitree_rl_gym"):
        shutil.copy(HERE / "g1-walk-policy" / name, args.out / name)


if __name__ == "__main__":
    main()
