// The 4.4 room shared by drive.html, localize.html and learn.html.
// Ported from map_drive.py and learn_drive.py; the rover is core.Rover, not RNE.
import { json, points, thin, plan, clearance, lookAt, renderPoints, wrap, clamp, dist } from './core.js';

export const SPEED = 0.2, TURN = 1.5, MAST = 1.2, TILT = 0.25;
export const W32 = 32, H32 = 24;

export async function loadRoom() {
  const info = await json('room.json');
  const cloud = await points('room-points.bin', info.points);
  const scene = info.scene;
  const origin = scene.origin_m;
  const boxes = scene.obstacles.map(([a, b, c, d]) => [a + origin[0], b + origin[1], c + origin[0], d + origin[1]]);
  const room = {
    info, cloud, scene, origin, boxes,
    small: thin(cloud, 0.05),                 // for the many small images of 4.5 and 4.6
    floor: info.floor_z_m,
    photos: info.photo_xy, photoDir: info.photo_dir,
    goal: info.photo_xy[info.goal_photo],
    focal32: info.camera.fx * W32 / info.camera.width,
  };
  room.route = (start, goal = room.goal) => plan({ ...scene }, [start[0] - origin[0], start[1] - origin[1]],
    [goal[0] - origin[0], goal[1] - origin[1]]).map(p => [p[0] + origin[0], p[1] + origin[1]]);
  room.clearance = p => clearance(boxes, p);
  return room;
}

/** The camera on the 1.2 m mast, facing `yaw` and tilted down. */
export function mastCamera(room, x, y, yaw) {
  return lookAt([x, y, room.floor + MAST], [Math.cos(yaw), Math.sin(yaw), -Math.tan(TILT)]);
}

/** learn_drive.Room.view: a 32 x 24 image with no pan head. */
export function view32(room, x, y, yaw, cloud = room.small) {
  return renderPoints(cloud, mastCamera(room, x, y, yaw), W32, H32, room.focal32, { floor: true });
}

/** map_drive.navigate: the pan head turns to where nearby photos looked. */
export function panYaw(room, x, y) {
  let lx = 0, ly = 0;
  room.photos.forEach((p, i) => {
    const w = Math.exp(-((p[0] - x) ** 2 + (p[1] - y) ** 2) / (2 * 0.35 ** 2));
    const d = room.photoDir[i], n = Math.hypot(d[0], d[1]);
    lx += w * d[0] / n; ly += w * d[1] / n;
  });
  return Math.atan2(ly, lx);
}

/** learn_drive.driver: head for the next corner, slow down to stop at the goal. */
export function driver(pose, route, index, goal) {
  const [x, y, yaw] = pose;
  while (index < route.length - 1 && Math.hypot(route[index][0] - x, route[index][1] - y) < 0.12) index++;
  const error = wrap(Math.atan2(route[index][1] - y, route[index][0] - x) - yaw);
  const toGoal = Math.hypot(goal[0] - x, goal[1] - y);
  const v = toGoal < 0.06 ? 0 : SPEED * Math.max(0, Math.cos(error)) * Math.min(1, toGoal / 0.2);
  return [v, clamp(3 * error, -TURN, TURN), index];
}

/** learn_drive.camera_effects for one image. */
export function cameraEffects(image, r, strength = 1) {
  const k = strength, out = new Float32Array(image.length);
  const gain = r.uniform() * 0.8 * k + 1 - 0.4 * k;
  const tint = [0, 1, 2].map(() => r.uniform() * 0.4 * k + 1 - 0.2 * k);
  for (let i = 0; i < image.length; i++) out[i] = image[i] * gain * tint[i % 3];
  if (r.uniform() < Math.min(1, k / 3)) {
    const copy = out.slice();
    for (let v = 0; v < H32; v++) for (let u = 0; u < W32; u++) for (let c = 0; c < 3; c++) {
      const at = (uu) => copy[3 * (v * W32 + ((uu + W32) % W32)) + c];
      out[3 * (v * W32 + u) + c] = (at(u - 1) + at(u) + at(u + 1)) / 3;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = clamp(out[i] + r.normal(0, 0.04 * k), 0, 1);
  return out;
}

/** learn_drive.starts: free spots near the photos, at least 0.8 m from the goal. */
export function starts(room, count, r) {
  const found = [];
  while (found.length < count) {
    const p = room.photos[Math.floor(r.uniform() * room.photos.length)];
    const q = [p[0] + r.normal(0, 0.2), p[1] + r.normal(0, 0.2)];
    if (room.clearance(q) > 0.12 && dist(q, room.goal) > 0.8) {
      try { room.route(q); } catch { continue; }
      found.push(q);
    }
  }
  return found;
}

/** Draw the room from above (points below 1 m) with blocked cells, once; returns the TopView. */
export function roomTop(room, TopView, canvas) {
  const xs = room.photos.map(p => p[0]), ys = room.photos.map(p => p[1]);
  const top = new TopView(canvas, [Math.min(...xs) - 1, Math.min(...ys) - 1, Math.max(...xs) + 1, Math.max(...ys) + 1]);
  top.drawPoints({ ...room.cloud, xyz: room.cloud.xyz.map((v, i) => i % 3 === 2 ? v - room.floor : v) }, 1.0);
  top.boxes(room.boxes, [0, 0], 'rgba(230,70,70,.28)');
  top.keep();
  return top;
}
