// Shared pieces of the browser labs: data loading, the 4.2 planner, point rendering,
// a simple two-wheeled rover, and drawing helpers. Ported from books/physical-ai/examples.

export const DATA = new URL('../data/', import.meta.url).href;

export async function json(name) {
  const r = await fetch(DATA + name);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r.json();
}

export async function bytes(name) {
  const r = await fetch(DATA + name);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

/** Points written by site_maps.py: int16 mm (x, y, z) then uint8 rgb. */
export async function points(name, count) {
  const raw = await bytes(name);
  const mm = new Int16Array(raw.buffer, 0, count * 3);
  const xyz = new Float32Array(count * 3);
  for (let i = 0; i < xyz.length; i++) xyz[i] = mm[i] / 1000;
  const rgb = raw.slice(count * 6, count * 9);
  return { n: count, xyz, rgb };
}

/** Keep one point per cube of the given size (the first one met). */
export function thin(cloud, size) {
  const seen = new Set();
  const keep = [];
  for (let i = 0; i < cloud.n; i++) {
    const k = `${Math.floor(cloud.xyz[3 * i] / size)},${Math.floor(cloud.xyz[3 * i + 1] / size)},${Math.floor(cloud.xyz[3 * i + 2] / size)}`;
    if (!seen.has(k)) { seen.add(k); keep.push(i); }
  }
  const xyz = new Float32Array(keep.length * 3), rgb = new Uint8Array(keep.length * 3);
  keep.forEach((i, j) => { for (let a = 0; a < 3; a++) { xyz[3 * j + a] = cloud.xyz[3 * i + a]; rgb[3 * j + a] = cloud.rgb[3 * i + a]; } });
  return { n: keep.length, xyz, rgb };
}

export const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
export const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** A small seeded random generator (mulberry32) with a normal sampler. */
export function rng(seed = 1) {
  let s = seed >>> 0;
  const uniform = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = (mean = 0, sd = 1) => {
    if (spare !== null) { const v = spare; spare = null; return mean + sd * v; }
    let u = 0, v = 0;
    while (u === 0) u = uniform();
    v = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return mean + sd * r * Math.cos(2 * Math.PI * v);
  };
  return { uniform, normal };
}

/**
 * The planner of navigate_room.py: breadth-first search over 10 cm cells whose centres are at
 * least radius + 8 cm from every obstacle box, then keep only the corners.
 * scene: {size_m, radius_m, obstacles: [[x0, y0, x1, y1]...]} in the scene's own coordinates.
 * Returns the corners, ending with the goal itself. Throws when there is no route.
 */
export function plan(scene, start, goal, cellSize = 0.10, margin = 0.08) {
  const [width, depth] = scene.size_m;
  const padding = scene.radius_m + margin;
  const boxes = scene.obstacles;
  const cell = p => [Math.floor(p[0] / cellSize), Math.floor(p[1] / cellSize)];
  const centre = c => [(c[0] + 0.5) * cellSize, (c[1] + 0.5) * cellSize];
  const free = ([x, z]) => {
    if (!(padding <= x && x <= width - padding && padding <= z && z <= depth - padding)) return false;
    for (const [l, lo, r, hi] of boxes) {
      if (l - padding <= x && x <= r + padding && lo - padding <= z && z <= hi + padding) return false;
    }
    return true;
  };
  const first = cell(start), last = cell(goal);
  if (![start, goal, centre(first), centre(last)].every(free)) throw new Error('出発点かゴールが障害物に近すぎます');
  const key = c => `${c[0]},${c[1]}`;
  const previous = new Map([[key(first), null]]);
  const queue = [first];
  let head = 0;
  const lastKey = key(last);
  while (head < queue.length && !previous.has(lastKey)) {
    const [x, z] = queue[head++];
    for (const [dx, dz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const next = [x + dx, z + dz];
      const k = key(next);
      if (!previous.has(k) && free(centre(next))) { previous.set(k, [x, z]); queue.push(next); }
    }
  }
  if (!previous.has(lastKey)) throw new Error('ゴールまでの経路が見つかりません');
  const path = [last];
  while (key(path[path.length - 1]) !== key(first)) path.push(previous.get(key(path[path.length - 1])));
  path.reverse();
  const corners = [];
  for (let i = 1; i + 1 < path.length; i++) {
    const [b, c, a] = [path[i - 1], path[i], path[i + 1]];
    if (b[0] !== a[0] && b[1] !== a[1]) corners.push(c);
  }
  return [centre(first), ...corners.map(centre), centre(last), [...goal]];
}

/** Distance from a point to the nearest box (scene coordinates). */
export function clearance(boxes, q) {
  let best = Infinity;
  for (const [x0, y0, x1, y1] of boxes) {
    const dx = Math.max(x0 - q[0], 0, q[0] - x1), dy = Math.max(y0 - q[1], 0, q[1] - y1);
    best = Math.min(best, Math.hypot(dx, dy));
  }
  return best;
}

/**
 * A simple two-wheeled rover in place of RNE: the wheels reach the commanded speeds with a
 * short lag, the body moves as a unicycle, and it stops when its 9 cm radius would enter a box.
 * Not RNE's physics, so the numbers differ a little from the book.
 */
export class Rover {
  constructor(x, y, yaw, boxes, { wheel = 0.035, track = 0.15, radius = 0.09, lag = 0.08 } = {}) {
    Object.assign(this, { x, y, yaw, boxes, wheel, track, radius, lag });
    this.left = 0; this.right = 0; this.time = 0; this.bumps = 0;
  }
  /** One step of dt seconds with wheel speed commands in rad/s. */
  step(leftCmd, rightCmd, dt = 1 / 60) {
    const k = Math.min(1, dt / this.lag);
    this.left += (leftCmd - this.left) * k;
    this.right += (rightCmd - this.right) * k;
    const l = this.left * this.wheel, r = this.right * this.wheel;
    const v = (l + r) / 2, w = (r - l) / this.track;
    const yaw = this.yaw + w * dt;
    const nx = this.x + v * dt * Math.cos(yaw), ny = this.y + v * dt * Math.sin(yaw);
    this.yaw = yaw;
    if (clearance(this.boxes, [nx, ny]) > this.radius) { this.x = nx; this.y = ny; } else this.bumps++;
    this.time += dt;
  }
  wheelSpeeds(v, w) { return [(v - w * this.track / 2) / this.wheel, (v + w * this.track / 2) / this.wheel]; }
}

/** Camera pose like map_drive.look_at: returns rows right, down, forward and the eye. */
export function lookAt(eye, dir) {
  const f = normalise(dir);
  const r = normalise([f[1], -f[0], 0]);              // forward x up(0,0,1)
  const d = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
  return { eye, r, d, f };
}
function normalise(v) { const n = Math.hypot(...v); return v.map(a => a / n); }

/**
 * Draw points seen from a camera into an RGB float image (0-1), nearest point wins.
 * spread: half-size in pixels of the square drawn for each point.
 */
export function renderPoints(cloud, cam, w, h, focal, { spread = 0, cx = w / 2, cy = h / 2, near = 0.1, floor = false } = {}) {
  const image = new Float32Array(w * h * 3);
  const depth = new Float32Array(w * h).fill(Infinity);
  const { eye, r, d, f } = cam;
  const p = cloud.xyz, c = cloud.rgb;
  for (let i = 0; i < cloud.n; i++) {
    const x = p[3 * i] - eye[0], y = p[3 * i + 1] - eye[1], z = p[3 * i + 2] - eye[2];
    const zc = x * f[0] + y * f[1] + z * f[2];
    if (zc <= near) continue;
    const xc = x * r[0] + y * r[1] + z * r[2], yc = x * d[0] + y * d[1] + z * d[2];
    const u0 = floor ? Math.floor(focal * xc / zc + cx) : Math.round(focal * xc / zc + cx);
    const v0 = floor ? Math.floor(focal * yc / zc + cy) : Math.round(focal * yc / zc + cy);
    for (let du = -spread; du <= spread; du++) {
      const u = u0 + du;
      if (u < 0 || u >= w) continue;
      for (let dv = -spread; dv <= spread; dv++) {
        const v = v0 + dv;
        if (v < 0 || v >= h) continue;
        const k = v * w + u;
        if (zc < depth[k]) {
          depth[k] = zc;
          image[3 * k] = c[3 * i] / 255; image[3 * k + 1] = c[3 * i + 1] / 255; image[3 * k + 2] = c[3 * i + 2] / 255;
        }
      }
    }
  }
  return image;
}

/** Put an RGB float image on a canvas, scaled up without smoothing. */
export function showImage(canvas, image, w, h) {
  const small = new ImageData(w, h);
  for (let k = 0; k < w * h; k++) {
    small.data[4 * k] = clamp(image[3 * k], 0, 1) * 255;
    small.data[4 * k + 1] = clamp(image[3 * k + 1], 0, 1) * 255;
    small.data[4 * k + 2] = clamp(image[3 * k + 2], 0, 1) * 255;
    small.data[4 * k + 3] = 255;
  }
  const tmp = new OffscreenCanvas(w, h);
  tmp.getContext('2d').putImageData(small, 0, 0);
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
}

/** A top-down drawing of a map region on a canvas, with world <-> pixel conversion. */
export class TopView {
  constructor(canvas, [x0, y0, x1, y1]) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    const scale = Math.min(canvas.width / (x1 - x0), canvas.height / (y1 - y0));
    this.scale = scale;
    this.x0 = (x0 + x1) / 2 - canvas.width / scale / 2;
    this.y1 = (y0 + y1) / 2 + canvas.height / scale / 2;
    this.background = null;
  }
  px([x, y]) { return [(x - this.x0) * this.scale, (this.y1 - y) * this.scale]; }
  world(px, py) { return [px / this.scale + this.x0, this.y1 - py / this.scale]; }
  eventWorld(event) {
    const b = this.canvas.getBoundingClientRect();
    return this.world((event.clientX - b.left) * this.canvas.width / b.width, (event.clientY - b.top) * this.canvas.height / b.height);
  }
  /** Draw map points lower than `below` m, higher points last, and keep it as the background. */
  drawPoints(cloud, below = 1.0, dark = '#111') {
    const { ctx, canvas } = this;
    ctx.fillStyle = dark;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const order = [];
    for (let i = 0; i < cloud.n; i++) if (cloud.xyz[3 * i + 2] < below) order.push(i);
    order.sort((a, b) => cloud.xyz[3 * a + 2] - cloud.xyz[3 * b + 2]);
    const s = Math.max(0, Math.round(this.scale / 60));
    for (const i of order) {
      const [u0, v0] = this.px([cloud.xyz[3 * i], cloud.xyz[3 * i + 1]]).map(Math.floor);
      for (let du = -s; du <= s; du++) for (let dv = -s; dv <= s; dv++) {
        const u = u0 + du, v = v0 + dv;
        if (u < 0 || v < 0 || u >= canvas.width || v >= canvas.height) continue;
        const k = 4 * (v * canvas.width + u);
        img.data[k] = cloud.rgb[3 * i]; img.data[k + 1] = cloud.rgb[3 * i + 1]; img.data[k + 2] = cloud.rgb[3 * i + 2];
      }
    }
    ctx.putImageData(img, 0, 0);
    this.keep();
  }
  keep() { this.background = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height); }
  restore() { if (this.background) this.ctx.putImageData(this.background, 0, 0); }
  boxes(list, offset = [0, 0], fill = 'rgba(220,60,60,.35)') {
    this.ctx.fillStyle = fill;
    for (const [x0, y0, x1, y1] of list) {
      const [a, b] = this.px([x0 + offset[0], y1 + offset[1]]), [c, d] = this.px([x1 + offset[0], y0 + offset[1]]);
      this.ctx.fillRect(a, b, c - a, d - b);
    }
  }
  line(points, color, width = 2, dash = []) {
    if (points.length < 2) return;
    const { ctx } = this;
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.lineJoin = 'round';
    ctx.beginPath();
    points.forEach((p, i) => { const [u, v] = this.px(p); i ? ctx.lineTo(u, v) : ctx.moveTo(u, v); });
    ctx.stroke(); ctx.restore();
  }
  dot(p, color, r = 5, outline = '#fff') {
    const [u, v] = this.px(p);
    const { ctx } = this;
    ctx.beginPath(); ctx.arc(u, v, r, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
    if (outline) { ctx.lineWidth = 1.5; ctx.strokeStyle = outline; ctx.stroke(); }
  }
  robot(x, y, yaw, color = '#ffb020', size = 0.12) {
    const { ctx } = this;
    const [u, v] = this.px([x, y]);
    const s = size * this.scale;
    ctx.save(); ctx.translate(u, v); ctx.rotate(-yaw);
    ctx.beginPath(); ctx.moveTo(s, 0); ctx.lineTo(-s * .7, s * .6); ctx.lineTo(-s * .7, -s * .6); ctx.closePath();
    ctx.fillStyle = color; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = '#000'; ctx.stroke();
    ctx.restore();
  }
}

/** Run fn(step) on animation frames until it returns false; returns a stop function. */
export function animate(fn) {
  let alive = true, id = 0;
  const tick = () => { if (!alive) return; if (fn() === false) { alive = false; return; } id = requestAnimationFrame(tick); };
  id = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(id); };
}

export const fmt = (x, d = 2) => Number(x).toFixed(d);
