// Part 5 in the browser: the Go2 trot and the G1 walking policy, run in MuJoCo's own
// WebAssembly build (@mujoco/mujoco, the same 4.0.1 as the book's Python).
// Ported from legged_robots.py and humanoid_walk.py. Runs in browsers and in Node.
import { plan, wrap, clamp, dist } from './core.js';

export const MUJOCO_URL = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@4.0.1/mujoco.js';

export async function loadMujoco(url = MUJOCO_URL) {
  const module = await import(url);
  return module.default();
}

/**
 * Compile a robot folder written by site_robots.py, with extra world geoms (XML) appended
 * to the scene's worldbody. read(name) returns the file's bytes (Uint8Array).
 */
export async function compile(mj, read, sceneFile, modelFile, extraGeoms = '') {
  const vfs = new mj.MjVFS();
  const modelXml = new TextDecoder().decode(await read(modelFile));
  for (const [, file] of modelXml.matchAll(/<mesh\b[^>]*file="([^"]+)"/g)) vfs.addBuffer(file, await read(file));
  vfs.addBuffer(modelFile, await read(modelFile));
  let scene = new TextDecoder().decode(await read(sceneFile));
  scene = scene.replace(/<\/worldbody>(?![\s\S]*<\/worldbody>)/, `${extraGeoms}\n</worldbody>`);
  const model = mj.MjModel.from_xml_string(scene, vfs);
  return model;
}

export function boxGeoms(boxes, height, prefix = 'blocked') {
  return boxes.map(([x0, y0, x1, y1], i) =>
    `<geom name="${prefix}${i}" type="box" size="${(x1 - x0) / 2} ${(y1 - y0) / 2} ${height / 2}" ` +
    `pos="${(x0 + x1) / 2} ${(y0 + y1) / 2} ${height / 2}" rgba="0 0 0 0"/>`).join('\n');
}

function yaw(q, a = 3) {
  const w = q[a], x = q[a + 1], y = q[a + 2], z = q[a + 3];
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
}

/** Geom ids whose names start with one of the prefixes. */
function namedGeoms(mj, model, prefixes) {
  const ids = new Set();
  for (let g = 0; g < model.ngeom; g++) {
    const name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM.value, g);
    if (name && prefixes.some(p => name.startsWith(p))) ids.add(g);
  }
  return ids;
}

function touches(data, ids) {
  for (let i = 0; i < data.ncon; i++) {
    const c = data.contact.get(i);
    const hit = ids.has(c.geom1) || ids.has(c.geom2);
    c.delete?.();
    if (hit) return true;
  }
  return false;
}

/* ---------------- Go2 ---------------- */

/** legged_robots.go2_control: trot; a longer stride on one side turns the dog. */
export function go2Control(model, data, home, left, right = left) {
  const link = 0.213, height = 2 * link * Math.cos(0.9);
  const t = data.time, phase = 2 * Math.PI * 2.5 * t, ramp = clamp(t - 0.35, 0, 1);
  const target = home.slice();
  const moving = left !== 0 || right !== 0;
  [0, Math.PI, Math.PI, 0].forEach((shift, leg) => {
    const a = phase + shift, stride = leg % 2 ? right : left;
    const x = -stride * ramp * Math.cos(a);
    const z = moving ? height - 0.06 * ramp * Math.max(0, Math.sin(a - 0.6)) : height;
    const knee = -Math.acos(clamp((x * x + z * z) / (2 * link * link) - 1, -1, 1));
    target[3 * leg + 1] = -Math.atan2(x, z) - knee / 2;
    target[3 * leg + 2] = knee;
  });
  const q = data.qpos, v = data.qvel, c = data.ctrl, range = model.actuator_ctrlrange;
  for (let i = 0; i < model.nu; i++) c[i] = clamp(80 * (target[i] - q[7 + i]) - 2 * v[6 + i], range[2 * i], range[2 * i + 1]);
}

export function go2Home(model, data) {
  const home = [];
  for (let i = 0; i < model.nu; i++) home.push(data.qpos[model.jnt_qposadr[model.actuator_trnid[2 * i]]]);
  return home;
}

/** The dog of 5.4: walk a planned route through the hall, stepping one 2 ms tick at a time. */
export class Go2Walk {
  constructor(mj, model, route, { start, stride = 0.07, gain = 1.5, reach = 0.25 }) {
    Object.assign(this, { mj, model, route, stride, gain, reach });
    const data = this.data = new mj.MjData(model);
    mj.mj_resetDataKeyframe(model, data, 0);
    const [x, y, h] = start;
    data.qpos[0] = x; data.qpos[1] = y;
    data.qpos[3] = Math.cos(h / 2); data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = Math.sin(h / 2);
    this.home = go2Home(model, data);
    this.blocked = namedGeoms(mj, model, ['blocked']);
    this.step_ = 0; this.waypoint = 0; this.strides = [stride, stride];
    this.trace = [[x, y]]; this.bumps = 0; this.reached = false; this.done = false;
    this.update = Math.round(0.1 / model.opt.timestep);
  }
  step() {
    const { data, model, mj } = this;
    if (this.step_ % this.update === 0) {
      const p = [data.qpos[0], data.qpos[1]];
      this.trace.push(p);
      while (dist(p, this.route[this.waypoint]) < this.reach) {
        if (this.waypoint === this.route.length - 1) { this.reached = true; break; }
        this.waypoint++;
      }
      if (this.reached) { this.done = true; return; }
      const target = this.route[this.waypoint];
      const error = wrap(Math.atan2(target[1] - p[1], target[0] - p[0]) - yaw(data.qpos));
      const turn = clamp(this.gain * error, -1, 1);
      this.strides = [this.stride * (1 - turn), this.stride * (1 + turn)];
    }
    go2Control(model, data, this.home, ...this.strides);
    mj.mj_step(model, data);
    if (touches(data, this.blocked)) this.bumps++;
    this.step_++;
  }
  walked() {   // 記録した点を結んだ長さに、最後の点から今の位置までを足す
    const t = this.trace, q = this.data.qpos;
    return t.reduce((s, p, i) => i ? s + dist(p, t[i - 1]) : 0, 0) + dist(t[t.length - 1], [q[0], q[1]]);
  }
}

/* ---------------- G1 ---------------- */

/** humanoid_walk.WalkingPolicy: LSTM(47->64) -> Linear(64,32) -> ELU -> Linear(32,12). */
export class WalkingPolicy {
  constructor(manifest, weights) {
    const values = new Float32Array(weights.buffer, weights.byteOffset, weights.byteLength / 4);
    const t = {};
    for (const e of manifest.weights.tensors) {
      const size = e.shape.reduce((a, b) => a * b, 1);
      t[e.name] = { v: values.subarray(e.offset_f32, e.offset_f32 + size), shape: e.shape };
    }
    this.wi = t['memory.weight_ih_l0'].v; this.wh = t['memory.weight_hh_l0'].v;
    this.bias = new Float32Array(256).map((_, i) => t['memory.bias_ih_l0'].v[i] + t['memory.bias_hh_l0'].v[i]);
    this.l0 = [t['actor.0.weight'].v, t['actor.0.bias'].v]; this.l1 = [t['actor.2.weight'].v, t['actor.2.bias'].v];
    this.contract = manifest.deployment;
    this.reset();
  }
  // LSTMの記憶を消す。歩かせるたびに呼ばないと、前回の歩行の記憶が残って結果が変わる
  reset() { this.hidden = new Float32Array(64); this.cell = new Float32Array(64); }
  act(obs) {
    // float32 arithmetic, as the NumPy version computes in float32
    const f = Math.fround, gates = new Float32Array(256);
    for (let r = 0; r < 256; r++) {
      let s = 0;
      for (let c = 0; c < 47; c++) s = f(s + f(this.wi[r * 47 + c] * obs[c]));
      let s2 = 0;
      for (let c = 0; c < 64; c++) s2 = f(s2 + f(this.wh[r * 64 + c] * this.hidden[c]));
      gates[r] = f(f(s + s2) + this.bias[r]);
    }
    const sig = x => 1 / (1 + Math.exp(-x));
    for (let k = 0; k < 64; k++) {
      const i = gates[k], fg = gates[64 + k], g = gates[128 + k], o = gates[192 + k];
      this.cell[k] = sig(fg) * this.cell[k] + sig(i) * Math.tanh(g);
      this.hidden[k] = sig(o) * Math.tanh(this.cell[k]);
    }
    const [w0, b0] = this.l0, [w1, b1] = this.l1;
    const x = new Float32Array(32), out = new Float32Array(12);
    for (let r = 0; r < 32; r++) { let s = 0; for (let c = 0; c < 64; c++) s = f(s + f(w0[r * 64 + c] * this.hidden[c])); s = f(s + b0[r]); x[r] = s > 0 ? s : Math.expm1(s); }
    for (let r = 0; r < 12; r++) { let s = 0; for (let c = 0; c < 32; c++) s = f(s + f(w1[r * 32 + c] * x[c])); out[r] = f(s + b1[r]); }
    return out;
  }
}

export const DESK = { size: [0.24, 0.7, 0.72], centre: 0.38, approach: 0.8 };
export const ahead = ([x, y, h], d) => [x + d * Math.cos(h), y + d * Math.sin(h)];
export function deskBox(stand) {
  const h = stand[2], [cx, cy] = ahead(stand, DESK.centre);
  const hx = Math.abs(DESK.size[0] * Math.cos(h)) / 2 + Math.abs(DESK.size[1] * Math.sin(h)) / 2;
  const hy = Math.abs(DESK.size[0] * Math.sin(h)) / 2 + Math.abs(DESK.size[1] * Math.cos(h)) / 2;
  return [cx - hx, cy - hy, cx + hx, cy + hy];
}
export function deskGeom(desk) {
  const [x0, y0, x1, y1] = desk;
  return `<geom name="desk" type="box" size="${(x1 - x0) / 2} ${(y1 - y0) / 2} ${DESK.size[2] / 2}" pos="${(x0 + x1) / 2} ${(y0 + y1) / 2} ${DESK.size[2] / 2}" rgba="0.55 0.42 0.3 1"/>`;
}

/** humanoid_walk.run's route: plan to 0.8 m behind the stand point, then walk straight in. */
export function g1Route(scene, origin, start, stand) {
  const desk = deskBox(stand);
  const local = ([a, b, c, d]) => [a - origin[0], b - origin[1], c - origin[0], d - origin[1]];
  const approach = ahead(stand, -DESK.approach);
  const route = plan({ ...scene, obstacles: [...scene.obstacles, local(desk)] },
    [start[0] - origin[0], start[1] - origin[1]], [approach[0] - origin[0], approach[1] - origin[1]]);
  return [...route.slice(0, -2).map(p => [p[0] + origin[0], p[1] + origin[1]]), approach, [stand[0], stand[1]]];
}

/** The humanoid of 5.5, stepping one 2 ms tick at a time. */
export class G1Walk {
  constructor(mj, model, policy, route, { start, stand, speed = 0.5, reach = 0.2, wait = 3 }) {
    Object.assign(this, { mj, model, policy, route, stand, speed, reach, wait });
    policy.reset();
    const c = this.contract = policy.contract;
    model.opt.timestep = c.physics_dt_s;
    const data = this.data = new mj.MjData(model);
    const [x, y, h] = start;
    data.qpos[0] = x; data.qpos[1] = y; data.qpos[2] = 0.8;
    data.qpos[3] = Math.cos(h / 2); data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = Math.sin(h / 2);
    mj.mj_forward(model, data);
    this.default = Float32Array.from(c.default_joint_rad);
    this.action = new Float32Array(12); this.target = Float32Array.from(this.default);
    this.obs = new Float32Array(47); this.command = new Float32Array(3);
    this.furniture = namedGeoms(mj, model, ['blocked', 'desk']);
    this.k = 0; this.waypoint = 0; this.phase = 'walk'; this.bumps = 0; this.lowest = 9;
    this.arrivedAt = null; this.arrivedXY = null; this.trace = [[x, y]]; this.done = false;
  }
  step() {
    const { mj, model, data, contract: c } = this;
    {
      const q = data.qpos, v = data.qvel, ctrl = data.ctrl;
      for (let i = 0; i < 12; i++) ctrl[i] = (this.target[i] - q[7 + i]) * c.kp_nm_per_rad[i] - v[6 + i] * c.kd_nm_s_per_rad[i];
    }
    mj.mj_step(model, data);
    const q = data.qpos, v = data.qvel;   // read the views again: a step can move WebAssembly memory
    if (touches(data, this.furniture)) this.bumps++;
    this.k++;
    if (this.k % c.control_decimation) return;
    const p = [q[0], q[1]], heading = yaw(q);
    if (this.k % (5 * c.control_decimation) === 0) this.trace.push(p);
    this.lowest = Math.min(this.lowest, q[2]);
    const cmd = this.command;
    if (this.phase === 'walk') {
      while (dist(p, this.route[this.waypoint]) < this.reach && this.waypoint < this.route.length - 1) this.waypoint++;
      const goal = this.route[this.waypoint];
      const error = wrap(Math.atan2(goal[1] - p[1], goal[0] - p[0]) - heading);
      const d = dist(p, goal);
      if (this.waypoint === this.route.length - 1 && d < this.reach) { this.phase = 'turn'; cmd.fill(0); }
      else { cmd[0] = this.speed * Math.max(0, Math.cos(error)) * Math.min(1, d / 0.4 + 0.3); cmd[1] = 0; cmd[2] = clamp(2 * error, -0.8, 0.8); }
    }
    if (this.phase === 'turn') {
      const error = wrap(this.stand[2] - heading);
      cmd[0] = 0; cmd[1] = 0; cmd[2] = clamp(2 * error, -0.6, 0.6);
      if (Math.abs(error) < 5 * Math.PI / 180) { this.phase = 'stop'; this.arrivedAt = data.time; this.arrivedXY = p; cmd.fill(0); }
    }
    if (this.phase === 'stop' && data.time - this.arrivedAt > this.wait) { this.done = true; return; }
    const phase = (this.k * model.opt.timestep) % c.gait_period_s / c.gait_period_s;
    const o = this.obs, w = q[3], x = q[4], y = q[5], z = q[6];
    for (let i = 0; i < 3; i++) o[i] = v[3 + i] * c.angular_velocity_scale;
    o[3] = 2 * (-z * x + w * y); o[4] = -2 * (z * y + w * x); o[5] = 1 - 2 * (w * w + z * z);
    for (let i = 0; i < 3; i++) o[6 + i] = cmd[i] * c.command_scale[i];
    for (let i = 0; i < 12; i++) { o[9 + i] = q[7 + i] - this.default[i]; o[21 + i] = v[6 + i] * c.joint_velocity_scale; o[33 + i] = this.action[i]; }
    o[45] = Math.sin(2 * Math.PI * phase); o[46] = Math.cos(2 * Math.PI * phase);
    this.action = this.policy.act(o);
    for (let i = 0; i < 12; i++) this.target[i] = Math.fround(Math.fround(this.action[i] * c.action_scale) + this.default[i]);
  }
  walked() {   // 記録した点を結んだ長さに、最後の点から今の位置までを足す
    const t = this.trace, q = this.data.qpos;
    return t.reduce((s, p, i) => i ? s + dist(p, t[i - 1]) : 0, 0) + dist(t[t.length - 1], [q[0], q[1]]);
  }
}
