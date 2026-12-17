// 5.6: a standing G1 lifts a box from a desk with both hands.
// A port of books/physical-ai/examples/humanoid_pick.py (same model edits, same control and IK).
import { clamp } from './core.js';

export const DESK_X = 0.30, DESK_TOP = 0.72;     // box centre in front of the pelvis, desk height (m)
export const BOX = [0.12, 0.20, 0.12];           // depth, width, height the robot believes (m)
const ARM = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'];
const MODEL = 'g1_with_hands.xml', SCENE = 'scene_with_hands.xml';

/** Build the hand G1 with palm sites, the desk and the real box (width error and offset in metres). */
export async function buildPick(mj, read, { widthError = 0, offset = 0, mass = 0.3 } = {}) {
  const dec = new TextDecoder();
  let robot = dec.decode(await read(MODEL));
  const scene = dec.decode(await read(SCENE));
  // a point 8 cm along the hand from the wrist, roughly the middle of the palm
  for (const side of ['left', 'right'])
    robot = robot.replace(new RegExp(`(<body name="${side}_wrist_yaw_link"[^>]*>)`), `$1<site name="${side}_palm" pos="0.08 0 0"/>`);
  const size = [BOX[0], BOX[1] + widthError, BOX[2]];
  const extra =
    `<geom name="desk" type="box" size="0.12 0.35 ${DESK_TOP / 2}" pos="${DESK_X + 0.08} 0 ${DESK_TOP / 2}" rgba=".55 .42 .3 1"/>` +
    `<body name="box" pos="${DESK_X} ${offset} ${DESK_TOP + size[2] / 2}"><freejoint/>` +
    `<geom type="box" size="${size.map(v => v / 2).join(' ')}" mass="${mass}" friction="1 .005 .0001" rgba=".9 .4 .1 1"/></body>`;
  const i = scene.lastIndexOf('</worldbody>');
  const vfs = new mj.MjVFS();
  const meshes = [...robot.matchAll(/file="([^"]+)"/g)].map(m => m[1]);
  for (const f of new Set(meshes)) vfs.addBuffer(f, await read(f));
  vfs.addBuffer(MODEL, new TextEncoder().encode(robot));
  const model = mj.MjModel.from_xml_string(scene.slice(0, i) + extra + scene.slice(i), vfs);
  vfs.delete();
  const data = new mj.MjData(model);
  mj.mj_resetDataKeyframe(model, data, mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY.value, 'stand'));
  const boxBody = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, 'box');
  const start = model.jnt_qposadr[model.body_jntadr[boxBody]];
  [DESK_X, offset, DESK_TOP + size[2] / 2, 1, 0, 0, 0].forEach((v, k) => { data.qpos[start + k] = v; });
  mj.mj_forward(model, data);
  return { model, data, boxBody, size };
}

/** Solve A x = b for a small dense system (Gaussian elimination with partial pivoting). */
function solve(A, b, n) {
  const M = A.slice(), x = b.slice();
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r * n + c]) > Math.abs(M[p * n + c])) p = r;
    if (p !== c) { for (let k = 0; k < n; k++) [M[c * n + k], M[p * n + k]] = [M[p * n + k], M[c * n + k]]; [x[c], x[p]] = [x[p], x[c]]; }
    for (let r = c + 1; r < n; r++) {
      const f = M[r * n + c] / M[c * n + c];
      for (let k = c; k < n; k++) M[r * n + k] -= f * M[c * n + k];
      x[r] -= f * x[c];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = x[r];
    for (let k = r + 1; k < n; k++) s -= M[r * n + k] * x[k];
    x[r] = s / M[r * n + r];
  }
  return x;
}
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export class Pick {
  /** One run of the book's plan; call step() until done. */
  constructor(mj, built, { useCom = true } = {}) {
    Object.assign(this, built, { mj, useCom });
    const { model, data } = this;
    const id = (type, name) => mj.mj_name2id(model, mj.mjtObj[type].value, name);
    const nu = model.nu;
    this.joints = Array.from({ length: nu }, (_, a) => model.actuator_trnid[2 * a]);
    this.qadr = this.joints.map(j => model.jnt_qposadr[j]);
    this.vadr = this.joints.map(j => model.jnt_dofadr[j]);
    this.target = this.qadr.map(a => data.qpos[a]);
    this.ankles = ['left', 'right'].map(s => id('mjOBJ_ACTUATOR', `${s}_ankle_pitch_joint`));
    this.feet = ['left', 'right'].map(s => id('mjOBJ_BODY', `${s}_ankle_roll_link`));
    this.arms = Object.fromEntries(['left', 'right'].map(s => [s, ARM.map(n => id('mjOBJ_ACTUATOR', `${s}_${n}_joint`))]));
    this.sites = Object.fromEntries(['left', 'right'].map(s => [s, id('mjOBJ_SITE', `${s}_palm`)]));
    this.previousCom = null;
    this.phase = 'stand';
    this.startZ = null;
    this.run = this.plan();
  }
  pitch() {
    const q = this.data.qpos, [w, x, y, z] = [q[3], q[4], q[5], q[6]];
    return Math.atan2(2 * (w * y - x * z), 1 - 2 * (y * y + z * z));
  }
  /** Hold the joint targets; tilt both ankles to keep the body upright and the centre of mass over the feet. */
  hold(target) {
    const { mj, model } = this, data = this.data;
    const com = data.subtree_com[3 * 1 + 0];
    const velocity = this.previousCom === null ? 0 : (com - this.previousCom) / model.opt.timestep;
    this.previousCom = com;
    let correction = this.pitch() + 0.08 * data.qvel[4];
    if (this.useCom) {
      const feet = (data.xpos[3 * this.feet[0]] + data.xpos[3 * this.feet[1]]) / 2 + 0.03;
      correction += 4 * (com - feet) + 0.8 * velocity;
    }
    const control = target.slice();
    for (const a of this.ankles) control[a] += clamp(correction, -0.35, 0.35);
    const ctrl = this.data.ctrl;
    for (let a = 0; a < control.length; a++) ctrl[a] = control[a];
    mj.mj_step(model, this.data);
  }
  /** Arm angles that put the palm at goal, fingers forward and palm facing the box (IK). */
  solveArm(side, goal, joints) {
    const { mj, model } = this;
    const probe = new mj.MjData(model);
    const nq = model.nq, nv = model.nv;
    for (let k = 0; k < nq; k++) probe.qpos[k] = this.data.qpos[k];
    this.qadr.forEach((a, k) => { probe.qpos[a] = joints[k]; });
    const site = this.sites[side], sign = side === 'left' ? -1 : 1;
    const wanted = [[1, 0, 0], cross([0, sign, 0], [1, 0, 0]), [0, sign, 0]];   // columns
    const actuators = this.arms[side];
    const jp = new mj.DoubleBuffer(3 * nv), jr = new mj.DoubleBuffer(3 * nv);
    try {
      for (let it = 0; it < 300; it++) {
        mj.mj_kinematics(model, probe);
        mj.mj_comPos(model, probe);
        const R = probe.site_xmat, p = probe.site_xpos;
        const turn = [0, 0, 0];
        for (let i = 0; i < 3; i++) {
          const c = cross([R[9 * site + i], R[9 * site + 3 + i], R[9 * site + 6 + i]], wanted[i]);
          for (let k = 0; k < 3; k++) turn[k] += 0.5 * c[k];
        }
        const error = [goal[0] - p[3 * site], goal[1] - p[3 * site + 1], goal[2] - p[3 * site + 2], 0.3 * turn[0], 0.3 * turn[1], 0.3 * turn[2]];
        if (Math.hypot(...error) < 1e-4) break;
        mj.mj_jacSite(model, probe, jp, jr, site);
        const P = jp.GetView(), Q = jr.GetView(), n = actuators.length;
        const J = new Float64Array(6 * n);
        actuators.forEach((a, c) => {
          const v = this.vadr[a];
          for (let r = 0; r < 3; r++) { J[r * n + c] = P[r * nv + v]; J[(r + 3) * n + c] = 0.3 * Q[r * nv + v]; }
        });
        const JJ = new Float64Array(36);
        for (let r = 0; r < 6; r++) for (let s = 0; s < 6; s++) {
          let sum = r === s ? 1e-3 : 0;
          for (let c = 0; c < n; c++) sum += J[r * n + c] * J[s * n + c];
          JJ[r * 6 + s] = sum;
        }
        const y = solve(JJ, error, 6);
        actuators.forEach((a, c) => {
          let dq = 0;
          for (let r = 0; r < 6; r++) dq += J[r * n + c] * y[r];
          const q = this.qadr[a], j = this.joints[a];
          probe.qpos[q] = clamp(probe.qpos[q] + dq, model.jnt_range[2 * j], model.jnt_range[2 * j + 1]);
        });
      }
      return this.qadr.map(a => probe.qpos[a]);
    } finally { jp.delete(); jr.delete(); probe.delete(); }
  }
  *moveHands(left, right, seconds) {
    const start = this.target.slice();
    const goal = this.solveArm('right', right, this.solveArm('left', left, start));
    const steps = Math.round(seconds / this.model.opt.timestep);
    for (let k = 0; k < steps; k++) {
      const a = Math.min(1, (k + 1) / (0.7 * steps)), s = 3 * a * a - 2 * a ** 3;
      this.hold(start.map((v, i) => v + (goal[i] - v) * s));
      yield;
    }
    this.target = goal;
  }
  *plan() {
    for (let k = 0, n = Math.round(1 / this.model.opt.timestep); k < n; k++) { this.hold(this.target); yield; }
    this.startZ = this.data.xpos[3 * this.boxBody + 2];
    const centre = [DESK_X, 0, DESK_TOP + BOX[2] / 2];   // where the robot believes the box is
    const squeeze = BOX[1] / 2 + 0.035 - 0.03, open = BOX[1] / 2 + 0.095;
    const steps = [['raise', open, 0.15, 3], ['open', open, 0, 1.5], ['squeeze', squeeze, 0, 1], ['lift', squeeze, 0.15, 1.5], ['hold', squeeze, 0.15, 2]];
    for (const [name, half, up, seconds] of steps) {
      this.phase = name;
      yield* this.moveHands([centre[0], centre[1] + half, centre[2] + up], [centre[0], centre[1] - half, centre[2] + up], seconds);
    }
    this.phase = 'done';
  }
  /** Advance one physics step; false once the plan is over. */
  step() { return !this.run.next().done; }
  get lifted() { return this.startZ === null ? 0 : this.data.xpos[3 * this.boxBody + 2] - this.startZ; }
  result() {
    const d = this.data, b = 3 * this.boxBody;
    return { box_lifted_m: +this.lifted.toFixed(3), held: this.lifted > 0.08,
      box_final_m: [d.xpos[b], d.xpos[b + 1], d.xpos[b + 2]].map(v => +v.toFixed(3)),
      pelvis_height_m: +d.qpos[2].toFixed(3), standing_at_end: d.qpos[2] > 0.65 };
  }
}
