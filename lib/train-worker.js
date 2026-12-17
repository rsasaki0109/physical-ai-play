// Train learn_drive.py's network (2304 -> 64 tanh -> 2) with Adam, off the page's thread.
import { rng as makeRng } from './core.js';
import { cameraEffects } from './room.js';

const HIDDEN = 64;

self.onmessage = ({ data }) => {
  const { images, commands, count, inputs, steps, batch, augment, scale } = data;
  const r = makeRng(1);
  const x = new Float32Array(images), y = new Float32Array(commands);
  const mean = new Float32Array(inputs), spread = new Float32Array(inputs);
  for (let n = 0; n < count; n++) for (let i = 0; i < inputs; i++) mean[i] += x[n * inputs + i] / count;
  for (let n = 0; n < count; n++) for (let i = 0; i < inputs; i++) spread[i] += (x[n * inputs + i] - mean[i]) ** 2 / count;
  for (let i = 0; i < inputs; i++) spread[i] = Math.sqrt(spread[i]) + 0.05;
  const norm = (src, dst) => { for (let i = 0; i < inputs; i++) dst[i] = (src[i] - mean[i]) / spread[i]; };

  const w1 = new Float32Array(inputs * HIDDEN).map(() => r.normal(0, 1 / Math.sqrt(inputs)));
  const b1 = new Float32Array(HIDDEN), w2 = new Float32Array(HIDDEN * 2).map(() => r.normal(0, 1 / Math.sqrt(HIDDEN))), b2 = new Float32Array(2);
  const params = [w1, b1, w2, b2];
  const m1 = params.map(p => new Float32Array(p.length)), m2 = params.map(p => new Float32Array(p.length));
  const grads = params.map(p => new Float32Array(p.length));

  const order = Array.from({ length: count }, (_, i) => i);
  for (let i = count - 1; i > 0; i--) { const j = Math.floor(r.uniform() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  const check = order.slice(0, Math.floor(count / 10)), learn = order.slice(Math.floor(count / 10));

  const xin = new Float32Array(batch * inputs), hid = new Float32Array(batch * HIDDEN), out = new Float32Array(batch * 2);
  const g = new Float32Array(batch * 2), gh = new Float32Array(batch * HIDDEN);
  function forward(rows, n) {
    for (let b = 0; b < n; b++) {
      for (let j = 0; j < HIDDEN; j++) hid[b * HIDDEN + j] = b1[j];
      for (let i = 0; i < inputs; i++) {
        const v = rows[b * inputs + i];
        if (v === 0) continue;
        const base = i * HIDDEN, hb = b * HIDDEN;
        for (let j = 0; j < HIDDEN; j++) hid[hb + j] += v * w1[base + j];
      }
      for (let j = 0; j < HIDDEN; j++) hid[b * HIDDEN + j] = Math.tanh(hid[b * HIDDEN + j]);
      for (let k = 0; k < 2; k++) { let s = b2[k]; for (let j = 0; j < HIDDEN; j++) s += hid[b * HIDDEN + j] * w2[j * 2 + k]; out[b * 2 + k] = s; }
    }
  }
  function heldOut() {
    let e = 0, n = 0;
    for (let s = 0; s < check.length; s += batch) {
      const rows = check.slice(s, s + batch);
      rows.forEach((idx, b) => norm(x.subarray(idx * inputs, (idx + 1) * inputs), xin.subarray(b * inputs, (b + 1) * inputs)));
      forward(xin, rows.length);
      rows.forEach((idx, b) => { for (let k = 0; k < 2; k++) { e += (out[b * 2 + k] - y[idx * 2 + k] / scale[k]) ** 2; n++; } });
    }
    return e / n;
  }
  const t0 = performance.now();
  const raw = new Float32Array(inputs);
  for (let step = 1; step <= steps; step++) {
    const rows = Array.from({ length: batch }, () => learn[Math.floor(r.uniform() * learn.length)]);
    rows.forEach((idx, b) => {
      let src = x.subarray(idx * inputs, (idx + 1) * inputs);
      if (augment) { raw.set(cameraEffects(src, r)); src = raw; }
      norm(src, xin.subarray(b * inputs, (b + 1) * inputs));
    });
    forward(xin, batch);
    for (const gr of grads) gr.fill(0);
    const [gw1, gb1, gw2, gb2] = grads;
    rows.forEach((idx, b) => {
      for (let k = 0; k < 2; k++) g[b * 2 + k] = 2 * (out[b * 2 + k] - y[idx * 2 + k] / scale[k]) / batch;
      for (let j = 0; j < HIDDEN; j++) {
        const h = hid[b * HIDDEN + j];
        gh[b * HIDDEN + j] = (g[b * 2] * w2[j * 2] + g[b * 2 + 1] * w2[j * 2 + 1]) * (1 - h * h);
        gw2[j * 2] += h * g[b * 2]; gw2[j * 2 + 1] += h * g[b * 2 + 1];
        gb1[j] += gh[b * HIDDEN + j];
      }
      gb2[0] += g[b * 2]; gb2[1] += g[b * 2 + 1];
      for (let i = 0; i < inputs; i++) {
        const v = xin[b * inputs + i];
        if (v === 0) continue;
        const base = i * HIDDEN, hb = b * HIDDEN;
        for (let j = 0; j < HIDDEN; j++) gw1[base + j] += v * gh[hb + j];
      }
    });
    for (let i = 0; i < w1.length; i++) gw1[i] += 1e-4 * w1[i];
    for (let i = 0; i < w2.length; i++) gw2[i] += 1e-4 * w2[i];
    const c1 = 1 - 0.9 ** step, c2 = 1 - 0.999 ** step;
    params.forEach((p, q) => {
      const gp = grads[q], a = m1[q], s = m2[q];
      for (let i = 0; i < p.length; i++) {
        a[i] = 0.9 * a[i] + 0.1 * gp[i];
        s[i] = 0.999 * s[i] + 0.001 * gp[i] * gp[i];
        p[i] -= 1e-3 * (a[i] / c1) / (Math.sqrt(s[i] / c2) + 1e-8);
      }
    });
    if (step % Math.max(1, Math.floor(steps / 10)) === 0 || step === steps)
      postMessage({ progress: step / steps, step, error: heldOut(), seconds: (performance.now() - t0) / 1000 });
  }
  postMessage({ done: true, w1, b1, w2, b2, mean, spread });
};
