// three.js drawing for the Part 5 labs: the hall's points, robot meshes from site_robots.py,
// lines on the floor and a camera that follows the robot.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { DATA, bytes, json } from './core.js';

export class View {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0e1013);
    this.camera = new THREE.PerspectiveCamera(50, 4 / 3, 0.05, 100);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.6); sun.position.set(3, -2, 6); this.scene.add(sun);
    this.lines = new THREE.Group(); this.scene.add(this.lines);
    this.robot = null; this.follow = true; this.followed = new THREE.Vector3();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.raycaster = new THREE.Raycaster();
  }
  resize() {
    const w = this.canvas.clientWidth, h = Math.round(w * 3 / 4);
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }
  async hall(info, cloud, below = 1.8) {
    const keep = [];
    for (let i = 0; i < cloud.n; i++) if (cloud.xyz[3 * i + 2] < below) keep.push(i);
    const xyz = new Float32Array(keep.length * 3), rgb = new Uint8Array(keep.length * 3);
    keep.forEach((i, j) => { for (let a = 0; a < 3; a++) { xyz[3 * j + a] = cloud.xyz[3 * i + a]; rgb[3 * j + a] = cloud.rgb[3 * i + a]; } });
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(xyz, 3));
    g.setAttribute('color', new THREE.BufferAttribute(rgb, 3, true));
    this.scene.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.025, vertexColors: true })));
  }
  /** Load a robot's look; bodies are moved by update(data). */
  async loadRobot(name) {
    if (this.robot) this.scene.remove(this.robot.group);
    const info = await json(`robots/${name}/visual.json`);
    const blob = await bytes(`robots/${name}/visual.bin`);
    const group = new THREE.Group(), bodies = new Map();
    for (const g of info.geoms) {
      const vert = new Float32Array(blob.buffer, g.vert[0], g.vert[1] * 3);
      const face = new Uint32Array(blob.buffer, g.face[0], g.face[1] * 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(vert, 3));
      geo.setIndex(new THREE.BufferAttribute(face, 1));
      geo.computeVertexNormals();
      const [r, gg, b] = g.rgba;
      const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: new THREE.Color(r, gg, b), roughness: 0.6, metalness: 0.1, flatShading: true }));
      if (!bodies.has(g.body)) { const o = new THREE.Group(); bodies.set(g.body, o); group.add(o); }
      bodies.get(g.body).add(mesh);
    }
    this.scene.add(group);
    this.robot = { group, bodies };
  }
  /** Stand the robot's world at (x, y) turned by yaw in the hall (its bodies keep their own frame). */
  place(x, y, yaw) { this.robot.group.position.set(x, y, 0); this.robot.group.rotation.set(0, 0, yaw); }
  /** Draw a box in the robot's frame; with a body id it moves with that body in update(). */
  robotBox(size, color, body = null, pos = [0, 0, 0]) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(...size), new THREE.MeshStandardMaterial({ color, roughness: 0.7 }));
    if (body === null) { m.position.set(...pos); this.robot.group.add(m); return m; }
    const o = new THREE.Group(); o.add(m); this.robot.group.add(o); this.robot.bodies.set(body, o);
    return m;
  }
  update(data, root = 1) {
    if (!this.robot) return;
    const xpos = data.xpos, xquat = data.xquat;
    for (const [b, o] of this.robot.bodies) {
      o.position.set(xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2]);
      o.quaternion.set(xquat[4 * b + 1], xquat[4 * b + 2], xquat[4 * b + 3], xquat[4 * b]);
    }
    const p = new THREE.Vector3(xpos[3 * root], xpos[3 * root + 1], xpos[3 * root + 2] * 0.6);
    if (this.follow) {
      const shift = p.clone().sub(this.followed);
      this.camera.position.add(shift); this.controls.target.add(shift);
    }
    this.followed.copy(p);
  }
  aim(target, from) {
    this.controls.target.set(...target);
    this.camera.position.set(...from);
    this.followed.set(...target);
  }
  setLines(list) {
    this.lines.clear();
    for (const { points, color, width = 3, z = 0.03 } of list) {
      if (points.length < 2) continue;
      const g = new THREE.BufferGeometry().setFromPoints(points.map(p => new THREE.Vector3(p[0], p[1], z)));
      this.lines.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color, linewidth: width })));
    }
  }
  box([x0, y0, x1, y1], height, color) {
    const m = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, y1 - y0, height), new THREE.MeshStandardMaterial({ color }));
    m.position.set((x0 + x1) / 2, (y0 + y1) / 2, height / 2);
    this.scene.add(m);
    return m;
  }
  marker(p, color) {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.02, 24), new THREE.MeshBasicMaterial({ color }));
    m.rotation.x = Math.PI / 2; m.position.set(p[0], p[1], 0.02);
    this.lines.add(m);
  }
  /** The floor point under a click, or null. */
  floorAt(event) {
    const b = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((event.clientX - b.left) / b.width) * 2 - 1, -((event.clientY - b.top) / b.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = new THREE.Vector3();
    return this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), hit) ? [hit.x, hit.y] : null;
  }
  render() { this.controls.update(); this.renderer.render(this.scene, this.camera); }
}

export const robotFile = name => async file => bytes(`robots/${name}/${file}`);
