/* Fast Eyes world view: a map of the room that builds up as the arm looks around.
   Each reading of the 8x8 time-of-flight sensor on the wrist is a ray from the sensor (its pose from the arm's measured
   joint angles) to a surface. The cell where the ray ends gains evidence of being occupied, the cells it passes through
   gain evidence of being free (log-odds, as in OctoMap), so the map keeps what is there and forgets what moved away.
   Occupied cells are drawn as small cubes coloured by height (or by the wrist camera's colour when given).
   Plain JavaScript, no library besides three.js. */
import * as THREE from 'three';

const HIT = 0.85, MISS = -0.4, LMIN = -2.0, LMAX = 3.5, OCC = 0.6;   // log-odds steps, clamps, occupied threshold

export class VoxelMap {
  constructor(scene, W3, { voxel = 0.04, max = 40000 } = {}) {
    this.scene = scene; this.W3 = W3; this.v = voxel; this.max = max;
    this.cells = new Map();             // key "i,j,k" -> { l (log-odds), r, g, b (colour sum), n (colour samples), t (last hit) }
    this.rays = 0; this.dirty = false; this.lastRender = 0;
    const g = new THREE.BoxGeometry(voxel * 0.92, voxel * 0.92, voxel * 0.92);
    this.mesh = new THREE.InstancedMesh(g, new THREE.MeshStandardMaterial({ roughness: 0.85, metalness: 0, transparent: true, opacity: 0.9 }), max);
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage); this.mesh.count = 0; this.mesh.frustumCulled = false;
    this.mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(3 * max), 3);
    scene.add(this.mesh);
    this.live = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 0.022, color: 0xf59e0b, sizeAttenuation: true }));
    this.live.frustumCulled = false; scene.add(this.live);
  }
  key(p) { const v = this.v; return `${Math.floor(p[0] / v)},${Math.floor(p[1] / v)},${Math.floor(p[2] / v)}`; }
  cell(k) { let c = this.cells.get(k); if (!c) { c = { l: 0, r: 0, g: 0, b: 0, n: 0, t: 0 }; this.cells.set(k, c); } return c; }
  /* One reading: rays from `origin` (world, metres) to each of `points`; `colors` (0-1 rgb) optional, one per point;
     `maxFree` (m) limits how far free space is carved (no reading beyond it means nothing about further cells). */
  integrate(origin, points, colors, t = performance.now(), maxFree = 3.0) {
    const v = this.v;
    for (let i = 0; i < points.length; i++) {
      const p = points[i], d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]], L = Math.hypot(d[0], d[1], d[2]);
      if (!(L > 0.02)) continue;
      const end = this.key(p), steps = Math.floor(Math.min(L, maxFree) / (v * 0.7));
      for (let s = 1; s < steps; s++) {                // free space along the ray, stopping a cell short of the hit
        const f = s * v * 0.7 / L; if (f * L > L - v) break;
        const k = this.key([origin[0] + d[0] * f, origin[1] + d[1] * f, origin[2] + d[2] * f]);
        if (k === end) break;
        const c = this.cells.get(k); if (c) c.l = Math.max(LMIN, c.l + MISS);
      }
      const c = this.cell(end); c.l = Math.min(LMAX, c.l + HIT); c.t = t;
      if (colors && colors[i]) { c.r += colors[i][0]; c.g += colors[i][1]; c.b += colors[i][2]; c.n++; }
      this.rays++;
    }
    this.dirty = true;
  }
  /* The sensor's current points, drawn bright (what it sees right now). */
  setLive(points) {
    const a = new Float32Array(3 * points.length);
    points.forEach((p, i) => { const q = this.W3(p); a[3 * i] = q.x; a[3 * i + 1] = q.y; a[3 * i + 2] = q.z; });
    this.live.geometry.setAttribute('position', new THREE.BufferAttribute(a, 3)); this.live.geometry.attributes.position.needsUpdate = true;
  }
  render(force) {
    if (!this.dirty && !force) return;
    const t = performance.now(); if (!force && t - this.lastRender < 120) return;
    this.lastRender = t; this.dirty = false;
    const m = new THREE.Matrix4(), col = new THREE.Color(), v = this.v; let n = 0;
    for (const [k, c] of this.cells) {
      if (c.l < OCC) { if (c.l <= LMIN + 0.01) this.cells.delete(k); continue; }
      if (n >= this.max) break;
      const [i, j, kk] = k.split(',').map(Number), w = [(i + 0.5) * v, (j + 0.5) * v, (kk + 0.5) * v];
      m.makeTranslation(...this.W3(w).toArray()); this.mesh.setMatrixAt(n, m);
      if (c.n) col.setRGB(c.r / c.n, c.g / c.n, c.b / c.n, THREE.SRGBColorSpace);
      else col.setHSL(Math.max(0, Math.min(0.75, 0.62 - w[2] * 0.35)), 0.65, 0.55);   // by height: low blue -> high warm
      this.mesh.setColorAt(n, col); n++;
    }
    this.mesh.count = n; this.mesh.instanceMatrix.needsUpdate = true; if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
    this.occupied = n;
  }
  clear() { this.cells.clear(); this.rays = 0; this.render(true); this.setLive([]); }
  setVisible(on) { this.mesh.visible = on; this.live.visible = on; }
  stats() { return { cells: this.cells.size, occupied: this.occupied || 0, rays: this.rays, voxel: this.v }; }
}
