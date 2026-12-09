/* Fast Eyes room map: a truncated signed distance field (TSDF) in hashed bricks of 8×8×8 cells (roommap.md, 3-4).

   Two layers use it:
   - the room layer (ROOM): 4 cm cells in the webcam's own camera frame (x right, y down, z forward, metres), fused
     from each depth map cell by cell (integrateDepth). Its depth is the live depth's own scale unless the scale
     experiment is on (mapscale.js); the caller hands over z already in the map's scale.
   - the desk layer (DESK): 2 cm cells in the arm's base frame (x, y on the desk, z up), fused from the wrist 8×8
     sensor's zones ray by ray (integrateRays).
   Each cell keeps a signed distance to the surface seen along its line of sight (+ in front, - behind, clamped to
   ±τ), a weight (how much it has been seen), a colour and a few flag bits. Space behind the first surface stays
   unknown; something that moved away is carved, because the view now passes through where it was.

   The room layer also keeps a reference depth image (refZ, refW: one averaged depth per lookup cell, map scale) and a
   short-lived people layer (8 cm cells that expire after 1.5 s).

   A display and planning aid only: the arm's stops never read it. Pure: no DOM, no THREE, no network, no imports, so it
   runs in a module worker and in Node. */

export const ROOM = { layer: 'room', vox: 0.04, brick: 8, cap: 4000, wCap: 20, wDraw: 3, wFree: 8, tauVox: 3, tauRel: 0.02,
                      zMin: 0.3, zMax: 2.0, coarseM: 1.5, appearN: 12, colorBand: 0.5, peopleCap: 20000, appearGate: true };
// DESK.wCap is 20, not the design's 50 (a deviation). A desk cell gets at most one update per 8×8 reading, so the cap
// sets how many readings a change takes to show. With 50, a moved box's old top clears only at exactly 2 sweeps of the
// 20°/s sweep (N9: 0 of 12 cells free after sweep 1, 12 of 12 after sweep 2, right at the limit), and with
// map_check.mjs's stepped sweep only 8 of 14 are free after 3 sweeps. With 20: all free after sweep 1, and 14 of 14
// after 2 stepped sweeps. Desk height noise is the same with either (p10/p90 -0.72/+0.52 cm at 50, -0.78/+0.53 cm at
// 20). 20 is also the room's value.
export const DESK = { layer: 'desk', vox: 0.02, brick: 8, cap: 1500, wCap: 20, wDraw: 2, tauVox: 3, tauRel: 0.04,
                      lMin: 0.05, lMax: 1.2, box: [[-0.8, -0.8, -0.2], [0.8, 0.8, 0.9]], colorBand: 0.5 };

export const GRAZE_COS = 0.26;       // cos 75°: a surface seen more steeply than this is not fused
export const NO_NORMAL_COS = 0.5;    // the cos used when a cell's neighbours give no normal
export const Z_CAP = 50;             // m: depths beyond are capped
export const REF_CAP = 20;           // the reference depth image's weight cap
export const PEOPLE_VOX = 0.08, PEOPLE_MS = 1500;
export const POINTS_MAX = { room: 100000, desk: 40000 };
export const QUERY_MAX = 8e6;        // cells in one query box
const SDF_PER_M = 10000;             // stored signed distance: Int16 in 0.1 mm (±3.2 m; τ is at most 1 m at Z_CAP)
const W_ONE = 64;                    // stored weight: Uint16 in 1/64
const HAS_COL = 1;                   // flag bit: the cell has a colour

/* τ, the truncation distance, at depth z (room) or ray length z (desk) */
export function tauOf(cfg, z) { return Math.max(cfg.tauVox * cfg.vox, cfg.tauRel * z); }
/* a depth cell's weight from its depth and the cos of the angle between its surface normal and its ray: 0 when the
   surface is seen at a grazing angle (over 75°); cos NaN means no normal could be computed */
export function weightOf(z, cosT) {
  const c = cosT === cosT ? cosT : NO_NORMAL_COS;
  if (c < GRAZE_COS) return 0;
  return Math.min(1, Math.max(0.2, 1 / (z * z))) * Math.max(c, GRAZE_COS);
}
const now = () => globalThis.performance.now();
const livePerson = (e, tMs) => e > tMs && e <= tMs + PEOPLE_MS;
const keyOf = (i, j, k) => (i + 512) * 1048576 + (j + 512) * 1024 + (k + 512);   // numbers, never strings
const inKey = (i, j, k) => i >= -512 && i < 512 && j >= -512 && j < 512 && k >= -512 && k < 512;

export class Tsdf {
  constructor(cfg = {}) {
    const c = this.cfg = { ...(cfg.layer === 'desk' ? DESK : ROOM), ...cfg };
    if (c.brick !== 8) throw new Error('tsdf: bricks are 8×8×8 cells');
    this.room = c.layer !== 'desk';
    const n = c.cap * 512;
    this.sdf = new Int16Array(n); this.w = new Uint16Array(n); this.rgb = new Uint8Array(3 * n); this.fl = new Uint8Array(n);
    this.bi = new Int16Array(c.cap); this.bj = new Int16Array(c.cap); this.bk = new Int16Array(c.cap);
    this.lastT = new Float64Array(c.cap);
    this.slots = new Map();                        // brick key -> slot
    this.grid = null; this.refZ = null; this.refW = null;
    this.people = new Map();                       // people layer: 8 cm cell key -> expiry (ms)
    this.stamp = null;                             // desk: the reading that last touched each cell
    this.clear();
  }

  clear() {
    this.slots.clear(); this.nUsed = 0; this.refused = 0;
    if (this.refZ) { this.refZ.fill(0); this.refW.fill(0); this.app.fill(0); }
    this.people.clear(); this.peopleDropped = 0;
    if (this.stamp) this.stamp.fill(0);
    this.frames = 0; this.reading = 0; this.ms = 0; this.tMs = 0;
    this.counts = { surface: 0, free: 0, coarse: 0, at: -1 };
  }

  /* the slot of brick (i, j, k); with make, a new zeroed one if there is none and the cap allows; -1 otherwise */
  brick(i, j, k, make) {
    if (!inKey(i, j, k)) return -1;
    const key = keyOf(i, j, k);
    const s = this.slots.get(key);
    if (s !== undefined) return s;
    if (!make) return -1;
    if (this.nUsed >= this.cfg.cap) { this.refused++; return -1; }
    const t = this.nUsed++, a = t * 512, b = a + 512;
    this.sdf.fill(0, a, b); this.w.fill(0, a, b); this.fl.fill(0, a, b); this.rgb.fill(0, 3 * a, 3 * b);
    this.bi[t] = i; this.bj[t] = j; this.bk[t] = k; this.lastT[t] = 0;
    this.slots.set(key, t);
    return t;
  }

  /* per lookup cell scratch, and the reference depth image, for a grid of gw × gh cells */
  _grid(g) {
    const nm = g.gw * g.gh;
    if (!this.refZ || this.refZ.length !== nm) {
      this.refZ = new Float32Array(nm); this.refW = new Float32Array(nm);
      this.zc = new Float32Array(nm); this.wu = new Float32Array(nm); this.tu = new Float32Array(nm);
      this.app = new Uint8Array(nm); this.hold = new Uint8Array(nm);
    }
    if (!this.qx || this.qx.length !== g.gw || this.qy.length !== g.gh) { this.qx = new Float64Array(g.gw); this.qy = new Float64Array(g.gh); }
    for (let x = 0; x < g.gw; x++) this.qx[x] = (g.su * x + g.ou - g.cx) / g.f;    // the ray of cell (x, y) is (qx, qy, 1)
    for (let y = 0; y < g.gh; y++) this.qy[y] = (g.sv * y + g.ov - g.cy) / g.f;
    this.grid = g;
  }

  /* People layer: the 8 cm cell of camera point (x, y, z) is "a person was here" until tMs + 1.5 s. An entry is live
     while tMs < expiry <= tMs + 1.5 s: one stamped further ahead came from a clock that has since gone back, and is
     dropped rather than kept until the clock catches up. */
  _person(x, y, z, tMs) {
    const i = Math.floor(x / PEOPLE_VOX), j = Math.floor(y / PEOPLE_VOX), k = Math.floor(z / PEOPLE_VOX);
    if (!inKey(i, j, k)) return;
    this.people.set(keyOf(i, j, k), tMs + PEOPLE_MS);
  }
  _prunePeople(tMs) {
    const P = this.people, cap = this.cfg.peopleCap;
    for (const [k, e] of P) if (!livePerson(e, tMs)) P.delete(k);
    if (P.size > cap) for (const k of P.keys()) { P.delete(k); this.peopleDropped++; if (P.size <= cap) break; }   // oldest first
  }

  /* Room layer: one depth map. fr = { grid: {gw, gh, su, ou, sv, ov, f, cx, cy}, z: Float32Array (m, map scale,
     NaN none), cls: Uint8Array (0 static, 1 person, 2 arm, 255 invalid), rgb: Uint8Array (3 per cell, sRGB), tMs,
     zMax?, appearGate? }. Section 4.1 steps 3-8. */
  integrateDepth(fr) {
    const t0 = now(), c = this.cfg, g = fr.grid, gw = g.gw, gh = g.gh;
    this._grid(g);
    const Z = fr.z, C = fr.cls, RGB = fr.rgb, tMs = fr.tMs || 0;
    const zMax = fr.zMax || c.zMax, zMin = c.zMin, gate = fr.appearGate ?? c.appearGate;
    const vox = c.vox, tauMin = c.tauVox * vox, tauRel = c.tauRel;
    const zc = this.zc, wu = this.wu, tu = this.tu, qx = this.qx, qy = this.qy, refZ = this.refZ, refW = this.refW;
    const app = this.app, hold = this.hold, wFree = c.wFree, appearN = c.appearN;
    let people = 0, held = 0;
    // 1. per lookup cell: depth, τ, and for static cells the weight from the normal (0: not fused). A static cell whose
    //    depth is more than 2τ in front of the long-seen reference depth (refW >= wFree) is a surface appearing in
    //    long-free space: for its first appearN frames it goes to the people layer, not to the static map (4.4).
    for (let y = 0; y < gh; y++) {
      const yv = qy[y];
      for (let x = 0; x < gw; x++) {
        const i = y * gw + x, cl = C[i];
        let z = Z[i];
        hold[i] = 0;
        if (cl === 255 || !(z > 0)) { zc[i] = NaN; wu[i] = 0; app[i] = 0; continue; }
        if (z > Z_CAP) z = Z_CAP;
        const tau = Math.max(tauMin, tauRel * z);
        zc[i] = z; tu[i] = tau;
        if (cl !== 0) {
          wu[i] = 0; app[i] = 0;
          if (cl === 1 && !(x & 1) && !(y & 1) && z >= zMin && z <= zMax) { this._person(z * qx[x], z * yv, z, tMs); people++; }
          continue;
        }
        wu[i] = W_ONE * weightOf(z, this._cos(Z, C, x, y, gw, gh, z));
        if (gate && refW[i] >= wFree && z < refZ[i] - 2 * tau) {
          if (app[i] < 255) app[i]++;
          if (app[i] < appearN) {
            hold[i] = 1; held++;
            if (!(x & 1) && !(y & 1) && z >= zMin && z <= zMax) this._person(z * qx[x], z * yv, z, tMs);
          }
        } else app[i] = 0;
      }
    }
    // 2. allocate the bricks round each fused surface (every 2nd cell in x and y): at z - τ, z and z + τ on its ray
    let lastKey = -1;
    for (let y = 0; y < gh; y += 2) for (let x = 0; x < gw; x += 2) {
      const i = y * gw + x;
      if (!(wu[i] > 0) || hold[i]) continue;
      const z = zc[i], tau = tu[i];
      if (z > zMax + tau || z + tau < zMin) continue;
      for (let s = -1; s <= 1; s++) {
        const zz = Math.min(zMax, Math.max(zMin, z + s * tau));
        const bi = Math.floor(zz * qx[x] / vox) >> 3, bj = Math.floor(zz * qy[y] / vox) >> 3, bk = Math.floor(zz / vox) >> 3;
        if (!inKey(bi, bj, bk)) continue;
        const key = keyOf(bi, bj, bk);
        if (key === lastKey) continue;
        lastKey = key;
        if (!this.slots.has(key)) this.brick(bi, bj, bk, true);
      }
    }
    // 3. every allocated brick, cell by cell
    const A = g.f / g.su, Bx = (g.cx - g.ou) / g.su, Ay = g.f / g.sv, By = (g.cy - g.ov) / g.sv, xMax = gw - 0.5, yMax = gh - 0.5;
    const SDF = this.sdf, W = this.w, FL = this.fl, CR = this.rgb, wCap = c.wCap, wCapU = wCap * W_ONE;
    const band = c.colorBand;
    let updated = 0;
    for (let t = 0; t < this.nUsed; t++) {
      const x0 = this.bi[t] * 8 * vox, y0 = this.bj[t] * 8 * vox, z0 = this.bk[t] * 8 * vox;
      const zLo = z0 + 0.5 * vox, zHi = z0 + 7.5 * vox;
      if (zHi < zMin || zLo > zMax) continue;
      if (zLo > 0) {                                 // all 8 corner cells on one side outside the image: skip
        const xa = x0 + 0.5 * vox, xb = x0 + 7.5 * vox, ya = y0 + 0.5 * vox, yb = y0 + 7.5 * vox;
        const u1 = Math.min(xa / zLo, xa / zHi), u2 = Math.max(xb / zLo, xb / zHi), v1 = Math.min(ya / zLo, ya / zHi), v2 = Math.max(yb / zLo, yb / zHi);
        if (A * u2 + Bx < -0.5 || A * u1 + Bx > xMax || Ay * v2 + By < -0.5 || Ay * v1 + By > yMax) continue;
      }
      let touched = false;
      const base = t * 512;
      for (let k = 0; k < 8; k++) {
        const Xz = z0 + (k + 0.5) * vox;
        if (Xz < zMin || Xz > zMax) continue;
        const iz = 1 / Xz;
        for (let j = 0; j < 8; j++) {
          const fy = Ay * (y0 + (j + 0.5) * vox) * iz + By;
          if (fy < -0.5 || fy >= yMax) continue;
          const row = ((fy + 0.5) | 0) * gw;
          for (let i = 0; i < 8; i++) {
            const fx = A * (x0 + (i + 0.5) * vox) * iz + Bx;
            if (fx < -0.5 || fx >= xMax) continue;
            const p = row + ((fx + 0.5) | 0), w = wu[p];
            if (!(w > 0)) continue;                    // invalid, person, arm or grazing: not fused here
            const tau = tu[p], sdf = zc[p] - Xz;
            if (sdf < -tau) continue;                  // behind the seen surface: unknown, never touched
            if (hold[p] && sdf < tau) continue;       // an appearing surface's band: held out (its way in is carved)
            const idx = base + k * 64 + j * 8 + i, W0 = W[idx], S0 = SDF[idx];
            // the stored weight counts for at most wCap samples like this one, so a cell follows a change within
            // about wCap frames (1.7 s) whatever its distance and angle
            const We = W0 < wCap * w ? W0 : wCap * w, Wsum = We + w;
            SDF[idx] = Math.round((S0 * We + (sdf > tau ? tau : sdf) * SDF_PER_M * w) / Wsum);
            if (sdf < band * tau && sdf > -band * tau) {
              const q = 3 * p, r = 3 * idx;
              if (FL[idx] & HAS_COL) {
                CR[r] = Math.round((CR[r] * We + RGB[q] * w) / Wsum); CR[r + 1] = Math.round((CR[r + 1] * We + RGB[q + 1] * w) / Wsum);
                CR[r + 2] = Math.round((CR[r + 2] * We + RGB[q + 2] * w) / Wsum);
              } else { CR[r] = RGB[q]; CR[r + 1] = RGB[q + 1]; CR[r + 2] = RGB[q + 2]; FL[idx] |= HAS_COL; }
            }
            W[idx] = W0 + w > wCapU ? wCapU : Math.round(W0 + w);
            touched = true; updated++;
          }
        }
      }
      if (touched) this.lastT[t] = tMs;
    }
    // 4. the reference depth image (static cells)
    for (let i = 0; i < gw * gh; i++) {
      const w = wu[i] / W_ONE;
      if (!(w > 0) || hold[i]) continue;
      const z = zc[i], rz = refZ[i], rw = refW[i], re = Math.min(rw, REF_CAP * w);
      if (rw === 0 || Math.abs(z - rz) > 2 * tu[i]) { refZ[i] = z; refW[i] = w; }
      else { refZ[i] = (rz * re + z * w) / (re + w); refW[i] = Math.min(REF_CAP, rw + w); }
    }
    // 5. the people layer: drop expired cells, keep to the cap
    if (people || held || this.people.size > c.peopleCap || this.frames % 12 === 0) this._prunePeople(tMs);
    this.frames++; this.tMs = tMs; this.counts.at = -1;
    this.ms = now() - t0;
    return { ms: this.ms, updated, held, people, bricks: this.nUsed };
  }

  /* |cos| of the angle between depth cell (x, y)'s surface normal and its ray (NaN: no normal). The normal is the cross
     product of the differences to the ±1 neighbours along x and along y; next to a depth edge, the side with the
     smaller jump (a difference across the edge would look like a grazing surface and drop the cell). */
  _cos(Z, C, x, y, gw, gh, z) {
    const qx = this.qx, qy = this.qy, i = y * gw + x;
    const at = j => (C[j] !== 255 && Z[j] > 0 ? Math.min(Z_CAP, Z[j]) : NaN);
    const zl = x > 0 ? at(i - 1) : NaN, zr = x < gw - 1 ? at(i + 1) : NaN, zu = y > 0 ? at(i - gw) : NaN, zd = y < gh - 1 ? at(i + gw) : NaN;
    let ax, az, bx, by, bz;
    if (zr === zr && (zl !== zl || Math.abs(zr - z) <= Math.abs(z - zl))) { ax = zr * qx[x + 1] - z * qx[x]; az = zr - z; }
    else if (zl === zl) { ax = z * qx[x] - zl * qx[x - 1]; az = z - zl; }
    else return NaN;
    const ay = az * qy[y];
    if (zd === zd && (zu !== zu || Math.abs(zd - z) <= Math.abs(z - zu))) { by = zd * qy[y + 1] - z * qy[y]; bz = zd - z; }
    else if (zu === zu) { by = z * qy[y] - zu * qy[y - 1]; bz = z - zu; }
    else return NaN;
    bx = bz * qx[x];
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx, nn = Math.hypot(nx, ny, nz);
    if (!(nn > 0)) return NaN;
    const rx = qx[x], ry = qy[y], rr = Math.hypot(rx, ry, 1);
    return Math.abs(nx * rx + ny * ry + nz) / (nn * rr);
  }

  /* Desk layer: one 8×8 reading as sub-rays. rd = { origin: [x, y, z], ends: Float32Array (3 per sub-ray), zone?:
     Int16Array (the zone of each sub-ray), rgb?: Uint8Array (4 per zone: r, g, b, a; a 0 = no colour) | null, tMs },
     all in the base frame (m). Section 4.5: the band round each end is written (allocating), the way in is carved
     (only in bricks that exist). Each cell changes at most once per reading: bands first, then the carving. */
  integrateRays(rd) {
    const t0 = now(), c = this.cfg, vox = c.vox, E = rd.ends, n = (E.length / 3) | 0, o = rd.origin, tMs = rd.tMs || 0;
    if (!this.stamp) this.stamp = new Uint32Array(c.cap * 512);
    const st = this.stamp, rs = ++this.reading;
    const [lo, hi] = c.box, w = 1 / 3, step = vox / 2, band = c.colorBand ?? 0.5;
    let updated = 0;
    const cellAt = (px, py, pz, make) => {
      if (px < lo[0] || px > hi[0] || py < lo[1] || py > hi[1] || pz < lo[2] || pz > hi[2]) return -1;
      const ix = Math.floor(px / vox), iy = Math.floor(py / vox), iz = Math.floor(pz / vox);
      const s = this.brick(ix >> 3, iy >> 3, iz >> 3, make);
      if (s < 0) return -1;
      const idx = s * 512 + (iz & 7) * 64 + (iy & 7) * 8 + (ix & 7);
      if (st[idx] === rs) return -1;                 // already changed by this reading
      st[idx] = rs; this.lastT[s] = tMs;
      return idx;
    };
    for (let pass = 0; pass < 2; pass++) {
      for (let r = 0; r < n; r++) {
        const dx = E[3 * r] - o[0], dy = E[3 * r + 1] - o[1], dz = E[3 * r + 2] - o[2], L = Math.hypot(dx, dy, dz);
        if (!(L > c.lMin && L < c.lMax)) continue;
        const ux = dx / L, uy = dy / L, uz = dz / L, tau = tauOf(c, L);
        const col = rd.rgb && rd.zone ? 4 * rd.zone[r] : -1, hasCol = col >= 0 && rd.rgb[col + 3] > 0;
        if (pass === 0) {                              // the band round the end: allocate, write the signed distance
          for (let t = L - tau; t <= L + tau + 1e-9; t += step) {
            const idx = cellAt(o[0] + t * ux, o[1] + t * uy, o[2] + t * uz, true);
            if (idx < 0) continue;
            const ix = Math.floor((o[0] + t * ux) / vox), iy = Math.floor((o[1] + t * uy) / vox), iz = Math.floor((o[2] + t * uz) / vox);
            const tc = ((ix + 0.5) * vox - o[0]) * ux + ((iy + 0.5) * vox - o[1]) * uy + ((iz + 0.5) * vox - o[2]) * uz;
            const s = Math.max(-tau, Math.min(tau, L - tc));
            this._fuse(idx, s, w, Math.abs(s) < band * tau && hasCol ? rd.rgb : null, col);
            updated++;
          }
        } else {                                       // the way in: carve, never allocate
          for (let t = 0.03; t < L - tau; t += step) {
            const idx = cellAt(o[0] + t * ux, o[1] + t * uy, o[2] + t * uz, false);
            if (idx < 0) continue;
            this._fuse(idx, tau, w, null, -1);
            updated++;
          }
        }
      }
    }
    this.frames++; this.tMs = tMs; this.counts.at = -1;
    this.ms = now() - t0;
    return { ms: this.ms, updated, bricks: this.nUsed };
  }
  _fuse(idx, s, w, rgb, q) {                       // as in integrateDepth: the stored weight counts for at most wCap samples
    const wU = w * W_ONE, W0 = this.w[idx], We = Math.min(W0, this.cfg.wCap * wU), Wsum = We + wU, wCapU = this.cfg.wCap * W_ONE;
    this.sdf[idx] = Math.round((this.sdf[idx] * We + s * SDF_PER_M * wU) / Wsum);
    if (rgb) {
      const r = 3 * idx, CR = this.rgb;
      if (this.fl[idx] & HAS_COL) for (let a = 0; a < 3; a++) CR[r + a] = Math.round((CR[r + a] * We + rgb[q + a] * wU) / Wsum);
      else { CR[r] = rgb[q]; CR[r + 1] = rgb[q + 1]; CR[r + 2] = rgb[q + 2]; this.fl[idx] |= HAS_COL; }
    }
    this.w[idx] = W0 + wU > wCapU ? wCapU : Math.round(W0 + wU);
  }

  /* a cell's centre in the layer frame */
  centre(t, i, j, k) { const v = this.cfg.vox; return [(this.bi[t] * 8 + i + 0.5) * v, (this.bj[t] * 8 + j + 0.5) * v, (this.bk[t] * 8 + k + 0.5) * v]; }
  /* the free test's τ at a cell centre: the room's at its depth, the desk's fixed one (its rays are shorter than 1.5 m) */
  _tauAt(p) { const c = this.cfg; return this.room ? tauOf(c, p[2]) : c.tauVox * c.vox; }

  /* Surface points (section 4.6): one per cell seen enough (W >= wDraw) within half a cell of the surface, moved to
     the zero crossing along the field's gradient. Colour: sRGB + alpha 0.35-1 by weight (the desk's cells with no
     colour by height). More than maxN: every k-th. out = { pos, col } reuses buffers that are large enough. */
  surface(maxN = POINTS_MAX[this.room ? 'room' : 'desk'], out = null) {
    const c = this.cfg, vox = c.vox, SDF = this.sdf, W = this.w, FL = this.fl, CR = this.rgb;
    const wD = c.wDraw * W_ONE, half = vox / 2 * SDF_PER_M, wCap = c.wCap * W_ONE;
    const total = this._count();
    const k = Math.max(1, Math.ceil(total / maxN)), n = Math.min(maxN, Math.ceil(total / k));
    const pos = out && out.pos && out.pos.length >= 3 * n ? out.pos : new Float32Array(3 * n);
    const col = out && out.col && out.col.length >= 4 * n ? out.col : new Uint8Array(4 * n);
    let m = 0, seen = 0;
    for (let t = 0; t < this.nUsed && m < n; t++) {
      const base = t * 512;
      for (let kk = 0; kk < 8; kk++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
        const idx = base + kk * 64 + j * 8 + i;
        if (W[idx] < wD || SDF[idx] >= half || SDF[idx] <= -half) continue;
        if (seen++ % k || m >= n) continue;
        const s = SDF[idx] / SDF_PER_M;
        const gx = this._grad(idx, i, 1), gy = this._grad(idx, j, 8), gz = this._grad(idx, kk, 64), g2 = gx * gx + gy * gy + gz * gz;
        const p = this.centre(t, i, j, kk);
        if (g2 > 0) {                                  // to the zero crossing along the normalised gradient
          const gn = Math.sqrt(g2);
          p[0] -= s * gx / gn; p[1] -= s * gy / gn; p[2] -= s * gz / gn;
        }
        pos[3 * m] = p[0]; pos[3 * m + 1] = p[1]; pos[3 * m + 2] = p[2];
        if (FL[idx] & HAS_COL) { col[4 * m] = CR[3 * idx]; col[4 * m + 1] = CR[3 * idx + 1]; col[4 * m + 2] = CR[3 * idx + 2]; }
        else if (!this.room) heightColour(p[2], col, 4 * m);
        else { col[4 * m] = col[4 * m + 1] = col[4 * m + 2] = 160; }
        col[4 * m + 3] = Math.round(255 * (0.35 + 0.65 * Math.min(1, W[idx] / wCap)));
        m++;
      }
    }
    return { pos, col, n: m };
  }
  /* the signed distance's gradient along one axis at cell idx (index i along that axis, stride st): central
     difference inside the brick, one-sided at its edges or next to a cell never seen; per metre */
  _grad(idx, i, st) {
    const W = this.w, S = this.sdf, v = this.cfg.vox * SDF_PER_M;
    const a = i > 0 && W[idx - st] > 0, b = i < 7 && W[idx + st] > 0;
    if (a && b) return (S[idx + st] - S[idx - st]) / (2 * v);
    if (b) return (S[idx + st] - S[idx]) / v;
    if (a) return (S[idx] - S[idx - st]) / v;
    return 0;
  }
  /* surface / free / coarse cell counts, recounted only when something changed */
  _count() {
    const K = this.counts, stamp = this.frames * 4096 + this.nUsed;
    if (K.at === stamp) return K.surface;
    const c = this.cfg, vox = c.vox, SDF = this.sdf, W = this.w, wD = c.wDraw * W_ONE, half = vox / 2 * SDF_PER_M;
    let surface = 0, free = 0, coarse = 0;
    for (let t = 0; t < this.nUsed; t++) {
      const base = t * 512;
      for (let kk = 0; kk < 8; kk++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
        const idx = base + kk * 64 + j * 8 + i;
        if (W[idx] < wD) continue;
        const s = SDF[idx];
        if (s < half && s > -half) {
          surface++;
          if (this.room) { const p = this.centre(t, i, j, kk); if (Math.hypot(p[0], p[1], p[2]) > c.coarseM) coarse++; }
        } else if (s >= 0.8 * this._tauAt(this.centre(t, i, j, kk)) * SDF_PER_M) free++;
      }
    }
    Object.assign(K, { surface, free, coarse, at: stamp });
    return surface;
  }

  /* Counts in an axis-aligned box [min, max] of the layer frame (section 4.7). A cell seen enough (W >= wDraw) is
     surface (|sdf| < vox/2), occupied (sdf <= vox/2; surface cells too), free (sdf >= 0.8τ) or else unknown. A room
     cell not seen enough is free when the reference depth image puts a surface more than τ behind it, else unknown;
     room cells farther than coarseM from the webcam are left out unless includeCoarse. people: people-layer cells
     overlapping the box. A box that is not two finite 3-vectors, or holds more than QUERY_MAX cells, gets
     { error, cells } and no counts: an answer, never a throw, so one bad query cannot stop the map's worker. */
  query(min, max, { includeCoarse = false } = {}) {
    const c = this.cfg, vox = c.vox, wD = c.wDraw * W_ONE, half = vox / 2 * SDF_PER_M;
    const ok = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
    if (!ok(min) || !ok(max)) return { error: 'tsdf query: min and max must be [x, y, z] in metres', cells: 0 };
    const lo = min.map(v => Math.ceil(v / vox - 0.5)), hi = max.map(v => Math.floor(v / vox - 0.5));
    const cells = Math.max(0, hi[0] - lo[0] + 1) * Math.max(0, hi[1] - lo[1] + 1) * Math.max(0, hi[2] - lo[2] + 1);
    if (cells > QUERY_MAX) return { error: `tsdf query: box too large (${cells} cells, at most ${QUERY_MAX})`, cells };
    const r = { surface: 0, occupied: 0, free: 0, unknown: 0, people: 0, coarse: 0, skipped: 0, cells: 0 };
    const g = this.grid, room = this.room;
    const A = g && g.f / g.su, Bx = g && (g.cx - g.ou) / g.su, Ay = g && g.f / g.sv, By = g && (g.cy - g.ov) / g.sv;
    for (let iz = lo[2]; iz <= hi[2]; iz++) for (let iy = lo[1]; iy <= hi[1]; iy++) {
      let lastB = NaN, slot = -1;                    // NaN: no brick column looked up yet (any integer is a real one)
      for (let ix = lo[0]; ix <= hi[0]; ix++) {
        const X = (ix + 0.5) * vox, Y = (iy + 0.5) * vox, Zc = (iz + 0.5) * vox;
        if (room && Math.hypot(X, Y, Zc) > c.coarseM) { if (!includeCoarse) { r.skipped++; continue; } r.coarse++; }
        r.cells++;
        if ((ix >> 3) !== lastB) { lastB = ix >> 3; slot = this.brick(ix >> 3, iy >> 3, iz >> 3, false); }
        const idx = slot < 0 ? -1 : slot * 512 + (iz & 7) * 64 + (iy & 7) * 8 + (ix & 7);
        if (idx >= 0 && this.w[idx] >= wD) {
          const s = this.sdf[idx];
          if (s < half && s > -half) r.surface++;
          if (s <= half) r.occupied++;
          else if (s >= 0.8 * this._tauAt([X, Y, Zc]) * SDF_PER_M) r.free++;
          else r.unknown++;
          continue;
        }
        if (room && g && Zc >= c.zMin && Zc <= c.zMax) {   // not seen enough: the reference depth image
          const fx = A * X / Zc + Bx, fy = Ay * Y / Zc + By;
          if (fx >= -0.5 && fx < g.gw - 0.5 && fy >= -0.5 && fy < g.gh - 0.5) {
            const p = ((fy + 0.5) | 0) * g.gw + ((fx + 0.5) | 0);
            if (this.refW[p] >= 3 && Zc < this.refZ[p] - tauOf(c, this.refZ[p])) { r.free++; continue; }
          }
        }
        r.unknown++;
      }
    }
    if (room) {
      for (const [k, e] of this.people) {
        if (!livePerson(e, this.tMs)) continue;
        const i = Math.floor(k / 1048576) - 512, j = (Math.floor(k / 1024) % 1024) - 512, kk = (k % 1024) - 512;
        if ((i + 1) * PEOPLE_VOX > min[0] && i * PEOPLE_VOX < max[0] && (j + 1) * PEOPLE_VOX > min[1] && j * PEOPLE_VOX < max[1] &&
            (kk + 1) * PEOPLE_VOX > min[2] && kk * PEOPLE_VOX < max[2]) r.people++;
      }
    }
    if (r.coarse) r.note = 'shape errors of several cm beyond 1.5 m';
    return r;
  }

  /* bytes: memory in use (used bricks, the reference image, the people layer); reserved: what the constructor and the
     scratch arrays set aside (cap bricks; the OS commits their pages as they are first written, so bytes is the
     better guess at the worker's real size). Recounts every cell when the map changed since the last count (0.4 ms at
     275 bricks, 1.4 ms at 1,700 on the M5 Max): post it at 2 Hz or less, not after every frame. */
  stats() {
    const c = this.cfg;
    this._count();
    let peopleCells = 0;
    for (const e of this.people.values()) if (livePerson(e, this.tMs)) peopleCells++;
    const nm = this.refZ ? this.refZ.length : 0, stampB = this.stamp ? 512 * 4 : 0;
    const bytes = this.nUsed * (512 * 8 + 40 + stampB) + nm * 22 + this.people.size * 40;
    const reserved = c.cap * (512 * 8 + 14 + stampB) + this.nUsed * 40 + nm * 22 + this.people.size * 40;
    return { layer: c.layer, bricks: this.nUsed, cap: c.cap, full: this.nUsed >= c.cap, nearlyFull: this.nUsed >= 0.8 * c.cap,
             refused: this.refused, surface: this.counts.surface, free: this.counts.free, coarse: this.counts.coarse,
             frames: this.frames, ms: this.ms, bytes, reserved, peopleCells, peopleDropped: this.peopleDropped };
  }
}

/* The old wrist voxel map's colours by height: blue low to warm high (z in m above the desk), into col[o..o+2] */
function heightColour(z, col, o) {
  const h = Math.max(0, Math.min(0.75, 0.62 - z * 0.35)), s = 0.65, l = 0.55;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
  const f = t => { t = (t % 1 + 1) % 1; return t < 1 / 6 ? p + (q - p) * 6 * t : t < 0.5 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p; };
  col[o] = Math.round(255 * f(h + 1 / 3)); col[o + 1] = Math.round(255 * f(h)); col[o + 2] = Math.round(255 * f(h - 1 / 3));
}
