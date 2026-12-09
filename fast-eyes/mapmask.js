/* Fast Eyes room map: the main thread's pure helpers (roommap.md 3.3, 4.3, 4.5, 14.3, 14.4), kept out of world.js so
   they can be tested in Node.

   Room layer masks, on the depth map's half grid (gw × gh lookup cells; cell (gx, gy) is frame pixel
   u = su·gx + ou, v = sv·gy + ov; f, cx, cy in frame pixels):
   - fillBoxDepth: each person box marks its cells (2 cells of margin, as bodyMask) with the person's depth; a cell
     inside several boxes keeps the largest, +Infinity if any of them has no depth.
   - boxPerson: a box cell is the person unless it is clearly behind them (0.45 m + 8% of their distance, the
     cloud's own rule).
   - paintCapsules / capsuleDepth: the arm's capsules (camera frame, metres) on the grid, and their near side's depth.
   - cellClass: one cell's class for the map: 0 static, 1 person, 2 arm, 255 invalid.
   Desk layer feed (the wrist 8×8):
   - toBase / fromBase: world <-> the arm's base frame ([x, y, yaw in DEGREES, surface z] from arm.baseWorld()).
   - deskMotion: fuse a reading only while the wrist turns under 30°/s and moves under 0.15 m/s.
   - deskRays: each zone reading as 3×3 sub-rays, in the base frame.

   Pure: no DOM, no THREE, no network, no imports. */

export const BEHIND_M = 0.45, BEHIND_REL = 0.08;   // "behind a person": deeper than their depth + 0.45 m + 8%
export const BOX_MARGIN = 2;                       // cells round a person's box, as bodyMask
export const NEAR_Z = 0.1;                         // m: capsules are cut at this depth in front of the webcam
export const CLS = { static: 0, person: 1, arm: 2, invalid: 255 };

/* frame pixel -> fractional grid cell */
export const cellX = (u, g) => (u - g.ou) / g.su;
export const cellY = (v, g) => (v - g.ov) / g.sv;

/* BZ (gw·gh, filled with NaN by the caller): for each { box: [x1, y1, x2, y2] frame px, z: m or NaN } the cells of the
   box plus 2 cells of margin get the largest person depth covering them, or +Infinity if a covering person's depth
   is unknown. Why the largest: a cell inside two boxes is static only if it is behind both. */
export function fillBoxDepth(BZ, boxes, g) {
  let n = 0;
  for (const p of boxes || []) {
    const b = p && p.box;
    if (!b || !(b[2] >= b[0]) || !(b[3] >= b[1])) continue;
    const zb = p.z > 0 && isFinite(p.z) ? p.z : Infinity;
    const x0 = Math.max(0, Math.floor(cellX(b[0], g)) - BOX_MARGIN), x1 = Math.min(g.gw - 1, Math.ceil(cellX(b[2], g)) + BOX_MARGIN);
    const y0 = Math.max(0, Math.floor(cellY(b[1], g)) - BOX_MARGIN), y1 = Math.min(g.gh - 1, Math.ceil(cellY(b[3], g)) + BOX_MARGIN);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const i = y * g.gw + x, cur = BZ[i];
      if (cur !== cur || zb > cur) BZ[i] = zb;
      n++;
    }
  }
  return n;
}
/* a cell at depth z inside a person box of depth bz is the person unless it is clearly behind them; bz +Infinity
   (depth unknown): always; bz NaN (no box): never */
export function boxPerson(z, bz) {
  if (bz !== bz) return false;
  return !(z > bz + BEHIND_M + BEHIND_REL * bz);
}
/* One cell's class for the map (section 4.3). z: live depth (NaN or 0: invalid for any reason: no depth, the black
   bars, the UI disk, a flying pixel, below the floor); onBody: on a person's pose capsules and not behind them
   (world.js: who && !behind); bz: the cell's BZ; arm: inside the arm's capsules, whatever the depth. */
export function cellClass(z, onBody, bz, arm) {
  if (arm) return 2;
  if (!(z > 0)) return 255;
  if (onBody || boxPerson(z, bz)) return 1;
  return 0;
}

/* a capsule cut to z >= NEAR_Z: its ends a, b (cut), their projections (frame px), and the radius in px at its nearer
   end; null if all of it is nearer than NEAR_Z */
function project(c, g, margin) {
  let a = c.a, b = c.b;
  if (a[2] < NEAR_Z && b[2] < NEAR_Z) return null;
  const cut = (p, q) => { const t = (NEAR_Z - p[2]) / (q[2] - p[2]); return [p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), NEAR_Z]; };
  if (a[2] < NEAR_Z) a = cut(a, b); else if (b[2] < NEAR_Z) b = cut(b, a);
  const zn = Math.min(a[2], b[2]);
  return { a, b, ua: g.f * a[0] / a[2] + g.cx, va: g.f * a[1] / a[2] + g.cy, ub: g.f * b[0] / b[2] + g.cx, vb: g.f * b[1] / b[2] + g.cy,
           R: g.f * (c.r + margin) / zn };
}
/* cells (gx, gy) whose pixel centre lies within R px of the projected segment: calls fn(i) for each */
function cover(P, g, fn) {
  const x0 = Math.max(0, Math.floor(cellX(Math.min(P.ua, P.ub) - P.R, g))), x1 = Math.min(g.gw - 1, Math.ceil(cellX(Math.max(P.ua, P.ub) + P.R, g)));
  const y0 = Math.max(0, Math.floor(cellY(Math.min(P.va, P.vb) - P.R, g))), y1 = Math.min(g.gh - 1, Math.ceil(cellY(Math.max(P.va, P.vb) + P.R, g)));
  const ex = P.ub - P.ua, ey = P.vb - P.va, ee = ex * ex + ey * ey || 1e-12, R2 = P.R * P.R;
  for (let y = y0; y <= y1; y++) {
    const v = g.sv * y + g.ov;
    for (let x = x0; x <= x1; x++) {
      const u = g.su * x + g.ou, t = Math.max(0, Math.min(1, ((u - P.ua) * ex + (v - P.va) * ey) / ee));
      const dx = u - P.ua - t * ex, dy = v - P.va - t * ey;
      if (dx * dx + dy * dy <= R2) fn(y * g.gw + x);
    }
  }
}
/* mask (gw·gh, zeroed by the caller) |= 1 in the cells of each camera-frame capsule { a: [x,y,z], b: [x,y,z], r }
   widened by margin (m). A capsule's radius in cells is f·(r + margin)/z at its nearer end. Returns cells painted. */
export function paintCapsules(mask, caps, g, margin = 0) {
  let n = 0;
  for (const c of caps || []) {
    const P = project(c, g, margin);
    if (P) cover(P, g, i => { if (!mask[i]) n++; mask[i] = 1; });
  }
  return n;
}
/* the near side's depth (m along the camera axis) of the capsules (no margin) through each cell's ray, NaN where none:
   for the test hook mapPaint 'armCaps' (section 14.6). The cells tried are those within a bound on the capsule's
   silhouette, then the exact ray test decides. f·r/zn (project's radius) is too small for a capsule near the webcam:
   a sphere of radius r whose centre is at depth zc and at angle θ off the axis projects to within
   f·r / ((zc - r)·cos θ) px of its centre's image, so that bound (the cut capsule's nearer end, and the larger angle
   of its two ends), plus a cell, is used; the whole grid when the cut capsule reaches within r of the webcam's
   plane. */
export function capsuleDepth(caps, g, out = null) {
  const D = out || new Float32Array(g.gw * g.gh).fill(NaN);
  for (const c of caps || []) {
    const P = project(c, g, 0);
    if (!P) continue;
    const zn = Math.min(P.a[2], P.b[2]), tan2 = Math.max(tanOff2(P.a), tanOff2(P.b));   // z >= NEAR_Z: finite
    P.R = (zn > c.r ? g.f * c.r * Math.sqrt(1 + tan2) / (zn - c.r) : Infinity) + Math.max(g.su, g.sv);
    cover(P, g, i => {
      const x = i % g.gw, y = (i - x) / g.gw, dx = (g.su * x + g.ou - g.cx) / g.f, dy = (g.sv * y + g.ov - g.cy) / g.f, L = Math.hypot(dx, dy, 1);
      const t = rayCapsule(dx / L, dy / L, 1 / L, c.a, c.b, c.r);
      if (t > 0) { const z = t / L; if (!(D[i] <= z)) D[i] = z; }
    });
  }
  return D;
}
const tanOff2 = p => (p[0] * p[0] + p[1] * p[1]) / (p[2] * p[2]);   // tan² of a point's angle off the camera axis
/* the first hit of the ray from the camera origin along unit (dx, dy, dz) with a capsule, or -1 (after I. Quilez) */
function rayCapsule(dx, dy, dz, a, b, r) {
  const bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2], ox = -a[0], oy = -a[1], oz = -a[2];
  const baba = bx * bx + by * by + bz * bz, bard = bx * dx + by * dy + bz * dz, baoa = bx * ox + by * oy + bz * oz;
  const rdoa = dx * ox + dy * oy + dz * oz, oaoa = ox * ox + oy * oy + oz * oz;
  const A = baba - bard * bard, B = baba * rdoa - baoa * bard, C = baba * oaoa - baoa * baoa - r * r * baba;
  let h = B * B - A * C;
  if (h >= 0 && A > 1e-12) {
    const t = (-B - Math.sqrt(h)) / A, y = baoa + t * bard;
    if (y > 0 && y < baba) return t;
  }
  let best = -1;
  for (const p of [a, b]) {                       // the end spheres
    const px = -p[0], py = -p[1], pz = -p[2], bb = dx * px + dy * py + dz * pz, cc = px * px + py * py + pz * pz - r * r;
    h = bb * bb - cc;
    if (h > 0) { const t = -bb - Math.sqrt(h); if (t > 0 && (best < 0 || t < best)) best = t; }
  }
  return best;
}

/* ---------- the desk layer's feed ---------- */
export const TOF_OFFSET = [0.028, 0, 0];   // the 8×8 sensor beside the wrist camera's lens (camera frame, m; world.js's)
export const DESK_DEG_S = 30, DESK_M_S = 0.15, DESK_GAP_S = 0.3, DESK_DT_MIN = 0.066;

/* world (x, y, z up) -> the arm's base frame: p_base = Rz(-yaw)·(p - [b0, b1, b3]), b = [x, y, yaw degrees, surface z].
   The arm is drawn turned by +yaw about world z, so this is its exact inverse. */
export function toBase(p, b) {
  const y = b[2] * Math.PI / 180, c = Math.cos(y), s = Math.sin(y), qx = p[0] - b[0], qy = p[1] - b[1];
  return [c * qx + s * qy, -s * qx + c * qy, p[2] - b[3]];
}
export function fromBase(q, b) {
  const y = b[2] * Math.PI / 180, c = Math.cos(y), s = Math.sin(y);
  return [b[0] + c * q[0] - s * q[1], b[1] + s * q[0] + c * q[1], q[2] + b[3]];
}
const angle = (a, b) => {                  // degrees between two directions
  const cx = a[1] * b[2] - a[2] * b[1], cy = a[2] * b[0] - a[0] * b[2], cz = a[0] * b[1] - a[1] * b[0];
  return Math.atan2(Math.hypot(cx, cy, cz), a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) * 180 / Math.PI;
};
/* The motion gate (section 4.5 step 1). prev: { P, tMs } at the previous 8×8 frame (fused or not) or null; P: the
   wrist pose now ({ pos, x, y, z }, world). The rate is the larger turn of the z and x axes over max(Δt, 66 ms).
   A Δt that is not positive (the same or an earlier time: a clock or epoch mix-up) or not a number is a gap too:
   with no real time step the rate means nothing. */
export function deskMotion(prev, P, tMs) {
  if (!prev || !prev.P) return { fuse: false, degS: NaN, mS: NaN, why: 'first reading' };
  const dt = (tMs - prev.tMs) / 1000;
  if (!(dt > 0)) return { fuse: false, degS: NaN, mS: NaN, why: 'no time step' };
  if (dt > DESK_GAP_S) return { fuse: false, degS: NaN, mS: NaN, why: 'after a gap' };
  const d = Math.max(dt, DESK_DT_MIN), Q = prev.P;
  const degS = Math.max(angle(Q.z, P.z), angle(Q.x, P.x)) / d;
  const mS = Math.hypot(P.pos[0] - Q.pos[0], P.pos[1] - Q.pos[1], P.pos[2] - Q.pos[2]) / d;
  const fuse = degS < DESK_DEG_S && mS < DESK_M_S;
  return { fuse, degS, mS, why: fuse ? '' : degS >= DESK_DEG_S ? 'turning' : 'moving' };
}
/* One 8×8 reading as sub-rays in the base frame (section 4.5 steps 2-3). P: wristPose(); rays: tof.zoneRays() (gripper
   self-hits already left out); o: { fovDeg, base: baseWorld(), limits: { box, lMin, lMax } (tsdf.js DESK),
   skip: tof.masks() (zones with a value above 0 see the gripper) | null, offset: TOF_OFFSET }. Each zone gives 3×3
   sub-rays at -1/3, 0, +1/3 of a zone's width, each ending at the zone's perpendicular distance; kept when the end is
   inside the box and lMin < length < lMax. */
export function deskRays(P, rays, o) {
  const step = o.fovDeg / 8 * Math.PI / 180, off = o.offset || TOF_OFFSET, b = o.base, { box, lMin, lMax } = o.limits;
  const toW = q => [P.pos[0] + P.x[0] * q[0] + P.y[0] * q[1] + P.z[0] * q[2], P.pos[1] + P.x[1] * q[0] + P.y[1] * q[1] + P.z[1] * q[2],
                    P.pos[2] + P.x[2] * q[0] + P.y[2] * q[1] + P.z[2] * q[2]];
  const origin = toBase(toW(off), b), ends = [], zone = [];
  for (const r of rays || []) {
    if (o.skip && o.skip[r.zone] > 0) continue;
    const d = r.p[2];
    if (!(d > 0)) continue;
    for (const sy of [-1 / 3, 0, 1 / 3]) for (const sx of [-1 / 3, 0, 1 / 3]) {
      const tx = Math.tan((r.ix - 3.5 + sx) * step), ty = Math.tan((r.iy - 3.5 + sy) * step);
      const e = toBase(toW([off[0] + d * tx, off[1] + d * ty, off[2] + d]), b);
      const L = Math.hypot(e[0] - origin[0], e[1] - origin[1], e[2] - origin[2]);
      if (!(L > lMin && L < lMax)) continue;
      if (e[0] < box[0][0] || e[0] > box[1][0] || e[1] < box[0][1] || e[1] > box[1][1] || e[2] < box[0][2] || e[2] > box[1][2]) continue;
      ends.push(e[0], e[1], e[2]); zone.push(r.zone);
    }
  }
  return { origin, ends: Float32Array.from(ends), zone: Int16Array.from(zone), n: zone.length };
}
