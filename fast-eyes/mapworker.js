/* Fast Eyes room map: the worker that builds the map (roommap.md section 5). A module worker, created by world.js only
   when the room map (or, later, the desk map) is switched on, and terminated when both are off.

   main -> worker
     {t:'init', room: ROOM overrides, desk: DESK overrides}
     {t:'frame', epoch, why, seq, tMs, grid:{gw, gh, su, ou, sv, ov, f, cx, cy}, z: Float32Array (live metric depth,
      NaN none), cls: Uint8Array (0 static, 1 person, 2 arm, 255 invalid), rgb: Uint8Array (3 per cell, sRGB),
      base: 'tag'|'tof'|'model'|'assumed', stale, anchor: 'auto'|'none'|'map', zMax, gain, appearGate, wantRef}
     {t:'rays', seq, tMs, origin:[3], ends: Float32Array, zone: Int16Array, rgb: Uint8Array|null}     (desk layer)
     {t:'clear', layer:'room'|'desk'|'all', epoch, why}   (the desk's epoch comes only with its clears)
     {t:'query', id, layer, min, max, includeCoarse} / {t:'surface', id, layer, maxN} / {t:'probe', id, pixels}
     a frame with probe: true (tests, for 5 s after each mapProbe) also carries people: Float32Array (bones, camera frame,
     live scale, 6 numbers each); the worker then keeps a copy of the frame for the probe's numbers
     {t:'points-back', layer, pos, col}          the main thread's used point buffers, back to the pool
   worker -> main
     {t:'buffers', z, cls, rgb, seq, epoch, ms, frames, s, how, held, rejected, restarts, restart, live, dropped}
     {t:'stat', layer, ...Tsdf.stats(), epoch, why, anchor:{how, s, held, rejected, restarts}, live, p90Z}
     {t:'points', layer, epoch, pos, col, n}     transferred, at most every 500 ms (room) / 250 ms (desk), when changed
     {t:'ref', epoch, tMs, gw, gh, z}             the reference depth image in the live scale, only when asked, <= 2 Hz
     {t:'reply', id, ...} / {t:'error', message}

   Every large array is transferred, never cloned. The frame's own arrays go back with 'buffers' for reuse; the point
   buffers come back with 'points-back' (a pool of 2 per layer). The scale found here (mapscale.js, opt-in experiment)
   scales this worker's own input only: the main thread never writes it to S.fit. No network calls. */
import { Tsdf, ROOM, DESK, POINTS_MAX, tauOf } from './tsdf.js?v=2026-12-08r';
import { ScaleKeeper } from './mapscale.js?v=2026-12-08r';

const ROOM_PTS_MS = 500, DESK_PTS_MS = 250, STAT_MS = 500, REF_MS = 500;
const L = {
  room: { map: null, cfg: { ...ROOM }, epoch: -1, why: '', changed: false, ptsAt: -1e9, statAt: -1e9, pool: [], p90Z: 0 },
  desk: { map: null, cfg: { ...DESK }, epoch: 0, why: 'the desk map was switched on', changed: false, ptsAt: -1e9, statAt: -1e9, pool: [], p90Z: 0 },
};
const keeper = new ScaleKeeper();
let last = { s: 1, how: 'none', held: false, rejected: 0, restart: null }, live = 1, refAt = -1e9, dropped = 0;
const tNow = () => performance.now();

function layer(name) {
  const Y = L[name];
  if (!Y.map) Y.map = new Tsdf(Y.cfg);
  return Y;
}
function fillPool(Y, name) {
  const n = POINTS_MAX[name];
  while (Y.pool.length < 2) Y.pool.push({ pos: new Float32Array(3 * n), col: new Uint8Array(4 * n) });
}
function clearLayer(name, epoch, why) {
  const Y = layer(name);
  Y.map.clear(); Y.changed = true; Y.why = why || 'cleared'; Y.p90Z = 0;
  if (epoch != null) Y.epoch = epoch;
  if (name === 'room') { keeper.reset(); last = { s: 1, how: 'none', held: false, rejected: 0, restart: null }; live = 1; }
}

/* 90th percentile of the surface points' depth (room: camera z), from a 25 cm histogram: the 3D view's fog extent */
function p90Of(pos, n) {
  if (n < 50) return 0;
  const H = new Uint32Array(240);
  for (let i = 0; i < n; i++) H[Math.min(239, Math.max(0, (pos[3 * i + 2] * 4) | 0))]++;
  let acc = 0;
  for (let b = 0; b < 240; b++) { acc += H[b]; if (acc >= 0.9 * n) return (b + 1) / 4; }
  return 60;
}
function postPoints(name, force) {
  const Y = L[name], t = tNow();
  if (!Y.map || (!Y.changed && !force) || t - Y.ptsAt < (name === 'room' ? ROOM_PTS_MS : DESK_PTS_MS)) return;
  if (!Y.pool.length) return;                         // the main thread still holds both buffers: next time
  const B = Y.pool.pop(), r = Y.map.surface(POINTS_MAX[name], B);
  Y.ptsAt = t; Y.changed = false;
  if (name === 'room') Y.p90Z = p90Of(r.pos, r.n);
  self.postMessage({ t: 'points', layer: name, epoch: Y.epoch, pos: r.pos, col: r.col, n: r.n }, [r.pos.buffer, r.col.buffer]);
}
function postStat(name, force) {
  const Y = L[name], t = tNow();
  if (!Y.map || (!force && t - Y.statAt < STAT_MS)) return;
  Y.statAt = t;
  const st = Y.map.stats();
  self.postMessage({ t: 'stat', ...st, layer: name, epoch: Y.epoch, why: Y.why, dropped, p90Z: Y.p90Z,
    ...(name === 'room' ? { anchor: { how: last.how, s: last.s, held: last.held, rejected: last.rejected, restarts: keeper.restarts }, live } : {}) });
}

function onFrame(m) {
  const Y = layer('room');
  const back = extra => self.postMessage({ t: 'buffers', z: m.z, cls: m.cls, rgb: m.rgb, seq: m.seq, epoch: Y.epoch, ...extra }, [m.z.buffer, m.cls.buffer, m.rgb.buffer]);
  if (m.epoch < Y.epoch) { dropped++; back({ stale: true, frames: Y.map.frames }); return; }   // from before a restart
  if (m.epoch > Y.epoch) clearLayer('room', m.epoch, m.why);
  const nm = m.grid.gw * m.grid.gh, M = Y.map;
  // the scale (mapscale.js): 'none' (s = 1) unless the opt-in experiment 'map' is on and the scale is not measured
  const ctx = { z0: m.z, cls: m.cls, refZ: M.refZ, refW: M.refW, frames: M.refZ && M.refZ.length === nm ? M.frames : 0,
                base: m.base, stale: !!m.stale, zMax: m.zMax };
  const k = keeper.step(m.anchor || 'auto', ctx, (m.tMs || 0) / 1000);
  last = k;
  if (k.restart) {                                    // the keeper reset itself; the main thread starts a new epoch
    M.clear(); Y.changed = true; live = m.gain || 1;
    back({ ms: 0, frames: 0, s: 1, how: k.how, held: k.held, rejected: k.rejected, restarts: keeper.restarts, restart: k.restart, live });
    postStat('room', true);
    return;
  }
  if (k.s !== 1) { const z = m.z, s = k.s; for (let i = 0; i < nm; i++) z[i] *= s; }
  const r = M.integrateDepth({ grid: m.grid, z: m.z, cls: m.cls, rgb: m.rgb, tMs: m.tMs, zMax: m.zMax, appearGate: m.appearGate });
  live = k.s * (m.gain || 1);                         // map depth ÷ live depth for this frame: the drawing scale L
  Y.changed = true;
  if (m.wantRef && tNow() - refAt >= REF_MS && M.refZ) {
    refAt = tNow();
    const z = new Float32Array(nm), rz = M.refZ, rw = M.refW;
    for (let i = 0; i < nm; i++) z[i] = rw[i] >= 3 ? rz[i] / live : NaN;
    self.postMessage({ t: 'ref', epoch: Y.epoch, tMs: m.tMs, gw: m.grid.gw, gh: m.grid.gh, grid: m.grid, z }, [z.buffer]);
  }
  if (m.probe) probeFrame(m, M, Y.epoch);
  back({ ms: r.ms, frames: M.frames, s: k.s, how: k.how, held: k.held, rejected: k.rejected, restarts: keeper.restarts, restart: null, live, people: r.people });
  postPoints('room');
  postStat('room');
}

/* ---------- mapProbe (tests; roommap.md 8) ----------
   Per probed frame: a copy of its depth (map scale) and classes, the union of its arm cells over the epoch, the person
   cells of the epoch's first probed frame, and the people's bones. On request: the static surface's ghosts and the
   rest, counted against the latest probed frame. */
const PR = { epoch: -2, z: null, cls: null, union: null, first: null, ppl: null, frames: 0, armLast: 0, armStatic: 0 };
function probeFrame(m, M, epoch) {
  const nm = m.z.length;
  if (PR.epoch !== epoch || !PR.z || PR.z.length !== nm) Object.assign(PR, { epoch, z: new Float32Array(nm), cls: new Uint8Array(nm), union: new Uint8Array(nm), first: null, frames: 0, armStatic: 0 });
  PR.z.set(m.z); PR.cls.set(m.cls);
  const C = m.cls, wu = M.wu, first = PR.first ? null : [];
  let arm = 0, used = 0;
  for (let i = 0; i < nm; i++) {
    const c = C[i];
    if (c === 2) { arm++; PR.union[i] = 1; if (wu && wu[i] > 0) used++; }   // an arm cell given a weight: fused as static (must not be)
    else if (c === 1 && first) first.push(i);
  }
  if (first) PR.first = Uint32Array.from(first);
  PR.armLast = arm; PR.armStatic += used; PR.frames++;
  const P = m.people, Lm = live;
  PR.ppl = P && P.length ? Float32Array.from(P, v => v * Lm) : null;   // to the map's scale
}
function probeNow(M, pixels) {
  const c = M.cfg, g = M.grid, vox = c.vox, out = { epoch: L.room.epoch, probedFrames: PR.frames, surface: 0 };
  if (!g || !PR.z || PR.epoch !== L.room.epoch) return { ...out, surface: M._count(), floating: null, floatingFrac: null, peopleInStatic: null,
    armCellsLastFrame: null, armCellsUsedStatic: null, armUnionFloating: null, armUnion: null, fillIn: null, fillInOf: 0, refZAt: null };
  const SDF = M.sdf, W = M.w, wD = c.wDraw * 64, half = vox / 2 * 10000, gw = g.gw, gh = g.gh;
  const A = g.f / g.su, Bx = (g.cx - g.ou) / g.su, Ay = g.f / g.sv, By = (g.cy - g.ov) / g.sv;
  const segs = PR.ppl, ns = segs ? segs.length / 6 : 0, R2 = 0.15 * 0.15;
  let surface = 0, floating = 0, armFloat = 0, pinS = 0;
  for (let t = 0; t < M.nUsed; t++) {
    const base = t * 512, x0 = M.bi[t] * 8, y0 = M.bj[t] * 8, z0 = M.bk[t] * 8;
    for (let k = 0; k < 8; k++) for (let j = 0; j < 8; j++) for (let i = 0; i < 8; i++) {
      const idx = base + k * 64 + j * 8 + i;
      if (W[idx] < wD || SDF[idx] >= half || SDF[idx] <= -half) continue;
      surface++;
      const X = (x0 + i + 0.5) * vox, Y = (y0 + j + 0.5) * vox, Z = (z0 + k + 0.5) * vox;
      if (Z > 0.05) {
        const fx = A * X / Z + Bx, fy = Ay * Y / Z + By;
        if (fx >= -0.5 && fx < gw - 0.5 && fy >= -0.5 && fy < gh - 0.5) {
          const p = ((fy + 0.5) | 0) * gw + ((fx + 0.5) | 0), zm = PR.z[p];
          // the latest frame sees past this static cell, more than 2τ behind it: a ghost not yet carved
          if (PR.cls[p] === 0 && zm > Z + 2 * tauOf(c, Z)) { floating++; if (PR.union[p]) armFloat++; }
        }
      }
      for (let s = 0; s < ns; s++) {                // within 15 cm of a person's bone now
        const o = 6 * s, ax = segs[o], ay = segs[o + 1], az = segs[o + 2], bx = segs[o + 3] - ax, by = segs[o + 4] - ay, bz = segs[o + 5] - az;
        const bb = bx * bx + by * by + bz * bz, u = bb > 0 ? Math.max(0, Math.min(1, ((X - ax) * bx + (Y - ay) * by + (Z - az) * bz) / bb)) : 0;
        const dx = X - ax - u * bx, dy = Y - ay - u * by, dz = Z - az - u * bz;
        if (dx * dx + dy * dy + dz * dz < R2) { pinS++; break; }
      }
    }
  }
  let filled = 0, union = 0;
  const F = PR.first || new Uint32Array(0);
  for (let q = 0; q < F.length; q++) if (M.refW[F[q]] >= 3) filled++;
  for (let i = 0; i < PR.union.length; i++) union += PR.union[i];
  const refZAt = Array.isArray(pixels) ? pixels.map(([u, v]) => {
    const x = Math.round((u - g.ou) / g.su), y = Math.round((v - g.ov) / g.sv);
    if (!(x >= 0 && x < gw && y >= 0 && y < gh)) return null;
    const i = y * gw + x; return M.refW[i] >= 3 ? M.refZ[i] / live : null;
  }) : null;
  return { ...out, surface, floating, floatingFrac: surface ? floating / surface : 0, peopleInStatic: segs ? pinS : null,
           armCellsLastFrame: PR.armLast, armCellsUsedStatic: PR.armStatic, armUnionFloating: armFloat, armUnion: union,
           fillIn: F.length ? filled / F.length : null, fillInOf: F.length, refZAt };
}

function handle(m) {
  switch (m.t) {
    case 'init':
      if (m.room) Object.assign(L.room.cfg, m.room);
      if (m.desk) Object.assign(L.desk.cfg, m.desk);
      L.room.map = L.desk.map = null;
      fillPool(L.room, 'room'); fillPool(L.desk, 'desk');
      self.postMessage({ t: 'ready' });
      return;
    case 'frame': onFrame(m); return;
    case 'rays': {
      const Y = layer('desk');
      Y.map.integrateRays(m); Y.changed = true;
      postPoints('desk'); postStat('desk');
      return;
    }
    case 'clear':
      // one layer: its new epoch (the room's from the main thread's frames, the desk's from its clears); 'all': the room's
      for (const name of m.layer === 'all' ? ['room', 'desk'] : [m.layer]) { clearLayer(name, name === 'room' || m.layer !== 'all' ? m.epoch : null, m.why); postStat(name, true); }
      return;
    case 'query': {
      const Y = layer(m.layer === 'desk' ? 'desk' : 'room');
      self.postMessage({ t: 'reply', id: m.id, layer: m.layer, epoch: Y.epoch, live, ...Y.map.query(m.min, m.max, { includeCoarse: !!m.includeCoarse }) });
      return;
    }
    case 'surface': {
      const name = m.layer === 'desk' ? 'desk' : 'room', Y = layer(name);
      const r = Y.map.surface(Math.min(POINTS_MAX[name], m.maxN || POINTS_MAX[name]));
      self.postMessage({ t: 'reply', id: m.id, layer: name, epoch: Y.epoch, live, pos: r.pos, n: r.n }, [r.pos.buffer]);
      return;
    }
    case 'stats': postStat(m.layer === 'desk' ? 'desk' : 'room', true); return;
    case 'probe': { const Y = layer('room'); self.postMessage({ t: 'reply', id: m.id, ...probeNow(Y.map, m.pixels) }); return; }
    case 'points-back': {
      const Y = L[m.layer === 'desk' ? 'desk' : 'room'], n = POINTS_MAX[m.layer === 'desk' ? 'desk' : 'room'];
      if (m.pos && m.pos.length >= 3 * n && Y.pool.length < 2) Y.pool.push({ pos: m.pos, col: m.col });
      return;
    }
    default: throw new Error(`map worker: unknown message ${m && m.t}`);
  }
}
self.onmessage = e => {
  try { handle(e.data); }
  catch (err) { self.postMessage({ t: 'error', message: String((err && err.message) || err) }); }
};
