/* Fast Eyes object memory (object permanence). A pure module: no DOM, no three.js, no imports; the clock is injected.

   Things (ThingMemory): one track per thing, whatever its label. Two passes per detector frame (ByteTrack style: low-score
   detections keep tracks alive but never start one), label votes, birth after 3 hits in 5 frames, an existence score L
   (log-odds, a heuristic) that drops only while the thing should have been seen, the states visible / occluded /
   out_of_view / missing / held, a gone list with revival by place, an event log and queries.
   People (PeopleMemory): a memory layer over the live people tracks. It reads plain copies of them (liveSnapshot), keeps
   its own entries in the camera frame with a constant-velocity Kalman filter, re-links a new live track to a coasting
   entry (or to one whose live track has gone unmatched for 0.2 s), and never writes anything back. The arm's people
   stop reads the live tracks only, never this. NaN places (no depth) are ignored throughout.
   occlusionVerdict: should a thing have been seen, from the depth at it and round it, relative to the surroundings.

   Times t are seconds on the page's performance clock (performance.now() / 1000); positions are metres, world frame
   (x, y on the plane, z up) for things, camera frame for people.

   ThingMemory.step(cam, hi, lo, ctx), cam 'webcam' | 'wrist', on each fresh detector frame or wrist pass.
     hi / lo: observations { name, score, box: [x1,y1,x2,y2] | null, pos: [x,y,z], size: [w,d,h], z, n }
     ctx: { t, steady, camE,          // seconds; webcam steady; S.viewEpoch.cam
            view(tr) -> verdict,      // 'in_view' | 'in_view_nodepth' | 'occluded' | 'out_of_view' | 'unknown'
            hit(tr, o, high, t),      // world.js: updateObj on a high hit (it never changes tr.wbox / vref / anch)
            ring(o) -> Float32Array(8) | null,   // depths round a webcam box when the depth is fresh (vref)
            kind(a, b), camPos | toCam(w),       // the label matcher; the camera's world position (or the webcam's toCam)
            base, baseE,              // S.arm.baseWorld() [x, y, yaw deg, surface height] and S.baseEpoch.n
            gripper, holding,         // the gripper's world position, whether the jaws hold something
            pic }                     // { seg, x, y }: how far the picture has shifted (px, summed over pans) since the
                                      // source started; seg changes at a cut; null while not known
   A track keeps every field today's world.js code reads (id, name, pos, size, vel, hist, box, firstSeen, lastSeen,
   stillSince, anchor, static, frozen, moveVotes, seenN ...) and adds the memory fields (eid, tent, votes, L, seen ...). */

/* ---------- constants (design section 13) ---------- */
export const TH = {
  HI_MAX: 16, LO_MAX: 12, LOW_CONF: 0.12,
  GATE_MIN: 0.35, GATE_K: 0.12, GATE_MOVING: 0.25, IOU_GATE: 0.2,          // pass 1 gate: d < max(0.35, 0.12 r) (+0.25 moving) or IoU > 0.2
  W_IOU: 0.6, W_DIST: 0.4, LABEL_PEN: 0.35, LABEL_SHARE: 0.15,             // cost 0.6 (1 - IoU) + 0.4 d / G + penalties
  SIZE_PEN: 0.15, SIZE_PEN_X: 2.5, SIZE_REJECT_X: 4, KEEP_COST: 0.95,
  LOW_IOU: 0.3, LOW_GATE_K: 0.5, LOW_KEEP: 0.7, LOW_VOTE: 0.5,            // pass 2 (low-score detections); a low hit's vote
  SAME_THING_IOU: 0.6, SAME_THING_VOTE: 0.5,
  BIRTH_N: 3, BIRTH_OF: 5, WRIST_BIRTH_N: 2, WRIST_BIRTH_OF: 3, TENT_MAX_S: 2, TENT_MAX: 40,
  L_HI: 1.0, L_LO: 0.5, L_MIN: -2, L_MAX: 3.5, L_BORN: 1.5, L_REVIVE: 1.5, L_GONE: -1.0, L_FOUND: 2, L_NOT_FOUND: -1.5,
  RATE_IN_VIEW: 3.0, RATE_IN_VIEW_STATIC: 1.5, RATE_NODEPTH: 0.8, RATE_NODEPTH_STATIC: 0.4,   // log-odds per second
  FLAKY_RATE: 0.5, FLAKY_N: 2, FLAKY_WINDOW_S: 300, DT_MAX: 0.25,
  VIS_HOLD_S: 0.4, VOTE_WINDOW_S: 0.5, VOTE_N: 3, VIEW_MAX: 40, VIEW_REUSE_S: 0.5, VREF_EVERY_S: 0.5,
  REVIVE_S: 600, REVIVE_D: 0.10, REVIVE_K: 0.05, REVIVE_IOU: 0.5, UNDO_S: 20, HELD_PLACE_S: 1.0,   // or its last webcam box (steady, same epoch)
  FORGET_S: 1800, FORGET_VIDEO_S: 60, GONE_KEEP_S: 600, LIVE_MAX: 120, GONE_MAX: 200,
  VOTE_SUM: 40, RELABEL_X: 1.5, VOTE_DROP: 0.05,
  EVENTS: 500, HIDDEN_LOG_S: 1.0, START_S: 5,
  MH_N: 64, MH_MOVE: 0.05, MH_EVERY_S: 30, MOVED_REFREEZE: 0.15,
  SYNC_EPS: 1e-6, RELIFT_F: 0.005, BASE_M: 0.002, BASE_DEG: 0.1,
  SYNC_MIN_M: 0.0005, SYNC_BOX: [3, 2, 6],                                  // a reframe that moves no place in the box by 0.5 mm waits
  PRED_VMAX: 1.0, PRED_S: 0.5, MOVING_SHOW_S: 1.5,                          // MOVING_SHOW_S: world.js stateOf's 'moving'
  REID_IOU: 0.5, REID_YOUNG_S: 30,                                           // not in the design (review, 7 Dec): a thing from before a webcam move, found again by its last webcam box
  // (review, 8 Dec) that box first moved by the picture's shift since (ctx.pic: world.js measures it as the webcam pans).
  // (review round 2, 8 Dec) a box seen while the webcam pans sits up to one motion step off the shift then known (the
  // shift is measured 4 times a second, the detections come between), so a thing from an older epoch is also found by
  // its last steady box, and the test is looser: IoU >= REID_IOU_LOOSE, or centres within half the larger box side plus
  // one motion step (REID_STEP_F of the picture's width, 60 px at 1280; REID_STEP_PX with no width known), sides within 2x
  REID_IOU_LOOSE: 0.3, REID_STEP_F: 0.047, REID_STEP_PX: 60, REID_SIDE_X: 2, REID_STEADY: 1,   // REID_STEADY 0: the last box only (test controls)
};
export const PH = {
  POSE_LO: 0.20, LOW_MAX: 8, LOW_NMS: 0.5,
  RELINK_MAX: 1.5, RELINK_A: 0.5, RELINK_B: 0.8, RELINK_H: 1.6, EDGE: 0.15,  // re-link gate min(1.5, 0.5 + 0.8 coastS) m
  RELINK_LINKED_S: 0.2, LIVE_IDS: 8, RELINK_DZ_SIG: 2,                    // not in the design: the depth's noise off the re-link distance                                        // a still-linked entry is a candidate after 0.2 s unseen
  LOW_IOU: 0.3, LOW_D: 0.5, LOW_ONLY_S: 2,
  COAST_OCCLUDED_S: 3, COAST_OUT_S: 10, COAST_MISSING_S: 1.0,
  KF_Q: 1.0, KF_S0: 0.05, KF_SZ: 0.04, KF_LOW_X: 2, KF_EXTRAP_S: 0.8, KF_TAU: 1, KF_VMAX: 1.5,
  KF_COAST_S: 0.2,          // not in the design: coasting (damping) starts 0.2 s after the last measurement, not between frames
  IV_ALPHA: 0.5, IV_S: 0.5, APPEAR_N: 3, APPEAR_OF: 5, MAX: 20, HIDDEN_LOG_S: 1.0,
};
export const VERDICTS = ['in_view', 'in_view_nodepth', 'occluded', 'out_of_view', 'unknown'];
const SEEN_CODE = { visible: 0, occluded: 1, out_of_view: 2, missing: 3, held: 4, gone: 5 };
const SEEN_NAME = ['visible', 'occluded', 'out_of_view', 'missing', 'held', 'gone'];
const HIDDEN = new Set(['occluded', 'out_of_view', 'missing']);
const maxSide = o => o.size ? Math.max(o.size[0], o.size[1], o.size[2]) : 0;

/* ---------- small helpers ---------- */
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => Math.hypot(a[0], a[1], a[2]);
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const fin3 = p => !!p && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2]);   // a usable point (no NaN depth)
const r3 = v => v && v.map(x => Math.round(x * 1000) / 1000);
const r1 = x => Math.round(x * 10) / 10;
export const iou = (a, b) => { const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]); const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9); };
export function quantile(a, p) { const s = Float64Array.from(a).sort(); return s[Math.min(s.length - 1, Math.round(p * (s.length - 1)))]; }
/* A webcam box moved by an image shift [dx, dy] (pixels): where that part of the picture is after the webcam panned. */
export const shiftBox = (b, s) => (b && s ? [b[0] + s[0], b[1] + s[1], b[2] + s[0], b[3] + s[1]] : null);
export function etTime(wallMs) { return new Date(wallMs).toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour12: false }) + ' ET'; }

/* The default kind matcher: the same word, singular or plural ('cup' and 'cups'; each word of a longer label). The
   page replaces it with grip's skKind (setKind). */
const singular = w => w.replace(/(ch|sh|ss|x)es$/, '$1').replace(/ies$/, 'y').replace(/([^s])s$/, '$1');
const phrase = s => String(s).toLowerCase().trim().split(/\s+/).map(singular).join(' ');
export function defaultKind(a, b) { return a != null && b != null && phrase(a) === phrase(b); }

/* Greedy global minimum: pairs [cost, track index, observation index], cheapest first, each side used once. With at
   most about 120 x 28 pairs this is close to the Hungarian optimum, in microseconds. */
export function assign(pairs, nT, nO) {
  pairs.sort((a, b) => a[0] - b[0]);
  const ut = new Uint8Array(nT), uo = new Uint8Array(nO), out = [];
  for (const p of pairs) { if (ut[p[1]] || uo[p[2]]) continue; ut[p[1]] = 1; uo[p[2]] = 1; out.push(p); }
  return out;
}

/* Should the thing have been seen? zi: depths now at 5 points on its box; ring0: 8 depths round its box when it was
   last seen (vref.ring), ringNow: the same 8 now; z0: its depth then. Relative to the surroundings, so Depth Pro 2's
   5-20% scale wander over minutes reads as neither nearer nor farther. */
export function occlusionVerdict(zi, ring0, ringNow, z0) {
  if (!(z0 > 0)) return 'in_view_nodepth';
  const q = [];
  for (let k = 0; k < 8; k++) { const a = ringNow ? ringNow[k] : NaN, b = ring0 ? ring0[k] : NaN; if (a > 0 && b > 0 && isFinite(a) && isFinite(b)) q.push(a / b); }
  let s = q.length >= 4 ? quantile(q, 0.75) : NaN;       // the upper quartile: an occluder over part of the ring only lowers ratios
  const wide = !(s >= 0.8 && s <= 1.25); if (wide) s = 1;  // a big occluder over the whole ring, or a real jump: compare absolutely
  const zExp = s * z0, m = Math.max(0.15, (wide ? 0.15 : 0.10) * zExp);
  let valid = 0, near = 0;
  for (const z of zi) if (isFinite(z) && z > 0) { valid++; if (z < zExp - m) near++; }
  if (valid < 3) return 'in_view_nodepth';
  return near >= 3 ? 'occluded' : near <= 1 ? 'in_view' : 'in_view_nodepth';
}

/* Calibration snapshots (world.js calibSnap): { v, Rw: 3 rows, o, f, mode, scale }. toWorld(p) = Rw (p - o) and
   toCam(w) = o + Rw^T w, as in world.js. */
export function camFromWorld(c, w) { const R = c.Rw; return [c.o[0] + R[0][0] * w[0] + R[1][0] * w[1] + R[2][0] * w[2], c.o[1] + R[0][1] * w[0] + R[1][1] * w[1] + R[2][1] * w[2], c.o[2] + R[0][2] * w[0] + R[1][2] * w[1] + R[2][2] * w[2]]; }
export function worldFromCam(c, p) { const q = sub(p, c.o); return [dot(c.Rw[0], q), dot(c.Rw[1], q), dot(c.Rw[2], q)]; }
const snapCopy = c => c && { v: c.v, Rw: c.Rw.map(r => r.slice()), o: c.o.slice(), f: c.f, mode: c.mode, scale: c.scale };
const snapMoved = (a, b, eps) => { for (let i = 0; i < 3; i++) { if (Math.abs(a.o[i] - b.o[i]) > eps) return true; for (let j = 0; j < 3; j++) if (Math.abs(a.Rw[i][j] - b.Rw[i][j]) > eps) return true; } return false; };
/* How far a change of calibration pose moves a stored place, at most, over the camera-frame box [-bx, bx] x [-by, by] x
   [0, bz] (the working range). The move is affine in the camera point, so its largest size is at a corner. */
export function poseShift(a, b, box) {
  let m = 0;
  for (let k = 0; k < 8; k++) {
    const p = [k & 1 ? box[0] : -box[0], k & 2 ? box[1] : -box[1], k & 4 ? box[2] : 0];
    m = Math.max(m, dist(worldFromCam(a, p), worldFromCam(b, p)));
  }
  return m;
}

/* The arm's base frame (arm.js baseWorld(): [x, y, yaw degrees, surface height]): origin on the surface under the base,
   rotated about z by the yaw, as arm.js places the robot (three.js rotation about y, which is world z). */
export function toBaseFrame(b, w) { const a = -b[2] * Math.PI / 180, c = Math.cos(a), s = Math.sin(a), x = w[0] - b[0], y = w[1] - b[1]; return [c * x - s * y, s * x + c * y, w[2] - (b[3] || 0)]; }
export function fromBaseFrame(b, r) { const a = b[2] * Math.PI / 180, c = Math.cos(a), s = Math.sin(a); return [b[0] + c * r[0] - s * r[1], b[1] + s * r[0] + c * r[1], r[2] + (b[3] || 0)]; }

/* ---------- the event log: an append-only ring ---------- */
export class EventLog {
  constructor(n = TH.EVENTS, wall = () => Date.now()) { this.n = n; this.wall = wall; this.buf = []; this.head = 0; this.total = 0; }
  add(t, eid, cls, ev, data) {
    const e = { t, wall: this.wall(), eid, cls, ev, data: data || {} };
    if (this.buf.length < this.n) this.buf.push(e); else { this.buf[this.head] = e; this.head = (this.head + 1) % this.n; }
    this.total++; return e;
  }
  all() { return this.buf.length < this.n ? this.buf.slice() : this.buf.slice(this.head).concat(this.buf.slice(0, this.head)); }
  since(t) { return this.all().filter(e => e.t >= t); }
  last(k) { const a = this.all(); return a.slice(Math.max(0, a.length - k)); }
  get length() { return this.buf.length; }
  clear() { this.buf = []; this.head = 0; }
}
/* A short line for an event (the memory panel and the Ask card's changes; at most 48 characters). */
export function eventText(e, t) {
  const ago = Math.max(0, Math.round(t - e.t)), d = e.data || {};
  const what = e.ev === 'appeared' && d.start ? `${d.n} things seen at start` : e.ev === 'moved' && d.cm ? `${e.eid} moved ${d.cm} cm`
    : e.ev === 'relabelled' ? `${e.eid} now ${d.to}` : e.ev === 'merged' && d.into ? `${e.eid} was ${d.into}` : `${e.eid} ${e.ev.replace(/_/g, ' ')}`;
  // 'back' with its gap: one time for when, the gap in brackets ("person 1 back after 2 s 0 s ago" read as two times)
  if (e.ev === 'back' && d.gap_s) return `${e.eid} back ${ago} s ago (away ${Math.round(d.gap_s)} s)`.slice(0, 48);
  return `${what} ${ago} s ago`.slice(0, 48);
}

/* The Ask card's changes (design 7.1): thing events only (people share the log: their 'appeared' and 'back' filled the
   four slots), never an undone one, and nothing from before the last time the memory was cleared (Forget everything, a
   new source, Recalibrate, pause: its ids are no longer known). evs: oldest first, as EventLog.since gives them; the
   newest n come back first. */
export const ASK_CHANGES = new Set(['appeared', 'gone', 'back', 'moved', 'relabelled', 'picked', 'placed', 'verified', 'not_found']);
export function askChanges(evs, n = 4) {
  let k = -1; for (let i = evs.length - 1; i >= 0; i--) if (evs[i].ev === 'cleared') { k = i; break; }
  return evs.slice(k + 1).filter(e => e.eid && e.cls !== 'person' && !/^person \d+$/.test(e.eid) && !e.undone && !e.merged && ASK_CHANGES.has(e.ev)).reverse().slice(0, n);
}
/* While world.js holds the memory's pose back (its settle gate: a new camera pose reaches the memory only after it has
   stayed put for 1 s), this step's webcam observations are lifted in the new pose. Mapped into the memory's own pose
   (cref) first, so the stored places and the observations agree, and the reframe when the pose settles moves both once.
   A borrowed place is the memory's own already. */
export function obsToMemPose(cref, snap, obs) {
  if (!cref || !cref.Rw || !snap || !snap.Rw) return obs;
  return obs.map(o => (o.borrowed || !fin3(o.pos) ? o : { ...o, pos: worldFromCam(cref, camFromWorld(snap, o.pos)) }));
}

/* ---------- things ---------- */
const newTrack = (o, t, cam, k) => ({
  // today's fields (world.js matchObjects); id is the number given at confirmation
  id: null, name: o.name, pos: o.pos.slice(), size: o.size ? o.size.slice() : [0.1, 0.1, 0.1], vel: [0, 0, 0], hist: [], firstSeen: t, lastSeen: t,
  stillSince: t, anchor: o.pos.slice(), static: false, frozen: null, moveVotes: 0, seenN: 0, box: null,
  // memory fields (design 4.2)
  _k: k, eid: null, tent: true, recent: 1, age: 0, birthCam: cam, votes: {}, voteSum: 0, L: 0, seen: 'visible', why: '', seenSince: t,
  vb: { webcam: [], wrist: [] }, vt: { webcam: -Infinity, wrist: -Infinity }, vlast: { webcam: null, wrist: null },
  hitsBy: { webcam: 0, wrist: 0 }, lastSeenBy: { webcam: -Infinity, wrist: -Infinity }, lastBy: cam, anch: cam,
  wbox: null, wPic: null, wboxS: null, wPicS: null, wEpoch: null, vref: null, rel: null, bEpoch: null, baseLost: false, relift: false, reseat: false, placeBefore: null,
  lastHi: t, measured: null, mh: { a: new Float32Array(TH.MH_N * 5), n: 0, i: 0 }, goneAt: null, goneWhy: '', goneEv: null,
  revT: [], flakyN: 0, loggedSeen: null, lastGap: 0, lastMissV: null, fz0: null, _hs: -1, _pred: null,
});

export class ThingMemory {
  constructor({ clock, nextId, params, wall, events } = {}) {
    this.clock = clock || (() => performance.now() / 1000);
    this.P = { ...TH, ...(params || {}) };
    let n = 1; this.nextId = nextId || (() => n++);
    this.events = events || new EventLog(this.P.EVENTS, wall);
    this.kind = defaultKind; this.kindCache = new Map(); this.kindFn = null;
    this.forgetS = this.P.FORGET_S;
    this.counts = { births: 0, revived: 0, relabelled: 0, relifted: 0, forgotten: 0, gone: 0, undone: 0, flaky: 0, reframed: 0, rebased: 0, capped: 0, merged: 0, reseated: 0, panSeated: 0 };
    this.lastCleared = null;
    this._reset();
  }
  _reset() {                     // also the calibration and base references: an empty memory has no places to keep
    this.live = []; this.tent = []; this.gone = []; this.lastStep = {}; this.startT = null; this.startIds = [];
    this.full = false; this.wasHolding = false; this.k = 0; this.stepN = 0; this.t0 = null; this.camE = undefined;
    this.cref = null; this.bref = null; this.baseE = null;
  }
  setKind(fn) { this.kind = typeof fn === 'function' ? fn : defaultKind; this.kindCache.clear(); }
  _kind(kind, a, b) {            // the matcher's answers, cached per matcher (it runs for every gated pair)
    if (kind !== this.kindFn) { this.kindFn = kind; this.kindCache.clear(); }
    const k = a + '\u0001' + b; let v = this.kindCache.get(k);
    if (v === undefined) { v = !!kind(a, b); if (this.kindCache.size > 4000) this.kindCache.clear(); this.kindCache.set(k, v); }
    return v;
  }
  setForget(s) { this.forgetS = s > 0 ? s : this.P.FORGET_S; }
  clear(why = 'cleared', t = this.clock()) {
    this._reset();
    this.lastCleared = { why, t, wall: this.events.wall() };
    this.events.add(t, null, '', 'cleared', { why });
  }
  get all() { return this.live.concat(this.tent, this.gone); }
  find(eid) { return this.live.find(x => x.eid === eid) || this.gone.find(x => x.eid === eid) || null; }

  /* ----- one step ----- */
  step(cam, hi = [], lo = [], ctx = {}) {
    const P = this.P, t = ctx.t ?? this.clock(), kind = ctx.kind || this.kind;
    if (this.t0 == null) this.t0 = t;
    if (this.startT == null) this.startT = t;
    const prev = this.lastStep[cam], dt = prev == null ? 0 : Math.min(P.DT_MAX, Math.max(0, t - prev));
    this.lastStep[cam] = t; const sn = ++this.stepN;
    if (ctx.camE !== undefined) this.camE = ctx.camE;
    // an observation with no usable place (NaN depth) is not an observation
    if (hi.some(o => !fin3(o.pos))) hi = hi.filter(o => fin3(o.pos));
    if (lo.some(o => !fin3(o.pos))) lo = lo.filter(o => fin3(o.pos));
    // the jaws opened: what was held is placed where the gripper is (rule 13). A held thing whose pick was noted
    // without the jaws ever reporting holding is placed too once the pick is HELD_PLACE_S old (it never stays 'held').
    // A ctx with no holding field (undefined or null) says nothing about the jaws: nothing is placed on that step
    if (ctx.holding != null) {
      for (const tr of this.live) if (tr.seen === 'held') {
        if (ctx.holding) tr.heldSeen = true;
        else if (tr.heldSeen || this.wasHolding || t - tr.heldAt > P.HELD_PLACE_S) this._place(tr, t, ctx);
      }
      this.wasHolding = !!ctx.holding;
    }
    // tentative tracks of this camera: one more frame in their birth window
    for (const tr of this.tent) if (tr.birthCam === cam) { tr.recent = (tr.recent << 1) & 31; tr.age++; }

    // 1. predict
    const tracks = this.live.concat(this.tent), nT = tracks.length, nH = hi.length;
    const G = new Float64Array(nT), msT = new Float64Array(nT), msH = hi.map(maxSide), msL = lo.map(maxSide), WB = new Array(nT), WS = new Array(nT);
    for (let i = 0; i < nT; i++) {
      const tr = tracks[i], p = tr._pred = this._predict(tr, t, ctx);
      if (tr.seen === 'held' && ctx.gripper) tr.pos = ctx.gripper.slice();      // while held, its place is the gripper
      G[i] = Math.max(P.GATE_MIN, P.GATE_K * this._range(p, cam, ctx)) + (this._moving(tr, t) ? P.GATE_MOVING : 0);
      msT[i] = maxSide(tr);
      WB[i] = cam === 'webcam' ? this._wboxNow(tr, ctx) : null;   // its last webcam box in today's picture (once a step)
    }
    // 2. pass 1: high observations against every live and tentative track
    const pairs = [], revC = new Array(nH);
    for (let oi = 0; oi < nH; oi++) {
      const o = hi[oi];
      for (let ti = 0; ti < nT; ti++) {
        const tr = tracks[ti], g = G[ti], d = dist(o.pos, tr._pred), older = cam === 'webcam' && tr.wEpoch != null && tr.wEpoch !== ctx.camE;
        // its last webcam box, moved by the picture's shift since when that is known (a pan: also while the webcam still
        // moves), else as it was with the webcam steady. A thing from before a webcam move is found again by it (without a
        // tag the world frame moves with the webcam, and its place may be far off by then) by its last box or its last
        // steady one (a box seen mid-pan lags the shift), with the looser re-id test (_reidFit)
        const wb = o.box ? WB[ti] : null;
        let iouv = wb && !older ? iou(o.box, wb) : 0;
        if (o.box && older) {        // and its last steady box (once a step, only for things from an older epoch)
          if (WS[ti] === undefined) WS[ti] = P.REID_STEADY && tr.wboxS ? this._boxNow(tr.wboxS, tr.wPicS, ctx) : null;
          iouv = Math.max(this._reidFit(o.box, wb, ctx), this._reidFit(o.box, WS[ti], ctx));
        }
        if (!(iouv > P.IOU_GATE || d < g)) continue;
        const labelOk = this._labelOk(tr, o.name, kind);
        if (!labelOk && older) continue;   // an older camera epoch: compatible labels only
        // another label: a gone thing of this sighting's own kind, there, is the better answer (it is revived below)
        if (!labelOk && this.gone.length && (revC[oi] === undefined ? (revC[oi] = this._reviveCandidate(o, cam, t, ctx, kind)) : revC[oi])) continue;
        const sp = this._sizePen(msH[oi], msT[ti]); if (sp < 0) continue;
        const pen = (labelOk ? 0 : P.LABEL_PEN) + sp;
        const c = o.box ? P.W_IOU * (1 - iouv) + P.W_DIST * Math.min(1, d / g) + pen : Math.min(1, d / g) + pen;
        if (c < P.KEEP_COST) pairs.push([c, ti, oi]);
      }
    }
    const mt = new Uint8Array(nT), mo = new Uint8Array(nH), usedBoxes = [];
    for (const [, ti, oi] of assign(pairs, nT, nH)) {
      const tr = tracks[ti], o = hi[oi];
      this._hit(tr, o, cam, t, ctx, true, sn); mt[ti] = 1; mo[oi] = 1;
      if (o.box) usedBoxes.push([o.box, tr]);
    }
    // 3. the same thing under a second label (two classes on one box survive the per-class NMS)
    this._sameThing(hi, mo, usedBoxes, t);
    // 4. pass 2: low observations against confirmed tracks still unmatched
    if (lo.length) {
      const p2 = [];
      for (let oi = 0; oi < lo.length; oi++) {
        const o = lo[oi];
        for (let ti = 0; ti < nT; ti++) {
          const tr = tracks[ti]; if (mt[ti] || tr.tent || tr.seen === 'held') continue;
          const g = G[ti], d = dist(o.pos, tr._pred);
          const iouv = o.box && tr.wbox && ctx.steady && tr.wEpoch === ctx.camE ? iou(o.box, tr.wbox) : 0;
          if (!(iouv >= P.LOW_IOU || d < P.LOW_GATE_K * g)) continue;
          if (!this._labelOk(tr, o.name, kind)) continue;
          const sp = this._sizePen(msL[oi], msT[ti]); if (sp < 0) continue;
          const c = (o.box ? P.W_IOU * (1 - iouv) + P.W_DIST * Math.min(1, d / g) : Math.min(1, d / g)) + sp;
          if (c < P.LOW_KEEP) p2.push([c, ti, oi]);
        }
      }
      for (const [, ti, oi] of assign(p2, nT, lo.length)) { this._hit(tracks[ti], lo[oi], cam, t, ctx, false, sn); mt[ti] = 1; }
    }
    // 5. revival by place, 6. birth (a box overlapping one used this frame by IoU >= 0.6 only adds a vote)
    const rest = [];
    for (let oi = 0; oi < nH; oi++) if (!mo[oi]) rest.push(hi[oi]);
    rest.sort((a, b) => (b.score || 0) - (a.score || 0));
    for (const o of rest) {
      if (o.box) { const u = usedBoxes.find(([b]) => iou(o.box, b) >= P.SAME_THING_IOU); if (u) { this._vote(u[1], o.name, P.SAME_THING_VOTE, t); continue; } }
      const g = this._reviveCandidate(o, cam, t, ctx, kind);
      if (g) { this._revive(g, o, cam, t, ctx, sn); if (o.box) usedBoxes.push([o.box, g]); continue; }
      if (o.borrowed) continue;   // a place borrowed from a known thing (world.js borrowPlace) never starts a new one
      const tr = newTrack(o, t, cam, ++this.k);
      tr.bornMoving = cam === 'webcam' && ctx.steady === false;   // born while the webcam moved (_reid)
      this.tent.push(tr); this._hit(tr, o, cam, t, ctx, true, sn); tr.recent = 1;
      if (o.box) usedBoxes.push([o.box, tr]);
    }
    // two webcam-born things seen in the same step are two things (_reid never merges them)
    if (cam === 'webcam') this._coSeen(t, sn);
    // tentative tracks: confirmed, or dropped when they can no longer reach 3 of 5 (2 of 3 on the wrist), or after 2 s
    this._tentatives(t);
    // re-identification after a webcam move: a thing born since, in the box of one from before, is that one
    if (cam === 'webcam' && ctx.steady) this._reid(t, ctx, kind, sn);
    // 7. misses, only where the thing should have been seen
    this._misses(cam, t, dt, ctx, sn);
    // 8. states, 9. gone, 10. forget and caps
    this._states(t, ctx);
    this._forget(t);
    for (const tr of this.live) this._mh(tr, t, false);
    if (this.startIds.length && t - this.startT > P.START_S) {
      const n = this.startIds.length; this.events.add(t, null, '', 'appeared', { start: true, n, ids: this.startIds.slice(0, 20) }); this.startIds = [];
    }
    return this.live;
  }

  _predict(tr, t, ctx) {
    if (tr.seen === 'held' && ctx.gripper) return ctx.gripper;
    let p = tr.static && tr.frozen ? tr.frozen : tr.pos;
    if (this._moving(tr, t) && t - tr.lastSeen < this.P.PRED_S && tr.vel) {
      const s = norm(tr.vel), k = s > this.P.PRED_VMAX ? this.P.PRED_VMAX / s : 1, h = Math.min(t - tr.lastSeen, this.P.PRED_S) * k;
      p = [p[0] + tr.vel[0] * h, p[1] + tr.vel[1] * h, p[2] + tr.vel[2] * h];
    }
    return p;
  }
  _moving(tr, t) { return !tr.static && t - (tr.lastMoveT ?? -1e9) < this.P.MOVING_SHOW_S; }
  _range(p, cam, ctx) { return ctx.camPos ? dist(p, ctx.camPos) : cam === 'webcam' && ctx.toCam ? norm(ctx.toCam(p)) : 0; }
  /* A thing's last webcam box in today's picture: moved by the picture's shift since it was seen (ctx.pic, the same
     segment: no cut between), else as it was with the webcam steady (no shift known: a cut, a test with no shift), else
     null. Round 14's rule (the box only with the webcam steady, the same epoch) is the case with no shift known. */
  _wboxNow(tr, ctx) { return tr.wbox ? this._boxNow(tr.wbox, tr.wPic, ctx) : null; }
  /* The same for any stored box with the picture's shift when it was seen (also the last steady box, wboxS / wPicS). */
  _boxNow(box, a, ctx) {
    const b = ctx.pic;
    if (a && b && a.seg === b.seg) return shiftBox(box, [b.x - a.x, b.y - a.y]);
    return ctx.steady ? box : null;
  }
  /* The re-id test across a webcam move (review round 2, 8 Dec): 0 (no), else a score in (IOU_GATE, 1]: the IoU when
     >= REID_IOU_LOOSE, or (centres within half the larger side plus one motion step, sides within REID_SIDE_X) just over
     the pass-1 gate. A handbag 50 px wide 15-20 px off its shifted box is IoU ~0.5; this keeps it. */
  _reidFit(a, b, ctx) {
    if (!a || !b) return 0;
    const P = this.P, r = iou(a, b);
    if (r >= P.REID_IOU_LOOSE) return r;
    const sa = Math.max(a[2] - a[0], a[3] - a[1]), sb = Math.max(b[2] - b[0], b[3] - b[1]);
    if (!(sa > 0 && sb > 0) || Math.max(sa, sb) > P.REID_SIDE_X * Math.min(sa, sb)) return 0;
    const step = ctx.pic && ctx.pic.w > 0 ? P.REID_STEP_F * ctx.pic.w : P.REID_STEP_PX;
    const c = Math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2);
    return c <= 0.5 * Math.max(sa, sb) + step ? Math.max(r, P.IOU_GATE + 0.01) : 0;
  }
  /* Young webcam-born things (REID_YOUNG_S) note which tracks were seen in the same step: never the same thing. */
  _coSeen(t, sn) {
    const P = this.P; let young = false;
    for (const y of this.tent) if (y._hs === sn && y.birthCam === 'webcam') { young = true; break; }
    if (!young) for (const y of this.live) if (y._hs === sn && y.birthCam === 'webcam' && t - y.firstSeen <= P.REID_YOUNG_S) { young = true; break; }
    if (!young) return;
    const hit = this.live.concat(this.tent).filter(x => x._hs === sn);
    for (const y of hit) if (y.birthCam === 'webcam' && t - y.firstSeen <= P.REID_YOUNG_S) {
      const co = y.co || (y.co = new Set());
      for (const x of hit) if (x !== y) co.add(x._k);
    }
  }
  /* Is its place unknown? Without a tag the world frame moves with the webcam, so a place seen before a webcam move (an
     older camera epoch) says nothing about where the thing is now (review, 8 Dec): it is listed but not drawn, not
     counted as hidden, sent to Ask without a position and never planned to. With a tag (the frame is the tag's) the
     place is kept. Places from the wrist (relative to the arm's base) are always known. A thing in view whose next
     sighting has not come since the epoch changed (0.25 s apart while the webcam pans) keeps its place. */
  _epochLost(tr) { return tr.anch === 'webcam' && tr.wEpoch != null && this.camE !== undefined && tr.wEpoch !== this.camE && !(this.cref && this.cref.mode === 'tag'); }
  placeLost(tr) { return tr.seen !== 'visible' && tr.seen !== 'held' && this._epochLost(tr); }
  _labelOk(tr, name, kind) { return (tr.voteSum > 0 && (tr.votes[name] || 0) / tr.voteSum >= this.P.LABEL_SHARE) || this._kind(kind, name, tr.name); }
  _sizePen(a, b) {           // the largest sides: 0, the size penalty, or -1 to reject the pair
    if (!(a > 0 && b > 0)) return 0;
    const x = a > b ? a / b : b / a;
    return x > this.P.SIZE_REJECT_X ? -1 : x > this.P.SIZE_PEN_X ? this.P.SIZE_PEN : 0;
  }
  _sameThing(hi, mo, usedBoxes, t) {
    for (let oi = 0; oi < hi.length; oi++) {
      const o = hi[oi]; if (mo[oi] || !o.box) continue;
      const u = usedBoxes.find(([b]) => iou(o.box, b) >= this.P.SAME_THING_IOU);
      if (u) { this._vote(u[1], o.name, this.P.SAME_THING_VOTE, t); mo[oi] = 1; }
    }
  }
  _vote(tr, name, w, t) {
    const P = this.P, v = tr.votes;
    v[name] = (v[name] || 0) + w; tr.voteSum += w;
    if (tr.voteSum > P.VOTE_SUM) {                // capped by scaling down: however long the old label was seen, a new one seen steadily takes over after about 37 votes (3.4 s at 11 Hz)
      const k = P.VOTE_SUM / tr.voteSum; tr.voteSum = 0;
      for (const n in v) { v[n] *= k; if (v[n] < P.VOTE_DROP && n !== tr.name && n !== name) delete v[n]; else tr.voteSum += v[n]; }
    }
    let top = tr.name, tv = v[tr.name] || 0;
    for (const n in v) if (v[n] > tv) { top = n; tv = v[n]; }
    if (top === tr.name) return;
    if (tr.tent) { tr.name = top; return; }
    if (tv >= P.RELABEL_X * (v[tr.name] || 0)) {   // hysteresis; the eid never changes
      const from = tr.name; tr.name = top; this.counts.relabelled++; this._ev(t, tr, 'relabelled', { from, to: top });
    }
  }
  /* A sighting. High: L + 1, a full vote, the place kept (wbox, vref, relift, base frame) and world.js's updateObj;
     low: L + 0.5, half a vote, never moves or unfreezes anything. */
  _hit(tr, o, cam, t, ctx, high, sn) {
    const P = this.P;
    tr.L = Math.min(P.L_MAX, tr.L + (high ? P.L_HI : P.L_LO));
    this._vote(tr, o.name, high ? 1 : P.LOW_VOTE, t);
    if (t > tr.lastSeen) tr.lastGap = t - tr.lastSeen;
    tr.lastSeen = t; tr.hitsBy[cam]++; tr.lastSeenBy[cam] = t; tr.lastBy = cam; tr._hs = sn;
    if (high) { tr.lastHi = t; tr.baseLost = false; }
    if (tr.tent) tr.recent |= 1;
    if (tr.seen === 'held') { if (ctx.gripper) tr.pos = ctx.gripper.slice(); return; }   // its place is the gripper
    if (high) this._seat(tr, o, cam, t, ctx);
    const wasStatic = tr.static, unf = tr.unfrozen || 0;
    if (ctx.hit) ctx.hit(tr, o, high, t);
    if (!high) return;
    // (review round 2, 8 Dec) without a tag the world frame moves with the webcam: no 'moved' while it is not steady
    const quiet = cam === 'webcam' && ctx.steady === false && !(this.cref && this.cref.mode === 'tag');
    if (!tr.tent && !quiet && (tr.unfrozen || 0) > unf) this._ev(t, tr, 'moved', { cm: tr.frozen ? Math.round(100 * dist(o.pos, tr.frozen)) : null, how: 'unfrozen' });
    if (quiet && (tr.unfrozen || 0) > unf) tr.fz0 = null;   // nor when it is still again: its place before is not comparable
    if (!wasStatic && tr.static && tr.frozen) {
      if (!tr.tent && !quiet && tr.fz0 && dist(tr.frozen, tr.fz0) > P.MOVED_REFREEZE) this._ev(t, tr, 'moved', { cm: Math.round(100 * dist(tr.frozen, tr.fz0)), how: 'still again elsewhere' });
      tr.fz0 = tr.frozen.slice();
    }
  }
  /* The place-keeping part of a high hit (design 4.4, the parts that need no world.js state). */
  _seat(tr, o, cam, t, ctx) {
    if (cam === 'webcam') {
      // a place lost at a webcam move: this sighting is its place again (as a relift: no 'moved', stays static)
      if (this.placeLost(tr)) { tr.relift = true; tr.reseat = true; }
      // (review round 2, 8 Dec) the first sighting in a newer epoch of a thing still in view (no tag): its place is from
      // the frame before the move, so this sighting is its place (no 'moved' for the frame's drift; counted apart)
      if (!tr.tent && !tr.relift && this._epochLost(tr)) { tr.relift = true; tr.reseat = true; tr.panSeat = true; }
      if (o.box) { tr.wbox = o.box.slice(); tr.wPic = ctx.pic ? { ...ctx.pic } : null; }
      if (o.box && ctx.steady) { tr.wboxS = tr.wbox; tr.wPicS = tr.wPic; }   // its last steady box (re-id; never changed in place)
      tr.wEpoch = ctx.camE; tr.anch = 'webcam';
      if (ctx.ring && o.box && (!tr.vref || t - tr.vref.t >= this.P.VREF_EVERY_S || tr.relift)) { const ring = ctx.ring(o); if (ring) tr.vref = { z: o.z, ring, t }; }
      if (tr.relift) {                            // reseat the place lifted before a focal / scale change (6.3); stays static, no 'moved'
        tr.pos = o.pos.slice(); tr.anchor = o.pos.slice(); tr.p3 = []; tr.hist = [];
        if (tr.static) { tr.frozen = o.pos.slice(); tr.fbox = null; tr.moveVotes = 0; tr.fz0 = tr.frozen.slice(); }
        if (!tr.static && tr.panSeat) tr.fz0 = null;   // a refreeze after the move is not compared with a place in the old frame
        if (tr.panSeat) this.counts.panSeated++; else if (tr.reseat) this.counts.reseated++; else this.counts.relifted++;
        tr.relift = false; tr.reseat = false; tr.panSeat = false; tr.placeBefore = null;
      }
    } else {
      tr.anch = 'wrist'; tr.rel = ctx.base ? toBaseFrame(ctx.base, o.pos) : null; tr.bEpoch = ctx.baseE ?? this.baseE;
    }
  }
  _reviveCandidate(o, cam, t, ctx, kind) {
    let best = null, bd = Infinity;
    for (const g of this.gone) {
      if (t - g.goneAt > this.P.REVIVE_S) continue;
      const p = g.static && g.frozen ? g.frozen : g.pos, d = dist(o.pos, p);
      // in place by 3D distance, or (webcam steady, same epoch) by its last webcam box: the depth wobbles more than 0.05 r far off
      const boxOk = cam === 'webcam' && o.box && g.wbox && ctx.steady && g.wEpoch === ctx.camE && iou(o.box, g.wbox) >= this.P.REVIVE_IOU;
      if ((d > Math.max(this.P.REVIVE_D, this.P.REVIVE_K * this._range(p, cam, ctx)) && !boxOk) || !this._labelOk(g, o.name, kind)) continue;
      if (this._sizePen(maxSide(o), maxSide(g)) < 0) continue;
      const k = boxOk ? d - 1e3 : d;                  // a box in place first, then the nearest
      if (k < bd) { bd = k; best = g; }
    }
    return best;
  }
  _revive(tr, o, cam, t, ctx, sn) {
    const P = this.P, gap = t - tr.lastSeen, goneFor = t - tr.goneAt;
    this.gone.splice(this.gone.indexOf(tr), 1); this.live.push(tr);
    if (goneFor <= P.UNDO_S && tr.goneEv) { tr.goneEv.undone = true; this.counts.undone++; tr.flakyN++; this.counts.flaky++; }
    tr.revT = tr.revT.filter(x => t - x <= P.FLAKY_WINDOW_S); tr.revT.push(t);
    tr.goneAt = null; tr.goneWhy = ''; tr.goneEv = null; tr.vb = { webcam: [], wrist: [] }; tr.loggedSeen = null;
    this._hit(tr, o, cam, t, ctx, true, sn); tr.L = P.L_REVIVE;
    this._setSeen(tr, 'visible', '', t); this.counts.revived++;
    this._ev(t, tr, 'back', { from: 'gone', gap_s: r1(gap) });
  }
  /* A webcam move makes every thing seen before it out of view ('the webcam moved since'). When the view comes back,
     the detector often finds a thing again before the webcam counts as steady (1 s after the move), and it is born again
     under a new id. Here (webcam steady) a young webcam-born thing in the current epoch (born in the last REID_YOUNG_S)
     whose last webcam box covers (IoU >= REID_IOU) the last webcam box of an older thing of a compatible label is that
     thing: (a) the older one is still in an older epoch and was last seen before the young one was born (never both in
     view): it takes the young one's place and sightings; (b) the older one was found again by its box in this step and
     the young one was not seen: it is the copy born before the webcam was steady. Either way the older one keeps its id
     and the young one leaves ('merged'). Not in the design (review, 7 Dec: 5 objects got 12 ids in a 120 s pan clip).
     Round 2 (8 Dec): "never both in view" is that the two were never seen in the same step (_coSeen), not the times
     of their first and last sightings (a mid-pan sighting of the older one after the copy's birth kept them apart);
     the older one's last steady box counts too, and the test is _reidFit's in (a), and in (b) for a copy born while
     the webcam moved (one born steady needs IoU >= REID_IOU). */
  _reid(t, ctx, kind, sn) {
    const P = this.P;
    for (const o of this.live.slice()) {
      if (!this.live.includes(o) || o.anch !== 'webcam' || o.wEpoch == null || !o.wbox || o.seen === 'held') continue;
      const older = o.wEpoch !== ctx.camE;
      if (!older && o._hs !== sn) continue;
      let best = null, bv = 0, ob, os;
      for (const y of this.live) {
        if (y === o || y.wEpoch !== ctx.camE || !y.wbox || y.birthCam !== 'webcam' || y.hitsBy.wrist > 0 || y.seen === 'held') continue;
        if (t - y.firstSeen > P.REID_YOUNG_S || y.firstSeen <= o.firstSeen || !this._labelOk(o, y.name, kind)) continue;
        if (older ? (y.co && y.co.has(o._k)) || y.firstSeen <= o.firstSeen : y._hs === sn) continue;
        const yb = this._wboxNow(y, ctx); if (!yb) continue;
        if (ob === undefined) { ob = this._wboxNow(o, ctx); os = P.REID_STEADY && o.wboxS ? this._boxNow(o.wboxS, o.wPicS, ctx) : null; }
        const v = older || y.bornMoving ? Math.max(this._reidFit(yb, ob, ctx), this._reidFit(yb, os, ctx))
          : ((r) => (r >= P.REID_IOU ? r : 0))(Math.max(ob ? iou(yb, ob) : 0, os ? iou(yb, os) : 0));
        if (v > bv) { bv = v; best = y; }
      }
      if (best) this._merge(o, best, t, older);
    }
  }
  _merge(o, y, t, take) {
    const gap = t - o.lastSeen;
    if (take) for (const k of ['pos', 'size', 'vel', 'hist', 'box', 'lastSeen', 'stillSince', 'anchor', 'static', 'frozen', 'moveVotes', 'wbox', 'wEpoch', 'vref',
      'p3', 'ia', 'ib', 'fbox', 'iOut', 'judged', 'lastMoveT', 'frozenAt', 'lastHi', 'vb', 'vt', 'vlast', 'lastBy', '_hs', 'fz0', 'lastMissV', 'drawnT', 'drawnBox', 'wPic', 'wboxS', 'wPicS']) if (k in y) o[k] = y[k];
    o.seenN += y.seenN; o.hitsBy.webcam += y.hitsBy.webcam; o.lastSeenBy.webcam = Math.max(o.lastSeenBy.webcam, y.lastSeenBy.webcam);
    for (const n in y.votes) { o.votes[n] = (o.votes[n] || 0) + y.votes[n]; o.voteSum += y.votes[n]; }
    if (take) { o.anch = 'webcam'; o.relift = false; o.placeBefore = null; o.lastGap = gap; }
    o.L = Math.max(o.L, y.L);
    this.live.splice(this.live.indexOf(y), 1); this.counts.merged++;
    for (const e of this.events.all()) if (e.eid === y.eid && e.ev === 'appeared') e.merged = o.eid;   // not a new thing after all (askChanges)
    this._ev(t, y, 'merged', { into: o.eid });
    if (take) this._setSeen(o, y.seen, y.why, t);
    this._mh(o, t, true);
    if (o.loggedSeen && o.seen === 'visible') { this._ev(t, o, 'back', { gap_s: r1(gap) }); o.loggedSeen = null; }
  }
  _flaky(tr, t) { let n = 0; for (const x of tr.revT) if (t - x <= this.P.FLAKY_WINDOW_S) n++; return n >= this.P.FLAKY_N; }
  _tentatives(t) {
    const P = this.P, keep = [];
    for (const tr of this.tent) {
      const wrist = tr.birthCam === 'wrist', bits = tr.recent & (wrist ? 7 : 31);
      let n = 0; for (let b = bits; b; b >>= 1) n += b & 1;
      if (n >= (wrist ? P.WRIST_BIRTH_N : P.BIRTH_N)) { this._confirm(tr, t); continue; }
      // every hit it has has left the window it could still complete: 3 misses in a row (2 on the wrist)
      const dead = wrist ? (tr.recent & 3) === 0 : (tr.recent & 7) === 0;
      if (dead || t - tr.firstSeen > P.TENT_MAX_S) continue;
      keep.push(tr);
    }
    if (keep.length > P.TENT_MAX) { keep.sort((a, b) => a.firstSeen - b.firstSeen); keep.splice(0, keep.length - P.TENT_MAX); }
    this.tent = keep;
  }
  _confirm(tr, t) {
    tr.tent = false; tr.L = Math.max(tr.L, this.P.L_BORN);
    tr.id = this.nextId(); tr.eid = `${tr.name} ${tr.id}`;
    this.live.push(tr); this.counts.births++; this._setSeen(tr, 'visible', '', t); this._mh(tr, t, true);
    if (t - this.startT <= this.P.START_S) this.startIds.push(tr.eid);
    else this._ev(t, tr, 'appeared', { position: r3(tr.pos) });
  }
  /* Verdicts for the confirmed tracks this camera did not see. At most VIEW_MAX calls to ctx.view per step, oldest
     verdict first; the rest reuse a verdict under 0.5 s old, else 'unknown' (no decay). */
  _misses(cam, t, dt, ctx, sn) {
    const P = this.P, need = [];
    for (const tr of this.live) {
      if (tr._hs === sn || tr.seen === 'held') continue;
      const v = this._forced(tr, cam, ctx);
      if (v) this._verdict(tr, cam, t, v, dt); else need.push(tr);
    }
    if (need.length > P.VIEW_MAX) need.sort((a, b) => a.vt[cam] - b.vt[cam]);
    for (let i = 0; i < need.length; i++) {
      const tr = need[i]; let v;
      if (i < P.VIEW_MAX && ctx.view) { v = ctx.view(tr) || 'unknown'; tr.vt[cam] = t; tr.vlast[cam] = v; }
      else v = tr.vlast[cam] && t - tr.vt[cam] < P.VIEW_REUSE_S ? tr.vlast[cam] : 'unknown';
      this._verdict(tr, cam, t, v, dt);
    }
  }
  /* Verdicts that need no look: design 6.1 step 1 and 6.2 step 1 (fields of the track only), the older camera epoch
     and the typed base (6.3), which take no misses until a sighting. */
  _forced(tr, cam, ctx) {
    if (cam === 'webcam') {
      if (tr.wEpoch != null && ctx.camE !== undefined && tr.wEpoch !== ctx.camE) return 'out_of_view';
      if (tr.hitsBy.webcam < 2 || !tr.wbox) return 'unknown';
    } else {
      if (tr.baseLost) return 'out_of_view';
      if (tr.hitsBy.wrist < 2) return 'unknown';
    }
    return null;
  }
  _verdict(tr, cam, t, v, dt) {
    const P = this.P, vb = tr.vb[cam];
    vb.push([t, v]); if (vb.length > P.VOTE_N) vb.shift();
    let rate = v === 'in_view' ? (tr.static ? P.RATE_IN_VIEW_STATIC : P.RATE_IN_VIEW) : v === 'in_view_nodepth' ? (tr.static ? P.RATE_NODEPTH_STATIC : P.RATE_NODEPTH) : 0;
    if (rate && this._flaky(tr, t)) rate *= P.FLAKY_RATE;
    if (rate) { tr.L = Math.max(P.L_MIN, tr.L - rate * dt); tr.lastMissV = v; }
  }
  /* The majority of the last 3 verdicts of one camera within 0.5 s: 'in' (in_view*), 'occluded', 'out_of_view',
     'unknown', or null with none; a tie goes to the newest. */
  _majority(vb, t) {
    const c = { in: 0, occluded: 0, out_of_view: 0, unknown: 0 }; let last = null;
    for (const [ti, v] of vb) { if (t - ti > this.P.VOTE_WINDOW_S) continue; const k = v === 'in_view' || v === 'in_view_nodepth' ? 'in' : v; c[k]++; last = k; }
    if (!last) return null;
    let best = last; for (const k in c) if (c[k] > c[best]) best = k;
    return best;
  }
  _state(tr, t) {
    if (tr.seen === 'held') return ['held', 'in the gripper'];
    if (tr.baseLost) return ['out_of_view', "the arm's base was set again"];
    if (t - tr.lastSeen <= this.P.VIS_HOLD_S) return ['visible', ''];
    const m = { webcam: this._majority(tr.vb.webcam, t), wrist: this._majority(tr.vb.wrist, t) };
    if (m.webcam === 'in' || m.wrist === 'in') return ['missing', 'should be in view but has not been seen for a moment'];
    if (m.webcam === 'occluded' || m.wrist === 'occluded') return ['occluded', 'something is in front of it'];
    const why = this._epochLost(tr) ? 'place unknown: the webcam moved'
      : tr.anch === 'webcam' && tr.wEpoch != null && this.camE !== undefined && tr.wEpoch !== this.camE ? 'the webcam moved since'
      : tr.hitsBy.webcam < 2 ? "not in the wrist camera's view"
      : m.webcam === 'out_of_view' ? "outside the webcam's view" : 'cannot be checked from here now';
    return ['out_of_view', why];
  }
  _setSeen(tr, s, why, t) {
    if (s !== tr.seen) { tr.seen = s; tr.seenSince = t; this._mh(tr, t, true); }
    tr.why = why;
  }
  _states(t, ctx) {
    const P = this.P;
    for (const tr of this.live.slice()) {
      const [s, why] = this._state(tr, t);
      this._setSeen(tr, s, why, t);
      if (HIDDEN.has(s) && tr.loggedSeen !== s && t - tr.seenSince >= P.HIDDEN_LOG_S) { this._ev(t, tr, s, { why }); tr.loggedSeen = s; }
      else if (s === 'visible' && tr.loggedSeen) { this._ev(t, tr, 'back', { gap_s: r1(tr.lastGap) }); tr.loggedSeen = null; }
      if (tr.L <= P.L_GONE && s !== 'held') this._toGone(tr, t, tr.lastMissV === 'in_view' ? 'not seen where it was, with a clear line of sight'
        : 'not seen where it was (the depth could not tell whether something was in front)');
    }
  }
  _toGone(tr, t, why) {
    const i = this.live.indexOf(tr); if (i < 0) return;
    this.live.splice(i, 1);
    tr.goneAt = t; tr.goneWhy = why; tr.seen = 'gone'; tr.seenSince = t; tr.why = why; tr.loggedSeen = null;
    this._mh(tr, t, true);
    tr.goneEv = this._ev(t, tr, 'gone', { why }); this.counts.gone++;
    this.gone.push(tr);
  }
  _forget(t) {
    const P = this.P;
    for (const tr of this.live.slice()) {
      if ((tr.seen === 'occluded' || tr.seen === 'out_of_view') && t - tr.lastSeen > this.forgetS) this._drop(tr, t, `hidden for over ${Math.round(this.forgetS / 60)} min`);
    }
    while (this.live.length > P.LIVE_MAX) {          // the longest-hidden goes first
      let w = null;
      for (const tr of this.live) if (tr.seen !== 'held' && (!w || (tr.seen !== 'visible') > (w.seen !== 'visible') || ((tr.seen !== 'visible') === (w.seen !== 'visible') && tr.lastSeen < w.lastSeen))) w = tr;
      if (!w) break;
      this._drop(w, t, 'memory full'); this.counts.capped++;
    }
    this.gone = this.gone.filter(g => t - g.goneAt <= P.GONE_KEEP_S);
    if (this.gone.length > P.GONE_MAX) { this.gone.sort((a, b) => a.goneAt - b.goneAt); this.gone.splice(0, this.gone.length - P.GONE_MAX); this.counts.capped++; }
    this.full = this.live.length >= P.LIVE_MAX || this.gone.length >= P.GONE_MAX;   // while a cap binds, not for the session
  }
  _drop(tr, t, why) { const i = this.live.indexOf(tr); if (i < 0) return; this.live.splice(i, 1); this.counts.forgotten++; this._ev(t, tr, 'forgotten', { why }); }
  _ev(t, tr, ev, data) { return this.events.add(t, tr.eid, tr.name, ev, data); }
  /* The memory history: a ring of 64 [t, x, y, z, seen], on a move over 5 cm, a change of seen, or every 30 s. */
  _mh(tr, t, force) {
    const P = this.P, h = tr.mh, a = h.a, p = tr.static && tr.frozen ? tr.frozen : tr.pos, code = SEEN_CODE[tr.seen] ?? 0, tr0 = t - this.t0;
    if (!force && h.n) {
      const j = ((h.i + P.MH_N - 1) % P.MH_N) * 5;
      if (Math.hypot(p[0] - a[j + 1], p[1] - a[j + 2], p[2] - a[j + 3]) <= P.MH_MOVE && a[j + 4] === code && tr0 - a[j] < P.MH_EVERY_S) return;
    }
    const j = h.i * 5; a[j] = tr0; a[j + 1] = p[0]; a[j + 2] = p[1]; a[j + 3] = p[2]; a[j + 4] = code;
    h.i = (h.i + 1) % P.MH_N; h.n = Math.min(P.MH_N, h.n + 1);
  }

  /* ----- held (rule 13) ----- */
  _place(tr, t, ctx) {
    const g = ctx.gripper || tr.pos;
    tr.pos = [g[0], g[1], g[2] - (tr.size ? tr.size[2] / 2 : 0)];
    tr.anchor = tr.pos.slice(); tr.frozen = null; tr.static = false; tr.stillSince = tr.lastMoveT = t; tr.p3 = []; tr.hist = [];
    tr.ia = tr.ib = tr.fbox = null; tr.fz0 = null; tr.moveVotes = 0; tr.vel = [0, 0, 0];
    tr.anch = 'wrist'; tr.rel = ctx.base ? toBaseFrame(ctx.base, tr.pos) : null; tr.bEpoch = ctx.baseE ?? this.baseE; tr.baseLost = false;
    tr.vb = { webcam: [], wrist: [] }; tr.seen = 'placed';  // not a state: _state works it out again
    const [s, why] = this._state(tr, t); this._setSeen(tr, s, why, t);
    this._ev(t, tr, 'placed', { position: r3(tr.pos) });
  }

  /* ----- notes from the skills (design 7.6); false for an unknown id, or a not_found while holding ----- */
  note(eid, ev, data = {}, ctx = {}) {
    const P = this.P, t = ctx.t ?? this.clock(), holding = ctx.holding ?? this.wasHolding;
    let tr = this.live.find(x => x.eid === eid); const wasGone = !tr;
    if (!tr) tr = this.gone.find(x => x.eid === eid);
    if (!tr) return false;
    const camOf = by => (String(by || 'wrist').startsWith('webcam') ? 'webcam' : 'wrist');
    const seenNow = by => { const c = camOf(by); if (t > tr.lastSeen) tr.lastGap = t - tr.lastSeen; tr.lastSeen = t; tr.hitsBy[c]++; tr.lastSeenBy[c] = t; tr.lastBy = c; tr.baseLost = false; };
    const reviveNote = () => {
      this.gone.splice(this.gone.indexOf(tr), 1); this.live.push(tr);
      tr.revT = tr.revT.filter(x => t - x <= P.FLAKY_WINDOW_S); tr.revT.push(t);
      tr.goneAt = null; tr.goneWhy = ''; tr.goneEv = null; tr.vb = { webcam: [], wrist: [] }; tr.loggedSeen = null; this.counts.revived++;
      this._ev(t, tr, 'revived', { by: data.by || 'wrist' });
    };
    switch (ev) {
      case 'found':
        if (wasGone) reviveNote();
        seenNow(data.by); tr.L = Math.max(tr.L, P.L_FOUND); this._setSeen(tr, 'visible', '', t);
        this._ev(t, tr, 'found', { by: data.by || 'wrist' }); return true;
      case 'verified':
        if (wasGone) reviveNote();
        tr.measured = { t, position: data.position || null, size: data.size || null, support: data.support ?? null, top: data.top ?? null, by: data.by || 'wrist lock' };
        seenNow(data.by); tr.L = P.L_MAX; this._setSeen(tr, 'visible', '', t);
        this._ev(t, tr, 'verified', { by: tr.measured.by }); return true;
      case 'not_found':
        if (holding) return false;              // a look while holding may have seen the held thing: never mark gone
        if (wasGone) { this._ev(t, tr, 'not_found', { strong: !!data.strong }); return true; }
        if (data.strong) { tr.L = P.L_NOT_FOUND; this._ev(t, tr, 'not_found', { strong: true }); this._toGone(tr, t, 'the wrist camera looked and it was not there'); }
        else { tr.L = Math.min(tr.L, 0); this._ev(t, tr, 'not_found', { weak: true }); }
        return true;
      case 'picked':
        if (wasGone) return false;
        tr.seen = 'held'; tr.seenSince = tr.heldAt = t; tr.heldSeen = !!holding; tr.why = 'in the gripper'; tr.static = false; tr.frozen = null; tr.fz0 = null; tr.moveVotes = 0;
        tr.stillSince = tr.lastMoveT = t; tr.p3 = []; tr.hist = []; tr.ia = tr.ib = tr.fbox = null; tr.wbox = null; tr.vref = null; tr.relift = false; tr.placeBefore = null;
        if (ctx.gripper) { tr.pos = ctx.gripper.slice(); tr.anchor = tr.pos.slice(); }
        this._mh(tr, t, true); this._ev(t, tr, 'picked', {}); return true;
      case 'placed':
        if (wasGone || tr.seen !== 'held') return false;
        this._place(tr, t, ctx); return true;
      default: return false;
    }
  }

  /* ----- calibration and base changes (design 6.3); world.js omSync calls these before each step ----- */
  /* cref is what the stored webcam places agree with: its pose (v, Rw, o) moves on only with a reframe, its focal length
     and scale class only with a relift. So changes too small to act on (the feet height EMA rewrites c.o on most frames)
     add up until they matter, and none is lost. */
  syncCalib(snap, why = '', t = this.clock()) {
    if (!snap || !snap.Rw) return null;
    const c = this.cref, P = this.P;
    if (!c) { this.cref = snapCopy(snap); return null; }
    let did = null;
    // the pose: keep every webcam-anchored place where the camera saw it, once some place would move by SYNC_MIN_M
    if ((snap.v !== c.v || snapMoved(snap, c, P.SYNC_EPS)) && poseShift(c, snap, P.SYNC_BOX) > P.SYNC_MIN_M) {
      const fn = w => worldFromCam(snap, camFromWorld(c, w));
      for (const tr of this.all) if (tr.anch === 'webcam') this._mapPoints(tr, fn);
      c.v = snap.v; c.Rw = snap.Rw.map(r => r.slice()); c.o = snap.o.slice();
      this.counts.reframed++; did = 'reframed';
    }
    const fCh = c.f > 0 && snap.f > 0 && Math.abs(snap.f / c.f - 1) > P.RELIFT_F, sCh = (c.scale || '') !== (snap.scale || '');
    if (fCh || sCh) {                               // the scale: lifted again from the next webcam sighting
      const say = why || (sCh ? `the scale changed (${c.scale} to ${snap.scale})` : 'the focal length changed');
      for (const tr of this.all) if (tr.anch === 'webcam') { tr.relift = true; tr.vref = null; tr.placeBefore = say; }
      c.f = snap.f; c.scale = snap.scale; did = 'relift';
    } else if (!(c.f > 0)) c.f = snap.f;           // the first focal length known
    c.mode = snap.mode;
    return did;
  }
  syncBase(b, n, t = this.clock()) {
    if (!b) return null;
    const old = this.bref;
    if (this.baseE == null || !old) { this.baseE = n; this.bref = b.slice(); return null; }
    if (n !== this.baseE) {                         // a base typed by the user: wrist-anchored places are no longer known
      // the user types x, y and the yaw, never the surface height: a desk that moved meanwhile (the no-tag camera height,
      // between two steps) still carries what stands on it
      const dz = (b[3] || 0) - (old[3] || 0);
      if (Math.abs(dz) > this.P.BASE_M) for (const tr of this.all) if (tr.anch === 'wrist') this._mapPoints(tr, w => [w[0], w[1], w[2] + dz]);
      for (const tr of this.live.concat(this.tent)) if (tr.anch === 'wrist' && tr.bEpoch !== n) {
        tr.baseLost = true; tr.measured = null; tr.vb.wrist = [];
        if (!tr.tent && tr.seen !== 'held') this._setSeen(tr, 'out_of_view', "the arm's base was set again", t);
      }
      this.baseE = n; this.bref = b.slice(); return 'typed';
    }
    const dyaw = Math.abs((((b[2] - old[2]) % 360) + 540) % 360 - 180);
    if (Math.hypot(b[0] - old[0], b[1] - old[1], (b[3] || 0) - (old[3] || 0)) > this.P.BASE_M || dyaw > this.P.BASE_DEG) {
      // the base moved by itself (camera height): its things move with it, those of a base typed again too (where they
      // were is still the best guess, and the desk under them moved with the frame; S6, P6: without this a box seen
      // again after a typed base was a new thing once the no-tag frame had drifted past the gate)
      const fn = w => fromBaseFrame(b, toBaseFrame(old, w));
      for (const tr of this.all) if (tr.anch === 'wrist') this._mapPoints(tr, fn);
      this.bref = b.slice(); this.counts.rebased++; return 'auto';
    }
    return null;
  }
  _mapPoints(tr, fn) {
    const v = tr.vel && norm(tr.vel) > 0 ? sub(fn(add(tr.pos, tr.vel)), fn(tr.pos)) : null;
    tr.pos = fn(tr.pos); if (v) tr.vel = v;
    if (tr.frozen) tr.frozen = fn(tr.frozen);
    if (tr.anchor) tr.anchor = fn(tr.anchor);
    if (tr.fz0) tr.fz0 = fn(tr.fz0);
    if (tr.p3) tr.p3 = tr.p3.map(h => [h[0], fn(h[1])]);
    if (tr.hist) tr.hist = tr.hist.map(h => [h[0], fn(h[1])]);
    const h = tr.mh, a = h.a;
    for (let k = 0; k < h.n; k++) { const j = k * 5, w = fn([a[j + 1], a[j + 2], a[j + 3]]); a[j + 1] = w[0]; a[j + 2] = w[1]; a[j + 3] = w[2]; }
  }

  /* ----- queries (design 4.6) ----- */
  conf(tr) { return 1 / (1 + Math.exp(-tr.L)); }
  seenBy(tr) { return tr.hitsBy.webcam > 0 && tr.hitsBy.wrist > 0 ? 'both' : tr.hitsBy.wrist > 0 ? 'wrist' : 'webcam'; }
  labels(tr) { const s = tr.voteSum || 1; return Object.entries(tr.votes).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([c, w]) => ({ class: c, share: Math.round(100 * w / s) / 100 })); }
  /* The memory fields for one live thing (the scene graph adds them to today's object entry). */
  fields(tr, t = this.clock()) {
    const f = { seen: tr.seen, seen_by: this.seenBy(tr), conf: Math.round(100 * this.conf(tr)) / 100, labels: this.labels(tr),
      first_seen_s_ago: r1(t - tr.firstSeen) };
    if (tr.why && tr.seen !== 'visible') f.why = tr.why;
    if (tr.measured) f.measured = { s_ago: r1(t - tr.measured.t), by: tr.measured.by };
    if (tr.placeBefore) f.place_before = tr.placeBefore;
    if (this.placeLost(tr)) f.place_unknown = true;
    return f;
  }
  entry(tr, t = this.clock(), base = null) {
    const p = tr.static && tr.frozen ? tr.frozen : tr.pos;
    const e = { id: tr.eid, class: tr.name, position: this.placeLost(tr) ? null : r3(p), size: r3(tr.size), seen_s_ago: r1(t - tr.lastSeen),
      state: tr.static ? 'static' : this._moving(tr, t) ? 'moving' : 'still', by: tr.lastBy, ...this.fields(tr, t) };
    if (tr.seen === 'gone') { e.gone_s_ago = r1(t - tr.goneAt); e.last_seen_s_ago = r1(t - tr.lastSeen); e.why = tr.goneWhy; }
    if (base && e.position) e.from_arm_m = Math.round(100 * dist(p, [base[0], base[1], base[3] || 0])) / 100;
    return e;
  }
  entity(eid, t = this.clock(), base = null) { const tr = this.find(eid); return tr ? this.entry(tr, t, base) : null; }
  eventsSince(sinceT) { return this.events.since(sinceT); }
  recall(word, t = this.clock(), base = null, kind = this.kind) {
    const hit = tr => { const s = tr.voteSum || 1; return Object.entries(tr.votes).some(([c, w]) => w / s >= 0.2 && (this._kind(kind, word, c) || this._kind(kind, c, word))); };
    return this.live.concat(this.gone).filter(hit)
      .sort((a, b) => (b.seen === 'visible') - (a.seen === 'visible') || b.lastSeen - a.lastSeen).slice(0, 5)
      .map(tr => { const e = this.entry(tr, t, base); return { id: e.id, class: e.class, seen: e.seen, ago_s: e.seen_s_ago, position: e.position, from_arm_m: e.from_arm_m ?? null, conf: e.conf, by: tr.lastBy }; });
  }
  whereWas(eid, agoS, t = this.clock()) {
    const tr = this.find(eid); if (!tr || !tr.mh.n) return null;
    const want = t - agoS - this.t0, a = tr.mh.a; let best = -1, bd = Infinity;
    for (let k = 0; k < tr.mh.n; k++) { const d = Math.abs(a[k * 5] - want); if (d < bd) { bd = d; best = k; } }
    const j = best * 5;
    return { id: eid, position: r3([a[j + 1], a[j + 2], a[j + 3]]), seen: SEEN_NAME[a[j + 4]] || 'visible', at_s_ago: r1(t - (a[j] + this.t0)) };
  }
  view(eid) { const tr = this.find(eid); return tr ? { webcam: tr.vb.webcam.map(x => x.slice()), wrist: tr.vb.wrist.map(x => x.slice()) } : null; }
  stats() {
    const c = { visible: 0, occluded: 0, out_of_view: 0, missing: 0, held: 0, place_unknown: 0 };   // out_of_view: with a place
    for (const tr of this.live) if (c[tr.seen] != null) c[this.placeLost(tr) ? 'place_unknown' : tr.seen]++;
    return { ...c, gone: this.gone.length, tentative: this.tent.length, births: this.counts.births, revived: this.counts.revived,
      relabelled: this.counts.relabelled, relifted: this.counts.relifted, merged: this.counts.merged, events: this.events.total, full: this.full };
  }
  /* The graph's memory section, the parts this module knows (world.js adds on, people, forget_hidden_after_s, conf_is). */
  summary(t = this.clock()) {
    const s = this.stats();
    return { counts: { visible: s.visible, occluded: s.occluded, out_of_view: s.out_of_view, place_unknown: s.place_unknown, missing: s.missing, held: s.held,
        gone_10min: this.gone.filter(g => t - g.goneAt <= 600).length },
      gone_recent: this.gone.slice().sort((a, b) => b.goneAt - a.goneAt).slice(0, 20).map(g => ({ id: g.eid, class: g.name,
        position: this.placeLost(g) ? null : r3(g.static && g.frozen ? g.frozen : g.pos), gone_s_ago: r1(t - g.goneAt), last_seen_s_ago: r1(t - g.lastSeen), why: g.goneWhy })),
      full: this.full, last_cleared: this.lastCleared ? { why: this.lastCleared.why, at_et: etTime(this.lastCleared.wall) } : null };
  }
}

/* ---------- people ---------- */
/* A constant-velocity Kalman filter per axis (state [p, v]). Within KF_COAST_S of the last measurement it is the plain
   model; past that it is coasting: the velocity is damped with tau 1 s and the position extrapolated at most 0.8 s past
   the last measurement, then held. |v| is capped at 1.5 m/s. A measurement after a gap longer than KF_EXTRAP_S restarts
   the filter (v = 0): the held prediction says nothing about how the person moved meanwhile, and the plain update would
   put the whole jump into the velocity. A measurement with a NaN in it (no depth) is ignored. */
export class KalmanCV {
  constructor(p = PH) { this.q = p.KF_Q; this.ex = p.KF_EXTRAP_S; this.tau = p.KF_TAU; this.vmax = p.KF_VMAX; this.g0 = p.KF_COAST_S; this.x = null; }
  reset() { this.x = null; }
  get ready() { return !!this.x; }
  _gap(g) {                 // [displacement time, velocity factor] for a gap of g seconds
    if (g <= this.g0) return [g, 1];
    const ge = Math.min(g, this.ex), d = ge <= this.g0 ? ge : this.g0 + this.tau * (1 - Math.exp(-(ge - this.g0) / this.tau));
    return [d, Math.exp(-(g - this.g0) / this.tau)];
  }
  init(z, sigma, t) { const s2 = sigma * sigma; this.x = z.slice(0, 3); this.v = [0, 0, 0]; this.P = [[s2, 0, 1], [s2, 0, 1], [s2, 0, 1]]; this.t = t; }
  pos(t) { if (!this.x) return null; const [d] = this._gap(Math.max(0, t - this.t)); return [this.x[0] + this.v[0] * d, this.x[1] + this.v[1] * d, this.x[2] + this.v[2] * d]; }
  vel(t) { if (!this.x) return null; const [, k] = this._gap(Math.max(0, t - this.t)); return mul(this.v, k); }
  update(z, sigma, t) {
    if (!fin3(z) || !(sigma > 0)) return;
    if (!this.x || t - this.t > this.ex) { this.init(z, sigma, t); return; }
    const g = Math.max(0, t - this.t), [d, k] = this._gap(g), ge = Math.min(g, this.ex), q = this.q, R = sigma * sigma;
    for (let a = 0; a < 3; a++) {
      const p = this.x[a] + this.v[a] * d, v = this.v[a] * k, [P00, P01, P11] = this.P[a];
      const n00 = P00 + 2 * ge * P01 + ge * ge * P11 + q * ge * ge * ge / 3, n01 = P01 + ge * P11 + q * ge * ge / 2, n11 = P11 + q * ge;
      const S = n00 + R, K0 = n00 / S, K1 = n01 / S, y = z[a] - p;
      this.x[a] = p + K0 * y; this.v[a] = v + K1 * y;
      this.P[a] = [(1 - K0) * n00, (1 - K0) * n01, n11 - K1 * n01];
    }
    const s = norm(this.v); if (s > this.vmax) this.v = mul(this.v, this.vmax / s);
    this.t = t;
  }
}

/* The pelvis of a live track (the hips' middle), world frame, or null. */
export function pelvisOf(tr) { const J = tr.j; return J && J[11] && J[12] ? [(J[11][0] + J[12][0]) / 2, (J[11][1] + J[12][1]) / 2, (J[11][2] + J[12][2]) / 2] : null; }
/* Where the pelvis is when the hips are not seen (world frame, z up): 0.5 m below the shoulders' middle (or one
   shoulder), else 0.75 m below the head's points, else the middle of whatever joints are seen. Without it a person seen
   from the waist up (seated at a table, or coming out from behind something) has no place, and is never re-linked
   (P5, 7 Dec: 13 of 13 refused re-links on the pillar clip were "no pelvis on the new track"). */
export function pelvisGuess(tr) {
  const p = pelvisOf(tr); if (p) return p;
  const J = tr.j || [], mid = ids => { const v = ids.map(i => J[i]).filter(Boolean); return v.length ? [0, 1, 2].map(a => v.reduce((s, w) => s + w[a], 0) / v.length) : null; };
  const sh = mid([5, 6]); if (sh) return [sh[0], sh[1], sh[2] - 0.5];
  const hd = mid([0, 1, 2, 3, 4]); if (hd) return [hd[0], hd[1], hd[2] - 0.75];
  return mid([...Array(17).keys()]);
}
/* Plain copies of the live tracks for people memory (design 5.1): it reads S.tracks and writes nothing. toCam: world ->
   camera frame. tS: the time lift() stamped on the tracks it matched this frame. pelC: the pelvis, or pelvisGuess. */
export function liveSnapshot(tracks, tS, toCam) {
  const out = [];
  for (const tr of tracks) {
    const pel = pelvisGuess(tr), jC = new Float32Array(51).fill(NaN);
    for (let j = 0; j < 17; j++) { const w = tr.j[j]; if (w) { const c = toCam(w); jC[3 * j] = c[0]; jC[3 * j + 1] = c[1]; jC[3 * j + 2] = c[2]; } }
    out.push({ id: tr.id, box: tr.box.slice(), matched: tr.seen === tS, h: tr.box[3] - tr.box[1], pelC: pel ? toCam(pel) : null, jC });
  }
  return out;
}
const edgeOf = (b, W, H, k) => {        // the frame edge the box is within k of (fractions of the frame), or null
  const d = [[b[0] / W, 'left'], [(W - b[2]) / W, 'right'], [b[1] / H, 'top'], [(H - b[3]) / H, 'bottom']].sort((x, y) => x[0] - y[0]);
  return d[0][0] <= k ? d[0][1] : null;
};
const nearEdge = (b, edge, W, H, k) => edge === 'left' ? b[0] / W <= k : edge === 'right' ? (W - b[2]) / W <= k : edge === 'top' ? b[1] / H <= k : (H - b[3]) / H <= k;

export class PeopleMemory {
  constructor({ clock, params, events, wall } = {}) {
    this.clock = clock || (() => performance.now() / 1000);
    this.P = { ...PH, ...(params || {}) };
    this.events = events || new EventLog(TH.EVENTS, wall);
    this.counts = { relinked: 0, low: 0, created: 0, dropped: 0, capped: 0 };
    this._reset();
  }
  _reset() { this.list = []; this.known = new Set(); this.camE = undefined; this.stepN = 0; this.full = false; this.refused = []; }
  clear(why = 'cleared', t = this.clock()) { this._reset(); if (why) this.events.add(t, null, 'person', 'cleared', { why }); }
  /* live: liveSnapshot(S.tracks) (plain copies; never written); lows: [{ box, pelC, score }] (low-score poses lifted in
     the camera frame); ctx: { t, camE, view(entry) -> verdict, W, H }. */
  step(live, lows = [], ctx = {}) {
    const P = this.P, t = ctx.t ?? this.clock(), W = ctx.W || 1, H = ctx.H || 1, sn = ++this.stepN;
    // 7. the webcam moved: coasting entries are dropped; linked ones restart their filter at the next measurement
    if (this.camE !== undefined && ctx.camE !== this.camE) {
      const ids = new Set(live.map(s => s.id));
      for (const e of this.list.slice()) {
        if (e.live != null && ids.has(e.live)) { e.kf.reset(); e.iv = [0, 0]; e.camE = ctx.camE; }
        else this._drop(e, t, 'lost', 'the webcam moved');
      }
    }
    this.camE = ctx.camE;
    // 1. predict
    for (const e of this.list) this._predict(e, t);
    // 2. linked updates
    const byId = new Map(); for (const s of live) byId.set(s.id, s);
    const used = new Set();
    for (const e of this.list) {
      const s = e.live != null ? byId.get(e.live) : null;
      if (s && s.matched) { this._update(e, s, t, false, W, H, sn); used.add(s.id); }
    }
    // 4. (before 3, so that 'coasting' is right there) live ids no longer listed: coasting from lastSeen
    for (const e of this.list) if (e.live != null && !byId.has(e.live)) e.live = null;
    // 3. matched live tracks with no entry: back to an entry that had that id, a re-link, or a new entry. known: the
    // ids listed last step (an id the live layer dropped never comes back, so this is all it needs to remember)
    const fresh = [], orphans = [];
    for (const s of live) {
      if (!s.matched || used.has(s.id)) continue;
      const back = this.list.find(e => e.upd !== sn && e.liveIds.includes(s.id));
      if (back) { back.live = s.id; this._update(back, s, t, false, W, H, sn); used.add(s.id); continue; }
      (this.known.has(s.id) ? orphans : fresh).push(s);
    }
    if (fresh.length) {
      const pairs = [], why = new Map();   // why: for each new live track, why the nearest candidate was refused (tests read it)
      const no = (s, e, w, d) => { const o = why.get(s); if (!o || (d ?? Infinity) < (o.d ?? Infinity)) why.set(s, { pid: e ? e.pid : null, why: w, d }); };
      for (const s of fresh) for (const e of this.list) {
        if (e.upd === sn) continue;
        if (e.camE !== ctx.camE) { no(s, e, 'webcam moved'); continue; }
        if (!fin3(s.pelC)) { no(s, e, 'no pelvis on the new track'); continue; }
        if (!fin3(e.pred)) { no(s, e, 'no prediction'); continue; }
        const coastS = t - e.lastSeen;
        // coasting entries, and linked ones whose live track has gone unmatched for RELINK_LINKED_S (the live layer
        // keeps a lost track listed for 0.6 s, so its new id can come while the old one is still listed). A shorter
        // miss is a person missed for a frame or two: a newcomer next to them must not take their pid
        if (e.live != null && coastS < P.RELINK_LINKED_S) continue;
        // distance with the depth's own noise taken off along the line of sight: a monocular depth of a person half hidden
        // (coming out from behind something) is often 0.3-0.6 m off at 4-5 m, while the image position is good to a few
        // cm (P5, 7 Dec: re-links refused at 1.26 m against a 1.13 m gate). 2 sigma of the Kalman measurement noise.
        const dz = Math.max(0, Math.abs(s.pelC[2] - e.pred[2]) - P.RELINK_DZ_SIG * (P.KF_S0 + P.KF_SZ * Math.abs(e.pred[2])));
        const d = Math.hypot(s.pelC[0] - e.pred[0], s.pelC[1] - e.pred[1], dz);
        if (!(d <= Math.min(P.RELINK_MAX, P.RELINK_A + P.RELINK_B * coastS))) { no(s, e, `too far (${d.toFixed(2)} m, gate ${Math.min(P.RELINK_MAX, P.RELINK_A + P.RELINK_B * coastS).toFixed(2)} m)`, d); continue; }   // written so that NaN fails
        const h1 = s.h || (s.box[3] - s.box[1]), h2 = e.h || 1; if (!(Math.max(h1, h2) / Math.max(1e-6, Math.min(h1, h2)) <= P.RELINK_H)) { no(s, e, `heights ${Math.round(h1)} / ${Math.round(h2)} px`, d); continue; }
        if (e.seen === 'out_of_view' && e.edge && !nearEdge(s.box, e.edge, W, H, P.EDGE)) { no(s, e, `left by the ${e.edge} edge`, d); continue; }   // it left by an edge: back by that edge only
        pairs.push([d, s, e]);
      }
      pairs.sort((a, b) => a[0] - b[0]);
      const took = new Set();
      for (const [, s, e] of pairs) {
        if (took.has(s) || e.upd === sn) continue;
        took.add(s); e.live = s.id; e.liveIds.push(s.id); if (e.liveIds.length > P.LIVE_IDS) e.liveIds.shift(); this.counts.relinked++;
        this._update(e, s, t, false, W, H, sn); used.add(s.id);
      }
      for (const s of fresh) if (!took.has(s)) { orphans.push(s); const w = why.get(s); this.refused.push({ t, id: s.id, ...(w || { pid: null, why: 'nobody hidden to link to' }) }); if (this.refused.length > 50) this.refused.shift(); }
    }
    for (const s of orphans) this._create(s, t, ctx, W, H, sn);
    this.known = new Set(byId.keys());
    // 5. low-score poses against the entries not updated this frame
    if (lows.length) {
      const pairs = [];
      for (let li = 0; li < lows.length; li++) {
        const l = lows[li]; if (!fin3(l.pelC) || !l.box) continue;
        for (const e of this.list) {
          if (e.upd === sn || !fin3(e.pred) || !e.pbox) continue;
          if (e.lowSince != null && t - e.lowSince > P.LOW_ONLY_S) continue;   // kept alive by low hits alone for 2 s: no more
          const d = dist(l.pelC, e.pred); if (!(d <= P.LOW_D) || !(iou(l.box, e.pbox) >= P.LOW_IOU)) continue;
          pairs.push([d, li, e]);
        }
      }
      pairs.sort((a, b) => a[0] - b[0]);
      const took = new Set();
      for (const [, li, e] of pairs) { if (took.has(li) || e.upd === sn) continue; took.add(li); this._update(e, lows[li], t, true, W, H, sn); this.counts.low++; }
    }
    // 6. entries not seen this frame: is the person hidden, out of view or missing? Coasting ones are dropped by limits.
    for (const e of this.list.slice()) {
      e.hits.push(e.upd === sn ? 1 : 0); if (e.hits.length > P.APPEAR_OF) e.hits.shift();
      if (e.upd === sn) { this._seen(e, 'visible', '', t); continue; }
      const v = ctx.view ? ctx.view(e) || 'unknown' : 'unknown';
      const s = v === 'occluded' ? 'occluded' : v === 'out_of_view' ? 'out_of_view' : 'missing';
      // 'missing' counts from the last sighting, or from the end of a hidden spell: someone behind something for 2 s who
      // steps out is 'missing' for the frame or two before the pose model finds them, and must not be dropped at once (P5b)
      if (s === 'missing' && e.seen !== 'missing') e.missFrom = e.seen === 'occluded' || e.seen === 'out_of_view' ? t : e.lastSeen;
      this._seen(e, s, v === 'unknown' ? 'cannot be checked now' : s === 'out_of_view' && e.edge ? `left by the ${e.edge} edge` : '', t);
      if (e.live != null) continue;              // still linked to a live track: never dropped here
      const coast = s === 'missing' ? t - Math.max(e.lastSeen, e.missFrom ?? e.lastSeen) : t - e.lastSeen, lim = s === 'occluded' ? P.COAST_OCCLUDED_S : s === 'out_of_view' ? (e.edge ? P.COAST_OUT_S : P.COAST_OCCLUDED_S) : P.COAST_MISSING_S;
      if (coast > lim) this._drop(e, t, s === 'out_of_view' && e.edge ? 'left' : 'lost', e.why || s);
    }
    // 8. events (the cap is kept by _create)
    for (const e of this.list) {
      if (!e.appeared && e.hits.reduce((a, b) => a + b, 0) >= P.APPEAR_N) { e.appeared = true; this._ev(t, e, 'appeared', {}); }
      if (HIDDEN.has(e.seen) && e.logged !== e.seen && t - e.seenSince >= P.HIDDEN_LOG_S) { if (e.appeared) this._ev(t, e, e.seen, { why: e.why }); e.logged = e.seen; }
    }
    this.full = this.list.length >= P.MAX;
    return this.list;
  }
  _predict(e, t) {
    e.pred = e.kf.ready ? e.kf.pos(t) : e.pelLast;
    const k = Math.min(Math.max(0, t - e.lastSeen), this.P.IV_S);
    e.pbox = e.box ? [e.box[0] + e.iv[0] * k, e.box[1] + e.iv[1] * k, e.box[2] + e.iv[0] * k, e.box[3] + e.iv[1] * k] : null;
  }
  _create(s, t, ctx, W, H, sn) {
    if (this.list.length >= this.P.MAX) {    // full: the oldest coasting entry makes room; with none, this person is not remembered
      let w = null;                            // (dropping a linked entry would only bring it back next frame, as a new one)
      for (const e of this.list) if (e.live == null && e.upd !== sn && (!w || e.lastSeen < w.lastSeen)) w = e;
      this.counts.capped++;
      if (!w) return;
      this._drop(w, t, 'lost', 'too many people to remember');
    }
    let pid = s.id;                            // the first live id it took in; a suffix in the rare case that number is taken
    for (let k = 0; this.list.some(e => e.pid === pid); k++) pid = `${s.id}${String.fromCharCode(98 + k)}`;
    const e = { pid, live: s.id, liveIds: [s.id], kf: new KalmanCV(this.P), box: null, boxT: t, iv: [0, 0], seenHi: t, lastSeen: t, lowSince: null,
      seen: 'visible', why: '', seenSince: t, edge: null, jC: null, pelAt: null, pelLast: null, h: 0, hits: [], logged: null, camE: ctx.camE,
      upd: -1, pred: null, pbox: null, appeared: false, lastGap: 0, born: t, __mem: true };
    this.list.push(e); this.counts.created++;
    this._update(e, s, t, false, W, H, sn);
  }
  _update(e, s, t, low, W, H, sn) {
    const P = this.P;
    if (fin3(s.pelC)) { const sig = (P.KF_S0 + P.KF_SZ * Math.abs(s.pelC[2])) * (low ? P.KF_LOW_X : 1); e.kf.update(s.pelC, sig, t); e.pelAt = t; e.pelLast = s.pelC.slice(); }
    const b = s.box;
    if (b) {
      if (e.box && t > e.boxT) {
        const dtb = t - e.boxT, c0 = [(e.box[0] + e.box[2]) / 2, (e.box[1] + e.box[3]) / 2], c1 = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
        e.iv = [e.iv[0] + P.IV_ALPHA * ((c1[0] - c0[0]) / dtb - e.iv[0]), e.iv[1] + P.IV_ALPHA * ((c1[1] - c0[1]) / dtb - e.iv[1])];
      }
      e.box = b.slice(); e.boxT = t; e.edge = edgeOf(b, W, H, P.EDGE);
    }
    if (!low) { e.h = s.h || (b ? b[3] - b[1] : e.h); e.jC = s.jC ? Float32Array.from(s.jC) : null; e.seenHi = t; e.lowSince = null; }
    else if (e.lowSince == null) e.lowSince = t;
    if (t > e.lastSeen) e.lastGap = t - e.lastSeen;
    e.lastSeen = t; e.upd = sn; e.camE = this.camE;
    if (!low && e.logged) { if (e.appeared) this._ev(t, e, 'back', { gap_s: r1(e.lastGap) }); e.logged = null; }
    this._predict(e, t);
  }
  _seen(e, s, why, t) { if (s !== e.seen) { e.seen = s; e.seenSince = t; } e.why = why; }
  _drop(e, t, ev, why) { const i = this.list.indexOf(e); if (i < 0) return; this.list.splice(i, 1); this.counts.dropped++; if (e.appeared) this._ev(t, e, ev, { why }); }
  _ev(t, e, ev, data) { return this.events.add(t, `person ${e.pid}`, 'person', ev, data); }
  /* Coasting entries that may be in view but undetected (the room map's person mask, S-5). */
  missingBoxes() { return this.list.filter(e => e.upd !== this.stepN && e.seen === 'missing' && e.pbox).map(e => ({ box: e.pbox.slice(), z: e.pred ? e.pred[2] : NaN, why: 'coast' })); }
  stats() {
    let coasting = 0; for (const e of this.list) if (e.upd !== this.stepN) coasting++;
    return { n: this.list.length, coasting, relinked: this.counts.relinked, low: this.counts.low };
  }
  /* Entries for the graph and the panel, camera frame (world.js converts). */
  entries(t = this.clock()) {
    return this.list.map(e => ({ id: `person ${e.pid}`, pid: e.pid, seen: e.seen, why: e.why || undefined, seen_s_ago: r1(t - e.lastSeen), live_track: e.live,
      position_cam: r3(e.pred), source: e.upd === this.stepN && e.live != null ? 'pose, every frame' : 'remembered' }));
  }
}
