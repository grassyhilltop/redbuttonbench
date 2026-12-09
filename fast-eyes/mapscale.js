/* Fast Eyes room map: the scale of the depth the map fuses (roommap.md 4.2).

   The map uses the live depth's own scale (S.fit) on every frame: a tag or a webcam-side 8×8 measures it per frame,
   otherwise it is Depth Pro 2's own metres. That is the anchor 'none' (s = 1), and 'auto' always gives it.
   'map' ("held to the first view") is an opt-in EXPERIMENT: each frame is scaled to agree with the map's own reference
   depth image of the same view. It removes frame-to-frame wander but keeps the first frames' error, and a map that
   carries its own scale can slide (the TUM experiment slid -37 to -62% in a room), so it is guarded:
   - a step of more than 3% from the recent scale is not used (held, counted as rejected). The recent scale is the
     median of the last 5 used scales, not the last one alone: a gate on the last value locks onto a noisy extreme
     and then rejects normal frames (section 4.2's "the gate is the fault"). A step of 3-6% is used when the frame
     before agrees with it within 3%: two frames confirm a move, while a lone bad fit stays out;
   - 12 rejections in a row mean the live scale really jumped: the map starts again ("scale jump");
   - more than 5% from the live depth for 2 s without a break: the map starts again ("scale drift").
   The scale found here applies to the map's own input only; it is never written to S.fit.

   An anchor returns a candidate { s, b, how, n, err } meaning 1/z_map = 1/(s·z0) + b (b = 0 for both shipped
   anchors), or null. ctx: { z0: Float32Array (live metric depth, NaN none), cls: Uint8Array (0 static), refZ, refW:
   Float32Array (map scale), frames: depth maps fused this epoch, base: 'tag' | 'tof' | 'model' | 'assumed',
   stale: bool, zMax }. Pure: no DOM, no network, no imports. */

export const N_INIT = 10, STEP_MAX = 0.03, DRIFT_MAX = 0.05, DRIFT_S = 2.0, JUMP_N = 12;
export const MAP_REF_W = 5, MAP_MIN_N = 500, MAP_MIN_FRAC = 0.01, MAD_K = 3, MAD_FLOOR = 0.002, HIST_N = 120;
export const REF_N = 5;                   // the step guard's reference: the median of the last REF_N used scales

export const ANCHORS = {
  none: () => ({ s: 1, b: 0, how: 'none', n: 0, err: NaN }),
  // EXPERIMENT. Ratios r = refZ / z0 over static cells with refW >= 5 and z0 <= zMax; a 3-MAD gate (scaled MAD, floor
  // 0.2% of the median); needs max(500, 1% of the cells) after the gate, else null; s = median(r).
  map: ctx => {
    const { z0, cls, refZ, refW } = ctx, n = z0.length, zMax = ctx.zMax || Infinity;
    const r = buf(0, n);
    let m = 0;
    for (let i = 0; i < n; i++) {
      const z = z0[i], rz = refZ[i];
      if (cls[i] === 0 && refW[i] >= MAP_REF_W && z > 0 && z <= zMax && rz > 0) r[m++] = rz / z;
    }
    const need = Math.max(MAP_MIN_N, MAP_MIN_FRAC * n);
    if (m < need) return null;
    // module scratch, no per-frame garbage: the median reorders r's first m values, which the steps below don't mind
    const med = median(r.subarray(0, m)), dev = buf(1, m).subarray(0, m);
    for (let i = 0; i < m; i++) dev[i] = Math.abs(r[i] - med);
    const mad = 1.4826 * median(dev), gate = MAD_K * Math.max(mad, MAD_FLOOR * med);
    let k = 0;
    for (let i = 0; i < m; i++) if (Math.abs(r[i] - med) <= gate) r[k++] = r[i];
    if (k < need) return null;
    const s = median(r.subarray(0, k));
    return { s, b: 0, how: 'map', n: k, err: mad / med };
  },
};

/* which anchor to use: a measured scale (a tag seen now, an 8×8 by the webcam) is used as it is; otherwise only the
   opt-in 'map', and only after the first N_INIT depth maps of an epoch */
export function pickAnchor(mode, ctx) {
  if ((ctx.base === 'tag' && !ctx.stale) || ctx.base === 'tof') return 'none';   // measured on every frame already
  if (mode !== 'map') return 'none';      // 'auto' and 'none': the live depth's own scale, for model and assumed too
  return ctx.frames < N_INIT ? 'none' : 'map';
}

/* One per room epoch. step() gives the scale for this frame's map input: { s, how, held, rejected (count since the
   last reset), restart: null | 'scale drift' | 'scale jump' }. On a restart it resets itself (s = 1); the caller
   starts the map again. hist keeps the last 120 steps; restarts counts them all. o: the guards' limits (tests);
   { refN: 1, confirmMax: 0 } is the design's first guard (the last scale as the reference, no two-frame move). */
export class ScaleKeeper {
  constructor(o = {}) {
    this.o = { stepMax: STEP_MAX, driftMax: DRIFT_MAX, driftS: DRIFT_S, jumpN: JUMP_N, refN: REF_N, confirmMax: 2 * STEP_MAX,
               anchors: ANCHORS, ...o };
    this.hist = []; this.restarts = 0;
    this.reset();
  }
  reset() { this.s = 1; this.how = 'none'; this.rejected = 0; this.run = 0; this.driftT = NaN; this.last = null; this.used = [1]; }
  step(mode, ctx, tS) {
    const O = this.o, name = pickAnchor(mode, ctx);
    let held = false, restart = null;
    if (name === 'none') { this.s = 1; this.run = 0; this.driftT = NaN; this.how = 'none'; this.last = null; this.used = [1]; }
    else {
      const c = O.anchors[name](ctx), prev = this.last;
      this.how = name; this.last = c;
      if (!c || !(c.s > 0)) held = true;                                    // no fit this frame: keep the last scale
      else {
        // the step from the recent scale: up to 3% is used; 3-6% only when the previous fit agrees within 3%
        const d = Math.abs(c.s / smallMedian(this.used) - 1);
        const ok = d <= O.stepMax || (d <= O.confirmMax && prev && prev.s > 0 && Math.abs(c.s / prev.s - 1) <= O.stepMax);
        if (!ok) {                                                          // held
          held = true; this.rejected++;
          if (++this.run >= O.jumpN) restart = 'scale jump';
        } else {
          this.s = c.s; this.run = 0;
          this.used.push(c.s); if (this.used.length > O.refN) this.used.shift();
        }
      }
      if (!restart) {
        if (Math.abs(this.s - 1) > O.driftMax) {
          // the drift clock starts now; again if time went back (a clock or epoch mix-up), so it never just stretches
          if (this.driftT !== this.driftT || tS < this.driftT) this.driftT = tS;
          else if (tS - this.driftT >= O.driftS) restart = 'scale drift';
        } else this.driftT = NaN;
      }
    }
    const out = { s: this.s, how: this.how, held, rejected: this.rejected, restart };
    if (restart) { this.restarts++; this.reset(); out.s = 1; }
    this.hist.push({ t: tS, how: out.how, s: out.s, held, rejected: out.rejected, restart });
    if (this.hist.length > HIST_N) this.hist.shift();
    return out;
  }
}

function smallMedian(a) {                 // a few values; a itself is left as it is
  const b = a.slice().sort((x, y) => x - y), n = b.length;
  return n & 1 ? b[n >> 1] : (b[n / 2 - 1] + b[n / 2]) / 2;
}
const scratch = [null, null];             // the ratios and their deviations
function buf(k, n) { if (!scratch[k] || scratch[k].length < n) scratch[k] = new Float32Array(n); return scratch[k]; }
/* the median of a (reordered in place): quickselect, O(n) */
function median(a) {
  const n = a.length;
  if (!n) return NaN;
  const k = n >> 1, hi = select(a, k);
  if (n & 1) return hi;
  let lo = -Infinity;
  for (let i = 0; i < k; i++) if (a[i] > lo) lo = a[i];
  return (lo + hi) / 2;
}
function select(a, k) {                   // a[k] is the k-th smallest afterwards; a[0..k-1] <= a[k]
  let l = 0, r = a.length - 1;
  while (l < r) {
    const p = a[(l + r) >> 1];
    let i = l, j = r;
    while (i <= j) {
      while (a[i] < p) i++;
      while (a[j] > p) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) r = j; else if (k >= i) l = i; else break;
  }
  return a[k];
}
