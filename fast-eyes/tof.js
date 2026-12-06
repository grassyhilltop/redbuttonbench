/* Fast Eyes world view: an 8x8 time-of-flight depth sensor next to the webcam (DFRobot SEN0628: RP2040 + ST VL53L7CX).
   Read with Web Serial. The stock firmware prints text lines "y0:216,220,...," to "y7:..." (8 distances in mm per row,
   4000 = no reading). The airqual firmware (github.com/grassyhilltop/airqual) prints one JSON object per line; its
   {"t":"tof"} frames carry raw ULD fixed point for up to 4 returns per zone, closest first (see "which return" below).
   Any other JSON line with a 64-number "dist" or "mm" array (mm) is taken too. Each zone looks 7.5 degrees wide (60 x 60 degrees over 8 x 8); taped next to the camera
   and facing the same way, a zone's distance lands on a known patch of the image, and the page fits the depth model's
   scale and offset to those 64 measured distances (the same fit a tag gives), so no tag is needed for metric depth.
   Orientation: "upright" = the sensor face looking where the camera looks, USB port at the bottom (DFRobot's
   convention, as checked by hand in airqual: zone column 0 on the image's left, row 0 at the top). */

const T = {
  port: null, reader: null, buf: '', rows: new Array(8).fill(null), frames: 0, times: [], lastAt: 0,
  rets: null, score: null, near: null, prev: null, frame: null, hist: [],   // see setFrame
  fovDeg: 60, orient: 'upright', mirror: false, err: '', note: '', format: '', bad: 0, ghosts: 0, cfg: null, sharpAsked: false,
};
const now = () => performance.now();

export function setOptions(o) { Object.assign(T, o); }
export function connected() { return !!T.port; }
export function where() { return T.where || 'wrist'; }   // 'wrist' (beside the arm's camera) or 'webcam'

/* On connect the page asks the airqual firmware for its state ('?') and sets the sensor's sharpener to 5 %, ST's default
   (UM3038), instead of airqual's 0: the sharpener removes the veiling glare that a bright close target (the gripper)
   spreads into the other zones. It is a RAM setting: unplugging the sensor restores airqual's 0. The stock firmware
   ignores both lines. */
const PAGE_SHARP = 5;
export async function connect(port) {
  if (!port && !('serial' in navigator)) throw new Error('this browser has no Web Serial (Chrome or Edge on a desktop has it)');
  const p = port || await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x2E8A }] });   // RP2040 boards (the SEN0628); cancelling keeps the sensor that is open
  await disconnect();
  baseline = null; T.rets = null; T.near = null; T.prev = null; T.prevRets = null; T.prevScore = null; T.frame = null; T.hist = [];   // a (re)connected sensor is learned afresh: arm again
  T.opening = true;
  try { await p.open({ baudRate: 115200 }); }         // USB CDC: the rate is ignored by the RP2040, but must not be 1200 (that reboots it into BOOTSEL)
  catch (e) { T.port = null; T.err = `sensor: could not open the port (${e.message || e})`; throw e; }
  finally { T.opening = false; }
  T.port = p;
  // the RP2040 firmware (stock and airqual) only sends while DTR is high: raise it, and ask the airqual firmware to talk
  try { await T.port.setSignals({ dataTerminalReady: true, requestToSend: true }); } catch (e) { T.note = `could not raise DTR (${e.message || e}); unplug and replug the sensor if nothing arrives`; }
  T.sharpAsked = false;
  try { const w = T.port.writable.getWriter(); await w.write(new TextEncoder().encode(`?\nsharp ${PAGE_SHARP}\n`)); w.releaseLock(); T.sharpAsked = true; } catch (_) { /* stock firmware ignores input */ }
  try { localStorage.setItem('fasteyes.tof.auto', '1'); } catch (_) { /* storage blocked */ }
  T.err = ''; T.frames = 0; T.times = []; T.buf = ''; T.rows.fill(null); T.format = ''; T.bad = 0; T.ghosts = 0; T.hist = []; T.cfg = null; T.fw = '';
  let rd; try { rd = T.reader = T.port.readable.pipeThrough(new TextDecoderStream()).getReader(); }
  catch (e) { const q = T.port; T.port = null; T.reader = null; T.err = `sensor: ${e.message || e}`; try { await q.close(); } catch (_) { /* gone */ } throw e; }
  const mine = T.port;
  (async () => {
    try { for (;;) { const { value, done } = await rd.read(); if (done) break; if (value) feed(value); } }
    catch (e) { if (T.port === mine) T.err = `sensor: ${e.message || e}`; }
    // the read loop ended without disconnect() (unplugged, cable brushed loose): let go of the port, so the 'connect'
    // event below can reopen it when it is plugged back in; until then guard() reports not live (the arm holds)
    if (T.port === mine) { T.port = null; T.reader = null; T.err = `${T.err || 'sensor unplugged'}: it reopens by itself when plugged back in`; try { await mine.close(); } catch (_) { /* gone */ } }
  })();
}
/* Reopen a sensor this site was already allowed to use (no chooser): on load, and when it is plugged back in. */
export async function autoConnect() {
  if (!('serial' in navigator)) return false;
  let auto = false; try { auto = localStorage.getItem('fasteyes.tof.auto') === '1'; } catch (_) { /* storage blocked */ }
  if (!auto || T.port || T.opening) return false;
  const ports = (await navigator.serial.getPorts()).filter(p => (p.getInfo().usbVendorId || 0) === 0x2E8A);
  for (const p of ports) { try { await connect(p); return true; } catch (e) { T.err = `sensor: ${e.message || e}`; } }
  return false;
}
if (typeof navigator !== 'undefined' && 'serial' in navigator) navigator.serial.addEventListener('connect', e => { if ((e.target.getInfo().usbVendorId || 0) === 0x2E8A && !T.port && !T.opening) autoConnect(); });
export async function disconnect(forget) {
  if (forget) { try { localStorage.removeItem('fasteyes.tof.auto'); } catch (_) { /* storage blocked */ } }
  const p = T.port, r = T.reader; T.port = null; T.reader = null;
  try { r && await r.cancel(); } catch (_) {} try { r && r.releaseLock(); } catch (_) {} try { p && await p.close(); } catch (_) {}
}

/* ---------- parsing ---------- */
export function feed(text) {
  T.buf += text;
  let i;
  while ((i = T.buf.indexOf('\n')) >= 0) { const line = T.buf.slice(0, i).trim(); T.buf = T.buf.slice(i + 1); if (line) parseLine(line); }
  if (T.buf.length > 65536) T.buf = '';   // no line end for 64 KB: resync (an airqual frame line is 3.6 KB at 2 returns per zone, up to 10.6 KB at 4)
}
/* Which return (airqual firmware). The airqual firmware runs the VL53L7CX as a smoke detector, not a range finder: closest
   return first, sharpener 0, crosstalk margin 0, so weak near "phantom" returns are reported ahead of the background
   (airqual docs/ARCHITECTURE.md 2.2-2.3, research/notes/02 section 6.2). On the wrist, return k = 0 is mostly not the
   room: our test sensor (5 Dec, 186 frames) sees the gripper at 6-12 cm in 16 zones, and its veiling glare as weak
   returns at 8-18 cm (estimated reflectance 0.5-5 %) in front of the real surfaces at 0.4-0.6 m (25-70 %) in most other
   zones. Reading only k = 0, as this page did, showed "0.1 m" almost everywhere. Distances themselves are right: raw
   dist / 4 = mm, as in the airqual viewer.
   The sensor's reflectance estimate mostly tells glare from surfaces: it is the return's signal scaled by distance
   squared (about 2.8 % x kcps/SPAD x m^2), so a real surface keeps its reflectance at any distance and glare (or mist)
   has almost none. But not always: black plastic, dark cloth and hair are about 2-8 %, the same as glare. Per zone:
   - real returns: status 5 or 9 (valid), 6, 10 or 12 (usable); not 13 (inconsistent, mostly secondary returns), 255 or
     the rest; only k < nt[zone] (later entries are stale in raw format).
   - "glare-like": a real return between 5 and 30 cm with an estimated reflectance under 5 % (airqual
     docs/HARDWARE_RESULTS.md: mist phantoms 8-34 cm, 0-2 %; the glare above 0.5-5 % at 8-25 cm). The picture and the
     depth fit leave these out and use the real return with the highest reflectance estimate (the surface that fills
     most of the zone), so a zone partly blocked by the gripper still shows the room; with a baseline (see guard) the
     gripper's own returns are left out of the picture altogether.
   - the arm's stop (guard) uses every real return, glare-like or not: a dark sleeve must stop the arm. Glare that is
     there all the time is learned at arming with the gripper (see guard); the sharpener (connect) removes most of it. */
const OK_STATUS = new Set([5, 6, 9, 10, 12]), GHOST_REFL_PCT = 5, GHOST_MIN_MM = 50, GHOST_MAX_MM = 300;
const glareLike = (d, refl) => d >= GHOST_MIN_MM && d < GHOST_MAX_MM && refl < GHOST_REFL_PCT;   // for the picture only
function fromAirqual(j) {
  const res = j.res == null ? 64 : +j.res;
  if (res !== 64) { T.note = res === 16 ? "the sensor is in 4x4 mode: this page needs 8x8 (send 'res 8')" : `unknown resolution ${j.res}`; return; }
  let tgt = +j.tgt; if (!(tgt >= 1 && tgt <= 4)) tgt = Math.round(j.dist.length / res);
  if (!(tgt >= 1 && tgt <= 4) || j.dist.length < res * tgt) { T.bad++; return; }
  const arr = k => (Array.isArray(j[k]) && j[k].length >= res * tgt ? j[k] : null), st = arr('st'), sig = arr('sig'), refl = arr('refl');
  const nt = Array.isArray(j.nt) && j.nt.length >= res ? j.nt : null;
  const rets = new Float32Array(256), score = new Float32Array(256);
  let ghosts = 0;
  for (let z = 0; z < 64; z++) {
    const n = Math.min(nt ? +nt[z] || 0 : 1, tgt), got = [];
    for (let k = 0; k < n; k++) {
      const i = z * tgt + k, d = j.dist[i] / 4;                              // Q2 fixed point -> mm (may be negative)
      if (!(d > 0) || !OK_STATUS.has(st ? +st[i] : 5)) continue;
      const r = refl ? refl[i] / 2 : NaN;                                    // Q1 -> %
      if (refl && glareLike(d, r)) ghosts++;
      got.push([d, isFinite(r) ? r : sig ? sig[i] / 2048 * d * d / 1e6 : -k]);   // Q11 -> kcps/SPAD; without either, the closest
    }
    got.sort((a, b) => a[0] - b[0]).forEach(([d, s], k) => { rets[z * 4 + k] = d; score[z * 4 + k] = s; });
  }
  T.temp = j.temp; T.hasRefl = !!refl;
  setFrame(rets, score, 'airqual firmware', ghosts);
}
function oneReturn(mm, format) {   // stock firmware and plain JSON: one distance per zone (stock: 0 or 4000 = none)
  const rets = new Float32Array(256);
  for (let z = 0; z < 64; z++) { const d = +mm[z]; if (d > 0 && d < 4000) rets[z * 4] = d; }
  T.hasRefl = false;
  setFrame(rets, new Float32Array(256), format, 0);
}
export function parseLine(line) {
  const m = /^y([0-7])\s*:\s*(.*)$/.exec(line);
  if (m) {
    const r = +m[1], v = m[2].split(',').map(s => s.trim()).filter(s => s.length).map(Number);
    if (v.length !== 8 || v.some(x => !isFinite(x))) { if (T.frames) T.bad++; return; }
    if (r === 0) T.rows.fill(null);
    T.rows[r] = v;
    if (r === 7 && T.rows.every(Boolean)) oneReturn(T.rows.flat(), 'stock firmware');
    return;
  }
  if (line[0] === '{') {
    let j; try { j = JSON.parse(line); } catch (_) { if (T.frames) T.bad++; return; }   // the first line after opening is often a tail
    if (j.t === 'tof' && Array.isArray(j.dist)) { fromAirqual(j); return; }
    if (j.cfg && typeof j.cfg === 'object') T.cfg = j.cfg;                            // hello and ack carry the settings
    if (j.t === 'hello') { T.fw = `${j.fw} ${j.ver} on ${j.board || '?'} (${j.sensor || '?'})`; if (j.tof && j.tof !== 'running') T.note = `sensor ${j.tof}`; else if (T.note.startsWith('sensor ')) T.note = ''; return; }
    if (j.t === 'ack') { if (j.ok === false) T.note = `firmware refused '${j.cmd}': ${j.err || '?'}`; return; }
    if (j.t === 'log') { if (j.lvl === 'warn' || j.lvl === 'error') T.note = `firmware: ${j.msg}`; return; }
    const a = j.dist || j.mm || (j.tof && (j.tof.dist || j.tof.mm));
    if (Array.isArray(a) && a.length === 64) oneReturn(a, 'JSON');
  }
}
/* T.rets: the real returns of zone z in mm at [4z .. 4z+3], nearest first, 0 = none; T.score: how well each fills the
   zone (reflectance estimate). T.near: the nearest real return per zone (0 = none), T.prev the previous frame's.
   T.frame: the distance per zone for the picture, the depth fit and the 3D rays (0 = none). T.hist: the last 3 s of
   frames, for the learning (setBaseline). */
const HIST = 45;   // 3 s at 15 frames per s: the gripper's rarer returns (a jaw tip in 1 frame of 6) are seen
function setFrame(rets, score, format, ghosts) {
  const near = new Float32Array(64);
  for (let z = 0; z < 64; z++) near[z] = rets[z * 4];
  T.prev = T.near; T.prevRets = T.rets; T.prevScore = T.score; T.rets = rets; T.score = score; T.near = near;
  T.hist.push({ rets, score, near, t: now() }); if (T.hist.length > HIST) T.hist.shift();
  forgetStep();
  if (!baseline && where() === 'wrist' && T.hist.length >= HIST) setBaseline(true);   // first 3 s on the wrist: learn the gripper for the picture (auto)
  T.frame = picture();
  T.format = format; T.ghosts = ghosts; T.frames++;
  const t = now(); T.lastAt = t; T.times.push(t); while (T.times.length && t - T.times[0] > 2000) T.times.shift();
}

/* ---------- what the sensor sees of the arm itself, and the arm's close-range stop ----------
   Learning (setBaseline): arm.js calls it when the arm is armed; starting a mode never learns, and arm.js refuses to
   start unless the learning it recorded at arming is the one in use (so a sensor that was not reporting at arming, or
   was unplugged since, means arming again). This file also learns once by itself (auto), 3 s after the sensor starts
   on the wrist, only so the picture leaves the gripper out before arming; that one never lets a mode start.
   From the last 3 s (45 frames, all fresh), a zone is "known" when it had a real return under 16 cm in at least 80 %
   of the frames: the gripper is there in almost every frame (the 5 Dec test capture: 16 of 17 zones in 186 of 186 frames;
   zone 45, the dim jaw edge, in 37-43 of 45 if the sharpener drops its dimmest returns), a hand or a sleeve that
   comes and goes is not learned. A known zone keeps the band (lo..hi, mm) of the returns
   that recur (within 8 mm in 3 or more frames: one stray return, as a jaw tip at 15.6 cm once, does not stretch it)
   and the highest reflectance estimate in it. Also recorded: whether the known zones form one patch (the gripper is
   one; a second patch is something else that was close), and the zones that are not known but had a return under
   15 cm in some frame ("flicker": residual glare, or something passing). After learning, a known zone that shows
   nothing in its band and nothing nearer for 15 frames running (1 s) is forgotten (it was not the gripper, which never
   leaves; something nearer that hides the gripper is counted anyway, and does not make it forget): from then on
   everything in it counts.
   Known limit: something held right beside the gripper (within 16 cm, in one patch with it) through most of the 3 s,
   or a fingertip in the gripper's own zones for a few frames of it, is learned as gripper until it leaves. Arm with
   hands and everything else at least 30 cm from the gripper.
   guard(), in the sensor's own frame (no arm pose, camera or 3D view needed): `near` is the nearest return in metres
   that the learning does not explain, counting
   - every real return in a zone that is not known, however dim (a dark sleeve or hair reads 2-8 %, like glare);
   - in a known zone, a return more than 2 cm nearer than its band (something in front of the gripper), more than
     1.5 cm beyond it (something just past the gripper, e.g. a hand 10-13 cm out where the gripper reads 7 cm), or
     inside it but much brighter than anything learned there (skin, 40-60 %, against a dark gripper or glare), when
     the zone had such a return in the previous frame too, within 3 cm of it or up to 10 cm farther (closing in at up
     to 1.5 m/s): 66 ms later than elsewhere, because the gripper's edge zones show a stray dim return now and then,
     never the same one two frames running in the capture;
   - eight or more unknown zones that read under 15 cm and then lose every return (a palm on the sensor): touching, 0.
   Not counted: something inside a known zone's band that is no brighter than the gripper (touching the gripper
   itself: no mode moves the gripper, so it cannot pinch; the wrist camera's hand stop and the joints' lag check
   remain). An earlier rule (a palm between the jaws hides the room behind them) is gone: it also fired whenever the
   gripper's side of the view faced open space.
   Not live when unplugged or silent for 0.4 s. */
const MASK_MM = 160, KNOWN_FRAC = 0.8, NEARER_MM = 20, BEYOND_MM = 15, BRIGHT_PCT = 15, BRIGHT_X = 3, FORGET_FRAMES = 15, FLICKER_MM = 150, RECUR_MM = 8, RECUR_N = 3, SAME_MM = 30, CLOSING_MM = 100;
let baseline = null;   // { b: band start (mm, 0 = not known), top: band end (mm), rmax: %, miss, n0, parts, flicker, id, auto }
let baseCount = 0;
export function setBaseline(auto = false) {
  const live = T.port && T.rets && now() - T.lastAt < 400;
  if (!live || !T.hist.length) return -1;                              // nothing fresh to learn from: keep what there was, say so
  const H = T.hist.filter(h => now() - h.t < 3500), n = H.length; if (!n) return -1;   // a stream that stalled and resumed: only the fresh frames
  const b = new Float32Array(64), top = new Float32Array(64), rmax = new Float32Array(64), flicker = [];
  for (let z = 0; z < 64; z++) {
    let nNear = 0, nClose = 0; const ds = [];                       // ds: [distance, frame, reflectance]
    H.forEach((h, f) => {
      let any = false, close = false;
      for (let k = 0; k < 4; k++) { const d = h.rets[z * 4 + k]; if (d > 0 && d < MASK_MM) { any = true; ds.push([d, f, h.score[z * 4 + k]]); } if (d > 0 && d < FLICKER_MM) close = true; }
      if (any) nNear++; if (close) nClose++;
    });
    if (nNear < KNOWN_FRAC * n) { if (nClose) flicker.push(z); continue; }
    let lo = 0, hi = 0, r = 0;
    for (const [d, , s] of ds) {                                       // keep returns that recur: within 8 mm in 3 or more frames
      const frames = new Set(ds.filter(e => Math.abs(e[0] - d) <= RECUR_MM).map(e => e[1]));
      if (frames.size < RECUR_N) continue;
      if (!lo || d < lo) lo = d; if (d > hi) hi = d; r = Math.max(r, s);
    }
    if (!lo) { if (nClose) flicker.push(z); continue; }
    b[z] = lo; top[z] = hi; rmax[z] = r;
  }
  let seen = 0;
  for (let z = 0; z < 64; z++) if (!b[z] && H.filter(h => h.near[z] > 0).length * 2 >= n) seen++;
  baseline = { b, top, rmax, miss: new Uint8Array(64), n0: b.filter(d => d > 0).length, parts: patches(b), flicker, seen, id: ++baseCount, auto: !!auto };
  T.frame = picture();
  return baseline.n0;
}
function patches(b) {                                                  // 8-connected patches of known zones
  const seen = new Uint8Array(64); let n = 0;
  for (let z = 0; z < 64; z++) {
    if (!b[z] || seen[z]) continue; n++; const st = [z]; seen[z] = 1;
    while (st.length) { const q = st.pop(), r = q >> 3, c = q & 7;
      for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) { const rr = r + dr, cc = c + dc, w = rr * 8 + cc; if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8 && b[w] && !seen[w]) { seen[w] = 1; st.push(w); } } }
  }
  return n;
}
function forgetStep() {                                                // per frame: a known zone empty of its band for 1 s is forgotten
  if (!baseline) return;
  for (let z = 0; z < 64; z++) {
    if (!baseline.b[z]) continue;
    let keep = false;   // the band is seen, or hidden behind something nearer (that is counted by guard, and the gripper is still there)
    for (let k = 0; k < 4; k++) { const d = T.rets[z * 4 + k]; if (d > 0 && (known(z, d) || d < baseline.b[z] - NEARER_MM)) keep = true; }
    baseline.miss[z] = keep ? 0 : Math.min(255, baseline.miss[z] + 1);
    if (baseline.miss[z] >= FORGET_FRAMES) { baseline.b[z] = 0; baseline.top[z] = 0; baseline.rmax[z] = 0; }
  }
}
export function masks() { return baseline ? Float32Array.from(baseline.b) : null; }   // per zone: the band's start (mm), 0 = not known
const known = (z, d) => baseline && baseline.b[z] > 0 && d >= baseline.b[z] - NEARER_MM && d <= baseline.top[z] + BEYOND_MM;
function picture() {
  const out = new Float32Array(64); if (!T.rets) return out;
  for (let z = 0; z < 64; z++) {
    let best = 0, bs = -Infinity;
    for (let k = 0; k < 4; k++) {
      const d = T.rets[z * 4 + k], s = T.score[z * 4 + k];
      if (!d || known(z, d) || (T.hasRefl && glareLike(d, s))) continue;
      if (s > bs) { bs = s; best = d; }
    }
    out[z] = best;
  }
  return out;
}
// The nearest return in known zone z that the learning does not explain and that was there in the previous frame
// too: within 3 cm of it, or up to 10 cm nearer (something closing in at up to 1.5 m/s; not a stray right after the
// room behind the gripper), in mm (0 = none).
const odd = (z, rets, score) => {
  const b = baseline.b[z], top = baseline.top[z], bright = Math.max(BRIGHT_PCT, BRIGHT_X * baseline.rmax[z]), o = [];
  for (let k = 0; k < 4; k++) { const d = rets[z * 4 + k]; if (d > 0 && d < 3500 && (d < b - NEARER_MM || d > top + BEYOND_MM || (T.hasRefl && score[z * 4 + k] > bright))) o.push(d); }
  return o;
};
function oddNear(z) {
  if (!T.prevRets) return 0;
  const now0 = odd(z, T.rets, T.score); if (!now0.length) return 0;
  const before = odd(z, T.prevRets, T.prevScore); let m = 0;
  for (const d of now0) if (before.some(e => e - d >= -SAME_MM && e - d <= CLOSING_MM) && (!m || d < m)) m = d;
  return m;
}
export function guard() {
  if (!T.port) return { live: false, why: T.err || 'not connected' };
  const age = now() - T.lastAt;
  if (!T.near || age > 400) return { live: false, why: T.near ? `no reading for ${(age / 1000).toFixed(1)} s` : 'no reading yet' };
  let near = Infinity, lost = 0, seen = 0, masked = 0;
  for (let z = 0; z < 64; z++) {
    if (baseline && baseline.b[z] > 0) {
      masked++;
      const o = oddNear(z); if (o) near = Math.min(near, o);
      continue;
    }
    const d = T.near[z] > 0 && T.near[z] < 3500 ? T.near[z] : 0;
    if (d > 0) { near = Math.min(near, d); seen++; }
    else if (T.prev && T.prev[z] > 0 && T.prev[z] < 150) lost++;
  }
  if (lost >= 8) near = 0;
  const L = baseline || {};
  return { live: true, near: isFinite(near) ? near / 1000 : null, age, seen, masked,
    learnId: L.id || 0, learnAuto: !!L.auto, learned: L.n0 || 0, forgot: L.n0 ? L.n0 - masked : 0, parts: L.parts || 0, flicker: L.flicker ? L.flicker.slice() : [] };
}
export function rate() { return T.times.length > 1 ? (T.times.length - 1) * 1000 / (T.times[T.times.length - 1] - T.times[0]) : 0; }

/* ---------- zones to the image ---------- */
// Zone i = row * 8 + col. Image-side indices (ix to the right, iy down) for the sensor's orientation.
export function zoneIndex(row, col, orient = T.orient, mirror = T.mirror) {
  let x = col, y = row;
  if (orient === 'rot90') [x, y] = [7 - y, x]; else if (orient === 'rot180') [x, y] = [7 - x, 7 - y]; else if (orient === 'rot270') [x, y] = [y, 7 - x];
  if (mirror) x = 7 - x;
  return [x, y];
}
// The samples for the depth fit: pixel (u, v) of each zone's centre in the analysed frame and its depth z along the
// camera axis (the sensor's distance is taken along the zone's ray), for zones with a reading between 3 cm and 3.5 m.
export function samples(K, maxAgeMs = 600) {
  if (!T.frame || !K || now() - T.lastAt > maxAgeMs) return [];
  const step = T.fovDeg / 8 * Math.PI / 180, out = [];
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const d = T.frame[r * 8 + c];
    if (!(d > 30 && d < 3500)) continue;
    const [ix, iy] = zoneIndex(r, c), tx = Math.tan((ix - 3.5) * step), ty = Math.tan((iy - 3.5) * step);
    const u = K.cx + K.f * tx, v = K.cy + K.f * ty;
    if (u < 4 || v < 4 || u > K.W - 5 || v > K.H - 5) continue;
    out.push({ u, v, z: d / 1000, zone: r * 8 + c });                 // the sensor reports distance along its axis (ST), not along the ray
  }
  return out;
}
export function status() {
  if (!T.port) return T.err || 'not connected';
  if (!T.frame) return `connected, waiting for the first frame${T.note ? ` (${T.note})` : ''}`;
  const shown = Array.from(T.frame).filter(d => d > 30 && d < 4000).length, n = nearest(), masked = baseline ? baseline.b.filter(d => d > 0).length : 0, when = baseline && baseline.auto ? 'learned when the sensor started (arming learns again)' : 'learned at arming';
  const sh = T.cfg && T.cfg.sharp != null ? `, sharpener ${T.cfg.sharp} %${T.sharpAsked && +T.cfg.sharp === PAGE_SHARP ? ' (set by this page against glare; a replug restores airqual\'s 0)' : ''}` : '';
  return `${T.format}${T.fw ? ` (${T.fw})` : ''}, ${rate().toFixed(1)} frames per s, ${shown} of 64 zones with a distance${masked ? ` (${masked} ${when}${masked > 22 ? ': more than the gripper\'s 17 or so, glare or something close' : ': the gripper'})` : ''}` +
    `${isFinite(n) ? `, nearest for the stop ${n.toFixed(2)} m` : ''}${T.ghosts ? `, ${T.ghosts} glare-like returns (dim, under 30 cm: left out of the picture, still counted by the stop unless learned as the gripper)` : ''}${sh}${T.bad ? `, ${T.bad} bad lines` : ''}`;
}
export function frame() { return T.frame; }
export function frameCount() { return T.frames; }
/* The current reading in the sensor's own frame (x right, y down, z forward, as the camera beside it sees the scene
   once the orientation is applied). The VL53L7CX reports perpendicular distance (ST: the chip converts radial to
   perpendicular and this cannot be turned off), so a zone at angles (ax, ay) with reading d is at (d tan ax, d tan ay, d).
   Each entry: the point (m), the unit direction, the distance along that direction, valid zones only. */
export function zoneRays(maxAgeMs = 600) {
  if (!T.frame || now() - T.lastAt > maxAgeMs) return [];
  const step = T.fovDeg / 8 * Math.PI / 180, out = [];
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const d = T.frame[r * 8 + c]; if (!(d > 30 && d < 3500)) continue;
    const [ix, iy] = zoneIndex(r, c), tx = Math.tan((ix - 3.5) * step), ty = Math.tan((iy - 3.5) * step), L = Math.hypot(tx, ty, 1);
    const z = d / 1000; out.push({ p: [z * tx, z * ty, z], dir: [tx / L, ty / L, 1 / L], d: z * L, zone: r * 8 + c, ix, iy });
  }
  return out;
}
// What the arm's stop sees: the nearest return (m) that the arming baseline does not explain (see guard), NaN if none.
export function nearest() { const g = guard(); return g.live && g.near != null ? g.near : NaN; }

/* ---------- colours ----------
   Distance to a position on the colour scale, linear in log(distance) between knots, so the human range gets most of
   the scale: 0.05-0.3 m (touching, the gripper) 15 %, 0.3-2.5 m (a hand, a person, the room) 75 %, 2.5-4 m 10 %.
   Position to colour: Turbo (Google, 2019, polynomial approximation) from red (near) to blue (far), its two darkest ends
   left out so far is still blue rather than black. No reading: grey. */
const HEAT_KNOTS = [[0.05, 0], [0.3, 0.15], [2.5, 0.9], [4.0, 1]];
export const HEAT_RANGE_M = [HEAT_KNOTS[0][0], HEAT_KNOTS[HEAT_KNOTS.length - 1][0]];
const HEAT_TICKS_M = [0.1, 0.3, 0.5, 1, 2, 4], NONE_RGB = [42, 47, 54];
export function heatPos(m) {
  if (!(m > HEAT_KNOTS[0][0])) return 0;
  for (let i = 1; i < HEAT_KNOTS.length; i++) {
    const [d0, p0] = HEAT_KNOTS[i - 1], [d1, p1] = HEAT_KNOTS[i];
    if (m <= d1) return p0 + (p1 - p0) * Math.log(m / d0) / Math.log(d1 / d0);
  }
  return 1;
}
function turbo(x) {
  x = Math.max(0, Math.min(1, x));
  const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [r, g, b].map(v => Math.round(255 * Math.max(0, Math.min(1, v))));
}
const posRGB = p => turbo(0.92 - 0.84 * p);                      // 0 (near) red .. 1 (far) blue
const css = (c, a = 1) => (a < 1 ? `rgba(${c[0]},${c[1]},${c[2]},${a})` : `rgb(${c[0]},${c[1]},${c[2]})`);
const inkFor = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 128 ? 'rgba(0,0,0,.8)' : 'rgba(255,255,255,.92)');
/* The 8x8 depth as a heat map on a canvas, laid out as the camera sees it (orientation applied): near warm, far cool,
   no reading grey, distance in each cell; a corner tick marks a zone masked for the gripper. */
export function drawHeat(cv) {
  const ctx = cv.getContext('2d'), side = Math.min(cv.width, cv.height), ox = (cv.width - side) / 2, oy = (cv.height - side) / 2, cw = side / 8, ch = side / 8;
  ctx.fillStyle = '#0e1013'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!T.frame) { ctx.fillStyle = '#9aa3ad'; ctx.font = '12px ui-monospace, Menlo, monospace'; ctx.fillText(T.port ? 'waiting for the sensor…' : 'not connected', 10, 20); return; }
  const stale = now() - T.lastAt > 1000, tk = Math.max(5, Math.round(cw * 0.22));
  ctx.font = `${Math.max(9, Math.floor(ch * 0.32))}px ui-monospace, Menlo, monospace`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const z = r * 8 + c, d = T.frame[z], [ix, iy] = zoneIndex(r, c), ok = d > 30 && d < 4000, col = ok ? posRGB(heatPos(d / 1000)) : NONE_RGB;
    const x = ox + ix * cw, y = oy + iy * ch;
    if (stale) ctx.globalAlpha = 0.45;
    ctx.fillStyle = css(col); ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
    if (baseline && baseline.b[z] > 0) { ctx.fillStyle = '#e8ecf1'; ctx.beginPath(); ctx.moveTo(x + 1, y + 1); ctx.lineTo(x + 1 + tk, y + 1); ctx.lineTo(x + 1, y + 1 + tk); ctx.fill(); }
    if (ok && cw > 26) { ctx.fillStyle = inkFor(col); ctx.fillText((d / 1000).toFixed(2), x + cw / 2, y + ch / 2); }
    ctx.globalAlpha = 1;
  }
  // colour bar with ticks (fixed scale, so a colour means the same distance every frame), then the grey and the tick
  if (cv.width - (ox + side) > 56) {
    const bx = ox + side + 12, by = oy + side * 0.08, bh = side * 0.72;
    for (let i = 0; i < bh; i++) { ctx.fillStyle = css(posRGB(i / bh)); ctx.fillRect(bx, by + i, 10, 1); }
    ctx.fillStyle = '#c3c9d1'; ctx.strokeStyle = '#c3c9d1'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.fillText('distance', bx - 2, by - 9);
    for (const m of HEAT_TICKS_M) { const y = Math.round(by + heatPos(m) * bh) + 0.5; ctx.beginPath(); ctx.moveTo(bx + 10, y); ctx.lineTo(bx + 14, y); ctx.stroke(); ctx.fillText(`${m} m`, bx + 16, y); }
    const ly = by + bh + 14;
    ctx.fillStyle = css(NONE_RGB); ctx.fillRect(bx, ly - 5, 10, 10); ctx.fillStyle = '#c3c9d1'; ctx.fillText('none', bx + 16, ly);
    ctx.fillStyle = '#e8ecf1'; ctx.beginPath(); ctx.moveTo(bx, ly + 11); ctx.lineTo(bx + 8, ly + 11); ctx.lineTo(bx, ly + 19); ctx.fill();
    ctx.fillStyle = '#c3c9d1'; ctx.fillText('gripper', bx + 16, ly + 15);
  }
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
}
// The zones on the video: a dot per zone with a reading, in the heat map's colours (near warm, far cool).
export function draw2d(ctx, k, K) {
  if (!T.frame || !K || now() - T.lastAt > 1000) return;
  const step = T.fovDeg / 8 * Math.PI / 180;
  ctx.save();
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const d = T.frame[r * 8 + c], [ix, iy] = zoneIndex(r, c);
    const u = K.cx + K.f * Math.tan((ix - 3.5) * step), v = K.cy + K.f * Math.tan((iy - 3.5) * step);
    if (u < 0 || v < 0 || u > K.W || v > K.H) continue;
    const ok = d > 30 && d < 4000;
    ctx.fillStyle = ok ? css(posRGB(heatPos(d / 1000)), 0.85) : 'rgba(120,120,120,.5)';
    ctx.beginPath(); ctx.arc(u, v, (ok ? 5 : 3) * k, 0, 7); ctx.fill();
  }
  ctx.restore();
}
