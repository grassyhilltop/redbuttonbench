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
   (UM3038), instead of airqual's 0. Against the gripper's glare it changes little (6 Dec, open space: 48 zones with
   glare under 20 cm at sharpener 0, 5, 20 and 40 alike; more of it is flagged status 12, "blurred"): the stop tells
   glare by its reflectance instead (see guard). It also asks for the strongest returns first: the chip measures up
   to 4 per zone and the firmware sends 2, so a real surface is never pushed out by dim glare in front of it (the
   glare never took both places in the 6 Dec recordings, and the strongest order read the same). RAM settings:
   unplugging the sensor restores airqual's sharpener 0 and closest-first order. The stock firmware ignores the lines. */
const PAGE_SHARP = 5;
export async function connect(port) {
  if (!port && !('serial' in navigator)) throw new Error('this browser has no Web Serial (Chrome or Edge on a desktop has it)');
  const p = port || await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x2E8A }] });   // RP2040 boards (the SEN0628); cancelling keeps the sensor that is open
  await disconnect();
  T.conn = (T.conn || 0) + 1; lastSweep = null;   // a new connection: no gripper sweep to reuse (see reuseSweep)
  baseline = null; T.rets = null; T.near = null; T.prev = null; T.prevRets = null; T.prevScore = null; T.frame = null; T.hist = [];   // a (re)connected sensor is learned afresh: arm again
  T.opening = true;
  try { await p.open({ baudRate: 115200 }); }         // USB CDC: the rate is ignored by the RP2040, but must not be 1200 (that reboots it into BOOTSEL)
  catch (e) { T.port = null; T.err = `sensor: could not open the port (${e.message || e})`; throw e; }
  finally { T.opening = false; }
  T.port = p;
  // the RP2040 firmware (stock and airqual) only sends while DTR is high: raise it, and ask the airqual firmware to talk
  try { await T.port.setSignals({ dataTerminalReady: true, requestToSend: true }); } catch (e) { T.note = `could not raise DTR (${e.message || e}); unplug and replug the sensor if nothing arrives`; }
  T.sharpAsked = false;
  try { const w = T.port.writable.getWriter(); await w.write(new TextEncoder().encode(`?\nsharp ${PAGE_SHARP}\norder strongest\n`)); w.releaseLock(); T.sharpAsked = true; } catch (_) { /* stock firmware ignores input */ }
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
   - the arm's stop (guard) leaves out returns under 2 % (the gripper's glare, measured on 6 Dec: see guard) and
     counts every brighter one: a dark sleeve (2-8 %) must stop the arm. */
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
  sweepStep();
  if (baseline) { grip.push(gripShare(rets)); if (grip.length > BLIND_N) grip.shift(); }
  if (!baseline && where() === 'wrist' && T.hist.length >= HIST) setBaseline(true);   // first 3 s on the wrist: learn the gripper for the picture (auto)
  T.frame = picture();
  T.format = format; T.ghosts = ghosts; T.frames++;
  const t = now(); T.lastAt = t; T.times.push(t); while (T.times.length && t - T.times[0] > 2000) T.times.shift();
}

/* ---------- what the sensor sees of the arm itself, and the arm's close-range stop ----------
   The sensor sees 60 x 60 degrees, so on the wrist the gripper fills a good part of its view: in the 5 Dec test capture
   (sharpener 0, 186 frames) 30 of the 64 zones had a valid return (status 5) under 20 cm in every frame, the jaws at
   6-9 cm (reflectance 20-50 %) and the dark parts beside them at 10-16 cm (1-5 %), with a few more zones at its edge
   coming and going. Those are real returns, not noise: the same zones read 4-10 mm of spread (one standard deviation)
   on surfaces 0.5 m away. Pointed at open space, they are all the sensor sees.
   And the gripper spreads glare over most of the rest: recorded on 6 Dec with the arm pointed at open space (nothing
   within 4 m), 48 of the 64 zones had a return under 20 cm in every frame, at sharpener 0, 5, 20 and 40 alike and with
   either target order; outside the 16 gripper zones their reflectance estimate was 0.5 % typically and never above
   3 % (99.9 % under 2.5 %; only the gripper's edge zones 45 and 63 reached 2 %), while skin reads 40-60 % and dark
   cloth or hair 2-8 %. The sensor's distances are steady (median spread 5.5 mm per zone); these returns are the
   gripper's glare, which no setting removes. So the stop (v5.2):
   - takes a return as glare when its reflectance estimate is under 2 % (PHANTOM_PCT) and leaves it out; every
     brighter real return counts, however dim (a firmware with no reflectance, the stock one, counts everything);
   - gives each zone a floor, like a camera's focus points: a return counts only when it is nearer than what that zone
     saw when the arm was armed (2 cm to spare). A zone that saw nothing within 20 cm is "watched": everything counts.
   Learning (setBaseline): arm.js calls it when the arm is armed; starting a mode never learns, and arm.js refuses to
   start unless the learning it recorded at arming is the one in use (so a sensor that was not reporting at arming, or
   was unplugged since, means arming again). This file also learns once by itself (auto), 3 s after the sensor starts
   on the wrist, only so the picture leaves the gripper out before arming; that one never lets a mode start.
   From the last 3 s (45 frames, all fresh), each zone is one of:
   - "gripper": a return that counts under 16 cm in at least 80 % of the frames; it keeps the band (lo..hi, mm) of the
     returns that recur (within 8 mm in 3 or more frames); its floor is the band's start: something between the
     sensor and the jaws still counts;
   - "edge": not the gripper, but a return that counts under 20 cm: beside a gripper zone, the gripper's edge (it
     flickers, a jaw tip): in any frame, but only if it recurs (two frames within 8 mm; or its floor would be 10 cm or
     more, which leaves the 10 cm hold as it was) and is no nearer than that gripper zone's floor (1 cm to spare); away
     from the gripper, in at least 80 % of the frames (something steady, a desk). Its floor is the second nearest of
     those frames' nearest returns (the nearest if there is one). So a hand passing or leaving during the 3 s leaves its
     zones watched (and Start is refused while it is within 15 cm). Not caught: a hand beside the gripper that lingers
     or leaves slowly (under 8 mm a frame) at or beyond the gripper's distance: those zones keep a floor;
   - "watched": the rest; no floor.
   The gripper sweep (sweep, below) adds the jaws' path. arm.js also refuses to start when the gripper zones form more
   than one patch (a hand held near the sensor through the 3 s, away from the gripper, reads like a second gripper),
   and, while the gripper is where it was at arming (and has been for 1 s), refuses to start and holds a running mode
   when a gripper zone has shown nothing at the start of its band (3 cm nearer to 3.5 cm past its first cluster) for 8
   frames (`gone`: a hand held by the jaws, or in front of them, during the 3 s, then gone). Not caught: a hand within
   3.5 cm of the jaws' own distance there (floors up to 3.5 cm lower), or a hand still there.
   guard(), in the sensor's own frame (no arm pose, camera or 3D view needed): `near` is the nearest return that counts,
   however dim above 2 % (a dark sleeve or hair reads 2-8 %), under its zone's floor, that was there (also under the
   floor) in the previous frame too (within 3 cm of it or up to 10 cm farther: closing in at up to 1.5 m/s; one stray
   return does not stop the arm, at the cost of 66 ms); 0 when eight or more watched zones read under 15 cm and then
   lose every return (a palm on the sensor). `blind` when, over the last 8 frames, under 30 % of the gripper's zones
   (median) show a return in their band: the sensor no longer sees the gripper (covered, fogged, knocked off the wrist).
   Not counted: glare (under 2 %) anywhere: something darker than that (black velvet) is not seen; and anything at or
   beyond a zone's floor. arm.js refuses to start with fewer than 12 watched zones, or blind, or with no gripper zones.
   guard().nearZone says which zone set `near` (see zoneInfo).
   Where it looks: by default only a narrow region in the centre in front of the jaws (stopRegion, see region()); the
   above applies inside it, and to every zone with stopRegion 'wide'.
   Not live when unplugged or silent for 0.4 s. */
const PHANTOM_PCT = 2;   // a return with a reflectance estimate under this is glare (see above)
const counts = (d, s) => d > 0 && d < 3500 && (!T.hasRefl || s >= PHANTOM_PCT);
const MASK_MM = 160, KNOWN_FRAC = 0.8, EDGE_MM = 200, FLOOR_MM = 20, RECUR_MM = 8, RECUR_N = 3, SAME_MM = 30, CLOSING_MM = 100, LOST_MM = 150;
const SWEEP_MAX = 16, SWEEP_MS = 3000, BLIND_FRAC = 0.3, BLIND_N = 8;
export const MIN_WATCHED = 12;
// The 8 zones around zone z, in the sensor's own rows and columns.
const NBR = Array.from({ length: 64 }, (_, z) => { const r = z >> 3, c = z & 7, o = []; for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) { const rr = r + dr, cc = c + dc; if ((dr || dc) && rr >= 0 && rr < 8 && cc >= 0 && cc < 8) o.push(rr * 8 + cc); } return o; });
// { b: band start (mm, 0 = not the gripper), top: band end (mm), floor: per zone (mm, Infinity = watched), watch: 1 = watched,
//   c0: end of the band's first cluster (mm), n0, edge, parts, id, auto, swept, sweeping, sweepFail, sweptDone;
//   during a sweep: pre, cand, base, chg, visits, steps, lastM, fi, leg, until, vcur/v1/v2 (per-visit nearest floors) }
let baseline = null;
let baseCount = 0;
const grip = [];         // per frame: the share of the gripper's zones that show it (for `blind`)
export function setBaseline(auto = false) {
  const live = T.port && T.rets && now() - T.lastAt < 400;
  if (!live || !T.hist.length) return -1;                              // nothing fresh to learn from: keep what there was, say so
  const H = T.hist.filter(h => now() - h.t < 3500), n = H.length; if (!n) return -1;   // a stream that stalled and resumed: only the fresh frames
  const b = new Float32Array(64), top = new Float32Array(64), c0 = new Float32Array(64), floor = new Float32Array(64).fill(Infinity), watch = new Uint8Array(64), edge = []; const edgeMins = {};
  for (let z = 0; z < 64; z++) {
    let nNear = 0; const ds = [], mins = [];                         // ds: [distance, frame]; mins: each frame's nearest under 20 cm
    H.forEach((h, f) => {
      let any = false, m = 0;
      for (let k = 0; k < 4; k++) { const d = h.rets[z * 4 + k]; if (!counts(d, h.score[z * 4 + k])) continue; if (d < MASK_MM) { any = true; ds.push([d, f]); } if (d < EDGE_MM && (!m || d < m)) m = d; }
      if (any) nNear++; if (m) mins.push(m);
    });
    if (nNear >= KNOWN_FRAC * n) {
      let lo = 0, hi = 0; const rec = [];
      for (const [d] of ds) {                                          // the band: returns that recur (within 8 mm in 3 or more frames)
        const frames = new Set(ds.filter(e => Math.abs(e[0] - d) <= RECUR_MM).map(e => e[1]));
        if (frames.size < RECUR_N) continue;
        rec.push(d); if (!lo || d < lo) lo = d; if (d > hi) hi = d;
      }
      if (lo) { rec.sort((x, y) => x - y); let c = lo; for (const d of rec) { if (d - c > RECUR_MM) break; c = d; }   // c0: the end of the band's first cluster
        b[z] = lo; top[z] = hi; c0[z] = c; floor[z] = Math.max(0, lo - FLOOR_MM); continue; }
    }
    if (mins.length) { mins.sort((x, y) => x - y); edgeMins[z] = mins; continue; }
    watch[z] = 1;
  }
  for (const k in edgeMins) {                                          // beside the gripper: its edge (flickers); elsewhere: something steady (a desk)
    const z = +k, mins = edgeMins[k];
    let gfl = Infinity; for (const w of NBR[z]) if (b[w] > 0) gfl = Math.min(gfl, floor[w]);
    const fl = Math.max(0, mins[Math.min(1, mins.length - 1)] - FLOOR_MM);
    const rec = mins.some((d, i) => i > 0 && d - mins[i - 1] <= RECUR_MM);   // mins is sorted: two frames within 8 mm
    const ok = isFinite(gfl) ? fl >= gfl - 10 && (rec || fl >= 100) : mins.length >= KNOWN_FRAC * n;   // beside: recurs, no nearer than the gripper itself
    if (ok) { edge.push(z); floor[z] = fl; } else watch[z] = 1;
  }
  baseline = { b, top, c0, floor, watch, n0: b.filter(d => d > 0).length, edge, parts: patches(b), id: ++baseCount, auto: !!auto, swept: 0, sweeping: false, sweepFail: '' };
  grip.length = 0; for (const h of H.slice(-BLIND_N)) grip.push(gripShare(h.rets));
  T.frame = picture();
  return baseline.n0;
}
// The share of the gripper's zones with a return in their band (from 3 cm nearer to 5 cm farther), any reflectance.
function gripShare(rets) {
  const B = baseline; if (!B || !B.n0) return 1;
  let n = 0;
  for (let z = 0; z < 64; z++) { if (!(B.b[z] > 0)) continue; for (let k = 0; k < 4; k++) { const d = rets[z * 4 + k]; if (d > 0 && d >= B.b[z] - 30 && d <= B.top[z] + 50) { n++; break; } } }
  return n / B.n0;
}
const median = a => { if (!a.length) return 1; const s = a.slice().sort((x, y) => x - y); return s[s.length >> 1]; };
/* The gripper sweep (arm.js opens the gripper fully and closes it fully, twice, then brings it back to where it was
   armed; it calls sweepLeg every tick, the sweep's heartbeat: 3 s without one undoes it):
   - a watched zone beside the gripper, its edge or a zone already taken gets a floor from a return in the jaws' range
     (the gripper bands, 3 cm nearer to 4 cm farther) seen in two frames running within 3 cm; during the sweep the
     floor is set by the first such return and may go at most 3 cm lower; a gripper or edge zone may go at most 3 cm
     under its arming floor (only a return under its arming floor, by 8 mm, counts there: the gripper's own band does not);
   - each zone counts its visits: a run of such returns, ended by 8 frames (0.5 s) without one. The jaws visit every
     zone of their path at least twice (each end of their travel once per cycle, the zones between on every pass); a
     zone they cover over nearly all their travel is one long visit, seen through 3 or 4 of the 4 passes;
   - at most 16 zones taken, else the sweep is undone (something besides the jaws);
   - at the end (sweep(false, 'done'), the gripper back where it was armed): if any changed zone still shows something
     under its arming floor (within 15 cm), the jaws are not what changed it: the whole sweep is undone (-2); then a
     zone visited only once and seen through fewer than 3 passes goes back to its arming floor (a hand that came and
     went, or stayed a while and left); a zone kept gets the floor of its second-nearest visit (never under the floor
     the sweep gave it, never over the arming floor), so one visit by something else does not set it.
     A sweep that does not get to the end (stopped, cut short, timed out) is undone too.
   One sweep counts per arming (sweep(true) refuses another: the 3 cm limits hold from the arming floors), unless the
   arming reused the last one (reuseSweep, below): then sweep(true) first puts back this arming's own floors.
   What it cannot tell apart: something beside the jaws, in their range, that comes and goes twice (0.5 s apart), or
   stays through 3 passes (13 s at 15°/s), and is gone by the end: its zones keep floors (at most 3 cm under the arming
   floor in the gripper's own zones). And
   during the sweep, in the zones beside the jaws, something is counted only once it is 3-5 cm nearer than where it
   was first seen (a hand closing in at 0.3-0.45 m/s is held at 2-4 cm): arm.js runs the sweep only with the wrist
   camera's hand stop working (or that stop switched off by the operator). sweep(false, ...) returns the zones taken,
   or -2 if undone; sweep(true) returns 0, or -1 when it cannot start. */
export function sweep(on, how = 'undo') {
  const B = baseline; if (!B) return -1;
  if (on) {
    if (B.sweptDone && !B.reused) return -1;                           // one sweep per arming
    if (B.reused) { B.floor = B.own.floor; B.watch = B.own.watch; B.edge = B.own.edge; B.own = null; B.reused = null; B.sweptDone = false; B.swept = 0; }   // a reused sweep: this arming's own floors first
    lastSweep = null;                                                  // a new sweep replaces the last one, whether it gets to its end or not
    B.pre = { floor: Float32Array.from(B.floor), watch: Uint8Array.from(B.watch), edge: B.edge.slice() };
    B.swept = 0; B.sweepFail = ''; B.cand = new Float32Array(64); B.base = new Float32Array(64); B.chg = new Uint8Array(64);
    B.visits = new Uint8Array(64); B.steps = new Uint8Array(64); B.lastM = new Int32Array(64).fill(-99); B.fi = 0; B.leg = 0;
    B.vcur = new Float32Array(64).fill(Infinity); B.v1 = new Float32Array(64).fill(Infinity); B.v2 = new Float32Array(64).fill(Infinity);
    B.until = now() + SWEEP_MS; B.sweeping = true; return 0;
  }
  if (!B.pre) { B.sweeping = false; return B.sweepFail ? -2 : -1; }
  B.sweeping = false;
  if (how !== 'done') { undoSweep(B.sweepFail || ''); return -2; }
  const last = T.hist.slice(-3);
  for (let z = 0; z < 64; z++) {                                       // the jaws are back: nothing new may be near there
    if (!B.chg[z]) continue;
    const fl = Math.min(B.pre.floor[z], LOST_MM); let n = 0;
    for (const h of last) if (nearestCounting(h.rets, h.score, z, fl)) n++;
    if (n >= 2) { undoSweep(`with the gripper back where it started, something is still within ${(fl / 10).toFixed(0)} cm in a zone the sweep changed (zone ${z}): not the jaws, so the sweep is undone`); return -2; }
  }
  const passes = v => (v & 1) + ((v >> 1) & 1) + ((v >> 2) & 1) + ((v >> 3) & 1);
  for (let z = 0; z < 64; z++) {                                       // visited once only (and not through 3 passes): back to the arming floor
    if (!B.chg[z] || B.visits[z] >= 2 || passes(B.steps[z]) >= 3) continue;
    B.chg[z] = 0;
    if (B.pre.watch[z] && !B.watch[z]) { B.edge = B.edge.filter(e => e !== z); B.swept--; }
    B.floor[z] = B.pre.floor[z]; B.watch[z] = B.pre.watch[z];
  }
  for (let z = 0; z < 64; z++) {                                       // kept: the floor of its second-nearest visit
    if (!B.chg[z]) continue;
    commitV(B, z);
    if (isFinite(B.v2[z]) && B.v2[z] > B.floor[z]) B.floor[z] = Math.min(B.v2[z], B.pre.watch[z] ? Infinity : B.pre.floor[z]);
  }
  lastSweep = { fromId: B.id, conn: T.conn, port: T.port, set: stopSettings(), b: Float32Array.from(B.b), floor0: Float32Array.from(B.pre.floor),
    chg: [...Array(64).keys()].filter(z => B.chg[z]).map(z => ({ z, floor: B.floor[z], was: B.pre.watch[z] ? 'watched' : B.b[z] > 0 ? 'gripper' : 'edge' })) };
  B.sweptDone = true; B.pre = null;
  return B.swept;
}
/* Reusing the last gripper sweep at the next arming (round 14; Joel, 6 Dec ~23:00 ET: "I already ran the gripper
   sweep"). Each arming learns the gripper afresh (setBaseline), and the floors a sweep gave belonged to that learning,
   so every Release and Arm meant another sweep. Now the last sweep that got to its end is kept (lastSweep: the
   learning it was taught on, the zones it changed and the floors it gave them, the stop's settings), and arm.js asks,
   right after an arming learns, whether it still applies (reuseSweep). It does only when this learning shows the same
   jaws, so their path is where the sweep found it:
   - the same sensor connection (a replug or a reload learns afresh), and the same settings that change the stop
     (where it sits, orientation, mirror, region, frames running, sharpener, return order, reflectance);
   - the same gripper zones, each band starting within 10 mm of where it started then (6 Dec night capture: within
     4 mm from one 3 s to the next), but for at most one zone at the gripper's edge that is learned as gripper one time
     and as edge the other, its floor within 10 mm (it flickers: zone 63 in the capture), never a zone the sweep changed;
   - every zone the sweep changed learned as it was then (watched, edge or gripper; a floor within 10 mm), or clearer:
     edge then (something within 20 cm at arming, often the jaw's edge flickering beside it: zone 20 in the capture) and
     watched now, where the sweep's floor is what a new sweep would give at most (the floor it gave came from the jaws,
     and was never more than 3 cm under that arming's floor); never watched then and edge now (something new near the
     jaws' path). And none of them showing anything nearer than its floor now (within 15 cm where it is watched) in 2
     or more frames of the 3 s, as at the sweep's own end.
   arm.js also asks that the gripper be armed within 3° of the opening the sweep was learned at.
   Then each zone the sweep changed gets the floor the sweep gave it, never over this arming's floor nor more than 3 cm
   under it (as in a sweep); a zone the sweep took (watched at arming) gets the floor it had. The stop is then what it
   was after that sweep: what comes nearer than the jaws in those zones still counts. Otherwise nothing changes and the
   reason is returned. Every later arming is compared with the learning the sweep was taught on (no drift). A sweep
   started afresh forgets the last one (and puts back this arming's own floors first); so does a new connection. */
let lastSweep = null;
const REUSE_MM = 10;
function stopSettings() {
  return { where: where(), orient: T.orient, mirror: !!T.mirror, region: wide() ? 'wide' : 'narrow', frames: steadyN(),
    sharp: T.cfg && T.cfg.sharp != null ? +T.cfg.sharp : null, order: (T.cfg && T.cfg.order) || null, refl: !!T.hasRefl };
}
const SETTING_SAY = { where: 'where it sits', orient: 'its orientation', mirror: 'its mirror setting', region: 'where its stop looks', frames: 'frames running for its stop',
  sharp: 'its sharpener', order: 'its return order', refl: 'its firmware (reflectance)' };
const cmOf = mm => `${(mm / 10).toFixed(1)} cm`;
// While the arm is released, for the gripper state beside Learn gripper sweep: '' while the sweep arm.js recorded (fromId)
// is still kept here for the next arming, with the same connection and stop settings; else why it cannot be reused.
export function sweepKept(fromId) {
  const S = lastSweep;
  if (!S) return 'the 8x8 sensor was reconnected since';             // connect() forgets it (arm.js forgets its own when a sweep starts)
  if (fromId != null && S.fromId !== fromId) return 'the 8x8 sensor has another sweep on record';
  if (!T.port) return 'the 8x8 sensor is not connected';
  if (S.port !== T.port || S.conn !== T.conn) return 'the 8x8 sensor was reconnected since';
  const set = stopSettings(); for (const k in set) if (set[k] !== S.set[k]) return `the 8x8 sensor's setting changed since (${SETTING_SAY[k] || k})`;
  return '';
}
// { ok, why, n (zones the sweep changed), taken (of them, zones that were watched at arming) }; fromId: the learning the
// sweep was taught on, as arm.js recorded it (the sweep this file kept must be that one); learnId: the learning arm.js
// recorded at this arming (the floors changed must be that learning's, not an earlier one's)
export function reuseSweep(fromId, learnId) {
  const B = baseline, S = lastSweep, no = why => ({ ok: false, why });
  if (!B || B.auto) return no('the 8x8 sensor did not learn the gripper at this arming');
  if (learnId != null && B.id !== learnId) return no('the 8x8 sensor\'s learning is not the one made at this arming');
  if (!S) return no('the 8x8 sensor was reconnected since');           // connect() forgets it (a sweep started afresh too, but then arm.js has none to ask for)
  if (fromId != null && S.fromId !== fromId) return no('the 8x8 sensor has another sweep on record');
  if (B.sweeping || B.sweptDone) return no('a sweep already ran at this arming');
  if (S.port !== T.port || S.conn !== T.conn) return no('the 8x8 sensor was reconnected since');
  const set = stopSettings(); for (const k in set) if (set[k] !== S.set[k]) return no(`the 8x8 sensor's setting changed since (${SETTING_SAY[k] || k})`);
  const chg = new Set(S.chg.map(c => c.z)), odd = [];
  for (let z = 0; z < 64; z++) {
    const g0 = S.b[z] > 0, g1 = B.b[z] > 0;
    if (g0 !== g1) odd.push(z);
    else if (g0 && Math.abs(B.b[z] - S.b[z]) > REUSE_MM) return no(`the jaws read differently: zone ${z} starts at ${cmOf(B.b[z])} now, ${cmOf(S.b[z])} then`);
  }
  if (odd.length > 1) return no(`the jaws show in other zones (${odd.join(', ')})`);
  for (const z of odd) if (chg.has(z) || !(Math.abs(B.floor[z] - S.floor0[z]) <= REUSE_MM)) return no(`the jaws show in other zones (zone ${z})`);   // gripper one time, edge the other, at the same distance
  for (const c of S.chg) {
    const z = c.z, now0 = B.watch[z] ? 'watched' : B.b[z] > 0 ? 'gripper' : 'edge';
    if (now0 !== c.was && !(c.was === 'edge' && now0 === 'watched')) return no(`zone ${z}, on the jaws' path, was learned as ${c.was} then and as ${now0} now`);   // clearer now is fine
    if (now0 !== 'watched' && !(Math.abs(B.floor[z] - S.floor0[z]) <= REUSE_MM)) return no(`zone ${z}, on the jaws' path, reads ${cmOf(B.floor[z] + FLOOR_MM)} now, ${cmOf(S.floor0[z] + FLOOR_MM)} then`);
  }
  const H = T.hist.filter(h => now() - h.t < 3500);
  for (const c of S.chg) {
    const fl = Math.min(B.floor[c.z], LOST_MM); let n = 0;
    for (const h of H) if (nearestCounting(h.rets, h.score, c.z, fl)) n++;
    if (n >= 2) return no(`something was within ${cmOf(fl)} in zone ${c.z}, on the jaws' path, while the arm was armed`);
  }
  B.own = { floor: Float32Array.from(B.floor), watch: Uint8Array.from(B.watch), edge: B.edge.slice() };
  let taken = 0;
  for (const c of S.chg) {
    const z = c.z;
    if (B.watch[z]) { B.watch[z] = 0; if (!B.edge.includes(z)) B.edge.push(z); B.floor[z] = c.floor; taken++; }   // watched now: the floor the sweep gave
    else B.floor[z] = Math.max(Math.min(c.floor, B.floor[z]), B.floor[z] - SWEEP_DROP_MM);
  }
  B.swept = taken; B.sweptDone = true; B.sweepFail = ''; B.reused = { fromId: S.fromId };
  return { ok: true, why: '', n: S.chg.length, taken };
}
// arm.js says which step the gripper is on, every tick: that is the sweep's heartbeat (no call for 3 s ends it)
export function sweepLeg(i) { if (baseline && baseline.sweeping) { baseline.leg = Math.max(0, Math.min(7, i | 0)); baseline.until = now() + SWEEP_MS; } }
function commitV(B, z) {                                              // a visit's nearest floor into the two nearest so far
  const v = B.vcur[z]; if (!isFinite(v)) return;
  if (v < B.v1[z]) { B.v2[z] = B.v1[z]; B.v1[z] = v; } else if (v < B.v2[z]) B.v2[z] = v;
  B.vcur[z] = Infinity;
}
function undoSweep(why) {
  const B = baseline; B.sweepFail = why; B.sweeping = false;
  if (B.pre) { B.floor = B.pre.floor; B.watch = B.pre.watch; B.edge = B.pre.edge; B.pre = null; }
  B.swept = 0;
}
const besideKnown = z => NBR[z].some(w => !baseline.watch[w]);
const SWEEP_DROP_MM = 30, GAP_N = 8;
function sweepStep() {
  const B = baseline; if (!B || !B.sweeping) return;
  if (now() > B.until) { undoSweep('the arm stopped driving the gripper sweep: undone'); return; }   // no heartbeat from arm.js for 3 s (a lost connection)
  let lo = Infinity, hi = 0; for (let z = 0; z < 64; z++) if (B.b[z] > 0) { lo = Math.min(lo, B.b[z]); hi = Math.max(hi, B.top[z]); }
  if (!isFinite(lo)) { lo = 50; hi = MASK_MM; }
  lo = Math.max(20, lo - 30); hi = Math.min(EDGE_MM, hi + 40);         // the jaws' range of distances
  const take = []; B.fi++;
  const visit = (z, f) => {                                            // a new visit after 8 frames without; its nearest floor; the passes it is seen in
    if (B.fi - B.lastM[z] > GAP_N) { commitV(B, z); B.visits[z] = Math.min(255, B.visits[z] + 1); B.vcur[z] = f; } else B.vcur[z] = Math.min(B.vcur[z], f);
    if (B.leg < 4) B.steps[z] |= 1 << B.leg; B.lastM[z] = B.fi;
  };
  for (let z = 0; z < 64; z++) {
    let m = 0; for (let k = 0; k < 4; k++) { const d = T.rets[z * 4 + k]; if (counts(d, T.score[z * 4 + k]) && d >= lo && d <= hi && (!m || d < m)) m = d; }
    const was = B.cand[z]; B.cand[z] = m;
    if (!m || !was || Math.abs(m - was) > SAME_MM) continue;           // two frames running, within 3 cm
    const f = Math.max(0, Math.min(m, was) - FLOOR_MM);
    if (B.chg[z]) {                                                    // changed already in this sweep: may go a little lower
      if (f < B.floor[z]) B.floor[z] = Math.max(f, B.base[z] - SWEEP_DROP_MM);
      if (B.pre.watch[z] || f < B.pre.floor[z] - RECUR_MM) visit(z, f); continue;   // a gripper or edge zone: only under its arming floor
    }
    if (!B.pre.watch[z]) {                                             // a gripper or edge zone: the jaw nearer than at arming
      if (f < B.floor[z]) { B.chg[z] = 1; B.base[z] = B.pre.floor[z]; B.floor[z] = Math.max(f, B.pre.floor[z] - SWEEP_DROP_MM); if (f < B.pre.floor[z] - RECUR_MM) visit(z, f); }
      continue;
    }
    if (besideKnown(z)) take.push([z, f]);                             // a watched zone beside the gripper: taken below (not this frame's neighbours)
  }
  for (const [z, f] of take) {
    if (B.swept >= SWEEP_MAX) { undoSweep(`more than ${SWEEP_MAX} zones changed while the gripper moved, so something besides the jaws is near: the sweep is undone`); return; }
    B.watch[z] = 0; B.edge.push(z); B.floor[z] = f; B.base[z] = f; B.chg[z] = 1; visit(z, f); B.swept++;
  }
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
export function masks() { return baseline ? Float32Array.from(baseline.b) : null; }   // per zone: the band's start (mm), 0 = not the gripper
const known = (z, d) => baseline && baseline.b[z] > 0 && d >= baseline.b[z] - 20 && d <= baseline.top[z] + 15;   // for the picture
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
const floorOf = z => (baseline ? baseline.floor[z] : Infinity);
const watchedN = () => (baseline ? baseline.floor.filter(f => f === Infinity).length : 64);
/* Where the stop looks (setOptions({ stopRegion })). Joel, 6 Dec: near the jaws the sensor is noisy (glare, the jaw's
   edge flickering in and out of the zones beside it, a bright thing behind the jaw moving its return), and the arm has
   to look around and poke things before the stop is tightened again. So by default the stop comes only from a narrow
   region where the readings are clean:
   - 'narrow' (the default): the centre of the view in front of the jaws, picture columns ix 2-5 and rows iy 1-4
     (zoneIndex: the sensor's orientation applies), less every zone within 2 zones (Chebyshev) of a gripper zone
     learned at arming. On the wrist (rot90) the jaw tips sit at ix 2-5, iy 5 and the URDF puts the tool point at
     ~(2.9, 4.9), so what is left is the band just past that 2-zone margin, above the tips toward the image centre:
     8 zones with the 6 Dec night masks (ix 2-5, iy 1-2), 6 with the live masks of 6 Dec morning (zone 12, at ix 6,
     iy 4, takes ix 4-5 of iy 2), 4 with the 5 Dec capture (its gripper reaches iy 4: only iy 1 is left).
     Not watched: the gripper's own zones and the 2 rings round them (something between the sensor and the jaws, beside
     or just in front of the jaw tips, the jaws' path when they open), the sides and the top row. The wrist camera's
     hand stop and the webcam's people stop still run, and arm.js's arming checks (blind, parts, 12 zones clear) are as
     they were. `gone` looks only for the gripper having left (nothing at or nearer than its learned band): which zones
     are the gripper still matters here (they shape the region), how far the jaw reads in them does not.
   - 'wide': every zone, each with its floor: the stop as it was before 6 Dec (tof.r12pre.js), the stricter one. It
     still holds for the jaw's edge seen from beside (see below): the narrow region is the answer to that. */
const REGION_IX = [2, 5], REGION_IY = [1, 4], GRIP_MARGIN = 2;
export const STOP_REGIONS = [{ id: 'narrow', label: 'the centre in front of the jaws (default)' }, { id: 'wide', label: 'the whole view (stricter)' }];
const wide = () => T.stopRegion === 'wide';
const cheb = (a, b) => Math.max(Math.abs((a >> 3) - (b >> 3)), Math.abs((a & 7) - (b & 7)));   // the same in the picture: zoneIndex only turns and flips
// Per zone (sensor order): 1 = the stop looks there.
function region() {
  const R = new Uint8Array(64), B = baseline;
  for (let z = 0; z < 64; z++) {
    const [ix, iy] = zoneIndex(z >> 3, z & 7);
    R[z] = wide() || (ix >= REGION_IX[0] && ix <= REGION_IX[1] && iy >= REGION_IY[0] && iy <= REGION_IY[1] && !(B && B.b.some((v, w) => v > 0 && cheb(z, w) <= GRIP_MARGIN))) ? 1 : 0;
  }
  return R;
}
// The zones the stop looks at now (sensor order, row * 8 + col), for the page to draw.
export function stopZones() { const R = region(); return [...R.keys()].filter(z => R[z]); }
/* The jaw seen from beside. The hold of 6 Dec morning: armed looking at a toy 21 cm away, a look-at turned the wrist
   and the stop held for minutes on "something 0.09-0.10 m in front of the gripper" (nearest 0.086-0.116 m), with
   nothing 10 cm away in the wrist image. The gripper does not move against the sensor, but what a zone reports of it
   depends on what else the zone sees: the firmware sends 2 of the chip's up to 4 returns, the strongest first, and the
   chip does not split two surfaces a few cm apart, so a bright surface close behind the jaw (the toy) can hide the
   jaw's return or pull it farther. Two ways that held the arm, both in the live numbers:
   - a zone next to the gripper's zones sees the edge of a jaw as a weak extra return at the jaw's distance (5 Dec capture:
     zones 13, 36, 44, 52 and 53 read 11-16 cm at 2-4.5 %, inside the bands beside them; 6 Dec night: zones 20 and 28
     now and then 10 cm at 2 %; live, zone 45, a gripper zone at night with its band at 87-102 mm, was not learned as
     one). With the toy behind it at arming, its floor came from the toy (or it stayed watched, the toy being past
     20 cm); once the toy was out of view, the jaw's return came through under that floor;
   - a gripper zone whose band was learned from the toy, not the jaw: live, zones 21 and 30 learned 136-137 mm, where
     the night capture of the same arm has 95-103 and 100-108 mm (every other gripper zone within 9 mm); their floors
     (116-117 mm) then sat above the jaw's own distance, the top of that 0.086-0.116 m.
   The narrow region (the default) leaves every zone within 2 of the gripper out, so neither reaches the stop there.
   'wide' still holds for both, as before 6 Dec. (A rule that left returns at a neighbouring jaw band out of the stop
   was tried in round 12 and dropped: it also hid a skin-bright fingertip, 40-60 %, held beside the jaw or just in front
   of it, so 'wide' was weaker than before, and the replay of this hold still held in 'wide'.) The jaw's edge seen from
   beside is dim (2-4.5 % in every capture); the jaw itself reads 20-50 % (JAW_PCT, used by gripGone). */
const JAW_PCT = 8;
// The nearest return that counts in zone z under its floor (mm, 0 = none) that the previous frame also had under the
// floor: within 3 cm of it, or up to 10 cm nearer (closing in at up to 1.5 m/s). With setOptions({ steadyFrames: 3 })
// the frame before that must have had one too (the same test, step by step): fewer one-off flickers, at one more frame
// (67 ms at 15 frames per s). The default is 2.
const steadyN = () => (+T.steadyFrames === 3 ? 3 : 2);
export const STEADY_FRAMES = [{ id: 2, label: '2 frames running (default)' }, { id: 3, label: '3 frames running (67 ms later)' }];
function steadyNear(z, fl) {
  if (!T.prevRets) return 0;
  let m = 0;
  for (let k = 0; k < 4; k++) {
    const d = T.rets[z * 4 + k]; if (!counts(d, T.score[z * 4 + k]) || d >= fl) continue;
    if (cameFrom(z, fl, d, 1) && (!m || d < m)) m = d;
  }
  return m;
}
// Had the frame `back` frames ago a return under the floor that d could have come from (and so on, steadyN frames)?
function cameFrom(z, fl, d, back) {
  const h = T.hist[T.hist.length - 1 - back]; if (!h) return false;
  for (let j = 0; j < 4; j++) {
    const e = h.rets[z * 4 + j];
    if (counts(e, h.score[z * 4 + j]) && e < fl && e - d >= -SAME_MM && e - d <= CLOSING_MM && (back + 1 >= steadyN() || cameFrom(z, fl, e, back + 1))) return true;
  }
  return false;
}
const nearestCounting = (rets, score, z, fl = Infinity) => { let m = 0; for (let k = 0; k < 4; k++) { const d = rets[z * 4 + k]; if (counts(d, score[z * 4 + k]) && d < fl && (!m || d < m)) m = d; } return m; };
// Gripper zones with no counting return at the start of their band (3 cm nearer to 3.5 cm past the band's first cluster)
// in any of the last 8 frames: what was learned there at arming has gone (a hand held by the jaws, or in front of them),
// so it was not the gripper. arm.js asks only while the gripper is where it was at arming. Replays of every capture:
// never fires (5 Dec desk, 6 Dec open space); +25 mm instead of +35 did, on the desk.
// With the narrow region a bright return nearer than the band (JAW_PCT or more: the jaw itself) also says the gripper is
// there: a toy close behind the jaw at arming can hide the jaw's return and be learned as the band (live: zones 21 and
// 30 at 136 mm, the jaw at 95-108 mm); once the toy is gone the jaw shows nearer. A dim one does not: a hand held just
// above the jaw tips through the 3 s is learned as gripper too, and once it has gone those zones may show the jaw's
// edge seen from beside (2-4.5 %, nearer than the hand's band); those zones still shape the region, so that must read
// as gone. Without reflectance (the stock firmware) only the band counts, as in 'wide'.
function gripGone() {
  const B = baseline; if (!B || !B.n0) return 0;
  const H = T.hist.slice(-BLIND_N); if (H.length < BLIND_N) return 0;
  let n = 0;
  for (let z = 0; z < 64; z++) {
    if (!(B.b[z] > 0)) continue;
    const lo = B.b[z] - 30, hi = B.c0[z] + 35, jaw = (d, s) => d >= lo || (!wide() && T.hasRefl && s >= JAW_PCT);
    if (!H.some(h => { for (let k = 0; k < 4; k++) { const d = h.rets[z * 4 + k], s = h.score[z * 4 + k]; if (counts(d, s) && d <= hi && jaw(d, s)) return true; } return false; })) n++;
  }
  return n;
}
/* guard(): the stop's reading (see above). Besides `near`, `nearZone`, `seen` (zones of the region with a return that
   counts) and the learning: `region` ('narrow' or 'wide'), `stopN` (zones the stop looks at), `stopWhole` (of those,
   the ones with no floor: everything counts there), `steadyFrames`. `watched` stays the whole view's count of zones
   clear at arming (arm.js refuses to start under 12). The palm rule needs 8 watched zones (no floor) that lose a near
   return at once; in the narrow region, every zone of it (3 or more; arm.js refuses to start under 3), with a floor
   or not: there a return under the floor, then nothing at all, counts the same. */
const PALM_N = 8;
export function guard() {
  const L = baseline || {}, R = region(), stopN = R.reduce((a, v) => a + v, 0), stopWhole = R.reduce((a, v, z) => a + (v && floorOf(z) === Infinity ? 1 : 0), 0);
  const learn = { learnId: L.id || 0, learnAuto: !!L.auto, learned: L.n0 || 0, masked: L.n0 || 0, watched: watchedN(), edge: L.edge ? L.edge.length : 0, region: wide() ? 'wide' : 'narrow', stopN, stopWhole, steadyFrames: steadyN() };
  if (!T.port) return { live: false, why: T.err || 'not connected', ...learn };
  const age = now() - T.lastAt;
  if (!T.near || age > 400) return { live: false, why: T.near ? `no reading for ${(age / 1000).toFixed(1)} s` : 'no reading yet', ...learn };
  let near = Infinity, nz = -1, lost = 0, seen = 0;
  for (let z = 0; z < 64; z++) {
    if (!R[z]) continue;                                               // outside the stop's region: not looked at
    const fl = floorOf(z), d = steadyNear(z, fl), now0 = nearestCounting(T.rets, T.score, z, fl), was = T.prevRets ? nearestCounting(T.prevRets, T.prevScore, z, fl) : 0;
    if (now0) seen++;
    if (d > 0) { if (d < near) { near = d; nz = z; } }
    else if ((fl === Infinity || !wide()) && !(T.near[z] > 0) && was > 0 && was < LOST_MM) lost++;   // a return that counted, then nothing at all
  }
  if (lost >= (wide() ? PALM_N : Math.min(PALM_N, Math.max(3, stopN)))) { near = 0; nz = -1; }   // a palm on the sensor: many zones, none in particular
  const gs = median(grip);
  return { live: true, near: isFinite(near) ? near / 1000 : null, nearZone: nz >= 0 ? zoneInfo(nz, near) : null, age, seen, ...learn, swept: L.swept || 0, sweeping: !!L.sweeping, sweepFail: L.sweepFail || '',
    parts: L.parts || 0, gone: gripGone(), sweptDone: !!L.sweptDone, sweepReused: !!L.reused, refl: !!T.hasRefl, gripSeen: gs, blind: !!(L.n0 && grip.length >= 3 && gs < BLIND_FRAC) };
}
/* Which zone set the stop's `near`, for the page: zone = row * 8 + col in the sensor's own order, ix/iy where it sits
   in the picture (zoneIndex: orientation applied), d in metres; kind: 'gripper' (nearer than the jaws' band there),
   'edge' (nearer than the floor learned at arming or by the sweep) or 'watched' (no floor); besideJaw: not a gripper
   zone but next to one (where the jaw's edge seen from beside can read, see JAW_PCT). */
function zoneInfo(z, mm) {
  const B = baseline, row = z >> 3, col = z & 7, [ix, iy] = zoneIndex(row, col), inGrip = !!B && B.b[z] > 0;
  return { zone: z, row, col, ix, iy, d: mm / 1000, kind: inGrip ? 'gripper' : !B || B.watch[z] ? 'watched' : 'edge', besideJaw: !!B && !inGrip && NBR[z].some(w => B.b[w] > 0) };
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
  const shown = Array.from(T.frame).filter(d => d > 30 && d < 4000).length, n = nearest(), g = guard(), when = baseline && baseline.auto ? 'learned when the sensor started (arming learns again)' : 'learned at arming';
  const sh = T.cfg && T.cfg.sharp != null ? `, sharpener ${T.cfg.sharp} %${T.cfg.order ? `, ${T.cfg.order} return first` : ''}${T.sharpAsked && +T.cfg.sharp === PAGE_SHARP ? ' (set by this page; a replug restores airqual\'s defaults)' : ''}` : '';
  const swept = baseline && baseline.swept ? ` (${baseline.swept} of them from the gripper sweep${baseline.reused ? ', reused at arming' : ''})` : '', part = g.stopN - g.stopWhole;
  const zones = !baseline ? '' : g.region === 'wide' ? `the stop watches ${watchedN()} zones whole (clear at arming) and the gripper's ${baseline.n0} and ${baseline.edge.length} at its edge only nearer than what they showed${swept}`
    : `the stop watches only the centre in front of the jaws: ${g.stopN} zones${part ? ` (${part} of them only nearer than what they showed)` : ''}, not the gripper's ${baseline.n0} or the 2 zones round them${g.stopN ? '' : ' (nothing left: arm again with the view clear, or watch the whole view)'}`;
  const learnt = baseline ? `; ${zones} (${when})${g.steadyFrames > 2 ? `, a reading needs ${g.steadyFrames} frames running` : ''}${g.blind ? '; it does NOT see the gripper now (covered?)' : ''}` : '';
  return `${T.format}${T.fw ? ` (${T.fw})` : ''}, ${rate().toFixed(1)} frames per s, ${shown} of 64 zones with a distance${learnt}` +
    `${isFinite(n) ? `, nearest for the stop ${n.toFixed(2)} m` : ''}${T.ghosts ? `, ${T.ghosts} glare-like returns (dim, under 30 cm: left out of the picture)` : ''}${sh}${T.bad ? `, ${T.bad} bad lines` : ''}`;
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
    const z = d / 1000; out.push({ p: [z * tx, z * ty, z], dir: [tx / L, ty / L, 1 / L], d: z * L, zone: r * 8 + c, ix, iy, grip: !!baseline && !baseline.watch[r * 8 + c] });   // grip: a gripper or edge zone (the jaws within EDGE_MM)
  }
  return out;
}
// What the arm's stop sees: the nearest return (m) that the arming baseline does not explain (see guard), NaN if none.
export function nearest() { const g = guard(); return g.live && g.near != null ? g.near : NaN; }

/* ---------- colours ----------
   Three maps (setOptions({ heatMap }), listed in HEAT_MAPS for the page's select). Each turns a distance into a
   position on its scale (0 near .. 1 far, fixed 0.05-4 m, so a colour means the same distance every frame) through
   knots, linear in distance or in log(distance) between them, then the position into a colour:
   - 'turbo' (the default, as before): log distance, so the human range gets most of the scale: 0.05-0.3 m (touching,
     the gripper) 15 %, 0.3-2.5 m (a hand, a person, the room) 75 %, 2.5-4 m 10 %; Turbo (Google, 2019, polynomial
     approximation) from red (near) to blue (far), its two darkest ends left out so far is still blue, not black.
   - 'grey': a classic grey depth map, pure distance: linear from white at 0.05 m to black at 4 m.
   - 'near': near detail. Linear in distance up to 1 m on 80 % of the scale (every 10 cm the same clear step, 30 vs
     40 cm as distinct as 80 vs 90 cm), then 1-4 m in log on the last 20 % (3.9 m vs 4 m is a 0.4 % step): what a
     depth viewer does with its colour range set to 1 m, keeping a faint far tail instead of one flat colour. Not
     colouring by 1/distance (disparity, as stereo and monocular depth tools show depth): here it would spend about
     half the scale on 5-15 cm, which is the gripper (left out of the picture), and leave 80 vs 90 cm a 2 % step.
     Colours: matplotlib's inferno (perceptually uniform, its lightness rises steadily), near pale yellow through
     orange, red and purple at 1 m to dark purple at 4 m, so brighter is nearer, as in the grey map, and it still
     reads in grey or with red-green colour blindness. Its black end is left out, so 4 m is not the background.
   No reading: dark grey (blue in the grey map, where every grey is a distance), or (option noneFar) the far end's
   colour, as if beyond 4 m (the sensor reports nothing past about 4 m, and in a dark room often nothing past 2-3 m). */
function turbo(x) {
  x = Math.max(0, Math.min(1, x));
  const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return [r, g, b].map(v => Math.round(255 * Math.max(0, Math.min(1, v))));
}
// matplotlib's inferno (CC0) at 17 even stops, linear in between
const INFERNO = [[0, 0, 4], [11, 7, 36], [33, 12, 74], [61, 9, 101], [87, 16, 110], [113, 25, 110], [138, 34, 106], [163, 44, 97], [188, 55, 84],
  [210, 70, 68], [228, 90, 49], [241, 115, 29], [249, 142, 9], [252, 172, 17], [249, 203, 53], [242, 234, 105], [252, 255, 164]];
function inferno(x) {
  const t = Math.max(0, Math.min(1, x)) * 16, i = Math.min(15, Math.floor(t)), f = t - i;
  return INFERNO[i].map((v, k) => Math.round(v + (INFERNO[i + 1][k] - v) * f));
}
// knots: [distance m, position, 1 = linear in distance up to here (else log)]
const HEAT = {
  turbo: { label: 'rainbow (log distance)', title: 'distance', knots: [[0.05, 0], [0.3, 0.15], [2.5, 0.9], [4.0, 1]], ticks: [0.1, 0.3, 0.5, 1, 2, 4],
    rgb: p => turbo(0.92 - 0.84 * p), none: [42, 47, 54], dot: [120, 120, 120] },
  grey: { label: 'grey (linear, near white)', title: 'linear 0.05-4 m', knots: [[0.05, 0], [4.0, 1, 1]], ticks: [0.05, 0.5, 1, 2, 3, 4],
    rgb: p => { const v = Math.round(255 * (1 - Math.max(0, Math.min(1, p)))); return [v, v, v]; }, none: [28, 44, 96], dot: [80, 120, 230] },
  near: { label: 'near detail (to 1 m)', title: 'near detail', knots: [[0.05, 0], [1.0, 0.8, 1], [4.0, 1]], ticks: [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1, 2, 4],
    rgb: p => inferno(1 - 0.85 * p), none: [42, 47, 54], dot: [120, 120, 120] },
};
export const HEAT_MAPS = Object.entries(HEAT).map(([id, h]) => ({ id, label: h.label }));
export const HEAT_RANGE_M = [0.05, 4.0];
const heat = (id = T.heatMap) => HEAT[id] || HEAT.turbo;
export function heatPos(m, map) {
  const K = heat(map).knots;
  if (!(m > K[0][0])) return 0;
  for (let i = 1; i < K.length; i++) {
    const [d0, p0] = K[i - 1], [d1, p1, lin] = K[i];
    if (m <= d1) return p0 + (p1 - p0) * (lin ? (m - d0) / (d1 - d0) : Math.log(m / d0) / Math.log(d1 / d0));
  }
  return 1;
}
export const heatRGB = (m, map) => heat(map).rgb(heatPos(m, map));   // [r, g, b] 0-255 for a distance in metres
const posRGB = p => heat().rgb(p);                                // 0 (near) .. 1 (far) in the chosen map
const noneRGB = () => (T.noneFar ? posRGB(1) : heat().none);
const css = (c, a = 1) => (a < 1 ? `rgba(${c[0]},${c[1]},${c[2]},${a})` : `rgb(${c[0]},${c[1]},${c[2]})`);
const inkFor = c => (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] > 128 ? 'rgba(0,0,0,.8)' : 'rgba(255,255,255,.92)');
/* The 8x8 depth as a heat map on a canvas, laid out as the camera sees it (orientation applied), in the chosen colour
   map, no reading in the map's own colour, distance in each cell; a corner tick marks a gripper zone, and corner
   brackets (like a camera's focus points) the zones the arm's stop watches whole (inside its region, see region()). */
export function drawHeat(cv) {
  const ctx = cv.getContext('2d'), side = Math.min(cv.width, cv.height), ox = (cv.width - side) / 2, oy = (cv.height - side) / 2, cw = side / 8, ch = side / 8, R = region();
  ctx.fillStyle = '#0e1013'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!T.frame) { ctx.fillStyle = '#9aa3ad'; ctx.font = '12px ui-monospace, Menlo, monospace'; ctx.fillText(T.port ? 'waiting for the sensor…' : 'not connected', 10, 20); return; }
  const stale = now() - T.lastAt > 1000, tk = Math.max(5, Math.round(cw * 0.22));
  ctx.font = `${Math.max(9, Math.floor(ch * 0.32))}px ui-monospace, Menlo, monospace`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const z = r * 8 + c, d = T.frame[z], [ix, iy] = zoneIndex(r, c), ok = d > 30 && d < 4000, col = ok ? posRGB(heatPos(d / 1000)) : noneRGB();
    const x = ox + ix * cw, y = oy + iy * ch;
    if (stale) ctx.globalAlpha = 0.45;
    ctx.fillStyle = css(col); ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
    const mark = inkFor(col);                                     // the marks in the text's colour: white vanishes on the grey map's near cells
    if (baseline && baseline.b[z] > 0) { ctx.fillStyle = mark; ctx.beginPath(); ctx.moveTo(x + 1, y + 1); ctx.lineTo(x + 1 + tk, y + 1); ctx.lineTo(x + 1, y + 1 + tk); ctx.fill(); }
    // brackets: the stop counts everything here; faint ones (narrow region only): it counts what is nearer than the floor
    if (baseline && R[z] && (baseline.watch[z] || !wide())) { const a = ctx.globalAlpha; if (!baseline.watch[z]) ctx.globalAlpha = a * 0.4; brackets(ctx, x + 3, y + 3, cw - 6, ch - 6, Math.max(4, cw * 0.2), mark); ctx.globalAlpha = a; }
    if (ok && cw > 26) { ctx.fillStyle = mark; ctx.fillText((d / 1000).toFixed(2), x + cw / 2, y + ch / 2); }
    ctx.globalAlpha = 1;
  }
  // colour bar with ticks (fixed scale, so a colour means the same distance every frame), then no reading, the tick and the brackets
  if (cv.width - (ox + side) > 56) {
    const bx = ox + side + 12, by = oy + side * 0.08, bh = side * 0.72;
    for (let i = 0; i < bh; i++) { ctx.fillStyle = css(posRGB(i / bh)); ctx.fillRect(bx, by + i, 10, 1); }
    ctx.fillStyle = '#c3c9d1'; ctx.strokeStyle = '#c3c9d1'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.fillText(heat().title, bx - 2, by - 9);
    for (const m of heat().ticks) { const y = Math.round(by + heatPos(m) * bh) + 0.5; ctx.beginPath(); ctx.moveTo(bx + 10, y); ctx.lineTo(bx + 14, y); ctx.stroke(); ctx.fillText(`${m} m`, bx + 16, y); }
    const ly = by + bh + 14;
    ctx.fillStyle = css(noneRGB()); ctx.fillRect(bx, ly - 5, 10, 10); ctx.fillStyle = '#c3c9d1'; ctx.fillText(T.noneFar ? 'none (far)' : 'none', bx + 16, ly);
    ctx.fillStyle = '#e8ecf1'; ctx.beginPath(); ctx.moveTo(bx, ly + 11); ctx.lineTo(bx + 8, ly + 11); ctx.lineTo(bx, ly + 19); ctx.fill();
    ctx.fillStyle = '#c3c9d1'; ctx.fillText('gripper', bx + 16, ly + 15);
    brackets(ctx, bx, ly + 24, 10, 10, 4); ctx.fillStyle = '#c3c9d1'; ctx.fillText('watched', bx + 16, ly + 29);
  }
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
}
function brackets(ctx, x, y, w, h, l, color = 'rgba(255,255,255,.9)') {   // four corner brackets round a box
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
  for (const [px, py, sx, sy] of [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]) { ctx.moveTo(px + sx * l, py); ctx.lineTo(px, py); ctx.lineTo(px, py + sy * l); }
  ctx.stroke(); ctx.restore();
}
// The zones on the video: a dot per zone with a reading, in the heat map's colours.
export function draw2d(ctx, k, K) {
  if (!T.frame || !K || now() - T.lastAt > 1000) return;
  const step = T.fovDeg / 8 * Math.PI / 180;
  ctx.save();
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const d = T.frame[r * 8 + c], [ix, iy] = zoneIndex(r, c);
    const u = K.cx + K.f * Math.tan((ix - 3.5) * step), v = K.cy + K.f * Math.tan((iy - 3.5) * step);
    if (u < 0 || v < 0 || u > K.W || v > K.H) continue;
    const ok = d > 30 && d < 4000;
    ctx.fillStyle = ok ? css(posRGB(heatPos(d / 1000)), 0.85) : css(T.noneFar ? posRGB(1) : heat().dot, 0.5);
    ctx.beginPath(); ctx.arc(u, v, (ok ? 5 : 3) * k, 0, 7); ctx.fill();
  }
  ctx.restore();
}
