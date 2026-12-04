/* Fast Eyes world view: an 8x8 time-of-flight depth sensor next to the webcam (DFRobot SEN0628: RP2040 + ST VL53L7CX).
   Read with Web Serial. The stock firmware prints text lines "y0:216,220,...," to "y7:..." (8 distances in mm per row,
   4000 = no reading); the airqual firmware (github.com/grassyhilltop/airqual) prints JSON lines, and any JSON line with
   a 64-number "dist" or "mm" array is taken too. Each zone looks 7.5 degrees wide (60 x 60 degrees over 8 x 8); taped next to the camera
   and facing the same way, a zone's distance lands on a known patch of the image, and the page fits the depth model's
   scale and offset to those 64 measured distances (the same fit a tag gives), so no tag is needed for metric depth.
   Orientation: "upright" = the sensor face looking where the camera looks, USB port at the bottom (DFRobot's
   convention, as checked by hand in airqual: zone column 0 on the image's left, row 0 at the top). */

const T = {
  port: null, reader: null, buf: '', rows: new Array(8).fill(null), frame: null, frames: 0, times: [], lastAt: 0,
  fovDeg: 60, orient: 'upright', mirror: false, err: '', note: '', format: '', bad: 0,
};
const now = () => performance.now();

export function setOptions(o) { Object.assign(T, o); }
export function connected() { return !!T.port; }
export function where() { return T.where || 'wrist'; }   // 'wrist' (beside the arm's camera) or 'webcam'

export async function connect(port) {
  await disconnect();
  if (!port && !('serial' in navigator)) throw new Error('this browser has no Web Serial (Chrome or Edge on a desktop has it)');
  T.port = port || await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x2E8A }] });   // RP2040 boards (the SEN0628)
  await T.port.open({ baudRate: 115200 });            // USB CDC: the rate is ignored by the RP2040, but must not be 1200 (that reboots it into BOOTSEL)
  // the RP2040 firmware (stock and airqual) only sends while DTR is high: raise it, and ask the airqual firmware to talk
  try { await T.port.setSignals({ dataTerminalReady: true, requestToSend: true }); } catch (e) { T.note = `could not raise DTR (${e.message || e}); unplug and replug the sensor if nothing arrives`; }
  try { const w = T.port.writable.getWriter(); await w.write(new TextEncoder().encode('?\n')); w.releaseLock(); } catch (_) { /* stock firmware ignores input */ }
  try { localStorage.setItem('fasteyes.tof.auto', '1'); } catch (_) { /* storage blocked */ }
  T.err = ''; T.frames = 0; T.times = []; T.buf = ''; T.rows.fill(null); T.format = '';
  T.reader = T.port.readable.pipeThrough(new TextDecoderStream()).getReader();
  (async () => {
    try { for (;;) { const { value, done } = await T.reader.read(); if (done) break; if (value) feed(value); } }
    catch (e) { if (T.port) T.err = `sensor: ${e.message || e}`; }
  })();
}
/* Reopen a sensor this site was already allowed to use (no chooser): on load, and when it is plugged back in. */
export async function autoConnect() {
  if (!('serial' in navigator)) return false;
  let auto = false; try { auto = localStorage.getItem('fasteyes.tof.auto') === '1'; } catch (_) { /* storage blocked */ }
  if (!auto || T.port) return false;
  const ports = (await navigator.serial.getPorts()).filter(p => (p.getInfo().usbVendorId || 0) === 0x2E8A);
  for (const p of ports) { try { await connect(p); return true; } catch (e) { T.err = `sensor: ${e.message || e}`; } }
  return false;
}
if ('serial' in navigator) navigator.serial.addEventListener('connect', e => { if ((e.target.getInfo().usbVendorId || 0) === 0x2E8A && !T.port) autoConnect(); });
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
  if (T.buf.length > 8192) T.buf = T.buf.slice(-4096);
}
export function parseLine(line) {
  const m = /^y([0-7])\s*:\s*(.*)$/.exec(line);
  if (m) {
    const r = +m[1], v = m[2].split(',').map(s => s.trim()).filter(s => s.length).map(Number);
    if (v.length !== 8 || v.some(x => !isFinite(x))) { T.bad++; return; }
    if (r === 0) T.rows.fill(null);
    T.rows[r] = v;
    if (r === 7 && T.rows.every(Boolean)) setFrame(T.rows.flat(), 'stock firmware');
    return;
  }
  if (line[0] === '{') {
    let j; try { j = JSON.parse(line); } catch (_) { T.bad++; return; }
    if (j.t === 'tof' && Array.isArray(j.dist)) {
      // the airqual firmware: raw ULD values, dist / 4 = mm, per-target arrays indexed zone * tgt + k (k = 0 nearest);
      // a zone counts if it has a target (nt) whose status is valid (5, 9) or weak-but-usable (6, 10, 12, 13)
      const res = j.res || 64, tgt = j.tgt || Math.round(j.dist.length / res), mm = new Float32Array(res), refl = new Float32Array(res);
      for (let z = 0; z < res; z++) {
        const i = z * tgt, st = j.st ? j.st[i] : 5, n = j.nt ? j.nt[z] : 1;
        mm[z] = n >= 1 && [5, 9, 6, 10, 12].includes(st) ? j.dist[i] / 4 : 0;   // ST: 5, 9 valid; 6 first range; 10 valid; 12 an edge; 13 (inconsistent) dropped
        refl[z] = j.refl ? j.refl[i] / 2 : NaN;
      }
      if (res === 64) { setFrame(mm, 'airqual firmware'); T.refl = refl; T.temp = j.temp; }
      return;
    }
    if (j.t === 'hello') { T.fw = `${j.fw} ${j.ver} on ${j.board || '?'} (${j.sensor || '?'})`; return; }
    const a = j.dist || j.mm || (j.tof && (j.tof.dist || j.tof.mm));
    if (Array.isArray(a) && a.length === 64) setFrame(a.map(Number), 'JSON');
  }
}
function setFrame(mm, format) {
  T.prev = T.frame; T.frame = Float32Array.from(mm); T.format = format; T.frames++;
  const t = now(); T.lastAt = t; T.times.push(t); while (T.times.length && t - T.times[0] > 2000) T.times.shift();
}
/* The arm's close-range stop, in the sensor's own frame (it needs no arm pose, no camera and no 3D view): the nearest
   reading in metres. Zones that saw the gripper itself (under 14 cm: the jaw tips are about 13 cm from the lens) when
   the baseline was taken count only when something is nearer than the gripper was. Eight or more zones that read under
   15 cm and then lose their reading (a palm over the sensor) count as touching (0). `seen` is how many of the other
   zones have a reading: a sensor that sees almost nothing (covered from the start, or the film still on) is not
   "clear". Not live when unplugged or silent for 0.4 s. */
const JAW_MM = 140;
let baseline = null;
export function setBaseline() { baseline = T.frame ? Float32Array.from(T.frame) : null; return baseline ? baseline.filter(d => d > 0 && d < JAW_MM).length : 0; }
export function guard() {
  if (!T.port) return { live: false, why: 'not connected' };
  const age = now() - T.lastAt;
  if (!T.frame || age > 400) return { live: false, why: T.frame ? `no reading for ${(age / 1000).toFixed(1)} s` : 'no reading yet' };
  let near = Infinity, lost = 0, seen = 0, masked = 0;
  for (let k = 0; k < T.frame.length; k++) {
    const d = T.frame[k] > 0 && T.frame[k] < 3500 ? T.frame[k] : 0, b = baseline ? baseline[k] : 0;
    if (b > 0 && b < JAW_MM) { masked++; if (d > 0 && d < b - 10) near = Math.min(near, d); continue; }
    if (d > 0) { near = Math.min(near, d); seen++; }
    else if (T.prev && T.prev[k] > 0 && T.prev[k] < 150) lost++;
  }
  if (lost >= 8) near = 0;
  return { live: true, near: isFinite(near) ? near / 1000 : null, age, seen, masked };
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
  const valid = T.frame ? Array.from(T.frame).filter(d => d > 30 && d < 3500).length : 0;
  const near = T.frame ? Math.min(...Array.from(T.frame).filter(d => d > 30 && d < 3500)) : NaN;
  return T.frame ? `${T.format}${T.fw ? ` (${T.fw})` : ''}, ${rate().toFixed(1)} frames per s, ${valid} of 64 zones with a reading${isFinite(near) ? `, nearest ${(near / 1000).toFixed(2)} m` : ''}${T.bad ? `, ${T.bad} bad lines` : ''}`
    : `connected, waiting for the first frame${T.note ? ` (${T.note})` : ''}`;
}
export function frame() { return T.frame; }
// Turbo (Google, 2019), polynomial approximation; 0 = near (dark red end reversed so near is warm), used with a fixed range
function turbo(x) {
  x = Math.max(0, Math.min(1, x));
  const r = 0.13572138 + x * (4.61539260 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.10667330 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  return `rgb(${Math.round(255 * Math.max(0, Math.min(1, r)))},${Math.round(255 * Math.max(0, Math.min(1, g)))},${Math.round(255 * Math.max(0, Math.min(1, b)))})`;
}
export const HEAT_RANGE_M = [0.02, 1.2];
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
export function nearest() { if (!T.frame || now() - T.lastAt > 600) return NaN; const v = Array.from(T.frame).filter(d => d > 30 && d < 3500); return v.length ? Math.min(...v) / 1000 : NaN; }
/* The 8x8 depth as a heat map on a canvas, laid out as the camera sees it (orientation applied): near warm, far cool,
   no reading grey, distance in each cell. */
export function drawHeat(cv) {
  const ctx = cv.getContext('2d'), side = Math.min(cv.width, cv.height), ox = (cv.width - side) / 2, oy = (cv.height - side) / 2, cw = side / 8, ch = side / 8;
  ctx.fillStyle = '#0e1013'; ctx.fillRect(0, 0, cv.width, cv.height);
  if (!T.frame) { ctx.fillStyle = '#9aa3ad'; ctx.font = '12px ui-monospace, Menlo, monospace'; ctx.fillText(T.port ? 'waiting for the sensor…' : 'not connected', 10, 20); return; }
  const stale = now() - T.lastAt > 1000;
  ctx.font = `${Math.max(9, Math.floor(ch * 0.32))}px ui-monospace, Menlo, monospace`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const d = T.frame[r * 8 + c], [ix, iy] = zoneIndex(r, c), ok = d > 30 && d < 3500;
    ctx.fillStyle = ok ? turbo(1 - (d / 1000 - HEAT_RANGE_M[0]) / (HEAT_RANGE_M[1] - HEAT_RANGE_M[0])) : '#2a2f36';   // near red, far blue
    if (stale) ctx.globalAlpha = 0.45;
    ctx.fillRect(ox + ix * cw + 1, oy + iy * ch + 1, cw - 2, ch - 2);
    if (ok && cw > 26) { ctx.fillStyle = 'rgba(0,0,0,.75)'; ctx.fillText((d / 1000).toFixed(2), ox + ix * cw + cw / 2, oy + iy * ch + ch / 2); }
    ctx.globalAlpha = 1;
  }
  // colour bar: distance, m (fixed range, so a colour means the same distance every frame)
  if (cv.width - (ox + side) > 46) {
    const bx = ox + side + 12, bh = side * 0.8, by = oy + side * 0.1;
    for (let i = 0; i < bh; i++) { ctx.fillStyle = turbo(1 - i / bh); ctx.fillRect(bx, by + i, 10, 1); }
    ctx.fillStyle = '#c3c9d1'; ctx.textAlign = 'left'; ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.fillText(`${HEAT_RANGE_M[0].toFixed(2)} m`, bx + 14, by + 8); ctx.fillText(`${HEAT_RANGE_M[1].toFixed(1)} m`, bx + 14, by + bh); ctx.fillText('distance', bx - 2, by - 6);
  }
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
}
// The zones on the video: a dot per zone with a reading, coloured from near (warm) to far (cool).
export function draw2d(ctx, k, K) {
  if (!T.frame || !K || now() - T.lastAt > 1000) return;
  const step = T.fovDeg / 8 * Math.PI / 180;
  ctx.save();
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const d = T.frame[r * 8 + c], [ix, iy] = zoneIndex(r, c);
    const u = K.cx + K.f * Math.tan((ix - 3.5) * step), v = K.cy + K.f * Math.tan((iy - 3.5) * step);
    if (u < 0 || v < 0 || u > K.W || v > K.H) continue;
    const ok = d > 30 && d < 3500, h = ok ? Math.max(0, Math.min(240, d / 3500 * 240)) : 0;
    ctx.fillStyle = ok ? `hsla(${h},85%,55%,.85)` : 'rgba(120,120,120,.5)';
    ctx.beginPath(); ctx.arc(u, v, (ok ? 5 : 3) * k, 0, 7); ctx.fill();
  }
  ctx.restore();
}
