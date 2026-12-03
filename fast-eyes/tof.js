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

export async function connect(port) {
  await disconnect();
  if (!port && !('serial' in navigator)) throw new Error('this browser has no Web Serial (Chrome or Edge on a desktop has it)');
  T.port = port || await navigator.serial.requestPort();
  await T.port.open({ baudRate: 115200 });            // USB CDC: the rate is ignored by the RP2040, but must not be 1200 (that reboots it into BOOTSEL)
  T.err = ''; T.frames = 0; T.times = []; T.buf = ''; T.rows.fill(null); T.format = '';
  T.reader = T.port.readable.pipeThrough(new TextDecoderStream()).getReader();
  (async () => {
    try { for (;;) { const { value, done } = await T.reader.read(); if (done) break; if (value) feed(value); } }
    catch (e) { if (T.port) T.err = `sensor: ${e.message || e}`; }
  })();
}
export async function disconnect() {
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
    try {
      const j = JSON.parse(line), a = j.dist || j.mm || (j.tof && (j.tof.dist || j.tof.mm));
      if (Array.isArray(a) && a.length === 64) setFrame(a.map(Number), 'JSON');
    } catch (_) { T.bad++; }
  }
}
function setFrame(mm, format) {
  T.frame = Float32Array.from(mm); T.format = format; T.frames++;
  const t = now(); T.lastAt = t; T.times.push(t); while (T.times.length && t - T.times[0] > 2000) T.times.shift();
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
    out.push({ u, v, z: d / 1000 / Math.hypot(tx, ty, 1), zone: r * 8 + c });
  }
  return out;
}
export function status() {
  if (!T.port) return T.err || 'not connected';
  const valid = T.frame ? Array.from(T.frame).filter(d => d > 30 && d < 3500).length : 0;
  return T.frame ? `${T.format}, ${rate().toFixed(1)} frames per s, ${valid} of 64 zones with a reading${T.bad ? `, ${T.bad} bad lines` : ''}` : 'connected, waiting for the first frame (the stock firmware prints y0: to y7: lines)';
}
export function frame() { return T.frame; }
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
