/* Fast Eyes world view, stage 3: the SO-101 arm in the 3D view.
   The arm is drawn from its URDF (TheRobotStudio SO-ARM100, so101_new_calib.urdf, Apache-2.0) with urdf-loader, placed on
   the plane by the tag (or, without a tag, at an assumed spot in front of the camera), never found by vision. Its joint
   angles come from one of three sources:
     - simulated (the default; labelled SIMULATED everywhere);
     - USB, read only: the page opens the arm's servo bus with Web Serial and asks each STS3215 servo for its present
       position (Feetech READ instruction, address 56). Only READ packets are ever written: there is no code path here
       that writes a register, enables torque or moves a joint. Not while another program drives the arm: two programs
       on one half-duplex bus can garble each other's packets (the OS may let both open the port);
     - a local feed: JSON over a WebSocket from any program that already has the arm open (LeRobot, the stop-zone loop).
   A visualisation only: the safety guard does not read it. */
import * as THREE from 'three';
import URDFLoader from 'urdf-loader';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';

export const ARM_FILES = { urdf: 'arm/so101/so101_new_calib.urdf', meshes: 13, bytes: 16129292,
  source: 'TheRobotStudio/SO-ARM100 @141aea7, Simulation/SO101 (Apache-2.0)' };
export const JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
const IDS = [1, 2, 3, 4, 5, 6];                      // LeRobot's SO-101 follower: servo ids in joint order
const CHAIN = ['base_link', 'shoulder_link', 'upper_arm_link', 'lower_arm_link', 'wrist_link', 'gripper_link', 'gripper_frame_link'];
const now = () => performance.now();
const median = a => { if (!a.length) return NaN; const s = Float64Array.from(a).sort(); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const r3 = v => v && v.map(x => Math.round(x * 1000) / 1000);

const A = {
  host: null, root: null, robot: null, ready: false, err: '',
  src: 'sim', base: null, limits: {}, rad: {}, raw: null, lastAt: 0, times: [], cal: null, calName: '',
  port: null, reader: null, writer: null, rx: [], busy: false, baud: 1000000, sent: null, reads: 0, misses: 0,
  ws: null, wsUrl: '', note: '', chainW: [], nearest: null,
};
const MAT = new THREE.MeshStandardMaterial({ color: 0x8796a8, roughness: 0.55, metalness: 0.15 });

/* ---------- loading ---------- */
export async function init(host, onStatus = () => {}) {
  A.host = host;
  const geoms = new Map();                           // one fetch and parse per mesh file (the servo mesh is used 10 times)
  const mgr = new THREE.LoadingManager();
  let loaded = 0;
  const loader = new URDFLoader(mgr);
  loader.parseCollision = false;
  loader.loadMeshCb = (path, manager, done) => {
    let p = geoms.get(path);
    if (!p) {
      p = new Promise((res, rej) => new STLLoader(manager).load(path, g => { g.computeVertexNormals(); loaded++; onStatus(`Arm: ${loaded} of ${ARM_FILES.meshes} meshes…`); res(g); }, undefined, rej));
      geoms.set(path, p);
    }
    p.then(g => done(new THREE.Mesh(g, MAT)), e => done(null, e));
  };
  onStatus(`Arm: loading the SO-101 description (${(ARM_FILES.bytes / 1e6).toFixed(1)} MB of meshes)…`);
  const robot = await new Promise((res, rej) => {
    let robot = null;
    mgr.onLoad = () => robot && res(robot);
    mgr.onError = url => rej(new Error(`could not load ${String(url).split('/').slice(-2).join('/')}`));
    loader.load(ARM_FILES.urdf, r => { robot = r; if (!geoms.size) res(r); });
  });
  robot.traverse(o => { if (o.isMesh) { o.material = MAT; o.castShadow = false; } });
  for (const j of JOINTS) { const jt = robot.joints[j]; A.limits[j] = [jt.limit.lower, jt.limit.upper]; A.rad[j] = 0; }
  // the URDF is z-up like the page's world frame; three.js is y-up: the same turn as the page's W3()
  robot.rotation.x = -Math.PI / 2;
  robot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(robot);  // stand it on the plane: lowest point at height 0
  const lift = -box.min.y;
  A.root = new THREE.Group(); A.inner = new THREE.Group(); A.inner.position.y = lift;
  A.inner.add(robot); A.root.add(A.inner); host.scene.add(A.root);
  A.robot = robot; A.ready = true; A.size = box.getSize(new THREE.Vector3());
  setSource('sim');
  return { meshes: geoms.size, heightM: +(A.size.y).toFixed(3) };
}

/* ---------- options ---------- */
// Base on the plane: x, y in metres from the tag centre (x along the tag's top edge, y towards its top); yaw in degrees,
// the way the arm faces, counter-clockwise from x (default -90: from 25 cm beyond the tag's top edge, facing the tag).
// Without a tag the origin is the point on the plane below the camera (y straight ahead).
export function setBase(b) { A.base = b; place(); }
function baseNow() {
  const c = A.host.calib();
  if (A.base) return { b: A.base, by: c && c.mode === 'tag' ? 'tag' : 'assumed' };
  return c && c.mode === 'tag' ? { b: [0, 0.25, -90], by: 'tag' } : { b: [0, 0.8, -90], by: 'assumed' };
}
function place() {
  if (!A.ready) return;
  const { b } = baseNow();
  A.root.position.copy(A.host.W3([b[0], b[1], 0]));
  A.root.rotation.set(0, b[2] * Math.PI / 180, 0);
  A.root.visible = !!A.host.calib();
  A.host.markDirty();
}
export function setCalibration(json, name) {          // a LeRobot calibration file: per joint range_min, range_max, drive_mode
  const c = typeof json === 'string' ? JSON.parse(json) : json;
  for (const j of JOINTS) if (!c[j] || !isFinite(c[j].range_min) || !isFinite(c[j].range_max)) throw new Error(`no range for ${j}`);
  A.cal = c; A.calName = name || 'calibration';
}

export async function setSource(src, arg) {
  stopSource();
  A.src = src; A.note = ''; A.times = []; A.lastAt = 0; A.raw = null;
  if (src === 'usb') {
    if (!('serial' in navigator)) { A.src = 'sim'; throw new Error('this browser has no Web Serial (Chrome or Edge on a desktop has it)'); }
    A.port = arg || await navigator.serial.requestPort();       // the browser's port chooser (needs the click)
    await A.port.open({ baudRate: A.baud });
    usbLoop().catch(e => { A.err = `USB: ${e.message || e}`; A.src = 'sim'; stopSource(); });
  } else if (src === 'feed') {
    A.wsUrl = arg || 'ws://127.0.0.1:8765';
    openFeed();
  }
}
function stopSource() {
  const p = A.port, r = A.reader, w = A.writer;
  A.port = A.reader = A.writer = null; A.rx = [];
  (async () => { try { r && await r.cancel(); } catch (_) {} try { r && r.releaseLock(); } catch (_) {} try { w && w.releaseLock(); } catch (_) {} try { p && await p.close(); } catch (_) {} })();
  if (A.ws) { try { A.ws.close(); } catch (_) {} A.ws = null; }
}

/* ---------- USB, read only (Feetech STS3215 protocol) ---------- */
// Instruction packet: FF FF id len instr params... checksum, len = params + 2, checksum = ~(id + len + instr + params) & FF.
// READ is instruction 0x02 with params [address, byte count]; the reply is FF FF id len error data... checksum.
export function readPacket(id, addr, n) {
  const p = [0xFF, 0xFF, id, 4, 0x02, addr, n];
  p.push(~(id + 4 + 0x02 + addr + n) & 0xFF);
  return Uint8Array.from(p);
}
// Pull complete status packets out of a byte list; drops our own request if the adapter echoes it.
export function parsePackets(bytes, sent) {
  const out = [];
  let i = 0;
  while (i + 4 <= bytes.length) {
    if (bytes[i] !== 0xFF || bytes[i + 1] !== 0xFF) { i++; continue; }
    if (i + 4 > bytes.length) break;
    const id = bytes[i + 2], len = bytes[i + 3];
    if (len < 2 || len > 64) { i++; continue; }
    if (i + 4 + len > bytes.length) break;
    const body = bytes.slice(i + 2, i + 4 + len - 1), chk = bytes[i + 3 + len];
    const sum = body.reduce((s, b) => s + b, 0);
    if ((~sum & 0xFF) !== chk) { i++; continue; }
    const pkt = bytes.slice(i, i + 4 + len);
    const echo = sent && pkt.length === sent.length && pkt.every((b, k) => b === sent[k]);
    if (!echo) out.push({ id, err: bytes[i + 4], data: bytes.slice(i + 5, i + 3 + len) });
    i += 4 + len;
  }
  return { packets: out, rest: bytes.slice(i) };
}
async function usbLoop() {
  const port = A.port;
  A.writer = port.writable.getWriter(); A.reader = port.readable.getReader();
  (async () => {                                      // reader: append every byte that arrives
    try { for (;;) { const { value, done } = await A.reader.read(); if (done) break; if (value) for (const b of value) A.rx.push(b); if (A.rx.length > 4096) A.rx.splice(0, A.rx.length - 4096); } }
    catch (_) { /* port closed */ }
  })();
  const raw = new Array(6).fill(null);
  while (A.src === 'usb' && A.port === port) {
    const t0 = now();
    for (let k = 0; k < 6; k++) {
      const pkt = readPacket(IDS[k], 56, 2);
      if (pkt[4] !== 0x02) throw new Error('refusing to send anything but READ');   // read-only guard
      A.sent = pkt; A.rx.length = 0;
      await A.writer.write(pkt);
      const end = now() + 25;
      let got = null;
      while (now() < end && !got) {
        await new Promise(r => setTimeout(r, 1));
        const { packets } = parsePackets(A.rx, A.sent);
        got = packets.find(p => p.id === IDS[k] && p.data.length === 2);
      }
      A.reads++;
      if (got) raw[k] = (got.data[0] | (got.data[1] << 8)) & 0x0FFF; else A.misses++;
    }
    if (raw.some(v => v != null)) {
      A.raw = raw.slice();
      JOINTS.forEach((j, k) => { if (raw[k] != null) A.rad[j] = rawToRad(j, raw[k]); });
      tickRate();
    }
    const wait = 33 - (now() - t0); if (wait > 0) await new Promise(r => setTimeout(r, wait));
  }
}
// Present position 0..4095 per turn. "New calibration": zero is the middle of the joint's range (LeRobot's range_min and
// range_max when a calibration file is loaded, else the servo's centre, 2048); drive_mode 1 turns the other way.
export function rawToRad(j, raw, cal = A.cal) {
  const c = cal && cal[j], mid = c ? (c.range_min + c.range_max) / 2 : 2048;
  const r = (raw - mid) * 2 * Math.PI / 4096;
  return c && c.drive_mode ? -r : r;
}

/* ---------- a local feed (WebSocket, JSON) ---------- */
// Accepted messages (one per update):
//   {"joints": {"shoulder_pan": 12.5, ...}, "units": "deg"}        units: deg (default), rad, raw (0-4095), m100 (LeRobot -100..100; gripper 0..100)
//   {"shoulder_pan.pos": 12.5, ..., "units": "deg"}                  LeRobot observation keys
//   {"angles": [6 numbers in joint order], "units": "rad"}
export function parseFeed(m, limits = A.limits, cal = A.cal) {
  const units = m.units || 'deg', out = {};
  let vals = {};
  if (Array.isArray(m.angles)) JOINTS.forEach((j, k) => { vals[j] = m.angles[k]; });
  else if (m.joints) vals = m.joints;
  else for (const j of JOINTS) if (m[`${j}.pos`] != null) vals[j] = m[`${j}.pos`];
  for (const j of JOINTS) {
    const v = +vals[j]; if (!isFinite(v)) continue;
    const [lo, hi] = limits[j] || [-Math.PI, Math.PI];
    out[j] = units === 'rad' ? v : units === 'raw' ? rawToRad(j, v, cal)
      : units === 'm100' ? (j === 'gripper' ? lo + v / 100 * (hi - lo) : lo + (v + 100) / 200 * (hi - lo)) : v * Math.PI / 180;
  }
  return out;
}
function openFeed() {
  let ws;
  try { ws = new WebSocket(A.wsUrl); } catch (e) { A.err = `Feed: ${e.message || e}`; return; }
  A.ws = ws; A.note = `connecting to ${A.wsUrl}…`;
  ws.onopen = () => { A.note = `connected to ${A.wsUrl}`; A.err = ''; };
  ws.onerror = () => { A.err = `Feed: no connection at ${A.wsUrl}`; };
  ws.onclose = () => { if (A.ws === ws && A.src === 'feed') { A.note = `closed; retrying ${A.wsUrl} in 2 s`; setTimeout(() => { if (A.ws === ws && A.src === 'feed') openFeed(); }, 2000); } };
  ws.onmessage = e => {
    try { const a = parseFeed(JSON.parse(e.data)); if (Object.keys(a).length) { Object.assign(A.rad, a); tickRate(); A.err = ''; } }
    catch (err) { A.err = `Feed: a message was not understood (${err.message || err})`; }
  };
}

/* ---------- simulated ---------- */
// A slow reach around a raised pose (degrees: centre, swing). Mapped on the page: with the shoulder past about +10° and
// the elbow straight the gripper would go through the table, so the swings stay on the raised side.
const SIM = { shoulder_pan: [0, 40], shoulder_lift: [-20, 25], elbow_flex: [-45, 30], wrist_flex: [0, 30], wrist_roll: [0, 60], gripper: [20, 18] };
function simulate(tS) {
  JOINTS.forEach((j, k) => { const [c, a] = SIM[j]; A.rad[j] = (c + a * Math.sin(2 * Math.PI * tS / (6 + 1.7 * k) + k * 0.9)) * Math.PI / 180; });
}
function tickRate() { const t = now(); A.lastAt = t; A.times.push(t); while (A.times.length && t - A.times[0] > 2000) A.times.shift(); }

/* ---------- per render frame ---------- */
export function tick(tS) {
  if (!A.ready) return;
  if (A.src === 'sim') { simulate(tS); tickRate(); }
  for (const j of JOINTS) { const [lo, hi] = A.limits[j]; A.robot.setJointValue(j, Math.min(hi, Math.max(lo, A.rad[j]))); }
  place();
  A.root.updateMatrixWorld(true);
  const v = new THREE.Vector3();
  A.chainW = CHAIN.map(n => { const o = A.robot.links[n] || A.robot.frames?.[n]; if (!o) return null; o.getWorldPosition(v); return [v.x, -v.z, v.y]; }).filter(Boolean);
  // nearest person: any joint (and the estimated hands) to the arm's chain of joints
  let best = null;
  for (const tr of A.host.tracks()) tr.j.forEach((w, i) => {
    if (!w) return;
    for (const c of A.chainW) { const d = Math.hypot(w[0] - c[0], w[1] - c[1], w[2] - c[2]); if (!best || d < best.d) best = { d, person: tr.id, joint: i }; }
  });
  A.nearest = best;
}
export function rate() { return A.times.length > 1 ? (A.times.length - 1) * 1000 / (A.times[A.times.length - 1] - A.times[0]) : 0; }
const SRC_NAME = { sim: 'SIMULATED', usb: 'USB (read only)', feed: 'local feed', manual: 'manual (fixed)' };
export function hudLine(KP) {
  if (!A.ready) return `arm    ${A.err || 'loading…'}`;
  const age = A.lastAt ? (now() - A.lastAt) / 1000 : Infinity, stale = A.src !== 'sim' && age > 1;
  const near = A.nearest ? ` · nearest person ${A.nearest.d.toFixed(2)} m (${KP[A.nearest.joint]})` : '';
  return `arm    ${SRC_NAME[A.src]} angles${stale ? ` (none for ${isFinite(age) ? age.toFixed(0) + ' s' : 'ever'})` : `, ${rate().toFixed(0)}/s`} · placed by ${baseNow().by === 'tag' ? 'the tag' : 'ASSUMED spot'}${near}`;
}
export function statusText() {
  if (!A.ready) return A.err || 'Loading…';
  const deg = JOINTS.map(j => `${j} ${(A.rad[j] * 180 / Math.PI).toFixed(0)}°`).join(', ');
  const src = A.src === 'usb' ? `USB, read only: ${A.reads} reads, ${A.misses} without a reply${A.raw ? `; raw ${A.raw.join(' ')}` : ''}; ${A.cal ? `ranges from ${A.calName}` : 'no calibration file: zero taken at the servo centre (2048)'}`
    : A.src === 'feed' ? `local feed ${A.note}` : 'SIMULATED (no arm connected)';
  const { b, by } = baseNow();
  return `${src}. ${deg}. Base ${b[0].toFixed(2)}, ${b[1].toFixed(2)} m, yaw ${b[2].toFixed(0)}° ${by === 'tag' ? 'from the tag centre' : 'from the point below the camera (ASSUMED: no tag)'}.${A.err ? ' ' + A.err : ''}`;
}
export function graph(KP) {
  if (!A.ready) return null;
  const { b, by } = baseNow(), g = A.chainW[A.chainW.length - 1];
  return { model: 'SO-101 (so101_new_calib.urdf, TheRobotStudio SO-ARM100)', placed_by: (by === 'tag' ? 'tag' : 'assumed spot (no tag)') + (A.base ? ', typed offset' : ', default offset'),
           base: { x: b[0], y: b[1], yaw_deg: b[2] }, angles_source: SRC_NAME[A.src], angles_per_s: Math.round(rate() * 10) / 10,
           angles_deg: Object.fromEntries(JOINTS.map(j => [j, Math.round(A.rad[j] * 1800 / Math.PI) / 10])), raw: A.raw,
           gripper_position: r3(g), joints_position: A.chainW.map(r3),
           nearest_person: A.nearest ? { target: `person ${A.nearest.person}`, joint: KP[A.nearest.joint], distance: Math.round(A.nearest.d * 100) / 100 } : null };
}
/* Where the 3D view puts the arm, drawn on the video (dashed): with the real arm in view this shows whether the placement holds. */
export function draw2d(ctx, k, project) {
  if (!A.ready || !A.root.visible || A.chainW.length < 2) return;
  const pts = A.chainW.map(project);
  ctx.save(); ctx.setLineDash([6 * k, 4 * k]); ctx.lineWidth = 3 * k; ctx.strokeStyle = 'rgba(245,158,11,.95)';
  ctx.beginPath(); let started = false;
  for (const p of pts) { if (!p) { started = false; continue; } if (!started) { ctx.moveTo(p[0], p[1]); started = true; } else ctx.lineTo(p[0], p[1]); }
  ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = 'rgba(245,158,11,.95)';
  for (const p of pts) if (p) { ctx.beginPath(); ctx.arc(p[0], p[1], 3.5 * k, 0, 7); ctx.fill(); }
  const last = pts.filter(Boolean).pop();
  if (last) {
    ctx.font = `600 ${12 * k}px ui-monospace, Menlo, monospace`;
    const s = `arm (${A.src === 'sim' ? 'simulated' : SRC_NAME[A.src]})`, w = ctx.measureText(s).width + 8 * k;
    ctx.fillStyle = 'rgba(0,0,0,.6)'; ctx.fillRect(last[0] + 6 * k, last[1] - 18 * k, w, 18 * k);
    ctx.fillStyle = '#fbbf24'; ctx.fillText(s, last[0] + 10 * k, last[1] - 5 * k);
  }
  ctx.restore();
}
/* Fixed angles in degrees (for tests and a future slider panel): source 'manual'. */
export function setManual(deg) { stopSource(); A.src = 'manual'; for (const j of JOINTS) if (deg[j] != null) A.rad[j] = deg[j] * Math.PI / 180; tickRate(); }
export function baseWorld() { return A.ready ? baseNow().b : null; }
export function setVisible(v) { if (A.root) A.root.visible = v; }
export function stop() { stopSource(); }
export function stats() { return { ready: A.ready, src: A.src, rate: rate(), reads: A.reads, misses: A.misses, raw: A.raw, err: A.err, nearest: A.nearest && A.nearest.d, chain: A.chainW.length, base: baseNow() }; }
