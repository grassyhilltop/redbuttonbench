/* Fast Eyes world view, stage 3: the SO-101 arm in the 3D view.
   The arm is drawn from its URDF (TheRobotStudio SO-ARM100, so101_new_calib.urdf, Apache-2.0) with urdf-loader, placed on
   the plane by the tag (or, without a tag, at an assumed spot in front of the camera), never found by vision. Its joint
   angles come from one of three sources:
     - simulated (the default; labelled SIMULATED everywhere);
     - USB: the page opens the arm's servo bus with Web Serial and asks each STS3215 servo for its present position
       (Feetech READ, address 56). It also pings and reads registers when checking the servos, and writes one thing,
       torque off (Torque_Enable = 0), only when the user asks during calibration. It never turns torque on, never sends
       a goal position and never writes the servos' memory (offsets, limits, ids). Not while another program drives the
       arm: two programs on one half-duplex bus can garble each other's packets (the OS may let both open the port);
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
  port: null, reader: null, writer: null, rx: [], busy: false, baud: 1000000, sent: null, reads: 0, misses: 0, jobs: [],
  pcal: null, servos: null, calWork: null, calRec: false,
  ws: null, wsUrl: '', note: '', chainW: [], nearest: null,
};
const MAT = new THREE.MeshStandardMaterial({ color: 0x8796a8, roughness: 0.55, metalness: 0.15 });
// The arm's reach, drawn round its base: a cylinder 0.55 m in radius (the SO-101 reaches about 0.42 m, plus a margin)
// and 0.9 m high. It turns red while any joint of a person is inside it. Display only.
const REACH_M = 0.55, REACH_H = 0.9;
const KPN = ['nose', 'left eye', 'right eye', 'left ear', 'right ear', 'left shoulder', 'right shoulder', 'left elbow', 'right elbow', 'left wrist', 'right wrist', 'left hip', 'right hip', 'left knee', 'right knee', 'left ankle', 'right ankle'];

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
  loadCal();
  // the URDF is z-up like the page's world frame; three.js is y-up: the same turn as the page's W3()
  robot.rotation.x = -Math.PI / 2;
  robot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(robot);  // stand it on the plane: lowest point at height 0
  const lift = -box.min.y;
  A.root = new THREE.Group(); A.inner = new THREE.Group(); A.inner.position.y = lift;
  A.inner.add(robot); A.root.add(A.inner); host.scene.add(A.root);
  A.reachMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false });
  A.ringMat = new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.8 });
  const cyl = new THREE.Mesh(new THREE.CylinderGeometry(REACH_M, REACH_M, REACH_H, 48, 1, true), A.reachMat); cyl.position.y = REACH_H / 2;
  const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 64 }, (_, i) => new THREE.Vector3(REACH_M * Math.cos(i / 64 * 2 * Math.PI), 0.005, REACH_M * Math.sin(i / 64 * 2 * Math.PI)))), A.ringMat);
  A.reachGroup = new THREE.Group(); A.reachGroup.add(cyl, ring); A.root.add(A.reachGroup); A.reach = { inside: [] };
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
/* A LeRobot calibration file (per joint: id, drive_mode, homing_offset, range_min, range_max, in the servo's homed counts),
   turned into the page's own form. When the servos were checked, their Homing_Offset registers say whether LeRobot has
   already written the offset into them; otherwise it is assumed it has. */
export function setCalibration(json, name) {
  const c = typeof json === 'string' ? JSON.parse(json) : json;
  for (const j of JOINTS) if (!c[j] || !isFinite(c[j].range_min) || !isFinite(c[j].range_max)) throw new Error(`no range for ${j}`);
  const joints = {};
  JOINTS.forEach((j, k) => {
    const f = c[j], h = +f.homing_offset || 0, mid0 = (f.range_min + f.range_max) / 2;
    const sv = A.servos && A.servos[k], hs = sv && sv.found && isFinite(sv.homing) ? sv.homing : h;
    const center = Math.round(mid0 + h - hs);
    joints[j] = { id: f.id ?? IDS[k], mid: center, center, dmin: f.range_min - mid0, dmax: f.range_max - mid0, flip: !!f.drive_mode };
  });
  A.pcal = { joints, at: new Date().toISOString().slice(0, 16).replace('T', ' '), from: `LeRobot file ${name || ''}`.trim() };
  saveCal();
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
  A.port = A.reader = A.writer = null; A.rx = []; A.calRec = false;
  for (const j of A.jobs.splice(0)) j.no(new Error('disconnected'));
  (async () => { try { r && await r.cancel(); } catch (_) {} try { r && r.releaseLock(); } catch (_) {} try { w && w.releaseLock(); } catch (_) {} try { p && await p.close(); } catch (_) {} })();
  if (A.ws) { try { A.ws.close(); } catch (_) {} A.ws = null; }
}

/* ---------- USB (Feetech STS3215 protocol) ---------- */
// Packet: FF FF id len instr params... checksum, len = params + 2, checksum = ~(id + len + instr + params) & FF.
// The page sends PING (1) and READ (2), and one WRITE (3): Torque_Enable (address 40) = 0, torque off, when the user
// asks for it during calibration. Nothing else: no torque on, no goal position, no EEPROM (offsets, limits, ids).
const sleep = ms => new Promise(r => setTimeout(r, ms));
function packet(id, instr, params) {
  const len = params.length + 2, p = [0xFF, 0xFF, id, len, instr, ...params];
  p.push(~(id + len + instr + params.reduce((a, b) => a + b, 0)) & 0xFF);
  return Uint8Array.from(p);
}
export function readPacket(id, addr, n) { return packet(id, 0x02, [addr, n]); }
export function pingPacket(id) { return packet(id, 0x01, []); }
export function torqueOffPacket(id) { return packet(id, 0x03, [40, 0]); }
export function allowedPacket(p) {                     // the only packets this page will put on the bus
  const instr = p[4];
  if (instr === 0x01 || instr === 0x02) return true;
  return instr === 0x03 && p[3] === 4 && p[5] === 40 && p[6] === 0;
}
// Pull complete status packets out of a byte list; drops our own request if the adapter echoes it.
export function parsePackets(bytes, sent) {
  const out = [];
  let i = 0;
  while (i + 4 <= bytes.length) {
    if (bytes[i] !== 0xFF || bytes[i + 1] !== 0xFF) { i++; continue; }
    const id = bytes[i + 2], len = bytes[i + 3];
    if (len < 2 || len > 64) { i++; continue; }
    if (i + 4 + len > bytes.length) break;
    const body = bytes.slice(i + 2, i + 4 + len - 1), chk = bytes[i + 3 + len];
    const sum = body.reduce((a, b) => a + b, 0);
    if ((~sum & 0xFF) !== chk) { i++; continue; }
    const pkt = bytes.slice(i, i + 4 + len);
    const echo = sent && pkt.length === sent.length && pkt.every((b, k) => b === sent[k]);
    if (!echo) out.push({ id, err: bytes[i + 4], data: bytes.slice(i + 5, i + 3 + len) });
    i += 4 + len;
  }
  return { packets: out, rest: bytes.slice(i) };
}
const u16 = p => p.data[0] | (p.data[1] << 8);
const sm11 = v => (v & 0x800) ? -(v & 0x7FF) : (v & 0x7FF);   // Homing_Offset: sign and magnitude, sign bit 11
export const wrap = x => ((((x + 2048) % 4096) + 4096) % 4096) - 2048;   // signed counts, -2048..2047
async function txrx(pkt, id, nData, timeout = 25) {
  if (!allowedPacket(pkt)) throw new Error('refusing to send that packet');
  A.sent = pkt; A.rx.length = 0;
  await A.writer.write(pkt); A.reads++;
  const end = now() + timeout;
  while (now() < end) {
    await sleep(1);
    const { packets } = parsePackets(A.rx, A.sent);
    const p = packets.find(q => q.id === id && q.data.length === nData);
    if (p) return p;
  }
  A.misses++; return null;
}
function job(fn) {                                    // runs between position sweeps
  if (A.src !== 'usb' || !A.port) return Promise.reject(new Error('connect the arm over USB first'));
  return new Promise((ok, no) => A.jobs.push({ fn, ok, no }));
}
async function usbLoop() {
  const port = A.port;
  A.writer = port.writable.getWriter(); A.reader = port.readable.getReader();
  (async () => {                                      // reader: append every byte that arrives
    try { for (;;) { const { value, done } = await A.reader.read(); if (done) break; if (value) for (const b of value) A.rx.push(b); if (A.rx.length > 4096) A.rx.splice(0, A.rx.length - 4096); } }
    catch (_) { /* port closed */ }
  })();
  while (A.src === 'usb' && A.port === port) {
    if (A.jobs.length) { const j = A.jobs.shift(); try { j.ok(await j.fn()); } catch (e) { j.no(e); } continue; }
    const t0 = now(), raw = new Array(6).fill(null);
    for (let k = 0; k < 6; k++) { const p = await txrx(readPacket(IDS[k], 56, 2), IDS[k], 2); if (p) raw[k] = u16(p) & 0x0FFF; }
    if (raw.some(v => v != null)) {
      A.raw = raw;
      JOINTS.forEach((j, k) => { if (raw[k] != null) A.rad[j] = rawToRad(j, raw[k]); });
      if (A.calRec) raw.forEach((r, k) => { if (r == null) return; const d = wrap(r - A.calWork.mid[k]); if (d < A.calWork.dmin[k]) A.calWork.dmin[k] = d; if (d > A.calWork.dmax[k]) A.calWork.dmax[k] = d; });
      tickRate();
    }
    const wait = 33 - (now() - t0); if (wait > 0) await sleep(wait);
  }
}
// Present position: 0..4095 per turn. Zero is the middle of the joint's range ("new calibration", as the URDF expects):
// from the page's calibration (or a LeRobot file); without one, the servo's centre, 2048. The gripper's recorded range
// is stretched over the URDF's gripper limits.
export function rawToRad(j, raw, cal = A.pcal) {
  if (cal && cal.joints && cal.joints[j]) {
    const c = cal.joints[j];
    if (j === 'gripper' && c.dmax - c.dmin > 20) {
      const [lo, hi] = A.limits.gripper || [-0.1745, 1.7453], f = Math.min(1.1, Math.max(-0.1, (wrap(raw - c.mid) - c.dmin) / (c.dmax - c.dmin)));
      return lo + (c.flip ? 1 - f : f) * (hi - lo);
    }
    return (c.flip ? -1 : 1) * wrap(raw - c.center) * 2 * Math.PI / 4096;
  }
  const c = cal && cal[j], mid = c ? (c.range_min + c.range_max) / 2 : 2048;   // a LeRobot file given directly
  const r = (raw - mid) * 2 * Math.PI / 4096;
  return c && c.drive_mode ? -r : r;
}

/* ---------- calibration from the page ---------- */
// 1. check the servos (ping, model, torque, homing offset, voltage, temperature); 2. if the torque is on, release it
// (the arm goes limp: hold it); 3. put every joint in the middle of its range and set the middle; 4. record the range
// while moving each joint end to end; 5. tick any joint that turns the wrong way in 3D. Kept in this browser and
// downloadable in LeRobot's format. Nothing is written to the servos' memory.
const CAL_KEY = 'fasteyes.arm.calibration';
function saveCal() { try { if (A.pcal) localStorage.setItem(CAL_KEY, JSON.stringify(A.pcal)); else localStorage.removeItem(CAL_KEY); } catch (_) { /* storage blocked */ } }
function loadCal() { try { const c = JSON.parse(localStorage.getItem(CAL_KEY) || 'null'); if (c && c.joints && JOINTS.every(j => c.joints[j])) A.pcal = c; } catch (_) { /* none */ } }
export function checkServos() {
  return job(async () => {
    const out = [];
    for (let k = 0; k < 6; k++) {
      const id = IDS[k], ping = await txrx(pingPacket(id), id, 0, 30);
      if (!ping) { out.push({ joint: JOINTS[k], id, found: false }); continue; }
      const rd = async (a, n) => { const p = await txrx(readPacket(id, a, n), id, n); return p ? (n === 2 ? u16(p) : p.data[0]) : null; };
      const model = await rd(3, 2), torque = await rd(40, 1), homing = await rd(31, 2), volts = await rd(62, 1), temp = await rd(63, 1);
      out.push({ joint: JOINTS[k], id, found: true, status: ping.err, model, torque, homing: homing == null ? null : sm11(homing), volts: volts == null ? null : volts / 10, tempC: temp });
    }
    A.servos = out;
    return out;
  });
}
export function releaseTorque() { return job(async () => { const ok = []; for (const id of IDS) ok.push(!!await txrx(torqueOffPacket(id), id, 0, 30)); if (A.servos) A.servos.forEach((s, k) => { if (ok[k]) s.torque = 0; }); return ok; }); }
export function setMiddle() {
  if (!A.raw || A.raw.some(v => v == null)) throw new Error('no position from every servo yet');
  const flip = A.pcal ? JOINTS.map(j => !!A.pcal.joints[j].flip) : new Array(6).fill(false);
  A.calWork = { mid: A.raw.slice(), dmin: new Array(6).fill(0), dmax: new Array(6).fill(0), flip };
}
export function startRange() { if (!A.calWork) throw new Error('set the middle first'); A.calWork.dmin.fill(0); A.calWork.dmax.fill(0); A.calRec = true; }
export function recording() { return !!A.calRec; }
export function finishRange() {
  if (!A.calWork) throw new Error('set the middle first');
  A.calRec = false;
  const w = A.calWork, joints = {}, small = [];
  JOINTS.forEach((j, k) => {
    joints[j] = { id: IDS[k], mid: w.mid[k], dmin: w.dmin[k], dmax: w.dmax[k], center: w.mid[k] + Math.round((w.dmin[k] + w.dmax[k]) / 2), flip: w.flip[k] };
    if (w.dmax[k] - w.dmin[k] < 200) small.push(j);                     // under about 18 degrees
  });
  A.pcal = { joints, at: new Date().toISOString().slice(0, 16).replace('T', ' '), from: 'calibrated in this page' };
  saveCal();
  return { small };
}
export function setFlip(j, v) { if (A.pcal && A.pcal.joints[j]) { A.pcal.joints[j].flip = !!v; saveCal(); } else if (A.calWork) A.calWork.flip[JOINTS.indexOf(j)] = !!v; }
export function forgetCalibration() { A.pcal = null; A.calWork = null; A.calRec = false; saveCal(); }
export function calibration() { return A.pcal; }
export function servos() { return A.servos; }
// LeRobot's format, in the homed counts LeRobot uses (the middle of the range reads 2047): not yet checked with LeRobot.
export function lerobotCalibration() {
  if (!A.pcal) return null;
  const out = {};
  JOINTS.forEach((j, k) => {
    const c = A.pcal.joints[j], sv = A.servos && A.servos[k], hs = sv && sv.found && isFinite(sv.homing) ? sv.homing : 0;
    out[j] = { id: c.id, drive_mode: 0, homing_offset: hs + c.center - 2047, range_min: 2047 + c.mid - c.center + c.dmin, range_max: 2047 + c.mid - c.center + c.dmax };
  });
  return out;
}
export function calRows() {                          // for the page's table
  return JOINTS.map((j, k) => {
    const raw = A.raw ? A.raw[k] : null, c = A.pcal && A.pcal.joints[j], w = A.calWork;
    const span = A.calRec && w ? w.dmax[k] - w.dmin[k] : c ? c.dmax - c.dmin : null;
    return { joint: j, id: IDS[k], raw, deg: raw == null ? null : A.rad[j] * 180 / Math.PI, rangeDeg: span == null ? null : span * 360 / 4096, flip: c ? !!c.flip : w ? !!w.flip[k] : false };
  });
}

/* ---------- a local feed (WebSocket, JSON) ---------- */
// Accepted messages (one per update):
//   {"joints": {"shoulder_pan": 12.5, ...}, "units": "deg"}        units: deg (default), rad, raw (0-4095), m100 (LeRobot -100..100; gripper 0..100)
//   {"shoulder_pan.pos": 12.5, ..., "units": "deg"}                  LeRobot observation keys
//   {"angles": [6 numbers in joint order], "units": "rad"}
export function parseFeed(m, limits = A.limits, cal = A.pcal) {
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
  // the reach: any joint inside the cylinder round the base
  const b = baseNow().b, inside = [];
  for (const tr of A.host.tracks()) tr.j.forEach((w, i) => { if (w && Math.hypot(w[0] - b[0], w[1] - b[1]) < REACH_M && w[2] < REACH_H) inside.push(`person ${tr.id} ${KPN[i]}`); });
  if (inside.length && !A.reach.inside.length) A.reach.entries = (A.reach.entries || 0) + 1;
  A.reach.inside = inside;
  const red = inside.length > 0;
  A.reachMat.color.setHex(red ? 0xef4444 : 0xf59e0b); A.reachMat.opacity = red ? 0.1 : 0.05; A.ringMat.color.setHex(red ? 0xef4444 : 0xf59e0b);
}
export function reachAlert() { return A.ready && A.root.visible && A.reach && A.reach.inside.length > 0; }
export function rate() { return A.times.length > 1 ? (A.times.length - 1) * 1000 / (A.times[A.times.length - 1] - A.times[0]) : 0; }
const SRC_NAME = { sim: 'SIMULATED', usb: 'USB', feed: 'local feed', manual: 'manual (fixed)' };
export function hudLine(KP) {
  if (!A.ready) return `arm    ${A.err || 'loading…'}`;
  const age = A.lastAt ? (now() - A.lastAt) / 1000 : Infinity, stale = A.src !== 'sim' && age > 1;
  const near = A.nearest ? ` · nearest person ${A.nearest.d.toFixed(2)} m (${KP[A.nearest.joint]})` : '';
  const reach = A.reach && A.reach.inside.length ? ` · INSIDE THE ARM'S REACH: ${A.reach.inside[0]}` : '';
  return `arm    ${SRC_NAME[A.src]} angles${stale ? ` (none for ${isFinite(age) ? age.toFixed(0) + ' s' : 'ever'})` : `, ${rate().toFixed(0)}/s`} · placed by ${baseNow().by === 'tag' ? 'the tag' : 'ASSUMED spot'}${reach || near}`;
}
export function statusText() {
  if (!A.ready) return A.err || 'Loading…';
  const deg = JOINTS.map(j => `${j} ${(A.rad[j] * 180 / Math.PI).toFixed(0)}°`).join(', ');
  const src = A.src === 'usb' ? `USB: ${A.reads} requests, ${A.misses} without a reply${A.raw ? `; raw ${A.raw.map(v => v ?? '–').join(' ')}` : ''}; ${A.pcal ? `calibration: ${A.pcal.from}, ${A.pcal.at}` : 'not calibrated: zero taken at the servo centre (2048)'}`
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
           nearest_person: A.nearest ? { target: `person ${A.nearest.person}`, joint: KP[A.nearest.joint], distance: Math.round(A.nearest.d * 100) / 100 } : null,
           reach: { display_only: true, radius_m: REACH_M, height_m: REACH_H, inside: A.reach ? A.reach.inside : [], entries: A.reach ? A.reach.entries || 0 : 0 } };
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
