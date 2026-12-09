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

export const ARM_FILES = { urdf: 'arm/so101/so101_new_calib_camera.urdf', meshes: 15, bytes: 16432110,   // the arm with its wrist camera and mount
  source: 'TheRobotStudio/SO-ARM100 @141aea7, Simulation/SO101 (Apache-2.0)' };
export const JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
const IDS = [1, 2, 3, 4, 5, 6];                      // LeRobot's SO-101 follower: servo ids in joint order
const CHAIN = ['base_link', 'shoulder_link', 'upper_arm_link', 'lower_arm_link', 'wrist_link', 'gripper_link', 'gripper_frame_link'];
const now = () => performance.now();
const median = a => { if (!a.length) return NaN; const s = Float64Array.from(a).sort(); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const r3 = v => v && v.map(x => Math.round(x * 1000) / 1000);

const A = {
  host: null, root: null, robot: null, ready: false, err: '',
  src: 'sim', base: null, limits: {}, rad: {}, raw: null, lastAt: 0, times: [], cal: null, calName: '', wristHfov: 90,
  port: null, reader: null, writer: null, rx: [], busy: false, baud: 1000000, sent: null, reads: 0, misses: 0, jobs: [],
  pcal: null, servos: null, calWork: null, calRec: false, servoErr: [0, 0, 0, 0, 0, 0], caps: [], capK: 0,
  motion: { allowed: false, armed: false, arming: false, target: null, maxDegPerS: 15, reason: '', mode: null, armedAt: 0, lastT: 0, script: null, log: [] },
  ws: null, wsUrl: '', note: '', chainW: [], nearest: null,
};
const MAT = new THREE.MeshStandardMaterial({ color: 0xf1ede4, roughness: 0.6, metalness: 0.0 });     // the printed parts: white PLA
const SERVO = new THREE.MeshStandardMaterial({ color: 0x1b1c1f, roughness: 0.45, metalness: 0.1 });  // STS3215 servos: black
// The person keep-out, drawn round the arm's base: a cylinder 0.9 m high, 0.20 m in radius by default (tight round the
// arm's footprint, so someone working beside it does not stop it; the SO-101 itself reaches about 0.42 m, so a hand
// can be hit outside the cylinder), set by setReach. It turns red while any joint of a person is inside it.
let REACH_M = 0.20; const REACH_H = 0.9;
export function setReach(r) { if (!(r > 0)) return REACH_M; REACH_M = Math.max(0.1, Math.min(0.8, r)); if (A.reachGroup) { A.reachGroup.scale.set(REACH_M, 1, REACH_M); A.host.markDirty(); } return REACH_M; }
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
    const dark = /sts3215|wrist_camera_so101/i.test(path);   // servos and the camera board are black
    p.then(g => { const m = new THREE.Mesh(g, dark ? SERVO : MAT); m.userData.servo = dark; done(m); }, e => done(null, e));
  };
  onStatus(`Arm: loading the SO-101 description (${(ARM_FILES.bytes / 1e6).toFixed(1)} MB of meshes)…`);
  const robot = await new Promise((res, rej) => {
    let robot = null;
    mgr.onLoad = () => robot && res(robot);
    mgr.onError = url => rej(new Error(`could not load ${String(url).split('/').slice(-2).join('/')}`));
    loader.load(ARM_FILES.urdf, r => { robot = r; if (!geoms.size) res(r); });
  });
  robot.traverse(o => { if (o.isMesh) { o.material = o.userData.servo ? SERVO : MAT; o.castShadow = false; } });
  for (const j of JOINTS) { const jt = robot.joints[j]; A.limits[j] = [jt.limit.lower, jt.limit.upper]; A.rad[j] = 0; }
  // a private copy for forward kinematics (motion checks the gripper stays above the desk), in the URDF's own z-up frame;
  // its base underside is the desk
  A.fk = robot.clone(); A.fk.updateMatrixWorld(true);
  // Both copies take the angles as they are, past the URDF's limits too (urdf-loader clamps to them unless told not
  // to). A calibrated arm goes further than the URDF says: Joel's turns its pan to ±120° and its wrist to ±103° (the
  // URDF: 110° and 95°). Clamped, the arm of 6 Dec at pan 119.6°, wrist -102.1° was drawn, and its wrist camera's view
  // placed in the room, 10° and 7° off, and the desk check and the planner worked on that other pose. Motion goals
  // still stay inside the URDF's limits (softLimits); a joint past them may only stay or come back in.
  for (const r of [robot, A.fk]) for (const j of JOINTS) r.joints[j].ignoreLimits = true;
  { const bb = new THREE.Box3(), base = A.fk.links.base_link; base.children.filter(c => !c.isURDFJoint).forEach(c => bb.expandByObject(c)); A.fkBase = isFinite(bb.min.z) ? bb.min.z : 0; }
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
  const cyl = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, REACH_H, 48, 1, true), A.reachMat); cyl.position.y = REACH_H / 2;   // unit radius, scaled to REACH_M
  const ring = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(Array.from({ length: 64 }, (_, i) => new THREE.Vector3(Math.cos(i / 64 * 2 * Math.PI), 0.005, Math.sin(i / 64 * 2 * Math.PI)))), A.ringMat);
  A.reachGroup = new THREE.Group(); A.reachGroup.add(cyl, ring); A.reachGroup.scale.set(REACH_M, 1, REACH_M); A.root.add(A.reachGroup); A.reach = { inside: [] };
  A.robot = robot; A.ready = true; A.size = box.getSize(new THREE.Vector3());
  // the wrist camera's view (OpenCV frame: z forward, x right, y down) and the 8x8 sensor's beside it, as frustums that
  // ride on the camera link
  const camLink = robot.links.wrist_camera_link;
  if (camLink) {
    A.camFrustum = frustumLines(A.wristHfov, 16 / 9, 0.14, 0x38bdf8); camLink.add(A.camFrustum);
    A.tofFrustum = frustumLines(60, 1, 0.10, 0xf59e0b); A.tofFrustum.position.set(0.028, 0, 0); camLink.add(A.tofFrustum);
  }
  setSource('sim');
  return { meshes: geoms.size, heightM: +(A.size.y).toFixed(3) };
}

function frustumLines(hfovDeg, aspect, len, color) {
  const tx = Math.tan(hfovDeg * Math.PI / 360) * len, ty = tx / aspect, c = [[-tx, -ty], [tx, -ty], [tx, ty], [-tx, ty]].map(([x, y]) => new THREE.Vector3(x, y, len));
  const o = new THREE.Vector3(), pts = [];
  for (let i = 0; i < 4; i++) pts.push(o, c[i], c[i], c[(i + 1) % 4]);
  return new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }));
}
export function setWristHfov(deg) {
  A.wristHfov = deg;
  if (A.camFrustum) { const p = A.camFrustum.parent; p.remove(A.camFrustum); A.camFrustum = frustumLines(deg, 16 / 9, 0.14, 0x38bdf8); p.add(A.camFrustum); }
}
/* The wrist camera's pose in the world frame (x, y on the plane, z up): position and the camera's axes (x right,
   y down, z forward), from the arm's joint angles. Null until the arm is drawn. */
/* A world point in the gripper's own frame (gripper_link), to tell readings that hit the gripper itself. */
export function gripperLocal(p) {
  const link = A.ready && A.robot.links.gripper_link; if (!link) return null;
  link.updateWorldMatrix(true, false);
  const v = new THREE.Vector3(p[0], p[2], -p[1]).applyMatrix4(new THREE.Matrix4().copy(link.matrixWorld).invert());
  return [v.x, v.y, v.z];
}
export function wristPose() {
  const link = A.ready && A.robot.links.wrist_camera_link; if (!link || !A.root.visible) return null;
  link.updateWorldMatrix(true, false);
  const e = link.matrixWorld.elements, w = (x, y, z) => [x, -z, y];   // three.js (y up) -> world (z up)
  return { pos: w(e[12], e[13], e[14]), x: w(e[0], e[1], e[2]), y: w(e[4], e[5], e[6]), z: w(e[8], e[9], e[10]), live: A.src === 'usb' || A.src === 'feed' || A.src === 'manual' };
}

/* ---------- options ---------- */
// Base on the plane: x, y in metres from the tag centre (x along the tag's top edge, y towards its top); yaw in degrees,
// the way the arm faces, counter-clockwise from x (default -90: from 25 cm beyond the tag's top edge, facing the tag).
// Without a tag the origin is the point on the plane below the camera (y straight ahead).
export function setBase(b) { A.base = b; place(); }
// Without a tag the default is a laptop on a desk: the arm clamped to the desk the person sits at, on the camera's
// right (the person's left), 48 cm right of the camera and 12 cm ahead of it, standing on the desk top 45 cm below the
// camera (0.75 m with the default 1.2 m camera: a standard desk, where the seated mannequin's hands rest). Its yaw turns
// the two pointed feet of its base (they lie along the base's own y axis) towards the person, who sits about 0.6 m
// straight ahead of the camera: from (0.48, 0.12) the person is at 135°, so the arm faced 45°. Joel, 6 Dec evening (top
// view, the arm reaching over his left knee): that is about 135° off, turned the other way it lies along the desk's long
// edge, so the default is 180°; the Robot row's ⟲/⟳ buttons turn it live in 15° steps (remembered). Joel's notes of 6 Dec
// (from 23 cm right, 25 cm below the camera, yaw 90): lower, so the base stands on the table at the sitter's belly
// height; a grid square (25 cm) further from him; turned 90° so its feet point at him. The 8x8 readings of that
// morning agree: they saw the desk's edge about 0.5 m out on the arm's +y side, the side its feet point to.
const ASSUMED_BASE = [0.48, 0.12, 180], DESK_BELOW_CAM = 0.45;
function baseNow() {
  const c = A.host.calib(), tag = c && c.mode === 'tag';
  const deskZ = !tag && c && c.camHeight > 0.4 ? Math.max(0, c.camHeight - DESK_BELOW_CAM) : 0;
  let b = A.base ? A.base.slice() : tag ? [0, 0.25, -90] : ASSUMED_BASE.slice();
  if (b.length === 3) b = [b[0], b[1], b[2], A.base ? (tag ? 0 : deskZ) : deskZ];   // x, y, yaw, height of the surface it stands on
  return { b, by: tag ? 'tag' : 'assumed' };
}
function place() {
  if (!A.ready) return;
  const { b } = baseNow();
  A.root.position.copy(A.host.W3([b[0], b[1], b[3] || 0]));
  A.root.rotation.set(0, b[2] * Math.PI / 180, 0);
  A.root.visible = !!A.host.calib();
  A.host.markDirty();
}
/* A LeRobot calibration file (per joint: id, drive_mode, homing_offset, range_min, range_max, in the servo's homed counts),
   turned into the page's own form. When the servos were checked, their Homing_Offset registers say whether LeRobot has
   already written the offset into them; otherwise it is assumed it has. */
export function setCalibration(json, name) {
  calUnlocked();
  const c = typeof json === 'string' ? JSON.parse(json) : json;
  for (const j of JOINTS) if (!c[j] || !isFinite(c[j].range_min) || !isFinite(c[j].range_max)) throw new Error(`no range for ${j}`);
  const joints = {};
  JOINTS.forEach((j, k) => {
    const f = c[j], h = +f.homing_offset || 0, mid0 = Math.round((f.range_min + f.range_max) / 2);   // whole counts
    const sv = A.servos && A.servos[k], hs = sv && sv.found && Number.isFinite(sv.homing) ? sv.homing : h;   // a timed-out read is null, not 0
    const center = Math.round(mid0 + h - hs);
    joints[j] = fitTurn({ id: f.id ?? IDS[k], mid: center, center, dmin: Math.round(f.range_min) - mid0, dmax: Math.round(f.range_max) - mid0, flip: !!f.drive_mode });
  });
  A.pcal = { joints, at: new Date().toISOString().slice(0, 16).replace('T', ' '), from: `LeRobot file ${name || ''}`.trim() };
  saveCal();
}

/* Reopen the arm's port this site was already allowed to use (no chooser): the last-used calibration is already in
   this browser (localStorage), so a plugged-in arm comes back as it was. */
export async function autoConnect() {
  if (!('serial' in navigator) || A.src === 'usb') return false;
  let auto = false; try { auto = localStorage.getItem('fasteyes.arm.auto') === '1'; } catch (_) { /* storage blocked */ }
  if (!auto) return false;
  const ports = (await navigator.serial.getPorts()).filter(p => [0x1A86, 0x0403, 0x10C4].includes(p.getInfo().usbVendorId || 0));
  for (const p of ports) { try { await setSource('usb', p); return true; } catch (e) { A.err = `USB: ${e.message || e}`; } }
  return false;
}
export function forgetPort() { try { localStorage.removeItem('fasteyes.arm.auto'); } catch (_) { /* storage blocked */ } }
export async function setSource(src, arg) {
  if (A.motion.armed || A.motion.arming || A.motion.pending) throw new Error('the arm is armed: press STOP, then Release (torque off) or untick Allow motion first');
  stopSource();
  A.src = src; A.note = ''; A.times = []; A.lastAt = 0; A.raw = null;
  if (src === 'usb') {
    if (!('serial' in navigator)) { A.src = 'sim'; throw new Error('this browser has no Web Serial (Chrome or Edge on a desktop has it)'); }
    A.port = arg || await navigator.serial.requestPort({ filters: [{ usbVendorId: 0x1A86 }, { usbVendorId: 0x0403 }, { usbVendorId: 0x10C4 }] });   // servo bus adapters (WCH, FTDI, SiLabs)
    try { await A.port.open({ baudRate: A.baud }); } catch (e) { A.port = null; A.src = 'sim'; throw e; }
    try { localStorage.setItem('fasteyes.arm.auto', '1'); } catch (_) { /* storage blocked */ }
    const port = A.port;
    usbLoop().catch(e => {
      if (A.port !== port) return;                     // an old connection's loop: leave the new one alone
      A.err = `USB: ${e.message || e}`;
      if (A.motion.armed || A.motion.arming) { endSweep(); A.motion.armed = A.motion.arming = false; A.motion.mode = null; mlog('USB lost while armed: the servos keep their last goal with torque on; reconnect and Release, or switch their power off'); }
      A.src = 'sim'; stopSource();
    });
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
// The page sends PING (1), READ (2) and torque off (WRITE Torque_Enable = 0) at any time. Only while armed for a live
// test (Motion, below) does it also write Torque_Enable = 1, Acceleration, Torque_Limit (at most 50 %) and goal
// positions (SYNC WRITE). Never the EEPROM (offsets, limits, ids): allowedPacket() refuses everything else.
const sleep = ms => new Promise(r => setTimeout(r, ms));
function packet(id, instr, params) {
  const len = params.length + 2, p = [0xFF, 0xFF, id, len, instr, ...params];
  p.push(~(id + len + instr + params.reduce((a, b) => a + b, 0)) & 0xFF);
  return Uint8Array.from(p);
}
export function readPacket(id, addr, n) { return packet(id, 0x02, [addr, n]); }
export function pingPacket(id) { return packet(id, 0x01, []); }
export function torqueOffPacket(id) { return packet(id, 0x03, [40, 0]); }
export function allowedPacket(p, armed = A.motion.armed || A.motion.arming) {   // the only packets this page will put on the bus
  const instr = p[4];
  if (instr === 0x01 || instr === 0x02) return true;                                // PING, READ
  if (instr === 0x03 && p[3] === 4 && p[5] === 40 && p[6] === 0) return true;      // torque off: always allowed
  if (!armed) return false;
  // armed for a live test (SRAM only, never EEPROM): torque on, acceleration, torque limit, and goal positions
  if (instr === 0x03 && p[3] === 4 && p[5] === 40 && p[6] === 1) return true;      // Torque_Enable = 1
  if (instr === 0x03 && p[3] === 4 && p[5] === 41) return true;                   // Acceleration
  if (instr === 0x03 && p[3] === 5 && p[5] === 48 && (p[6] | (p[7] << 8)) <= 500) return true;   // Torque_Limit, at most 50 %
  if (instr === 0x83 && p[2] === 0xFE && p[5] === 42 && p[6] === 2) return true;  // SYNC WRITE Goal_Position, 2 bytes each
  return false;
}
export function writePacket(id, addr, bytes) { return packet(id, 0x03, [addr, ...bytes]); }
export function syncWriteGoalsPacket(ids, raws) {             // SYNC WRITE to 0xFE: [42, 2, id, lo, hi, id, lo, hi, ...]
  const params = [42, 2]; ids.forEach((id, k) => params.push(id, raws[k] & 0xFF, (raws[k] >> 8) & 0x0F));
  return packet(0xFE, 0x83, params);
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
const pos15 = p => { const v = u16(p); return (v & 0x8000) ? -(v & 0x7FFF) : v; };   // Present_Position: sign and magnitude, sign bit 15 (as LeRobot reads it)
export const wrap = x => ((((x + 2048) % 4096) + 4096) % 4096) - 2048;   // signed counts, -2048..2047
async function txrx(pkt, id, nData, timeout = 25) {
  if (!allowedPacket(pkt)) throw new Error('refusing to send that packet');
  if (!A.writer) throw new Error('disconnected');
  A.sent = pkt; A.rx.length = 0;
  await A.writer.write(pkt); A.reads++;
  if (id === 0xFE) return true;                         // broadcast (sync write): no status packet comes back
  const end = now() + timeout, find = () => parsePackets(A.rx, A.sent).packets.find(q => q.id === id && q.data.length === nData);
  while (now() < end) { await sleep(1); const p = find(); if (p) return p; }
  await sleep(2); const late = find(); if (late) return late;   // a busy page can run the timer before the read that carries it
  A.misses++; return null;
}
function job(fn) {                                    // runs between position sweeps
  if (A.src !== 'usb' || !A.port || !A.writer) return Promise.reject(new Error('connect the arm over USB first'));
  return new Promise((ok, no) => A.jobs.push({ fn, ok, no }));
}
async function usbLoop() {
  const port = A.port;
  A.writer = port.writable.getWriter();
  (async () => {                                      // reader: append every byte that arrives; after a non-fatal error
    while (A.port === port && port.readable) {       // (break, framing, overrun) Web Serial gives a new stream: read on
      let r; try { r = A.reader = port.readable.getReader(); } catch (_) { break; }
      try { for (;;) { const { value, done } = await r.read(); if (done) break; if (value) for (const b of value) A.rx.push(b); if (A.rx.length > 4096) A.rx.splice(0, A.rx.length - 4096); } }
      catch (e) { if (A.port === port) A.note = `serial ${e.name || 'error'}: reading again`; }
      finally { try { r.releaseLock(); } catch (_) { /* already released */ } }
      if (A.port !== port) break;
      await sleep(20);
    }
  })();
  while (A.src === 'usb' && A.port === port) {
    if (A.jobs.length) { const j = A.jobs.shift(); try { j.ok(await j.fn()); } catch (e) { j.no(e); } continue; }
    const t0 = now(), raw = new Array(6).fill(null);
    // While armed, each read also brings the servo's torque, acceleration and torque cap (addresses 40-57): these live
    // in SRAM, and a servo that browns out and restarts comes back with torque off and its cap at 100 %, which the next
    // goal would switch on. Checked on every sweep, before any goal is written.
    const full = A.motion.armed;
    for (let k = 0; k < 6; k++) {
      const p = full ? await txrx(readPacket(IDS[k], 40, 18), IDS[k], 18) : await txrx(readPacket(IDS[k], 56, 2), IDS[k], 2); if (A.port !== port) break;
      if (!p) continue;
      A.servoErr[k] = p.err;
      const v = full ? (d => { const x = d[16] | (d[17] << 8); return (x & 0x8000) ? -(x & 0x7FFF) : x; })(p.data) : pos15(p);
      if (full) A.caps[k] = { torque: p.data[0], accel: p.data[1], limit: p.data[8] | (p.data[9] << 8) };
      if (v >= 0 && v <= 4095) raw[k] = v; else A.err = `servo ${IDS[k]} reads ${v}, outside 0-4095: power-cycle it`;
    }
    if (A.port !== port) break;
    if (raw.some(v => v != null)) {
      A.raw = raw;
      JOINTS.forEach((j, k) => { if (raw[k] != null) A.rad[j] = rawToRad(j, raw[k]); });
      if (A.calRec) raw.forEach((r, k) => { if (r == null) return; const d = wrap(r - A.calWork.mid[k]); if (d < A.calWork.dmin[k]) A.calWork.dmin[k] = d; if (d > A.calWork.dmax[k]) A.calWork.dmax[k] = d; });
      tickRate();
    }
    if (A.motion.armed && A.port === port) {
      try { await motionTick(raw); }
      catch (e) { endSweep(); A.motion.armed = false; A.motion.mode = null; A.motion.reason = `motion stopped: ${e.message || e}`; mlog(`${A.motion.reason} (torque may still be on, holding the last goal)`); }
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
function loadCal() { try { const c = JSON.parse(localStorage.getItem(CAL_KEY) || 'null'); if (c && c.joints && JOINTS.every(j => c.joints[j])) { JOINTS.forEach(j => fitTurn(c.joints[j])); A.pcal = c; saveCal(); } } catch (_) { /* none */ } }
/* Whole counts, and a whole-turn range centred on the servo's middle (LeRobot gives the wrist roll 0..4095 with its
   homing offset putting the middle at 2048) kept at exactly 0..4095, so no goal reaches the 0/4095 seam. A mid of
   2047.5 used to make 0..4095 read as crossing the seam by half a count, and arming was refused. A whole turn centred
   anywhere else (the servo's offset does not match the file, or a page calibration with the middle set off-centre) is
   left as it is and still refused at arming: clipping it would leave a lopsided window that the ±2048 angle wrap and
   the goals do not agree with. */
function fitTurn(c) {
  for (const k of ['mid', 'center', 'dmin', 'dmax']) if (Number.isFinite(c[k])) c[k] = Math.round(c[k]);
  if (c.dmax - c.dmin >= 4000 && Math.abs(seamMid(c) - 2048) <= 2 && c.center === c.mid) { const m0 = seamMid(c); c.dmin = -m0; c.dmax = 4095 - m0; }
  return c;
}
export function checkServos() {
  return job(async () => {
    const out = [];
    for (let k = 0; k < 6; k++) {
      const id = IDS[k], ping = await txrx(pingPacket(id), id, 0, 30);
      if (!ping) { out.push({ joint: JOINTS[k], id, found: false }); continue; }
      const rd = async (a, n) => { const p = await txrx(readPacket(id, a, n), id, n); return p ? (n === 2 ? u16(p) : p.data[0]) : null; };
      const model = await rd(3, 2), torque = await rd(40, 1), homing = await rd(31, 2), volts = await rd(62, 1), temp = await rd(63, 1);
      const mn = await rd(9, 2), mx = await rd(11, 2);
      out.push({ joint: JOINTS[k], id, found: true, status: ping.err, model, torque, homing: homing == null ? null : sm11(homing), volts: volts == null ? null : volts / 10, tempC: temp, min: mn, max: mx });
    }
    A.servos = out;
    // LeRobot writes its calibration into the servos (homing offset, min and max limits): when every joint has real
    // limits and the page has no calibration yet, the arm's own memory becomes the calibration, so a calibrated arm
    // needs no file and no steps here
    const mem = memoryCalibration(out);
    if (mem) { A.memCal = mem; if (!A.pcal) { A.pcal = mem; saveCal(); } }
    return out;
  });
}
function memoryCalibration(servos) {
  if (!servos || servos.length !== 6 || !servos.every(s => s.found && s.min != null && s.max != null && s.max > s.min && !(s.min === 0 && s.max === 4095 && s.joint !== 'wrist_roll'))) return null;
  const joints = {};
  servos.forEach(s => { const mid = (s.min + s.max) / 2; joints[s.joint] = fitTurn({ id: s.id, mid: Math.round(mid), center: Math.round(mid), dmin: s.min - Math.round(mid), dmax: s.max - Math.round(mid), flip: !!(A.pcal && A.pcal.joints[s.joint] && A.pcal.joints[s.joint].flip) }); });
  return { joints, at: new Date().toISOString().slice(0, 16).replace('T', ' '), from: "the arm's own memory (its LeRobot calibration)" };
}
export function useMemoryCalibration() { calUnlocked(); if (!A.memCal) return false; A.pcal = A.memCal; saveCal(); return true; }
export function releaseTorque() {
  stopGoals('torque off');
  return job(async () => { stopGoals('torque off'); const ok = []; for (const id of IDS) ok.push(!!await txrx(torqueOffPacket(id), id, 0, 30)); if (A.servos) A.servos.forEach((s, k) => { if (ok[k]) s.torque = 0; }); A.motion.torqueOn = !ok.every(Boolean) && !!A.motion.torqueOn; return ok; });
}
function calUnlocked() { if (A.motion.armed || A.motion.arming || A.motion.pending) throw new Error('the arm is armed: press STOP, then Release (torque off) or untick Allow motion before changing the calibration'); }
function stopGoals(why) { const m = A.motion; if (m.arming || m.pending) m.abort = why; endSweep(); if (m.armed) { const was = m.mode, t = now(); m.holds = (m.holds || 0) + 1; m.armed = false; m.mode = null; m.script = null; m.need = null; mlog(`${why}: goals stopped`); holdSaid(`${why}: goals stopped`, was, t); } }
export function setMiddle() {
  calUnlocked();
  if (!A.raw || A.raw.some(v => v == null)) throw new Error('no position from every servo yet');
  const flip = A.pcal ? JOINTS.map(j => !!A.pcal.joints[j].flip) : new Array(6).fill(false);
  A.calWork = { mid: A.raw.slice(), dmin: new Array(6).fill(0), dmax: new Array(6).fill(0), flip };
}
export function startRange() { calUnlocked(); if (!A.calWork) throw new Error('set the middle first'); A.calWork.dmin.fill(0); A.calWork.dmax.fill(0); A.calRec = true; }
export function recording() { return !!A.calRec; }
export function finishRange() {
  calUnlocked();
  if (!A.calWork) throw new Error('set the middle first');
  A.calRec = false;
  const w = A.calWork, joints = {}, small = [];
  JOINTS.forEach((j, k) => {
    joints[j] = fitTurn({ id: IDS[k], mid: w.mid[k], dmin: w.dmin[k], dmax: w.dmax[k], center: w.mid[k] + Math.round((w.dmin[k] + w.dmax[k]) / 2), flip: w.flip[k] });
    if (w.dmax[k] - w.dmin[k] < 200) small.push(j);                     // under about 18 degrees
  });
  A.pcal = { joints, at: new Date().toISOString().slice(0, 16).replace('T', ' '), from: 'calibrated in this page' };
  saveCal();
  return { small };
}
export function setFlip(j, v) { calUnlocked(); if (A.pcal && A.pcal.joints[j]) { A.pcal.joints[j].flip = !!v; saveCal(); } else if (A.calWork) A.calWork.flip[JOINTS.indexOf(j)] = !!v; }
export function forgetCalibration() { calUnlocked(); A.pcal = null; A.calWork = null; A.calRec = false; saveCal(); }
export function calibration() { return A.pcal; }
export function servos() { return A.servos; }
// LeRobot's format, in the homed counts LeRobot uses (the middle of the range reads 2047): not yet checked with LeRobot.
export function lerobotCalibration() {
  if (!A.pcal) return null;
  if (!A.servos || !A.servos.every(s => s.found && Number.isFinite(s.homing))) throw new Error('press Check servos first (every servo must answer), so the file\'s homing offsets match the servos');
  const out = {};
  JOINTS.forEach((j, k) => {
    const c = A.pcal.joints[j], hs = A.servos[k].homing;
    if (c.dmax - c.dmin >= 4000) { out[j] = { id: c.id, drive_mode: 0, homing_offset: hs + c.center - 2048, range_min: 0, range_max: 4095 }; return; }   // a whole turn
    out[j] = { id: c.id, drive_mode: 0, homing_offset: hs + c.center - 2047, range_min: Math.max(0, 2047 + c.mid - c.center + c.dmin), range_max: Math.min(4095, 2047 + c.mid - c.center + c.dmax) };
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

/* ---------- motion (live tests only) ----------
   Off unless the user ticks "Allow motion" and arms it. Arming: every servo answers and reads a sane position inside
   its calibrated range, torque capped at 30 % and acceleration low, goals set to the measured positions, then torque on
   (a goal write alone would switch torque on), then 0.3 s of watching that nothing moved by itself.
   Each cycle (about 30 Hz) the COMMANDED pose moves towards the target by at most speed x cycle time, within soft
   limits (the calibrated range and the URDF limits, 5 % in from each end), and never so that the gripper, the wrist or
   the wrist camera goes lower (forward kinematics on the URDF) once it is under the desk margin. The servo sees the
   error it needs to hold the arm up; a joint that falls more than 12° behind its goal is blocked or overloaded and
   the arm holds. Holding = the commanded pose stops where it is (torque stays on).
   The arm holds when: STOP, Space or Esc; the page loses focus or is hidden; a servo not answering or reading
   nonsense; a joint falling behind; and, for each of the three sensor stops that is on (setStop; all on at load):
   - 8x8 sensor: anything within 10 cm in the zones it watches (tof.js: by default the centre in front of the jaws,
     or the whole view), or the sensor covered; it must be on the wrist and reporting to start, with the learning from
     this arming still in use, at least 12 zones of the whole view clear at arming, 3 or more zones to watch, and
     nothing within 15 cm;
   - hands at the wrist: a hand within 35 cm of the gripper (wrist camera);
   - people in reach: a joint of a person inside the keep-out cylinder round the base;
   and when a stop that was working when the mode started stops reporting. A stop switched off is not checked at all:
   for live tests where the operator watches and holds Space or Esc. Disarms after 10 minutes. Release turns the
   torque off (the arm drops: hold it). Never writes the servos' memory (EEPROM). */
const TORQUE_LIMIT = 300, ACCEL = 30, SOFT = 0.05, ARM_MINUTES = 10;
const TRACK_DEG = { shoulder_pan: 12, shoulder_lift: 12, elbow_flex: 12, wrist_flex: 12, wrist_roll: 15, gripper: 30 };
const DESK_MARGIN = 0.03;                             // metres above the base's underside that the gripper may not go below
const WATCH_COUNTS = 60;
const RELIEF = 3 * Math.PI / 180;                     // after a blocked joint, its goal stays at most this far from it                              // about 5°: more than this right after torque on = something is wrong
// Goal counts for an angle, in the servo's own 0-4095 counts and never wrapped round: a joint whose range crosses the
// 0/4095 seam is refused at arming (the servo would take the long way round), so every goal inside the range is a
// plain number in 0..4095.
const seamMid = c => ((c.mid % 4096) + 4096) % 4096;
function crossesSeam(c) { const m0 = seamMid(c); return m0 + c.dmin < 0 || m0 + c.dmax > 4095; }
function angleToRaw(j, rad, cal = A.pcal) {
  const c = cal.joints[j], shift = seamMid(c) - c.mid;
  if (j === 'gripper' && c.dmax - c.dmin > 20) {
    const [lo, hi] = A.limits.gripper; let f = (rad - lo) / (hi - lo); if (c.flip) f = 1 - f;
    return Math.round(seamMid(c) + c.dmin + Math.max(0, Math.min(1, f)) * (c.dmax - c.dmin));
  }
  return Math.round(c.center + shift + (c.flip ? -1 : 1) * rad * 4096 / (2 * Math.PI));
}
function softLimits(j) {
  const [ulo, uhi] = A.limits[j], c = A.pcal && A.pcal.joints[j];
  let lo = ulo, hi = uhi;
  if (c && j !== 'gripper') {                          // the calibrated range, as angles about the zero
    const a = rawToRad(j, c.mid + c.dmin), b = rawToRad(j, c.mid + c.dmax);
    lo = Math.max(lo, Math.min(a, b)); hi = Math.min(hi, Math.max(a, b));
  }
  const m = (hi - lo) * SOFT; return [lo + m, hi - m];
}
/* The lowest of the wrist, the gripper, its tool point and the wrist camera for a pose, in metres above the underside
   of the base (forward kinematics on a private copy of the URDF, so the drawn arm is not touched). */
const FK_LINKS = ['lower_arm_link', 'wrist_link', 'gripper_link', 'moving_jaw_so101_v1_link', 'wrist_camera_mount_link', 'wrist_camera_link'];
function fkSetup() {                                   // each link's mesh box corners, in the link's own frame (at zero pose)
  A.fkPts = {};
  for (const j of JOINTS) A.fk.setJointValue(j, 0);
  A.fk.updateMatrixWorld(true);
  for (const n of FK_LINKS) {
    const l = A.fk.links[n]; if (!l) continue;
    const bb = new THREE.Box3(); l.children.filter(c => !c.isURDFJoint && !c.isURDFLink).forEach(c => bb.expandByObject(c));
    if (!isFinite(bb.min.x)) continue;
    const inv = new THREE.Matrix4().copy(l.matrixWorld).invert(), pts = [];
    for (const x of [bb.min.x, bb.max.x]) for (const y of [bb.min.y, bb.max.y]) for (const z of [bb.min.z, bb.max.z]) pts.push(new THREE.Vector3(x, y, z).applyMatrix4(inv));
    A.fkPts[n] = pts;
  }
}
/* The private copy at a pose, at the angles given (past the URDF's limits too: see init). */
function fkPose(pose) { for (const j of JOINTS) A.fk.setJointValue(j, pose[j]); A.fk.updateMatrixWorld(true); }
export function lowestPoint(pose) {
  if (!A.fk) return NaN;
  if (!A.fkPts) fkSetup();
  fkPose(pose);
  let z = Infinity; const v = new THREE.Vector3();
  for (const n in A.fkPts) { const l = A.fk.links[n]; for (const p of A.fkPts[n]) { v.copy(p).applyMatrix4(l.matrixWorld); z = Math.min(z, v.z); } }
  const tip = A.fk.links.gripper_frame_link; if (tip) { tip.getWorldPosition(v); z = Math.min(z, v.z); }
  return z - A.fkBase;
}
/* ---------- skills: reaching a point (numeric IK) and the poses of each skill ----------
   A model (or a click) names a skill and a target from the scene graph; it never gives angles. This code turns that into
   poses: inverse kinematics on the private URDF copy (damped least squares over pan, lift, elbow and wrist flex; the
   tool point is gripper_frame_link, between the jaw tips), placed where the 3D view puts the arm, preferring the jaws
   pointing straight down. look_at and follow move no tool point: they turn the wrist camera onto the target from
   where the arm is (aimPose). The motion then goes through the poses at the top speed with every stop on as for any
   mode. */
const IK_J = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex'];
const GRIP_OPEN = 0.75, HOVER_M = 0.10, LOOK_M = 0.15, LOOK_JAW_M = HOVER_M, LIFT_M = 0.10, SKILL_STEP_MS = 15000;
export const SKILLS = {
  pick_up: 'aim the wrist camera at the target and measure where it is (wrist camera and 8x8 sensor), then grasp it and lift it 10 cm',
  look_at: 'turn the wrist camera onto the target from about where the arm is (the camera no nearer than 15 cm, the jaws 10 cm)',
  verify: 'aim the wrist camera at the target and measure it (wrist camera and 8x8 sensor) to check it is there, touching nothing; then hold',
  follow: 'keep the wrist camera turned onto the target (a thing in the scene, not a hand or a person) as it moves',
  put_down: 'lower what the gripper holds onto the target (or onto the table below the gripper) and open',
  find: 'look around until a thing of the kind in target (a word such as "toy", not an id) is seen by the wrist camera or the webcam, then hold and name it; a later step can use it as target "found"',
  look_around: 'turn the wrist camera left and right once (the Look around mode), then hold',
  explore: 'swing the base back and forth, about 90° each side of the middle of its range (about 180° in all), at the top speed, until stopped (the Explore mode): the space round the arm must be clear',
  open_gripper: 'open the gripper where it is', go_home: 'back to the pose the arm was armed in', stop: 'hold where it is',
};
// skills the page runs as a motion mode (Look around, Explore), not as planned poses; find looks around while it watches
export const SKILL_MODES = { look_around: 'look', explore: 'explore', find: 'look' };
// skills that move the gripper: with the 8x8 stop on they need Learn gripper sweep first (gripperFree)
export const GRIP_SKILLS = ['pick_up', 'put_down', 'open_gripper'];
const GRIP_SAME_RAD = 0.5 * Math.PI / 180;   // a step whose gripper differs by more than this from where it is moves it
/* '' while the gripper may move (or the arm is not armed); else why a skill that moves it cannot start: planSkill,
   startSkill and the page's Ask row (its "Not yet", and Do it refusing at once) all say this. */
export function gripFixedWhy(skill) {
  const m = A.motion; if (!m.armed || gripperFree()) return '';
  return `${String(skill || 'it').replace('_', ' ')} moves the gripper, and the gripper is fixed: press Learn gripper sweep (once after arming), then Do it again${GRIP_WHY()}`;
}
function toolAt(pose, M) {
  fkPose(pose);
  const p = new THREE.Vector3(), q = new THREE.Vector3();
  A.fk.links.gripper_frame_link.getWorldPosition(p).applyMatrix4(M); A.fk.links.gripper_link.getWorldPosition(q).applyMatrix4(M);
  const P = [p.x, -p.z, p.y], d = [p.x - q.x, q.z - p.z, p.y - q.y], n = Math.hypot(...d) || 1;
  return { p: P, dir: d.map(x => x / n) };
}
/* Where the tool point is (world) for a pose (default: the one drawn). */
export function toolPoint(pose) { if (!A.ready || !A.fk) return null; place(); A.root.updateMatrixWorld(true); return toolAt(pose || A.rad, A.robot.matrixWorld.clone()).p; }
function ikLimits(j) { return A.pcal ? softLimits(j) : A.limits[j]; }
function solve4(a, b) {                                // a 4x4 (rows), b 4: Gaussian elimination with pivoting
  const n = 4, m = a.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
    [m[c], m[p]] = [m[p], m[c]]; if (Math.abs(m[c][c]) < 1e-12) return null;
    for (let r = 0; r < n; r++) if (r !== c) { const f = m[r][c] / m[c][c]; for (let k = c; k <= n; k++) m[r][k] -= f * m[c][k]; }
  }
  return m.map((r, i) => r[n] / r[i]);
}
const clampIK = q => { for (const j of IK_J) { const [lo, hi] = ikLimits(j); q[j] = Math.min(hi, Math.max(lo, q[j])); } return q; };
const sumSq = r => r.reduce((s, v) => s + v * v, 0);
/* Damped least squares over the four IK joints from q0 for a residual function (a step that does not lower the cost
   is retried shorter). Ends under tol, or when an accepted step gains less than minGain (a cost that cannot reach 0,
   as the camera aim's with its stay-where-you-are terms). clamp keeps each step inside the joints' limits. */
function descend(q0, res, tol = 4e-6, minGain = 0, clamp = clampIK) {
  const q = { ...q0 }; let r = res(q), c = sumSq(r), lam = 1e-3;
  for (let it = 0; it < 120 && c > tol; it++) {
    const J = IK_J.map(j => { const r2 = res({ ...q, [j]: q[j] + 1e-4 }); return r2.map((v, i) => (v - r[i]) / 1e-4); });   // J[k][i]: d r_i / d q_k
    const JtJ = IK_J.map((_, a) => IK_J.map((__, b) => J[a].reduce((s, v, i) => s + v * J[b][i], 0) + (a === b ? lam : 0)));
    const Jtr = IK_J.map((_, a) => -J[a].reduce((s, v, i) => s + v * r[i], 0));
    const dq = solve4(JtJ, Jtr); if (!dq) break;
    const q2 = { ...q }; IK_J.forEach((j, k) => { q2[j] = q[j] + Math.max(-0.3, Math.min(0.3, dq[k])); }); clamp(q2);
    const r2 = res(q2), c2 = sumSq(r2);
    if (c2 < c) { const gain = c - c2; Object.assign(q, q2); r = r2; c = c2; lam = Math.max(1e-6, lam / 3); if (gain < minGain) break; } else { lam *= 10; if (lam > 1e3) break; }
  }
  return q;
}
/* The wrist camera for a pose: its position and optical axis (the camera frame's +z) in the world, from forward
   kinematics on the private copy placed by M (the drawn arm's matrix). Null if the model has no wrist camera. */
function camAt(pose, M) {
  const l = A.fk.links.wrist_camera_link; if (!l) return null;
  fkPose(pose);
  const e = new THREE.Matrix4().multiplyMatrices(M, l.matrixWorld).elements, z = [e[8], -e[10], e[9]], n = Math.hypot(...z) || 1;   // three.js (y up) -> world (z up)
  return { pos: [e[12], -e[14], e[13]], z: z.map(v => v / n) };
}
/* How far the camera's axis is off the point c (degrees) and how far the camera is from it (m), for a pose. */
function aimOff(pose, c, M) {
  const k = camAt(pose, M), d = [c[0] - k.pos[0], c[1] - k.pos[1], c[2] - k.pos[2]], n = Math.hypot(...d) || 1e-9;
  return { deg: Math.acos(Math.max(-1, Math.min(1, (k.z[0] * d[0] + k.z[1] * d[1] + k.z[2] * d[2]) / n))) * 180 / Math.PI, n, k, d };
}
/* look_at and follow: from about where the arm is, the pose that turns the wrist camera's optical axis onto the point c
   (the target's middle; side: its half width), keeping the camera LOOK_M and the jaws LOOK_JAW_M from the target's box
   (box: its lowest and highest corners, world; see lookClear) and the arm above the desk margin. The arm stays where it
   is and looks, so it does not sweep the jaws towards what it was already watching (the hold of 6 Dec): first with pan and wrist flex and at most a small change of shoulder and elbow; only when that cannot
   (the camera right over the target or too close to it, the wrist at the end of its range) with more of them, still
   the least change that does; last, from a fresh pose (the camera too close to back away by turning less). Within AIM_MAX_DEG of the middle is aimed; a joint at the end of its range may leave it
   further off, which still counts while the axis passes through the target (inside its half width) and is no worse than
   before. Otherwise it throws, saying why. */
const AIM_OK_DEG = 1.5, AIM_MAX_DEG = 5;
/* How far a point is outside a box (m; negative inside: minus the depth), so that the clearance has a slope inside too. */
function boxDist(p, box) {
  const q = [0, 1, 2].map(i => Math.abs(p[i] - (box[0][i] + box[1][i]) / 2) - (box[1][i] - box[0][i]) / 2);
  return Math.hypot(...q.map(v => Math.max(v, 0))) + Math.min(Math.max(...q), 0);
}
/* How near the camera (cam) and the jaws (jaw: the tool point and the gripper's and moving jaw's mesh box corners, as
   lowestPoint) come to the box (m, boxDist), for the pose the private copy is at (aimOff put it there); slack: how far
   both are beyond what look_at keeps (negative: too near). The jaw tips sit 12.8 cm in front of the camera, nearly on its
   axis: a camera 15 cm from the target left them 1-2 cm from it (review 12), where the 8x8 cannot tell them from what
   they touch (its zones there see the jaws at 9-14 cm). They keep LOOK_JAW_M, pick_up's hover over its target: the
   nearest the jaws come to a target before a skill reaches down on purpose; 15 cm (the camera's) would refuse every
   target within about 30 cm of the base, where pick_up reaches. */
const JAW_LINKS = ['gripper_link', 'moving_jaw_so101_v1_link'];
function lookClear(camPos, box, M) {
  const v = new THREE.Vector3(), W = () => { v.applyMatrix4(M); return [v.x, -v.z, v.y]; };   // three.js (y up) -> world (z up)
  const cam = boxDist(camPos, box); let jaw = Infinity;
  const tip = A.fk.links.gripper_frame_link; if (tip) { tip.getWorldPosition(v); jaw = boxDist(W(), box); }
  for (const n of JAW_LINKS) { const l = A.fk.links[n]; if (l && A.fkPts && A.fkPts[n]) for (const p of A.fkPts[n]) { v.copy(p).applyMatrix4(l.matrixWorld); jaw = Math.min(jaw, boxDist(W(), box)); } }
  return { cam, jaw, slack: Math.min(cam - LOOK_M, jaw - LOOK_JAW_M) };
}
const AIM_TRIES = [   // per joint: how much a change costs (per radian) and the most it may turn (degrees)
  { reg: { shoulder_pan: 0.02, wrist_flex: 0.02, shoulder_lift: 0.3, elbow_flex: 0.3 }, turn: { shoulder_pan: 90, wrist_flex: 180, shoulder_lift: 30, elbow_flex: 30 } },
  { reg: { shoulder_pan: 0.02, wrist_flex: 0.02, shoulder_lift: 0.06, elbow_flex: 0.06 }, turn: { shoulder_pan: 90, wrist_flex: 180, shoulder_lift: 75, elbow_flex: 75 } },
  { reg: { shoulder_pan: 0.01, wrist_flex: 0.01, shoulder_lift: 0.01, elbow_flex: 0.01 }, turn: { shoulder_pan: 90, wrist_flex: 180, shoulder_lift: 180, elbow_flex: 180 }, fresh: true },
];
function aimPose(c, side, box, from, name) {
  if (!A.fk.links.wrist_camera_link) throw new Error('the arm model has no wrist camera to aim');
  place(); A.root.updateMatrixWorld(true);
  if (!A.fkPts) fkSetup();
  const M = A.robot.matrixWorld.clone(), ok0 = aimOff(from, c, M), cl0 = lookClear(ok0.k.pos, box, M);
  if (ok0.deg < AIM_OK_DEG && cl0.slack >= 0 && lowestPoint(from) >= DESK_MARGIN) return { pose: { ...from }, aim: ok0.deg, dist: ok0.n, clear: cl0.cam, jawClear: cl0.jaw };   // already on it: no motion
  let err = null;
  for (const t of AIM_TRIES) { const a = aimTry(c, side, box, from, name, M, ok0, t); if (!a.why) return a; err = a.why; }   // the last (the freest) try says why
  throw new Error(err);
}
function aimTry(c, side, box, from, name, M, ok0, { reg, turn: cap, fresh }) {
  const deg = Math.PI / 180;
  // inside the joints' limits; a joint already past them (an arm armed at the end of its range) may stay or come back in
  const clamp = q => { for (const j of IK_J) { const [lo, hi] = ikLimits(j); q[j] = Math.min(Math.max(hi, from[j]), Math.max(Math.min(lo, from[j]), q[j])); } return q; };
  const res = q => {
    const { k, d, n } = aimOff(q, c, M), r = k.z.map((v, i) => v - d[i] / n);   // about the angle off (radians), as a vector
    r.push(3 * Math.max(0, 0.008 - lookClear(k.pos, box, M).slack), 3 * Math.max(0, DESK_MARGIN + 0.008 - lowestPoint(q)));
    for (const j of IK_J) r.push(reg[j] * (q[j] - from[j]));                       // stay near where it is
    return r;
  };
  // seeds: where it is, and the pan turned either way by the angle between the camera's heading and the point's
  const h = Math.abs(Math.atan2(ok0.k.z[0] * ok0.d[1] - ok0.k.z[1] * ok0.d[0], ok0.k.z[0] * ok0.d[0] + ok0.k.z[1] * ok0.d[1]));
  const seeds = [0, h, -h].map(dp => ({ ...from, shoulder_pan: from.shoulder_pan + dp }));
  if (fresh) for (const dp of [0, h, -h]) for (const [l, e, w] of [[0, 0, 0], [-0.6, 0.6, 0.9], [0.4, -0.3, 0.9], [-0.3, 0.9, 1.2], [-0.9, 0.3, 1.2]]) seeds.push({ ...from, shoulder_pan: from.shoulder_pan + dp, shoulder_lift: l, elbow_flex: e, wrist_flex: w });   // solveIK's, and one further back
  let b = null;
  for (const seed of seeds) {
    const q = descend(clamp(seed), res, 1e-8, 1e-10, clamp), o = aimOff(q, c, M), lc = lookClear(o.k.pos, box, M), low = lowestPoint(q);
    const turn = Math.max(...IK_J.map(j => Math.abs(q[j] - from[j]) / (cap[j] * deg)));
    const s = { pose: q, aim: o.deg, dist: o.n, clear: lc.cam, jawClear: lc.jaw, slack: lc.slack, low, turn, score: o.deg + 2000 * Math.max(0, -lc.slack) + (low < DESK_MARGIN ? 100 : 0) + (turn > 1 ? 100 : 0) + 0.01 * turn };   // a cm too near counts as 20°
    if (!b || s.score < b.score) b = s;
    if (b.aim < AIM_OK_DEG && b.turn <= 1 && b.slack >= 0 && b.low >= DESK_MARGIN) break;
  }
  const worst = IK_J.reduce((w, j) => (Math.abs(b.pose[j] - from[j]) / cap[j] > Math.abs(b.pose[w] - from[w]) / cap[w] ? j : w), IK_J[0]);
  const through = Math.atan2(side, b.dist) / deg, jawsShort = b.jawClear - LOOK_JAW_M < b.clear - LOOK_M;   // the axis inside the target's half width; which is too near
  b.why = b.turn > 1 ? `cannot aim the wrist camera at ${name} from here: it needs ${(Math.abs(b.pose[worst] - from[worst]) / deg).toFixed(0)}° of ${worst.replace('_', ' ')} (look_at turns it at most ${cap[worst]}°): ${worst === 'shoulder_pan' ? 'it is behind the arm or too far round' : 'it is too close, or too far above or below'}`
    : b.aim > AIM_MAX_DEG && !(b.aim <= through && b.aim <= ok0.deg + 0.1) ? `cannot aim the wrist camera at ${name}: the nearest it turns to is ${b.aim.toFixed(0)}° off (behind the arm, or past the end of a joint's range)`
    : b.slack < -0.002 ? `${name} is too close to aim at: the ${jawsShort ? 'jaws' : 'camera'} would be ${(Math.max(0, jawsShort ? b.jawClear : b.clear) * 100).toFixed(0)} cm from it (look_at keeps the camera ${(LOOK_M * 100).toFixed(0)} cm away, the jaws ${(LOOK_JAW_M * 100).toFixed(0)} cm)`
    : b.low < DESK_MARGIN ? `aiming at ${name} would take the gripper under the desk margin` : '';
  return b;
}
/* The pose that puts the tool point at `target` (world, metres), from `from` (default: the commanded or shown pose).
   down: weight of "jaws straight down" (0 = position only). Returns { pose, err (m), tilt (deg from straight down) }. */
export function solveIK(target, { from, down = 1 } = {}) {
  if (!A.ready || !A.fk) return null;
  place(); A.root.updateMatrixWorld(true);
  const M = A.robot.matrixWorld.clone(), base = from || (A.motion.armed && A.motion.cmd ? { ...A.motion.cmd } : { ...A.rad });
  const W = 0.08 * down, mk = desk => q => {          // position, jaws down, and (desk) no part under the desk margin
    const t = toolAt(q, M), r = [t.p[0] - target[0], t.p[1] - target[1], t.p[2] - target[2], W * (t.dir[2] + 1)];
    if (desk) r.push(3 * Math.max(0, DESK_MARGIN + 0.008 - lowestPoint(q)));
    return r;
  };
  const seeds = [clampIK({ ...base })];
  for (const pan of [base.shoulder_pan, 0, -0.7, 0.7]) for (const [l, e, w] of [[0, 0, 0], [-0.6, 0.6, 0.9], [0.4, -0.3, 0.9], [-0.3, 0.9, 1.2]]) seeds.push(clampIK({ ...base, shoulder_pan: pan, shoulder_lift: l, elbow_flex: e, wrist_flex: w }));
  let best = null; const score = o => o.err + 0.0005 * o.tilt + (o.low < DESK_MARGIN ? 1 : 0);
  for (const seed of seeds) {
    let q = descend(seed, mk(false));                 // first freely, then (if it goes under the desk margin) with the desk
    if (lowestPoint(q) < DESK_MARGIN + 0.005) q = descend(q, mk(true));
    const t = toolAt(q, M), err = Math.hypot(t.p[0] - target[0], t.p[1] - target[1], t.p[2] - target[2]);
    const out = { pose: q, err, tilt: Math.acos(Math.max(-1, Math.min(1, -t.dir[2]))) * 180 / Math.PI, tool: t.p, low: lowestPoint(q) };
    if (!best || score(out) < score(best)) best = out;
    if (best.err < 0.004 && best.tilt < 8 && best.low >= DESK_MARGIN) break;
  }
  return best;
}
/* One pose that reaches `p` (raised as needed so no part of the arm goes under the desk margin), or an error (its
   missBy: how far off the nearest pose is, m). The jaws straight down first; when that misses by more than tol, with
   less of "jaws down" (0.3, then position only): the IK's jaws-down term costs as much as 2-3 cm of position at the
   edge of reach and near the base, so a pose with the jaws tilted further reached points refused as "out of reach
   (2-3 cm)" (Joel, 6 Dec: "10 cm above cat 618 is out of reach (the nearest the gripper gets is 3 cm away)"). */
function reachPose(p, from, what, tol = 0.02) {   // tol: how far off the point may be (a place to look from need not be exact)
  let worst = null;
  for (const down of [1, 0.3, 0]) {
    let q = null, z = p[2];
    for (let k = 0; k < 6; k++) {
      q = solveIK([p[0], p[1], z], { from, down });
      if (!q) throw new Error('the arm is not drawn yet');
      const low = lowestPoint(q.pose);
      if (low >= DESK_MARGIN + 0.005) break;
      z += DESK_MARGIN + 0.008 - low;
    }
    const miss = Math.hypot(q.tool[0] - p[0], q.tool[1] - p[1]), raised = q.tool[2] - p[2];   // measured on the solved pose
    const off = Math.max(miss, Math.abs(Math.min(0, raised)), q.err - Math.max(0, z - p[2]));
    let why = '';
    if (miss > tol || raised < -tol || q.err > tol + Math.max(0, z - p[2])) why = `${what} is out of reach (the nearest the gripper gets is ${(off * 100).toFixed(0)} cm away)`;
    else if (lowestPoint(q.pose) < DESK_MARGIN) why = `${what} would take the gripper under the desk margin`;
    if (!why) return { ...q, raised: Math.max(0, raised) };
    if (!worst || off < worst.off) worst = { why, off };
    if (off > 0.06) break;                            // far out of reach: tilting the jaws does not bring it 6 cm nearer
  }
  const e = new Error(worst.why); e.missBy = worst.off; throw e;
}
/* The waypoint half way down from the hover a to the grasp g (each reachPose's): the point between them, else (near the
   base, where both ends are reached but the point between is not: review of 7 Dec, "half way down to toy is out of
   reach (2-3 cm)") the pose half way between the two in joint angles, which is where the arm passes going straight from
   one to the other, when that keeps every part above the desk margin and the jaws within 3 cm of the line between. */
function midPose(p, a, g, what) {
  try { return reachPose(p, a.pose, what); }
  catch (e) {
    if (/not drawn/.test(e.message)) throw e;
    const q = { ...a.pose }; for (const j of IK_J) q[j] = (a.pose[j] + g.pose[j]) / 2;
    const t = toolAt(q, A.robot.matrixWorld.clone()).p, u = a.tool, v = g.tool, d = [v[0] - u[0], v[1] - u[1], v[2] - u[2]], n2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] || 1e-9;
    const k = Math.max(0, Math.min(1, ((t[0] - u[0]) * d[0] + (t[1] - u[1]) * d[1] + (t[2] - u[2]) * d[2]) / n2));
    const off = Math.hypot(t[0] - u[0] - k * d[0], t[1] - u[1] - k * d[1], t[2] - u[2] - k * d[2]);
    if (off > 0.03 || lowestPoint(q) < DESK_MARGIN) throw e;
    return { pose: q, tool: t, err: off, raised: 0 };
  }
}
/* The first place of a list ([point, what]) the gripper reaches, nearest the wanted one first: a target near the edge
   of reach is still reached from a little lower (or from the side). Throws, when none works, the error of the place it
   came nearest to (the first place's when they tie). */
function reachFirst(cands, from, tol) {
  let err = null;
  for (const [p, what] of cands) {
    try { return { ...reachPose(p, from, what, tol), what, p }; }
    catch (e) { if (/not drawn/.test(e.message)) throw e; if (!err || (e.missBy ?? 1) < (err.missBy ?? 1) - 0.005) err = e; }
  }
  throw err;
}
/* A skill and its target ({ id, position: [x, y, z] centre, size: [sx, sy, sz], support?: z of the surface under it,
   measured by the 8x8 sensor }) as a list of steps
   { label, pose, grip: 'open' | 'close' | 'keep', expect?: target top (the 8x8 stop expects it there) }.
   opt.preview: plan it even while the gripper is fixed, only to show the steps (the Ask row; never started). */
export function planSkill(skill, target, opt) {
  const m = A.motion; if (!A.ready) throw new Error('the arm is not drawn yet');
  if (!SKILLS[skill]) throw new Error(`no skill "${skill}"`);
  if (SKILL_MODES[skill]) return { skill, steps: [], mode: SKILL_MODES[skill] };   // no poses: the page starts the mode (startMode)
  const from = m.armed && m.cmd ? { ...m.cmd } : { ...A.rad }, [glo, ghi] = ikLimits('gripper'), open = glo + GRIP_OPEN * (ghi - glo);
  const needT = ['pick_up', 'look_at', 'follow', 'verify'].includes(skill);
  if (needT && !(target && target.position)) throw new Error(`${skill} needs a target with a position`);
  if (GRIP_SKILLS.includes(skill) && !(opt && opt.preview)) { const why = gripFixedWhy(skill); if (why) { const e = new Error(why); e.code = 'gripper-fixed'; throw e; } }
  const deskZ = baseNow().b[3] || 0, name = target ? target.id || 'the target' : 'the table';
  place(); A.root.updateMatrixWorld(true);
  const Minv = A.robot.matrixWorld.clone().invert(), local = p => { const v = A.host.W3(p).applyMatrix4(Minv); return [v.x, v.y, v.z]; };   // the 8x8 expectation, in the arm's own frame
  const h = (target && target.size && target.size[2]) || 0.06, sup = target && target.position && target.support != null && target.support < target.position[2] ? target.support : null;
  const top = target && target.position ? [target.position[0], target.position[1], target.position[2] + h / 2] : null;
  if (top && sup != null) top[2] = Math.max(target.position[2], Math.min(top[2], sup + h));   // it stands on the measured surface: no taller than its height above it
  const above = (dz, what) => [[top[0], top[1], top[2] + dz], `${(dz * 100).toFixed(0)} cm above ${what}`];
  const steps = [];
  if (skill === 'stop') return { skill, steps };
  if (skill === 'go_home') { if (!m.home) throw new Error('arm first'); return { skill, steps: [{ label: 'home', pose: { ...m.home, gripper: from.gripper }, grip: 'keep' }] }; }   // the gripper stays as it is (a held object stays held)
  if (skill === 'open_gripper') return { skill, steps: [{ label: 'open', pose: { ...from, gripper: open }, grip: 'open' }] };
  if (skill === 'look_at' || skill === 'follow' || skill === 'verify') {   // verify: look_at's aim; the page measures there (index.html)
    // the camera on the target's middle (inside its measured extent when the surface under it is known), at least
    // LOOK_M from its side (the jaws LOOK_JAW_M); when the arm cannot (too close to step back, the middle below the arm's own base), on the
    // middle of its upper half, then on its top: still looking at it
    const p = target.position, c = sup != null ? [p[0], p[1], Math.min(sup + h, Math.max(sup, p[2]))] : p.slice();
    const sx = target.size ? target.size[0] / 2 : 0.03, sy = target.size ? target.size[1] / 2 : 0.03, side = Math.min(sx, sy), hi = Math.max(c[2], top[2]);
    const box = [[p[0] - sx, p[1] - sy, sup != null ? sup : hi - h], [p[0] + sx, p[1] + sy, hi]];   // what the camera keeps LOOK_M from, the jaws LOOK_JAW_M
    let a = null, err = null;
    for (const [q, sd] of [[c, side], [[c[0], c[1], (c[2] + hi) / 2], side], [[c[0], c[1], hi], 0.01]]) {
      try { a = aimPose(q, sd, box, from, name); break; } catch (e) { if (/not drawn|no wrist camera/.test(e.message)) throw e; err = err || e; }
    }
    if (!a) throw err;
    return { skill, steps: [{ label: `aim the camera at ${name}`, pose: { ...from, ...a.pose }, grip: 'keep', track: skill === 'follow' }], aim: a.aim, camDist: a.dist, camClear: a.clear, jawClear: a.jawClear };
  }
  if (skill === 'pick_up') {
    if (A.holding && m.armed) throw new Error('the gripper already holds something: put it down (or open the gripper) first');
    const gz = Math.max(deskZ + 0.01, sup != null ? sup + 0.015 : -Infinity, top[2] - Math.min(0.035, h / 2));
    // the hover: straight above it (10, 7, 5, 3.5 cm), else from a little further out from the base (near the base the
    // elbow cannot fold enough to hold the jaws high over it, though it reaches the grasp itself: Joel's "10 cm above
    // cat 618 is out of reach (3 cm)" of 6 Dec, a toy about 12 cm from the base)
    const b0 = baseNow().b, rx = top[0] - b0[0], ry = top[1] - b0[1], rn = Math.hypot(rx, ry) || 1, ux = rx / rn, uy = ry / rn;
    const side = [[0.07, 0.04], [0.05, 0.06], [0.035, 0.08]].map(([dz, r]) => [[top[0] + ux * r, top[1] + uy * r, top[2] + dz], `${(dz * 100).toFixed(0)} cm above ${name}, ${(r * 100).toFixed(0)} cm further out`]);
    let a, g;
    const where = `${name} is ${(rn * 100).toFixed(0)} cm from the arm's base, its top ${((top[2] - deskZ) * 100).toFixed(0)} cm above the desk`;
    const hovers = [...[HOVER_M, 0.07, 0.05, 0.035].map(dz => above(dz, name)), ...side], hk = hovers.findIndex(c => c[1] === target.hoverFirst);
    if (hk > 0) hovers.unshift(...hovers.splice(hk, 1));   // the page's hint: the hover that worked for it a moment ago (each refused one costs about 0.1 s)
    try { a = reachFirst(hovers, from); }
    catch (e) { if (/not drawn/.test(e.message)) throw e; throw new Error(`${e.message}: ${where} (pick_up needs the jaws within 2 cm of a hover point 3.5-10 cm above it)`); }
    const hz = a.tool[2];                              // the hover height reached
    try { g = reachPose([top[0], top[1], gz], a.pose, name); }
    catch (e) { if (/not drawn/.test(e.message)) throw e; throw new Error(`${e.message}: ${where} (the jaws reach above it but not down to where they would close on it)`); }
    if (g.raised > Math.min(0.03, h / 2)) throw new Error(`${name} is too low to grasp: the jaws would stop ${(g.raised * 100).toFixed(0)} cm above where they should close (the desk margin)`);
    const mid = midPose([(top[0] + a.p[0]) / 2, (top[1] + a.p[1]) / 2, (gz + hz) / 2], a, g, `half way down to ${name}`);
    const l = reachFirst([...[LIFT_M, 0.07, 0.05].map(dz => [[top[0], top[1], gz + dz], `${(dz * 100).toFixed(0)} cm above where it grasps`]), [a.p, 'back up to where it came down from']], g.pose);   // near the base: back up the way it came
    const ex = local(top), atU = local(target.position);
    steps.push({ label: 'open', pose: { ...from, gripper: open }, grip: 'open' },
      { label: a.what, pose: { ...from, ...a.pose, gripper: open }, grip: 'open' },
      { label: `down to ${name}`, pose: { ...from, ...mid.pose, gripper: open }, grip: 'open', expect: ex, atU, via: true },
      { label: `down to ${name}`, pose: { ...from, ...g.pose, gripper: open }, grip: 'open', expect: ex },
      { label: 'close', pose: { ...from, ...g.pose, gripper: glo }, grip: 'close', expect: ex },
      { label: 'lift', pose: { ...from, ...mid.pose, gripper: glo }, grip: 'keep', expect: ex, via: true },
      { label: 'lift', pose: { ...from, ...l.pose, gripper: glo }, grip: 'keep', expect: ex });
    return { skill, steps, tilt: g.tilt };
  }
  if (skill === 'put_down') {
    const here = toolAt(from, (place(), A.root.updateMatrixWorld(true), A.robot.matrixWorld.clone())).p;
    const at = top ? [top[0], top[1], top[2] + 0.05] : [here[0], here[1], deskZ + 0.07];
    const a = reachFirst([HOVER_M, 0.07, 0.05].map(dz => [[at[0], at[1], at[2] + dz], `above ${name}`]), from), d = reachPose(at, a.pose, name);
    const ex = local(top || [at[0], at[1], deskZ]), atU = target && target.position ? local(target.position) : null;
    steps.push({ label: `above ${name}`, pose: { ...from, ...a.pose }, grip: 'keep' }, { label: `down to ${name}`, pose: { ...from, ...d.pose }, grip: 'keep', expect: ex, atU },
      { label: 'open', pose: { ...from, ...d.pose, gripper: open }, grip: 'open', expect: ex }, { label: 'up', pose: { ...from, ...a.pose, gripper: open }, grip: 'keep', expect: ex });
    return { skill, steps };
  }
  return { skill, steps };
}
/* Run a plan (planSkill's) as the 'skill' mode: the same start checks as any mode. getTarget (optional) gives the
   target's current position for follow. */
export function startSkill(plan, getTarget) {
  if (!plan || !plan.steps) throw new Error('no plan');
  if (plan.skill === 'stop') { hold('stop (asked)'); return; }
  if (plan.mode) { startMode(plan.mode); return; }    // look_around, explore, find: the mode, with its own checks
  const m0 = A.motion;
  // the gripper fixed (8x8 stop on, no sweep): no step may open, close or move it, however long ago the plan was made
  // (planSkill checks too, but the page starts a plan a tick or more later, and the 8x8 stop may be switched on meanwhile)
  if (m0.armed && !gripperFree() && plan.steps.some(s => s.grip === 'open' || s.grip === 'close' || (s.pose && s.pose.gripper != null && m0.cmd && Math.abs(s.pose.gripper - m0.cmd.gripper) > GRIP_SAME_RAD))) {
    const e = new Error(gripFixedWhy(plan.skill)); e.code = 'gripper-fixed'; throw e;
  }
  let sf = checkStart('skill'); const m = A.motion;
  if (m.mode === 'sweep') { hold('gripper sweep cut short by a skill'); sf = checkStart('skill'); }
  m.need = { hands: !!sf.handLive, people: !!sf.peopleLive };
  m.mode = 'skill'; m.reason = ''; m.fault = ''; m.skillId = (m.skillId || 0) + 1; markStart(plan.skill);
  m.script = { i: 0, t0: now(), ts: now(), start: { ...m.cmd }, name: plan.skill, steps: plan.steps.map(s => ({ ...s, pose: { ...s.pose } })), getTarget, expect: null };
  mlog(`start: ${plan.skill} (${plan.steps.map(s => s.label).join(' → ')}; ${stopsSay(m.need)})`);
}
/* What the 8x8 sensor may see without holding: the target a skill step reaches for (script.expect), what the jaws hold
   (A.heldNear, from the grasp until it is let go) and, for the rest of that skill, what they just let go. The 8x8 stop then holds only for what is nearer than the nearest of
   these, and does not count the gripper hidden behind them (blind). */
function expectedNear() {
  const m = A.motion, xs = [];
  if (m.mode === 'skill' && m.script && m.script.expect != null) xs.push(m.script.expect);
  if (m.mode === 'skill' && m.script && m.script.releasedNear != null) xs.push(m.script.releasedNear);   // just let go: it is still under the jaws
  if (A.holding && A.heldNear != null) xs.push(A.heldNear);
  return xs.length ? Math.min(...xs) : null;
}
function toLocal(p) { place(); A.root.updateMatrixWorld(true); const v = A.host.W3(p).applyMatrix4(A.robot.matrixWorld.clone().invert()); return [v.x, v.y, v.z]; }
// where the 8x8 sensor is (beside the wrist camera) to the target's top: the 8x8 stop holds only for what is nearer
function expectNear(topU, present) {                 // both in the arm's own frame (URDF), from the measured pose
  const cam = A.fk && A.fk.links.wrist_camera_link; if (!cam) return null;
  fkPose(present); const v = new THREE.Vector3(); cam.getWorldPosition(v);
  return Math.hypot(v.x - topU[0], v.y - topU[1], v.z - topU[2]);
}
function skillStep(present, sf) {
  const m = A.motion, s = m.script, deg = Math.PI / 180, st = s.steps[s.i];
  if (!st) { mlog(`${s.name} done${A.holding ? ' (holding something)' : ''}`); m.skillDone = m.skillId; m.mode = null; m.script = null; m.reason = ''; return; }
  if (s.entered !== s.i) {                                           // a step that reaches for the target: is it still where it was planned?
    s.entered = s.i; markStart(`${s.name}: ${st.label}`);
    if (st.atU && s.getTarget) {
      const t = s.getTarget();
      if (!t || !t.position) { hold(`${s.name}: the target is no longer in the scene: ask again`); return; }
      const u = toLocal(t.position), d = Math.hypot(u[0] - st.atU[0], u[1] - st.atU[1], u[2] - st.atU[2]);
      if (d > 0.04) { hold(`${s.name}: the target moved ${(d * 100).toFixed(0)} cm since it was planned: ask again`); return; }
    }
  }
  if (st.track && s.getTarget && now() - (s.tr || 0) > 500) {        // follow: aim again when the target moved 2 cm
    s.tr = now(); const t = s.getTarget();
    if (t && t.position && (!s.last || Math.hypot(t.position[0] - s.last[0], t.position[1] - s.last[1], t.position[2] - s.last[2]) > 0.02)) {
      s.last = t.position.slice();
      try { const p = planSkill('look_at', t); st.pose = p.steps[0].pose; } catch (e) { hold(`follow: ${e.message}`); return; }
    }
  }
  if (st.grip === 'keep' && (s.held != null || (A.holding && A.heldGrip != null))) st.pose.gripper = s.held != null ? s.held : A.heldGrip;
  m.target = { ...st.pose };
  if (st.grip === 'close') m.target.gripper = Math.max(st.pose.gripper, present.gripper - 12 * deg);   // never more than 12° past the jaws (the 30° lag hold)
  s.expect = st.expect ? expectNear(st.expect, present) : null;
  const cmdThere = !JOINTS.some(j => Math.abs(m.cmd[j] - m.target[j]) > 1e-6);
  if (!cmdThere) s.t0 = now();                                       // the clock starts once the command is there
  if (st.track && IK_J.every(j => Math.abs(present[j] - st.pose[j]) < 3 * deg)) s.ts = now();   // follow: at its aim, so the clock restarts
  if (now() - s.ts > SKILL_STEP_MS) { hold(`${s.name}: "${st.label}" not reached in ${SKILL_STEP_MS / 1000} s`); return; }
  if (st.track) return;                                              // follow goes on until stopped
  let done = st.via ? cmdThere : IK_J.every(j => Math.abs(present[j] - st.pose[j]) < 3 * deg) || now() - s.t0 > 1000;   // a waypoint: on as soon as the command is there
  if (st.grip === 'close') {                                         // closing: done when shut, or held by something (stalled 0.6 s)
    if (!s.mv || Math.abs(present.gripper - s.mv.g) > 0.5 * deg) s.mv = { g: present.gripper, t: now() };
    const shut = Math.abs(present.gripper - st.pose.gripper) < 3 * deg, stalled = !shut && now() - s.mv.t > 600 && m.cmd.gripper < present.gripper - 4 * deg;
    if (stalled) {
      s.held = Math.max(st.pose.gripper, present.gripper - 8 * deg); st.pose.gripper = s.held;
      const e = st.expect ? expectNear(st.expect, present) : null, seen = sf && sf.tofNear != null ? sf.tofNear : Infinity;   // what the 8x8 sees of it from now on
      A.holding = true; A.heldGrip = s.held; A.heldNear = Math.min(e != null ? e : Infinity, seen); if (!isFinite(A.heldNear)) A.heldNear = 0.08;
      mlog(`${s.name}: the jaws stopped on something at ${(present.gripper / deg).toFixed(0)}°: holding it`);
    } else if (shut) { s.held = null; A.holding = false; A.heldNear = null; A.heldGrip = null; mlog(`${s.name}: the jaws closed on nothing (missed?)`); }
    done = stalled || shut;
  } else if (st.grip === 'open') {
    done = done && Math.abs(present.gripper - st.pose.gripper) < 4 * deg;
    if (done && A.holding) { s.releasedNear = A.heldNear; A.holding = false; A.heldNear = null; A.heldGrip = null; s.held = null; }   // let go
  }
  if (done) { s.i++; s.ts = now(); s.t0 = now(); s.mv = null; }
}
function servoError(e) {                               // STS status byte
  const n = [[1, 'low or high voltage'], [2, 'an angle sensor fault'], [4, 'overheating'], [8, 'overcurrent'], [32, 'overload']].filter(([b]) => e & b).map(([, t]) => t);
  return n.length ? n.join(', ') : `error 0x${e.toString(16)}`;
}
function mlog(s) { const m = A.motion; m.log.push(`${new Date().toLocaleTimeString()} ${s}`); if (m.log.length > 20) m.log.shift(); }
export function allowMotion(on) { A.motion.allowed = !!on; if (!on && (A.motion.arming || A.motion.pending)) A.motion.abort = 'Allow motion unticked'; if (!on && A.motion.armed) disarm('motion not allowed any more'); }
async function readPositions() {                      // one sweep, sign-magnitude decoded; throws on a missing or odd reading
  const raw = [];
  for (let k = 0; k < 6; k++) {
    const p = await txrx(readPacket(IDS[k], 56, 2), IDS[k], 2); if (!p) throw new Error(`servo ${IDS[k]} (${JOINTS[k]}) does not answer`);
    const v = pos15(p); if (!(v >= 0 && v <= 4095)) throw new Error(`servo ${IDS[k]} (${JOINTS[k]}) reads ${v}, outside 0-4095: power-cycle it before moving`);
    raw.push(v);
  }
  return raw;
}
export function armMotion() {
  const m = A.motion;
  if (!m.allowed) return Promise.reject(new Error('tick "Allow motion" first'));
  if (A.src !== 'usb' || !A.port) return Promise.reject(new Error('connect the arm over USB first'));
  if (!A.pcal) return Promise.reject(new Error('the arm needs a calibration first (Check servos reads it from the arm)'));
  if (m.armed || m.arming || m.pending) return Promise.reject(new Error('already armed or arming'));
  for (const j of JOINTS) if (crossesSeam(A.pcal.joints[j])) return Promise.reject(new Error(`${j}'s range crosses the servo's 0/4095 seam, so a goal could send it the long way round: calibrate with LeRobot first (it centres each range with a homing offset)`));
  m.abort = null; m.pending = true;
  return job(async () => { try {
    if (m.abort || !m.allowed) throw new Error(`arming cancelled: ${m.abort || 'Allow motion unticked'}`);
    const raw = await readPositions(), prevTq = [];
    JOINTS.forEach((j, k) => {                        // inside the calibrated range (with 3 % slack), or refuse
      const c = A.pcal.joints[j], d = wrap(raw[k] - c.mid), slack = 0.03 * (c.dmax - c.dmin);
      if (j !== 'wrist_roll' && (d < c.dmin - slack || d > c.dmax + slack)) throw new Error(`${j} reads ${raw[k]}, outside its calibrated range: recalibrate or power-cycle before moving`);
      if (j === 'wrist_roll') {                         // a whole-turn roll is always "in range": near the seam it is outside the URDF's limits,
        const a = rawToRad(j, raw[k]), [lo, hi] = A.limits[j];   // where the drawn arm and the desk check would not match it
        if (!(a >= lo && a <= hi)) throw new Error(`the wrist roll reads ${raw[k]} (${Math.round(a * 180 / Math.PI)}°), past the arm model's ${Math.round(lo * 180 / Math.PI)}..${Math.round(hi * 180 / Math.PI)}°: turn it back towards the middle by hand, then arm`);
      }
    });
    for (let k = 0; k < 6; k++) {                     // each servo's torque and cap now (to put back if arming fails), its error bits
      const p = await txrx(readPacket(IDS[k], 40, 10), IDS[k], 10); if (!p) throw new Error(`servo ${IDS[k]} (${JOINTS[k]}) does not answer`);
      if (p.err) throw new Error(`servo ${IDS[k]} (${JOINTS[k]}) reports ${servoError(p.err)}: fix that before moving`);
      const lim = p.data[8] | (p.data[9] << 8);
      // holding already at a higher cap: lowering it to 30 % could let the arm sag, then drop. Release first.
      if (p.data[0] && lim > TORQUE_LIMIT) throw new Error(`servo ${IDS[k]} (${JOINTS[k]}) is already holding with torque on at a cap of ${Math.round(lim / 10)} %: hold the arm, Release (torque off), then arm`);
      prevTq.push(p.data[0] ? 1 : 0);
    }
    const write = async (id, addr, bytes, what) => { for (let t = 0; t < 2; t++) if (await txrx(writePacket(id, addr, bytes), id, 0, 30)) return; throw new Error(`servo ${id}: ${what} not confirmed`); };
    const cancelled = () => { if (m.abort) throw new Error(`arming cancelled: ${m.abort}`); };
    m.arming = true; let fault = 0;
    try {
      for (const id of IDS) { await write(id, 48, [TORQUE_LIMIT & 0xFF, TORQUE_LIMIT >> 8], 'torque limit'); await write(id, 41, [ACCEL], 'acceleration'); }
      cancelled();
      for (let t = 0; ; t++) {                        // goal = where it is (no jump), read back before torque on
        await txrx(syncWriteGoalsPacket(IDS, raw), 0xFE, 0);
        const g = []; for (let k = 0; k < 6; k++) { const p = await txrx(readPacket(IDS[k], 42, 2), IDS[k], 2); g.push(p ? u16(p) & 0x0FFF : null); }
        if (g.every((v, k) => v === raw[k])) break;
        if (t >= 1) throw new Error(`goal not confirmed by servo ${IDS[g.findIndex((v, k) => v !== raw[k])]} before torque on`);
      }
      cancelled();
      for (const id of IDS) await write(id, 40, [1], 'torque on');
      for (let s = 0; s < 3; s++) {                   // watch: with goal = measured, nothing should move by itself
        await sleep(100); cancelled(); const r = await readPositions();
        const k = r.findIndex((v, i) => Math.abs(wrap(v - raw[i])) > WATCH_COUNTS);
        if (k >= 0) { fault = k + 1; throw new Error(`${JOINTS[k]} moved ${Math.abs(wrap(r[k] - raw[k]))} counts by itself after torque on: torque is off again on it and on every servo that was off before`); }
      }
      cancelled();
    } catch (e) {
      // put each servo back as it was (one that was holding keeps holding where it is); the joint that moved, off too
      m.arming = false;
      const unconf = [];
      for (let k = 0; k < 6; k++) if (!prevTq[k] || fault === k + 1) { if (!await txrx(torqueOffPacket(IDS[k]), IDS[k], 0, 30).catch(() => null)) unconf.push(IDS[k]); }
      m.torqueOn = prevTq.some(Boolean) || unconf.length > 0;
      throw new Error(`${e.message}${!fault && prevTq.some(Boolean) ? ' (servos that had torque on before keep holding)' : ''}${unconf.length ? `; torque off NOT confirmed by servo(s) ${unconf.join(', ')}: switch the arm's power off` : ''}`);
    }
    m.arming = false; m.armed = true; m.torqueOn = true; A.caps = []; A.servoErr.fill(0); m.armedAt = now(); m.reason = ''; m.fault = ''; m.nears = []; m.mode = null; m.script = null; m.lastT = 0; m.missed = 0; m.need = null;
    m.cmd = Object.fromEntries(JOINTS.map((j, k) => [j, rawToRad(j, raw[k])])); m.armGrip = m.cmd.gripper; m.gripMovedAt = null; m.home = { ...m.cmd }; A.holding = false; A.heldNear = null; A.heldGrip = null;   // where the 8x8 learns the gripper
    m.target = { ...m.cmd }; trailReset(m.cmd);
    // the 8x8 learns the gripper now (only now); a mode starts only with this learning still in use
    const learned = A.host.tofBaseline ? A.host.tofBaseline() : -1, g0 = safetyNow();
    m.tofLearnId = (learned >= 0 || testSafety) && g0.tofLive && g0.tofLearnId && !g0.tofLearnAuto ? g0.tofLearnId : null;   // testSafety: simulated tests (it already overrides every stop)
    mlog(`armed: holding the measured pose${m.tofLearnId ? `; the 8x8 stop watches ${g0.tofRegion === 'narrow' && g0.tofStopN != null ? `${g0.tofStopN} zones in the centre in front of the jaws (${g0.tofWatched} of the whole view clear for 3 s; not the gripper's ${learned} or the 2 zones round them)` : `${g0.tofWatched} zones (clear for 3 s; not the gripper's ${learned} or the ${g0.tofEdge || 0} at its edge)`}` : `; the 8x8 learned nothing (not reporting)${stopOn.tof ? ': arm again with it on to start a mode, or switch its stop off' : ''}`}`);
    const reuse = reuseSweep(); if (reuse) mlog(reuse);
    return true;
  } finally { m.pending = false; } }).finally(() => { m.pending = false; });   // also when the job never ran (disconnected)
}
// fault: the hold is a fault of the arm itself (a joint blocked or overloaded, a servo not answering), which backOff
// does not move out of. It stays through any later hold (STOP, Space, the page losing focus, an 8x8 reading: none of
// them makes the way back clear); only a motion that starts (a mode, a Move click, a skill) or arming again clears it.
export function hold(reason = 'stop', fault = false) {   // the commanded pose stops where it is; torque stays on
  const m = A.motion; if (!m.armed) return;
  const was = m.mode, t = now();
  m.holds = (m.holds || 0) + 1;     // every hold counts, also one with the same reason as the last (the page's Ask row: a hold ends its plan)
  const need = m.need;
  endSweep(); m.mode = null; m.script = null; m.need = null; m.reason = reason; if (fault) m.fault = reason;
  m.target = m.cmd ? { ...m.cmd } : { ...A.rad };
  mlog(`hold: ${reason}`);
  // fix14 (Joel, 7 Dec: "once there is no human it goes back to exploring"): Explore held by a person in the keep-out
  // or a hand at the gripper resumes by itself once the webcam has seen no person and no hand for RESUME_CLEAR_MS.
  // Any other hold (STOP, Space, Esc, the 8x8 sensor, the tab or focus lost, a servo) cancels that, as does any other start.
  if (PEOPLE_HOLD.test(reason) && (was === 'explore' || m.resume)) {
    if (!m.resume) { m.resume = { mode: 'explore', clear: null, need: need || {} }; mlog(`explore resumes by itself ${RESUME_CLEAR_MS / 1000} s after no person or hand is in view (STOP or Esc cancels)`); }
    else m.resume.clear = null;
  } else m.resume = null;
  holdSaid(reason, was, t);
}
/* The page's stop flash (index.html, round 14): fn(reason, { mode, t }) runs the moment a hold stops a motion (t:
   performance.now() when the hold began), after the hold is in place; not when a mode ends by itself or is cut short
   by the next start. Whatever fn does, the hold stands. */
let onHoldFn = null;
export function onHold(fn) { onHoldFn = typeof fn === 'function' ? fn : null; }
const NOT_A_STOP = /^look around done$|^found | cut short (by|to back off)/;   // find ends its own Look around with hold('found <id>')
const PEOPLE_HOLD = /^a person inside the arm's keep-out|^a hand [\d.]+ m from the gripper/, RESUME_CLEAR_MS = 3000;
function resumeCheck(sf) {         // fix14: held Explore, waiting for the view to clear (motionTick, nothing running)
  const m = A.motion, r = m.resume;
  const clear = !!sf.peopleLive && sf.peopleInView === 0 && !sf.personInReach && !sf.handsInView && sf.hand == null && (!r.need.hands || !!sf.handLive);
  if (!clear) { r.clear = null; return; }
  if (r.clear == null) { r.clear = now(); return; }
  if (now() - r.clear < RESUME_CLEAR_MS) return;
  m.resume = null;
  try { startMode(r.mode); mlog(`no person or hand in view for ${RESUME_CLEAR_MS / 1000} s: ${r.mode} resumes`); }
  catch (e) { mlog(`${r.mode} did not resume: ${e.message}`); }
}
function holdSaid(reason, mode, t) { if (onHoldFn && mode && !NOT_A_STOP.test(reason)) { try { onHoldFn(reason, { mode, t }); } catch (_) { /* the flash only */ } } }
export function disarm(reason = 'disarmed') { const m = A.motion; if (!m.armed) return; hold(reason); m.armed = false; mlog(`${reason} (torque stays on, holding the last pose)`); }
// Torque off on every servo. Goals stop first (a goal write would switch torque back on). Returns which servos confirmed.
export async function releaseMotion() { const m = A.motion; endSweep(); m.armed = false; m.mode = null; m.script = null; m.need = null; const ok = await releaseTorque(); mlog(ok.every(Boolean) ? 'released: torque off' : `release NOT confirmed by servo(s) ${IDS.filter((_, k) => !ok[k]).join(', ')}`); return ok; }
export function cancelArming(why = 'stopped') { const m = A.motion; if (m.arming || m.pending) m.abort = why; }
export function setSpeed(degPerS) { A.motion.maxDegPerS = Math.max(3, Math.min(45, degPerS)); }
function safetyNow() { return testSafety || (A.host.safety ? A.host.safety() : {}); }
/* The three sensor stops, each of which the operator can switch off for a live test (all on when the page loads; the
   page shows a banner while any is off). A stop that is off is not checked at all: not to start, not while moving. */
const STOP_NAMES = { tof: 'the 8x8 sensor', hand: 'hands at the wrist', people: 'people in reach' };
const stopOn = { tof: true, hand: true, people: true };
export function setStop(k, on) {
  if (!(k in stopOn) || stopOn[k] === !!on) return;
  stopOn[k] = !!on; mlog(`stop ${on ? 'on' : 'OFF'}: ${STOP_NAMES[k]}`);
  const m = A.motion, sf = eff(safetyNow());
  if ((k === 'tof' || k === 'hand') && !on && m.mode === 'wristfollow') { hold(`the ${STOP_NAMES[k]} stop was switched off: Follow hand needs it on`); return; }
  if (k === 'tof' && !on && m.mode === 'sweep') { hold('the 8x8 stop was switched off mid-sweep: the gripper sweep needs it on, so it does not count'); return; }
  if (k === 'tof' && on && m.mode) { hold('the 8x8 stop was switched on mid-run: start again so its checks run'); return; }   // its start checks and the gripper lock apply from the next start
  if (m.need) { if (k === 'hand') m.need.hands = !!sf.handLive; if (k === 'people') m.need.people = !!sf.peopleLive; }   // switched on mid-run: kept to while it works
}
export function stops() { return { ...stopOn }; }
function eff(sf) {                                   // what the motion sees: the stops that are off report nothing
  const o = { ...sf };
  if (!stopOn.tof) { o.tofNear = null; o.tofNearZone = null; }
  if (!stopOn.hand) { o.hand = null; o.handLive = false; o.handDist = null; o.handBox = null; }
  if (!stopOn.people) { o.personInReach = null; o.peopleLive = false; }
  return o;
}
/* Which 8x8 zone gave the nearest reading (tof.js guard().nearZone, passed on by the host as tofNearZone): its row and
   column on the heat map, counted from 1 (ix, iy: the picture, orientation applied, as the page draws it; the sensor's
   own row and column only when the host gives no picture place), and whether it sits beside the jaw, so a hold says
   where to look. '' when the host has none. kind 'edge' is any zone with a floor (something within 20 cm there at
   arming, or the sweep): beside the jaw it is the jaw's edge, elsewhere something that was already there, now nearer. */
function zoneSay(sf) {
  const z = sf.tofNearZone || sf.nearZone;
  if (!z || !Number.isInteger(z.row) || !Number.isInteger(z.col)) return '';
  const pic = Number.isInteger(z.ix) && Number.isInteger(z.iy), at = pic ? `heat map row ${z.iy + 1}, column ${z.ix + 1}` : `sensor zone ${z.row},${z.col}`;
  return ` (${at}${z.besideJaw ? ', beside the jaw' : z.kind === 'gripper' ? ', a jaw zone' : z.kind === 'edge' ? ', nearer than it read at arming' : ''})`;
}
function stopsSay(need) {
  const on = [stopOn.tof ? '8x8 sensor' : null, need.hands ? 'hands at the wrist' : null, need.people ? 'people in reach' : null].filter(Boolean);
  const off = Object.keys(stopOn).filter(k => !stopOn[k]).map(k => STOP_NAMES[k]);
  return `stops: ${on.length ? on.join(', ') : 'none of the sensor stops'}${off.length ? `; OFF: ${off.join(', ')}` : ''}`;
}
// zones of the whole view clear at arming (tof.js MIN_WATCHED); zones the stop looks at (tof.js stopN: in the narrow
// region the gripper's zones and 2 rings round them are left out, so a gripper learned across the centre leaves few or
// none, and tof.js's palm rule needs 3); clearance to start
const TOF_MIN_WATCHED = 12, TOF_MIN_REGION = 3, START_CLEAR_M = 0.15;
// `gone` (tof.js): a gripper zone shows nothing at the start of its band. Only meaningful with the gripper exactly where it
// was at arming, and still for 1 s (the 8-frame window then has no frame with the jaw elsewhere).
const goneNow = sf => { const m = A.motion; return stopOn.tof && sf.tofGone > 0 && m.armGrip != null && Math.abs(m.cmd.gripper - m.armGrip) < 1e-6 && (m.gripMovedAt == null || now() - m.gripMovedAt > 1000); };
const GONE_SAY = sf => `something the 8x8 sensor learned as the gripper when the arm was armed has gone (${sf.tofGone} zone${sf.tofGone > 1 ? 's' : ''}: a hand held by the jaws, or in front of them, through the 3 s?)`;
function checkStart(mode) {
  const m = A.motion; if (!m.armed) throw new Error('arm first');
  if (m.arming || m.pending) throw new Error('still arming');
  const sf = eff(safetyNow());
  if (sf.hidden || sf.focused === false) throw new Error('the page must be in front and focused (so Space and Esc reach it)');
  if (mode === 'follow' && !sf.handTargetLive) throw new Error('Hand control needs the webcam running with hands on (World view card)');
  if (mode === 'wristfollow') {   // it relies on both stops: the hand it follows is in view on purpose
    if (!stopOn.tof) throw new Error('Follow hand needs the 8x8 stop on (it holds for anything within 20 cm of the 8x8 sensor, about 7 cm past the jaw tips): switch it on first');
    if (!stopOn.hand) throw new Error('Follow hand needs the hand stop on (it holds when the hand comes within 20 cm of the wrist camera, about 7 cm past the jaw tips): switch it on first');
    if (A.holding) throw new Error('Follow hand: put down what the jaws hold first (it holds for anything within 20 cm of the 8x8 sensor)');
    if (!sf.handLive) throw new Error('Follow hand needs the wrist camera running with hands on');
    if (!camJac(m.cmd)) throw new Error('Follow hand needs the arm model\'s wrist camera (to know which way to turn): turn the arm on in the 3D view');
  }
  if (mode === 'sweep' && !stopOn.tof) throw new Error('the gripper sweep teaches the 8x8 stop where the jaws go: switch that stop on first');
  if (mode === 'sweep' && m.sweptId && m.sweptId === m.tofLearnId && m.sweptHow !== 'reused') throw new Error("the jaws' path is already learned for this arming (one sweep per arming): Release and arm again to learn it afresh");
  if (mode === 'sweep' && stopOn.hand && !sf.handLive) throw new Error("the gripper sweep needs the wrist camera's hand stop working (while the jaws move, the 8x8 stop counts a hand beside them late): start the wrist camera with hands on, or switch the hand stop off for this test");
  if (stopOn.tof) {
    if (!sf.tofLive) throw new Error(`the 8x8 sensor on the wrist must be reporting: it is the close-range stop${sf.tofWhy ? ` (${sf.tofWhy})` : ''}; or switch the 8x8 stop off for this test`);
    // The 8x8 learned the gripper when the arm was armed; starting never re-learns it, so a hand (or anything) close
    // to the sensor now is an obstacle, not part of the gripper.
    if (!m.tofLearnId || sf.tofLearnId !== m.tofLearnId) throw new Error('the 8x8 sensor has not learned the gripper since the arm was armed (it was not reporting then, or it was reconnected since): Release, and arm again with the sensor reporting');
    if (!sf.tofGrip) throw new Error('when the arm was armed the 8x8 sensor did not see the gripper (on the wrist it always should): it may be covered, or not looking along the jaws. Fix that, Release, and arm again, or switch the 8x8 stop off for this test');
    const holdingNow = mode === 'skill' && A.holding && A.heldNear != null;   // what the jaws hold covers part of the view
    if (sf.tofBlind && !holdingNow) throw new Error('the 8x8 sensor no longer sees the gripper where it was at arming (covered, fogged or knocked?): clear it, then start; or switch the 8x8 stop off for this test');
    if (goneNow(sf)) throw new Error(`${GONE_SAY(sf)}: Release, and arm again with hands away from the gripper; or switch the 8x8 stop off for this test`);
    if (sf.tofParts > 1) throw new Error('when the arm was armed the 8x8 sensor saw something near it besides the gripper through the 3 s (a hand held there?): clear it, Release, and arm again; or switch the 8x8 stop off for this test');
    if (sf.tofWatched != null && sf.tofWatched < TOF_MIN_WATCHED && sf.tofRefl === false) throw new Error(`the 8x8 sensor reports no reflectance (the stock firmware), so the gripper's glare reads as objects and its stop could watch only ${sf.tofWatched} zones (it needs ${TOF_MIN_WATCHED}): flash the airqual firmware, or switch the 8x8 stop off for this test`);
    if (sf.tofWatched != null && sf.tofWatched < TOF_MIN_WATCHED) throw new Error(`when the arm was armed the 8x8 sensor had a clear view (nothing within 20 cm for 3 s) in only ${sf.tofWatched} zones, and its stop watches only those: it needs ${TOF_MIN_WATCHED}. Clear what is near the gripper, Release, and arm again, or switch the 8x8 stop off for this test`);
    if (sf.tofStopN != null && sf.tofStopN < TOF_MIN_REGION) throw new Error(`the 8x8 stop would watch ${sf.tofStopN ? `only ${sf.tofStopN} zone${sf.tofStopN === 1 ? '' : 's'}` : 'no zones'} in front of the jaws (it needs ${TOF_MIN_REGION}): at arming it learned the gripper across the centre of its view (a hand held there?). Clear it, Release, and arm again, or set the 8x8 stop to watch the whole view`);
    const clear = holdingNow ? Math.min(START_CLEAR_M, A.heldNear - 0.02) : START_CLEAR_M;
    if (sf.tofNear != null && sf.tofNear < clear) throw new Error(`something is ${sf.tofNear.toFixed(2)} m from the 8x8 sensor${zoneSay(sf)} (it must be ${(clear * 100).toFixed(0)} cm or more to start${holdingNow ? ', nearer than what the jaws hold' : ''}): clear it, or Back off, then start`);
  }
  const why = holdReason(sf, mode); if (why) throw new Error(`not started: ${why}`);
  return sf;
}
export function startMode(mode) {
  let sf = checkStart(mode); const m = A.motion;
  if (m.mode === 'sweep') { hold(`gripper sweep cut short by ${mode}`); sf = checkStart(mode); }   // undone: checked again against the floors that now apply
  if (mode === 'sweep' && A.host.tofSweep && A.host.tofSweep(true) < 0) throw new Error('the 8x8 sensor could not start the gripper sweep (one sweep per arming: Release and arm again to learn it afresh)');
  if (mode === 'sweep') { m.sweptId = null; m.sweptHow = null; m.sweepRec = null; m.sweepWhy = ''; }   // a new sweep replaces the last one (and a reused one); cut short, the gripper stays fixed
  m.need = { hands: !!sf.handLive, people: !!sf.peopleLive };   // stops working now must keep working
  m.mode = mode; m.reason = ''; m.fault = ''; m.script = { i: 0, t0: now(), start: { ...m.cmd } }; markStart(mode);
  mlog(`start: ${mode} (${stopsSay(m.need)})`);
}
/* One joint by deg degrees from where it is going (clicks add up), at the top speed, inside its soft limits; the same
   checks as a mode. The gripper: + opens. */
export function jog(joint, deg) {
  const m = A.motion; if (!JOINTS.includes(joint)) throw new Error(`no joint ${joint}`);
  let sf = checkStart('jog'), from = m.mode === 'jog' && m.target ? m.target : m.cmd; const [lo, hi] = softLimits(joint);
  if (joint === 'gripper' && !gripperFree()) throw new Error(`the gripper is fixed: press Learn gripper sweep (once after arming), then try again${GRIP_WHY()}`);
  // inside the soft limits; a joint that starts outside them (arming accepts a little slack) may only move back in
  const to = f => Math.max(Math.min(lo, f), Math.min(Math.max(hi, f), f + deg * Math.PI / 180));
  if (Math.abs(to(from[joint]) - from[joint]) < 1e-4) throw new Error(`${joint.replace('_', ' ')} is at its soft limit that way`);
  if (m.mode === 'sweep') { hold('gripper sweep cut short by a Move click'); sf = checkStart('jog'); from = m.cmd; }   // undone: checked again against the floors that now apply
  const t = to(from[joint]);
  if (m.mode !== 'jog') { m.need = { hands: !!sf.handLive, people: !!sf.peopleLive }; markStart('jog'); mlog(`jog (${stopsSay(m.need)})`); }   // clicks in a row are one motion
  m.mode = 'jog'; m.reason = ''; m.fault = ''; m.script = { t0: now(), start: { ...m.cmd } };
  m.target = { ...from, [joint]: t };
}
/* ---------- the way back ----------
   Since arming, the commanded pose leaves a crumb each time some arm joint has moved CRUMB_RAD from the last one, and
   each motion (a mode, a run of jog clicks, each step of a skill) marks the crumb it started from. backOff() retraces
   the crumbs, newest first, to where the last motion started: the path the arm just came along is the one way known to
   be clear, which is what gets it out of an 8x8 hold that refuses every other start ("freezing up"). It runs as mode
   'backoff' at BACK_DEG_S at most, with every stop on as for any mode, except that what held it may still be there:
   the 8x8 holds it only for something nearer than when it began (by BACK_NEARER_M), "when it began" being the nearest
   reading of the last NEAR0_MS (a held reading flickers: 0.086-0.116 m on 6 Dec with nothing moving). It does not
   start with the 8x8 covered (within COVERED_M in that time) or not seeing the gripper: it could not watch the way.
   Pressed again, it goes back one motion further, down to the pose the arm was armed in. */
const CRUMB_RAD = 1.5 * Math.PI / 180, TRAIL_MAX = 800, BACK_DEG_S = 6, BACK_NEARER_M = 0.015, NEAR0_MS = 1500, COVERED_M = 0.03;
const ARM_J = JOINTS.filter(j => j !== 'gripper');   // the gripper stays as it is while backing off
const poseOff = (a, b) => Math.max(...ARM_J.map(j => Math.abs(a[j] - b[j])));
function trailReset(pose) { const m = A.motion; m.trail = [{ ...pose }]; m.marks = [{ k: 0, label: 'arming' }]; }
function trailCut(n) { const m = A.motion; m.trail.length = n; m.marks = m.marks.filter(x => x.k < n); }   // crumbs from n on are behind it now
// After joints fell behind their goals in a motion going forward (blocked): the commanded poses since they stuck lie
// ahead of them, towards what blocked them. Cut the trail back to the newest crumb at or behind where those joints are,
// so Back off never retraces it; no further than where this motion started (the arm got there). Not for a back-off or
// an arm pushed while it holds: there the trail behind lies the other way, and cutting it would lose the way back.
function trailBehind(present, js) {
  const m = A.motion; if (!m.trail) return;
  const top = m.marks[m.marks.length - 1], lo = Math.max(1, top ? top.k + 1 : 1);
  const ahead = c => js.some(j => Math.sign(m.cmd[j] - present[j]) * (c[j] - present[j]) > 0.25 * Math.PI / 180);
  let n = m.trail.length; while (n > lo && ahead(m.trail[n - 1])) n--;
  if (n < m.trail.length) trailCut(n);
}
// The 8x8's nearest reading over the last NEAR0_MS (motionTick keeps it), null if none.
function nearSeen(sf) { const m = A.motion, t = now(); m.nears = (m.nears || []).filter(x => t - x.t < NEAR0_MS); if (sf.tofNear != null) m.nears.push({ t, d: sf.tofNear }); }
function nearestLately(sf) { const t = now(), ds = (A.motion.nears || []).filter(x => t - x.t < NEAR0_MS).map(x => x.d); if (sf.tofNear != null) ds.push(sf.tofNear); return ds.length ? Math.min(...ds) : null; }
function crumb() {
  const m = A.motion; if (!m.trail) trailReset(m.cmd);
  if (poseOff(m.cmd, m.trail[m.trail.length - 1]) < CRUMB_RAD) return;
  m.trail.push({ ...m.cmd });
  if (m.trail.length > TRAIL_MAX) {                  // the oldest go; the oldest left is where backing off ends
    const n = 100; m.trail.splice(0, n); m.marks = m.marks.map(x => ({ ...x, k: x.k - n })).filter(x => x.k >= 0);
    if (!m.marks.length || m.marks[0].k > 0) m.marks.unshift({ k: 0, label: 'an earlier pose' });
  }
}
function markStart(label) {                          // a motion starts from the command as it is now
  const m = A.motion; if (!m.cmd) return; if (!m.trail) trailReset(m.cmd);
  if (poseOff(m.cmd, m.trail[m.trail.length - 1]) > 1e-6) m.trail.push({ ...m.cmd });
  const k = m.trail.length - 1, top = m.marks[m.marks.length - 1];
  if (top && top.k === k) top.label = label; else m.marks.push({ k, label });
}
/* Where backing off would go: the newest mark more than half a degree from the command, and the crumbs to it. */
function wayBack() {
  const m = A.motion; if (!m.trail || !m.cmd) return null;
  const mk = m.marks.filter(x => x.k < m.trail.length).reverse().find(x => poseOff(m.trail[x.k], m.cmd) > 0.5 * Math.PI / 180);
  if (!mk) return null;
  const path = []; for (let k = m.trail.length - 1; k >= mk.k; k--) path.push(k);
  return { path, label: mk.label === 'arming' ? 'the arming pose' : `"${mk.label}"`, deg: poseOff(m.trail[mk.k], m.cmd) * 180 / Math.PI };
}
/* Whether the arm may back off now: '' or why not; with the safety reading and the way back when it may. Only an 8x8
   hold (or no hold at all) lets it: a hand or a person in the way, a stop that stopped reporting or a fault of the
   arm keeps it where it is, as for any start. */
function backOffPlan() {
  const m = A.motion;
  if (!m.armed) return { why: 'arm first' };
  if (m.arming || m.pending) return { why: 'still arming' };
  if (m.mode === 'backoff') return { why: 'already backing off' };
  const sf = eff(safetyNow()), only8 = ': back off only gets the arm out of an 8x8 hold';
  if (sf.hidden || sf.focused === false) return { why: 'the page must be in front and focused (so Space and Esc reach it)' };
  if (m.fault) return { why: `it held for ${m.fault}${only8}` };
  if (sf.hand != null) return { why: `a hand ${sf.hand.toFixed(2)} m from the gripper${only8}` };
  if (sf.personInReach) return { why: `a person inside the arm's keep-out (${sf.personInReach})${only8}` };
  if (stopOn.tof && !sf.tofLive) return { why: `the 8x8 sensor is not reporting${sf.tofWhy ? ` (${sf.tofWhy})` : ''}: it must watch the way back, or switch its stop off` };
  if (stopOn.tof && (!m.tofLearnId || sf.tofLearnId !== m.tofLearnId)) return { why: 'the 8x8 sensor has not learned the gripper since the arm was armed: Release, and arm again' };
  const n0 = stopOn.tof ? nearestLately(sf) : null;
  if (n0 != null && n0 <= COVERED_M) return { why: `the 8x8 sensor reads covered (${n0.toFixed(2)} m in the last ${NEAR0_MS / 1000} s): it could not watch the way back. Clear it, or switch its stop off` };
  if (stopOn.tof && sf.tofBlind && expectedNear() == null) return { why: 'the 8x8 sensor no longer sees the gripper (covered?): it could not watch the way back. Clear it, or switch its stop off' };
  const way = wayBack(); if (!way) return { why: 'nothing to go back to: the arm is where it was armed' };
  return { why: '', sf, n0, ...way };
}
/* Back off: retrace to where the last motion started (see above). Throws, saying why, when it cannot. */
export function backOff() {
  const p = backOffPlan(); if (p.why) throw new Error(`cannot back off: ${p.why}`);
  const m = A.motion, sf = p.sf;
  if (m.mode) hold(`${m.mode === 'skill' && m.script ? m.script.name : m.mode} cut short to back off`);   // a sweep is undone
  m.need = { hands: !!sf.handLive, people: !!sf.peopleLive };
  m.mode = 'backoff'; m.reason = ''; m.fault = '';
  m.script = { path: p.path, i: 0, ts: now(), grip: m.cmd.gripper, near0: p.n0, blind0: !!sf.tofBlind, gone0: goneNow(sf), label: p.label };
  const n0 = p.n0, watch = n0 == null ? '' : `; the 8x8 nearest ${n0.toFixed(2)} m in the last ${NEAR0_MS / 1000} s${zoneSay(sf)}: holds if nearer than ${(Math.min(0.10, n0 - BACK_NEARER_M)).toFixed(3)} m`;
  mlog(`back off: to where ${p.label} started, ${p.deg.toFixed(0)}° back along the way it came, at ${Math.min(m.maxDegPerS, BACK_DEG_S)}°/s${watch} (${stopsSay(m.need)})`);
}
function endSweep() {                                 // a sweep that does not get to its end is undone; the gripper stays fixed
  const m = A.motion; if (m.mode !== 'sweep') return;
  if (A.host.tofSweep) A.host.tofSweep(false, 'undo');
  mlog('gripper sweep cut short: undone, the gripper stays fixed (if a jaw stopped open in view, the 8x8 stop now sees it: switch that stop off, close the gripper, switch it on, then Release and arm again)');
}
/* For tests: override what the host reports to motion (null to restore). */
let testSafety = null;
export function testSetSafety(v) { testSafety = v; }
export function testSwept() { A.motion.sweptId = A.motion.tofLearnId; A.motion.sweptHow = 'learned'; }   // tests: as if the gripper sweep had run
/* Whether a start would find the 8x8 sensor reporting (or its stop off). A page that has just planned for a while (the
   IK, up to about a second; the 8x8's serial reader waits meanwhile, so its reading goes stale) starts the plan once
   this is true again, not at once. */
export function tofReady() { return !stopOn.tof || !!safetyNow().tofLive; }
// canBackOff: backOff() would start now; backOffWhy: why not, or (when it can) where it would go.
export function motionState() {
  const m = A.motion, bp = backOffPlan();
  return { canBackOff: !bp.why, backOffWhy: bp.why || `back to where ${bp.label} started, ${bp.deg.toFixed(0)}° back`, resume: m.resume ? (m.resume.clear != null ? `explore resumes in ${Math.max(0, (RESUME_CLEAR_MS - (now() - m.resume.clear)) / 1000).toFixed(0)} s unless a person or hand shows up (STOP or Esc cancels)` : 'explore resumes 3 s after no person or hand is in view (STOP or Esc cancels)') : '', allowed: m.allowed, armed: m.armed, arming: m.arming, pending: !!m.pending, torqueOn: !!m.torqueOn, mode: m.mode, modeSay: m.mode ? modeSay() : '', reason: m.reason, holds: m.holds || 0, speed: m.maxDegPerS, log: m.log.slice(-6), left: m.armed ? Math.max(0, ARM_MINUTES * 60 - (now() - m.armedAt) / 1000) : 0, need: m.need,
    stops: { ...stopOn }, gripperFree: gripperFree(), gripper: gripperState(), pose: m.cmd ? { ...m.cmd } : null,
    skill: m.mode === 'skill' && m.script ? { name: m.script.name, step: m.script.i, of: m.script.steps.length, label: (m.script.steps[m.script.i] || {}).label || 'done', expect: m.script.expect } : null, skillId: m.skillId || 0, skillDone: m.skillDone || 0, holding: !!A.holding, heldNear: A.holding ? A.heldNear : null };
}
// the gripper may move in a mode when the 8x8 stop is off, or once a sweep has taught it the jaws' path (this arming,
// or reused at this arming: reuseSweep)
function gripperFree() { const m = A.motion; return !stopOn.tof || (!!m.sweptId && m.sweptId === m.tofLearnId); }
/* Hand control's open hand / fist from how open the hand is (world.js handOpen: fingertips from the wrist over the palm's
   length, about 1.8 open, under 1.1 as a fist), with hysteresis: open above GRIP_OPEN_AT, a fist below GRIP_FIST_AT, in
   between it stays as it was; a change counts once GRIP_FRAMES sightings in a row agree. v null (no hand): forgotten.
   Hand control forgets it only after GRIP_LOST_MS with no hand (the webcam's hands come every 3rd frame, with a person
   in view, so a slow loop or a flickering person must not reset the count between sightings). */
export const GRIP_OPEN_AT = 1.5, GRIP_FIST_AT = 1.15, GRIP_FRAMES = 3, GRIP_LOST_MS = 1000;
export function gripVote(st, v, frames = GRIP_FRAMES) {
  if (v == null || !isFinite(v)) return { state: null, cand: null, n: 0 };
  const s = st || { state: null, cand: null, n: 0 }, want = v > GRIP_OPEN_AT ? 'open' : v < GRIP_FIST_AT ? 'fist' : null;
  if (!want || want === s.state) return { state: s.state, cand: null, n: 0 };
  const n = s.cand === want ? s.n + 1 : 1;
  return n >= frames ? { state: want, cand: null, n: 0 } : { state: s.state, cand: want, n };
}
/* Follow hand (mode 'wristfollow'): keeps a hand in the middle of the wrist camera by turning only the base (pan) and
   the wrist (wrist flex); shoulder, elbow, wrist roll and gripper stay as they were when it started, so it never
   reaches towards the hand. On each new sighting (world.js wristHand: the biggest hand) it turns WF_GAIN of the angle
   to the hand's middle, at most WF_STEP_DEG, from where the joints are, at most WF_DEG_S, and no further than
   WF_RANGE_DEG from where it started; within WF_DEAD of the middle it stays. No hand: it stays where it is. The hand
   it follows is in the picture on purpose, so here the hand stop holds for that hand only when it comes near (holdReason:
   nearer than WF_NEAR_M, or its box over WF_BOX of the picture), and also for anything the 8x8 sensor sees nearer than
   WF_NEAR_M (20 cm from the wrist camera and the sensor: the jaw tips sit 12.8 cm in front, so about 7 cm past them); it
   starts only with the 8x8 and hand stops on and working, and switching either off holds it.
   Which way it turns comes from the 3D model's wrist camera. If the camera were mounted otherwise, the hand would drift
   further from the middle each time the arm turns towards it; so would a hand faster than the arm. To tell them apart:
   after WF_GROW sightings in a row where the arm turned more than 1° towards the hand and the hand still got further off
   by at least half that turn, the arm stands still (up to WF_PAUSE sightings, until it has settled) and watches. A hand
   that moves on by itself (over WF_STILL) was only faster: the count starts again. One that stays put drifted because the
   arm turned: it holds. A sighting with no turn (in the middle, at the range edge) counts nothing. */
const WF_GAIN = 0.5, WF_STEP_DEG = 4, WF_DEG_S = 10, WF_RANGE_DEG = 40, WF_DEAD = 0.07, WF_NEAR_M = 0.20, WF_BOX = 0.40, WF_GROW = 4, WF_PAUSE = 4, WF_STILL = 0.025;
let testJac = null;
export function testCamJac(J) { testJac = J; }        // tests: how the camera axis turns per radian of pan and wrist flex (null: from the model)
export function testHolding(on) { A.holding = !!on; A.heldNear = on ? 0.06 : null; A.heldGrip = null; }   // tests: as if a skill had left something in the jaws
/* How the wrist camera's axis turns per radian of pan and of wrist flex at a pose, in the camera's own x (right) and y
   (down): [[x per pan, x per flex], [y per pan, y per flex]], from forward kinematics on the private copy; null without
   the arm model's wrist camera. */
function camJac(pose) {
  if (testJac) return typeof testJac === 'function' ? testJac(pose) : testJac;
  const l = A.fk && A.fk.links && A.fk.links.wrist_camera_link; if (!l) return null;
  const unitV = v => { const k = Math.hypot(...v) || 1; return v.map(x => x / k); }, dot3 = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const axes = q => { fkPose(q); const e = l.matrixWorld.elements; return { x: unitV([e[0], e[1], e[2]]), y: unitV([e[4], e[5], e[6]]), z: unitV([e[8], e[9], e[10]]) }; };
  const a0 = axes(pose), h = 1e-3, col = j => { const z = axes({ ...pose, [j]: pose[j] + h }).z, dz = [z[0] - a0.z[0], z[1] - a0.z[1], z[2] - a0.z[2]]; return [dot3(dz, a0.x) / h, dot3(dz, a0.y) / h]; };
  const cp = col('shoulder_pan'), cf = col('wrist_flex');
  return [[cp[0], cf[0]], [cp[1], cf[1]]].every(r => r.every(isFinite)) ? [[cp[0], cf[0]], [cp[1], cf[1]]] : null;
}
function wristFollowStep(present) {
  const m = A.motion, s = m.script, deg = Math.PI / 180, h = A.host.wristHand && A.host.wristHand();
  if (!h || h.box <= 0) { m.target = { ...m.cmd }; s.last = null; s.grow = 0; s.pause = 0; return; }   // no hand: stop where it is
  if (h.t === s.ht) return;                                          // the target set on the last sighting stands
  s.ht = h.t;
  const J = camJac(present); if (!J) { hold('follow hand: the arm model has no wrist camera, so it cannot tell which way to turn'); return; }
  const e = [Math.atan(h.u), Math.atan(h.v)], q = [present.shoulder_pan, present.wrist_flex], L = s.last; s.last = { e, q };
  let still = false;                                                 // this sighting: stand still and watch the hand
  if (L) {
    const dq = [q[0] - L.q[0], q[1] - L.q[1]], turned = Math.hypot(dq[0], dq[1]), turn = [J[0][0] * dq[0] + J[0][1] * dq[1], J[1][0] * dq[0] + J[1][1] * dq[1]];
    const de = Math.hypot(e[0] - L.e[0], e[1] - L.e[1]), grew = Math.hypot(e[0], e[1]) - Math.hypot(L.e[0], L.e[1]);
    if (s.pause) {
      if (turned < 0.5 * deg) {                                      // the arm stood still since the last sighting: did the hand?
        if (de < WF_STILL) { hold(`follow hand: the hand got further from the middle each time the arm turned towards it, and stayed put while the arm stood still: the wrist camera may be mounted other than the 3D model has it (or the hand moved faster than Follow hand turns, ${WF_DEG_S}°/s, and stopped just then)`); return; }
        s.pause = 0; s.grow = 0;                                     // it moves by itself: it was only faster than the arm
      } else if (s.pause >= WF_PAUSE) { s.pause = 0; s.grow = 0; }   // the arm did not settle: carry on
      else { s.pause++; still = true; }
    } else if (turned > deg && turn[0] * L.e[0] + turn[1] * L.e[1] > 0) {   // the arm turned towards the hand since the last sighting
      s.grow = grew > 0.5 * Math.hypot(turn[0], turn[1]) ? (s.grow || 0) + 1 : 0;
      if (s.grow >= WF_GROW) { s.pause = 1; still = true; }
    } else if (de > WF_STILL) s.grow = 0;                            // no turn, and the hand moved by itself
  }
  if (still) { m.target = { ...m.cmd }; return; }
  if (Math.abs(h.u) < WF_DEAD && Math.abs(h.v) < WF_DEAD) { m.target = { ...m.cmd }; return; }   // in the middle
  // damped least squares: the pan and wrist flex that turn the camera's axis WF_GAIN of the way to the hand
  const g = [WF_GAIN * e[0], WF_GAIN * e[1]], [[a, b], [c, d]] = J, lam = 0.01;
  const p11 = a * a + c * c + lam, p12 = a * b + c * d, p22 = b * b + d * d + lam, q1 = a * g[0] + c * g[1], q2 = b * g[0] + d * g[1], det = p11 * p22 - p12 * p12;
  const cap = WF_STEP_DEG * deg, R = WF_RANGE_DEG * deg, lim = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const dp = lim((p22 * q1 - p12 * q2) / det, -cap, cap), df = lim((p11 * q2 - p12 * q1) / det, -cap, cap);
  m.target = { ...s.start, shoulder_pan: lim(present.shoulder_pan + dp, s.start.shoulder_pan - R, s.start.shoulder_pan + R), wrist_flex: lim(present.wrist_flex + df, s.start.wrist_flex - R, s.start.wrist_flex + R) };
}
// the hand stop as Follow hand applies it to the hand it follows: '' or why it holds
function wfHandSay(sf) {
  if (sf.handDist != null && sf.handDist < WF_NEAR_M) return `a hand ${sf.handDist.toFixed(2)} m from the wrist camera (Follow hand holds nearer than ${(WF_NEAR_M * 100).toFixed(0)} cm, about 7 cm past the jaw tips)`;
  if (sf.handBox != null && sf.handBox > WF_BOX) return `a hand fills ${(sf.handBox * 100).toFixed(0)} % of the wrist camera's picture (Follow hand holds over ${(WF_BOX * 100).toFixed(0)} %)`;
  return '';
}
// what the status lines call the running mode: Hand control says hand open or fist, Follow hand where the hand is
function modeSay() {
  const m = A.motion, s = m.script || {};
  if (m.mode === 'follow') { const h = A.host.handTarget && A.host.handTarget(), g = s.grip && s.grip.state; return `hand control (${!h ? (now() - (s.gripT ?? -1e9) <= GRIP_LOST_MS ? 'hand lost' : 'no hand in the webcam') : g === 'open' ? 'hand open' : g === 'fist' ? 'fist' : 'hand seen'})`; }
  if (m.mode === 'wristfollow') {
    const h = A.host.wristHand && A.host.wristHand();
    return `follow hand (${!h || h.box <= 0 ? 'no hand in the wrist camera' : `${h.d != null ? `hand ${h.d.toFixed(2)} m, ` : ''}${s.pause ? 'pausing to check its turn' : Math.abs(h.u) < WF_DEAD && Math.abs(h.v) < WF_DEAD ? 'in the middle' : 'turning to it'}`})`;
  }
  return m.mode;
}
/* Reusing the last gripper sweep (round 14; Joel, 6 Dec ~23:00 ET: "I already ran the gripper sweep"). Right after
   an arming learns, the last sweep that got to its end counts again when the gripper was armed within GRIP_SAME_DEG of
   the opening it was swept at and the 8x8 learned the same jaws (tof.js reuseSweep says what "the same" takes, and
   puts the sweep's floors back); else the gripper stays fixed until Learn gripper sweep runs again, and the log and
   the gripper state say why. Returns the log line ('' when there is no sweep on record). */
const GRIP_SAME_DEG = 3;
const clockET = t => new Date(t).toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit', hour12: true }) + ' ET';   // "1:33 AM ET", as the log's own times
function reuseSweep() {
  const m = A.motion, r = m.sweepRec; m.sweptHow = null; m.sweepWhy = '';
  if (!r) return '';
  const at = clockET(r.at), dg = (m.armGrip - r.armGrip) * 180 / Math.PI;
  let why = '';
  if (!m.tofLearnId) why = 'the 8x8 sensor learned nothing at this arming';
  else if (!(Math.abs(dg) <= GRIP_SAME_DEG)) why = `the gripper is ${Math.abs(dg).toFixed(0)}° ${dg > 0 ? 'more open' : 'more closed'} than when it was swept`;
  else {
    const t = A.host.tofSweepReuse ? A.host.tofSweepReuse(r.learnId, m.tofLearnId) : null;
    if (t && t.ok) { m.sweptId = m.tofLearnId; m.sweptHow = 'reused'; return `gripper sweep from ${at} reused: the 8x8 learned the same jaws (${t.n} zone${t.n === 1 ? '' : 's'} of the jaws' path); the gripper may move`; }
    why = t ? t.why : 'this page cannot reuse it';
  }
  m.sweepWhy = `the sweep from ${at} was not reused: ${why}`;
  return `gripper sweep from ${at} not reused: ${why}. Press Learn gripper sweep before the gripper moves`;
}
// After "press Learn gripper sweep (once after arming), then ...": why the last sweep was not reused, if one was on record.
const GRIP_WHY = () => (A.motion.sweepWhy ? ` (${A.motion.sweepWhy})` : '');
// For the page: is the gripper free, and why. how: 'off' (the 8x8 stop is off), 'learned', 'reused', 'sweeping', 'fixed', 'idle' (not armed)
// Not armed, with a sweep on record: usable says whether the next arming can reuse it as things are now (the 8x8 still
// keeps it: same connection and settings; the gripper, read live while released, within GRIP_SAME_DEG of the opening it
// was swept at; a pick or put down moves it), why says why not, dg how far the gripper is from that opening (°, + more open).
function gripperState() {
  const m = A.motion, rec = m.sweepRec ? clockET(m.sweepRec.at) : null;
  if (!m.armed) {
    if (!rec) return { free: false, how: 'idle', at: null, why: '', usable: false };
    const kept = A.host && A.host.tofSweepKept ? A.host.tofSweepKept(m.sweepRec.learnId) : '';
    const live = A.src === 'usb' && A.raw && A.raw[JOINTS.indexOf('gripper')] != null, dg = live ? (A.rad.gripper - m.sweepRec.armGrip) * 180 / Math.PI : null;
    const moved = !kept && dg != null && !(Math.abs(dg) <= GRIP_SAME_DEG), why = kept || (moved ? `the gripper is ${Math.abs(dg).toFixed(0)}° ${dg > 0 ? 'more open' : 'more closed'} than then` : '');
    return { free: false, how: 'idle', at: rec, why, usable: !why, dg, moved };
  }
  if (m.mode === 'sweep') return { free: false, how: 'sweeping', at: null, why: '' };
  if (!stopOn.tof) return { free: true, how: 'off', at: rec, why: '' };
  // armed with a sweep: away, how far the gripper is now from the opening the sweep was learned at (°, + more open;
  // more than GRIP_SAME_DEG: Release there and the next arming will not reuse it)
  if (gripperFree()) return { free: true, how: m.sweptHow || 'learned', at: rec, why: '', away: m.sweepRec && m.cmd ? (m.cmd.gripper - m.sweepRec.armGrip) * 180 / Math.PI : null };
  return { free: false, how: 'fixed', at: rec, why: m.sweepWhy || '' };
}
// scripted targets: offsets in degrees from the pose when the mode started
const LOOK = [{ shoulder_pan: -35, wrist_flex: 10 }, { shoulder_pan: -35, wrist_flex: -15 }, { shoulder_pan: 0, wrist_flex: -15 }, { shoulder_pan: 35, wrist_flex: -15 }, { shoulder_pan: 35, wrist_flex: 10 }, { shoulder_pan: 0, wrist_flex: 0 }];
function scriptTarget(present, sf) {
  const m = A.motion, s = m.script, deg = Math.PI / 180, reached = () => JOINTS.every(j => Math.abs(present[j] - m.target[j]) < 2.5 * deg);
  if (m.mode === 'look') {
    if (s.i >= LOOK.length) { hold('look around done'); return; }
    const w = LOOK[s.i], tgt = { ...s.start }; for (const j in w) tgt[j] = s.start[j] + w[j] * deg;
    m.target = tgt; if (reached() || now() - s.t0 > 6000) { s.i++; s.t0 = now(); }
  } else if (m.mode === 'explore') {
    // a sweep of the base, back and forth, about 90° each side of the middle of its range (inside its soft limits), the
    // other joints as they were when it started, at the top speed, until a stop (round 14, Joel: a loop to test the
    // stops on). It goes first to the nearer end. Each leg is a move of its own for Back off (to where the leg began).
    // Something within 15 cm sends it back to the start pose, then on to the end on the far side of the start from
    // where it was seen (not just the other way: met on a leg heading back, or just after a turn at an end, that would
    // swing it straight back into it); if that comes 2 cm closer while going back, it holds.
    const near = sf.tofNear;
    if (near != null && near < 0.15) {
      if (!s.back) {
        const off = (present.shoulder_pan ?? m.cmd.shoulder_pan) - s.start.shoulder_pan;   // seen this side of the start
        s.back = true; s.backNear = near; s.dir = Math.abs(off) > 0.5 * deg ? (off > 0 ? -1 : 1) : -(s.dir || 1); s.leg = null; m.target = { ...s.start }; s.t0 = now();
        mlog(`obstacle ${near.toFixed(2)} m ahead: back to the start pose, then the side away from it`); return;
      }
      if (near < s.backNear - 0.02) { hold(`still closing in while backing off (${near.toFixed(2)} m, from ${s.backNear.toFixed(2)} m)`); return; }
      return;                                            // backNear stays where the back-off began: 2 cm closer than that holds
    }
    if (s.back) { if (!reached() && now() - s.t0 < 7000) return; s.back = false; }
    if (!s.ends) {
      const [lo, hi] = softLimits('shoulder_pan'), mid = (lo + hi) / 2, half = 90 * deg;
      s.ends = [Math.max(lo, mid - half), Math.min(hi, mid + half)]; s.dir = s.dir || (m.cmd.shoulder_pan >= mid ? 1 : -1); s.legs = 0;
    }
    const end = s.ends[s.dir > 0 ? 1 : 0];
    if (s.leg == null) { s.leg = end; s.legs++; s.at = now(); markStart('explore sweep'); }
    m.target = { ...s.start, shoulder_pan: end };
    if (Math.abs(m.cmd.shoulder_pan - end) > 1e-6) s.at = now();   // the clock starts once the command is there
    else if (Math.abs(present.shoulder_pan - end) < 2.5 * deg || now() - s.at > 1500) { s.dir = -s.dir; s.leg = null; }
  } else if (m.mode === 'follow') {
    // Hand control, from the webcam: x -> pan, y -> lift, an open hand opens the gripper (to 80 % of its range) and a
    // fist closes it (gripVote: a few sightings in a row; never more than 12° past the jaws, so a held thing is
    // squeezed, not a blocked-joint hold). The gripper moves only when the 8x8 stop is off or a sweep has taught it the
    // jaws' path (else a moving jaw reads as an obstacle in the zones it watches): otherwise it stays as it was
    const h = A.host.handTarget && A.host.handTarget();
    if (!h) { m.target = { ...m.cmd }; if (!(now() - (s.gripT ?? -1e9) <= GRIP_LOST_MS)) s.grip = gripVote(null, null); return; }   // no hand: stop where it is; its open/fist is forgotten after GRIP_LOST_MS
    if (h.t !== s.ht) { s.ht = h.t; s.gripT = now(); s.grip = gripVote(s.grip, h.open); }       // once per sighting
    const [glo, ghi] = A.limits.gripper, g = s.grip && s.grip.state;
    m.target = { ...s.start, shoulder_pan: s.start.shoulder_pan + h.x * 45 * deg, shoulder_lift: s.start.shoulder_lift - h.y * 20 * deg, elbow_flex: s.start.elbow_flex + h.y * 20 * deg,
      gripper: !gripperFree() ? s.start.gripper : g === 'open' ? glo + (ghi - glo) * 0.8 : g === 'fist' ? Math.max(glo, present.gripper - 12 * deg) : m.cmd.gripper };
  } else if (m.mode === 'wristfollow') {
    wristFollowStep(present);
  } else if (m.mode === 'skill') {
    skillStep(present, sf);
  } else if (m.mode === 'jog') {
    // done when the commanded pose has reached the target (it keeps going until then); after 8 s it stops where it is
    if (JOINTS.every(j => Math.abs(m.cmd[j] - m.target[j]) < 1e-6)) { m.mode = null; m.script = null; }
    else if (now() - s.t0 > 8000) { m.mode = null; m.script = null; m.target = { ...m.cmd }; }
  } else if (m.mode === 'backoff') {
    // back along the crumbs, newest first: the command reaches each before heading for the next (the path it came
    // along), the gripper stays as it is (a held object stays held); a crumb reached is dropped from the trail
    const k = s.path[s.i];
    if (k == null) { m.mode = null; m.script = null; m.reason = ''; mlog(`back off done: back where ${s.label} started`); return; }
    m.target = { ...m.trail[k], gripper: s.grip };
    if (ARM_J.every(j => Math.abs(goalOf(j, m.cmd[j], m.target[j]) - m.cmd[j]) < 1e-6)) { trailCut(k + 1); s.i++; s.ts = now(); }   // there, or as far as its limits let it go
    else if (now() - s.ts > 8000) hold(`back off: no way back for 8 s (a joint short of its goal?), ${s.path.length - s.i} of ${s.path.length} steps left`);
  } else if (m.mode === 'sweep') {
    // open fully and close fully, twice, then back to where it was armed; the 8x8 learns the jaws' path (tof.js sweep:
    // each zone of it is visited at least twice), with a heartbeat each tick. A step ends when the gripper is there (3°),
    // or has stopped moving for 1 s within 10° of it (the jaws meet before the closed limit); if it is not there 3 s
    // after the command got there, it holds and the sweep does not count. The last step goes back to the pose at arming,
    // even outside the soft limits (a gripper armed closed sits below them; motionTick lets it): that is where the 8x8
    // learned it. 0.4 s after the command is there, the 8x8 checks the zones the jaws changed.
    const [glo, ghi] = softLimits('gripper'), way = [ghi, glo, ghi, glo], home = s.start.gripper, N = way.length;
    if (A.host.tofSweepLeg) A.host.tofSweepLeg(Math.min(s.i, N + 1));
    if (s.i > N) {
      m.target = { ...s.start };
      if (Math.abs(m.cmd.gripper - home) > 1e-6) s.t0 = now();           // the 0.4 s start once the command is back
      if (now() - s.t0 < 400) return;
      const n = A.host.tofSweep ? A.host.tofSweep(false, 'done') : -1; m.mode = null; m.script = null;
      if (n < 0) { hold(n === -2 ? 'the gripper sweep was undone: something besides the jaws changed the 8x8 view' : 'the gripper sweep could not be checked (8x8 not reporting)'); return; }
      m.sweptId = m.tofLearnId; m.sweptHow = 'learned'; m.sweepWhy = ''; m.sweepRec = { learnId: m.tofLearnId, armGrip: m.armGrip, at: Date.now() };   // kept for the next arming (reuseSweep)
      m.reason = ''; mlog(`gripper sweep done: ${n} more zones of the 8x8 stop now count only what is nearer than the jaws; the gripper may move (kept for the next arming while the 8x8 sees the same jaws and the gripper is armed as open as it was at this arming, within ${GRIP_SAME_DEG}°)`); return;
    }
    const tgt = s.i < N ? way[s.i] : home;
    m.target = { ...s.start, gripper: tgt };
    if (Math.abs(m.cmd.gripper - tgt) > 1e-6) s.t0 = now();             // the clock starts once the command is there
    const off = Math.abs(present.gripper - tgt);
    if (!s.mv || Math.abs(present.gripper - s.mv.g) > 0.5 * deg) s.mv = { g: present.gripper, t: now() };
    if (off < 3 * deg || (now() - s.mv.t > 1000 && off < 10 * deg)) { s.i++; s.t0 = now(); s.mv = null; }
    else if (now() - s.t0 > 3000) hold(`the gripper did not follow its goal to ${s.i === N ? 'where it was' : tgt === ghi ? 'open' : 'closed'} within 3 s (${(off / deg).toFixed(0)}° short, top speed ${m.maxDegPerS}°/s): the sweep does not count, the gripper stays fixed`);
  }
}
function holdReason(sf, mode = A.motion.mode) {       // sf: as eff() gives it (the stops that are off report nothing); mode: the one running or starting
  const m = A.motion, bo = m.mode === 'backoff' && m.script ? m.script : null, wf = mode === 'wristfollow';
  if (sf.hidden) return 'the tab is hidden';
  if (sf.focused === false) return 'the page lost focus (Space and Esc would not reach it)';
  if (wf) { const w = wfHandSay(sf); if (w) return w; }               // Follow hand: the hand it follows holds it only when near
  else if (sf.hand != null) return `a hand ${sf.hand.toFixed(2)} m from the gripper`;
  const ex = expectedNear(), nearLim = ex != null ? Math.min(0.10, ex - 0.04) : 0.10;   // a target reached for, or a held object: only what is nearer than it
  // backing off out of an 8x8 hold: what held it is still there at first, so only getting nearer than when the back-off
  // began (by BACK_NEARER_M) holds it, and the blind and gone checks count only if they were not on already
  if (bo && bo.near0 != null && sf.tofNear != null && sf.tofNear < Math.min(nearLim, bo.near0 - BACK_NEARER_M)) return `nearer while backing off: something ${sf.tofNear.toFixed(2)} m from the 8x8 sensor${zoneSay(sf)}, ${bo.near0.toFixed(2)} m when it began`;
  if (!(bo && bo.near0 != null) && sf.tofNear != null && sf.tofNear < nearLim) return sf.tofNear <= COVERED_M ? 'the 8x8 sensor is covered or touching something' : `something ${sf.tofNear.toFixed(2)} m in front of the gripper${zoneSay(sf)}`;
  if (wf && sf.tofNear != null && sf.tofNear < WF_NEAR_M) return `something ${sf.tofNear.toFixed(2)} m from the 8x8 sensor${zoneSay(sf)} (Follow hand holds nearer than ${(WF_NEAR_M * 100).toFixed(0)} cm, about 7 cm past the jaw tips)`;
  if (sf.personInReach) return `a person inside the arm's keep-out (${sf.personInReach})`;
  if (m.mode && stopOn.tof && sf.tofBlind && expectedNear() == null && !(bo && bo.blind0)) return 'the 8x8 sensor no longer sees the gripper (covered?)';
  if (m.mode && m.mode !== 'sweep' && goneNow(sf) && !(bo && bo.gone0)) return GONE_SAY(sf);
  if (m.mode === 'sweep' && sf.tofSweepFail) return sf.tofSweepFail;
  if (m.mode && stopOn.tof && !sf.tofLive) return `the 8x8 sensor stopped reporting${sf.tofWhy ? ` (${sf.tofWhy})` : ''}`;
  if (m.need && m.need.hands && !sf.handLive) return 'the wrist camera\'s hand check stopped';
  if (m.need && m.need.people && !sf.peopleLive) return 'the webcam\'s people check stopped';
  return '';
}
// Where a goal may go: inside the soft limits; during a gripper sweep the gripper may also go back to its pose at arming
// (a gripper armed closed sits below them), which is where the 8x8 learned it.
function goalLimits(j) {
  const m = A.motion; let [lo, hi] = softLimits(j);
  if (j === 'gripper' && m.mode === 'sweep' && m.script && m.script.start) { lo = Math.min(lo, m.script.start.gripper); hi = Math.max(hi, m.script.start.gripper); }
  return [lo, hi];
}
// where joint j's goal goes for a target t from the command c: outside its soft limits a joint may stay, never go further out
function goalOf(j, c, t) { const [lo, hi] = goalLimits(j); return Math.max(Math.min(lo, c), Math.min(Math.max(hi, c), t)); }
// a held reading of the 8x8 that only changed (0.09 m, then 0.10 m): the reason is brought up to date without a log line
const NEAR_HOLD = /in front of the gripper|^nearer while backing off/, sameHold = (a, b) => NEAR_HOLD.test(a) && NEAR_HOLD.test(b);
async function motionTick(raw) {
  const m = A.motion;
  if (raw.some(v => v == null)) { hold('a servo did not answer', true); m.missed = (m.missed || 0) + 1; if (m.missed > 5) disarm('servos not answering'); return; }
  m.missed = 0;
  if ((now() - m.armedAt) / 60000 > ARM_MINUTES) { disarm(`armed for ${ARM_MINUTES} minutes: arm again to continue`); return; }
  const ek = A.servoErr.findIndex(e => e);
  if (ek >= 0) { stopGoals(`servo ${IDS[ek]} (${JOINTS[ek]}) reports ${servoError(A.servoErr[ek])}`); m.reason = `servo ${IDS[ek]} reports ${servoError(A.servoErr[ek])}: goals stopped`; return; }
  const ck = A.caps.findIndex(c => c && (c.torque !== 1 || c.accel !== ACCEL || c.limit !== TORQUE_LIMIT));
  if (ck >= 0) { const c = A.caps[ck]; stopGoals(`servo ${IDS[ck]} restarted or changed`); m.reason = `servo ${IDS[ck]} (${JOINTS[ck]}) reads torque ${c.torque}, acceleration ${c.accel}, torque cap ${c.limit} (it restarted?): goals stopped, the others hold. Release, then arm again`; return; }
  const present = Object.fromEntries(JOINTS.map((j, k) => [j, rawToRad(j, raw[k])]));
  const sf = eff(safetyNow()), why = holdReason(sf); nearSeen(sf);
  if (m.mode && m.resume) m.resume = null;              // something else started: no resume (fix14)
  if (why) { if (m.mode) hold(why); else if (m.reason !== why) { if (sameHold(m.reason, why)) m.reason = why; else hold(why); } }
  else if (m.mode) scriptTarget(present, sf);
  else if (m.resume && m.armed) resumeCheck(sf);
  if (!m.armed) return;
  const dt = Math.min(0.05, Math.max(0.01, (now() - (m.lastT || now())) / 1000)); m.lastT = now();
  const speed = m.mode === 'backoff' ? Math.min(m.maxDegPerS, BACK_DEG_S) : m.mode === 'wristfollow' ? Math.min(m.maxDegPerS, WF_DEG_S) : m.maxDegPerS;   // backing off, following a hand: slowly
  const maxStep = speed * Math.PI / 180 * dt, next = {};
  let lag = null; const lagJ = [];
  const goal = j => goalOf(j, m.cmd[j], m.target[j]);
  // a skill (and a back-off, along the path it came) moves the arm joints so that they arrive together
  const syncJ = m.mode === 'skill' ? IK_J : m.mode === 'backoff' ? ARM_J : null;
  const far = syncJ ? Math.max(...syncJ.map(j => Math.abs(goal(j) - m.cmd[j]))) : 0, sync = far > maxStep ? maxStep / far : 1;
  for (const j of JOINTS) {                          // the commanded pose moves at most maxStep towards the target
    const t = goal(j);
    next[j] = syncJ && syncJ.includes(j) ? m.cmd[j] + (t - m.cmd[j]) * sync : m.cmd[j] + Math.max(-maxStep, Math.min(maxStep, t - m.cmd[j]));
    if (j === 'gripper' && Math.abs(next[j] - m.cmd[j]) > 1e-9) m.gripMovedAt = now();
    if (Math.abs(next[j] - present[j]) > TRACK_DEG[j] * Math.PI / 180 && Math.abs(next[j] - present[j]) > Math.abs(m.cmd[j] - present[j])) {
      // blocked or too heavy: bring the goal to within 3° of where the joint is (once), so it neither keeps pushing
      // nor springs back when let go; then hold there
      next[j] = present[j] + Math.max(-RELIEF, Math.min(RELIEF, m.cmd[j] - present[j])); lag = lag || j; lagJ.push(j);
    }
  }
  const zNext = lowestPoint(next), zNow = lowestPoint(m.cmd);
  if (zNext < DESK_MARGIN && !(zNext >= zNow)) {     // would go (further) below the desk margin: stay
    for (const j of JOINTS) next[j] = m.cmd[j];
    if (m.mode) hold(`the next step would take the gripper ${(zNext * 100).toFixed(0)} cm from the desk`);
  }
  // last check before the bus: whole counts in 0..4095, and no further from the measured position than the lag
  // allowed above plus a margin (anything else is a bug: stop sending goals)
  const goals = JOINTS.map(j => angleToRaw(j, next[j]));
  const bad = goals.findIndex((g, k) => !Number.isInteger(g) || g < 0 || g > 4095 || Math.abs(g - raw[k]) > (TRACK_DEG[JOINTS[k]] + 4) * 4096 / 360);
  if (bad >= 0) {                                    // pushed far off: goal = where each joint is now (no spring-back), then stop
    if (raw.every(v => Number.isInteger(v) && v >= 0 && v <= 4095)) await txrx(syncWriteGoalsPacket(IDS, raw), 0xFE, 0);
    stopGoals('goal check'); m.reason = `${JOINTS[bad]}: goal ${goals[bad]} but it reads ${raw[bad]} (pushed, blocked or overloaded): goals stopped, holding where it is`; mlog(m.reason); return;
  }
  m.cmd = next;
  if (m.mode !== 'backoff') crumb();                 // a back-off uses the trail up instead
  else if (m.script && m.script.i > 0) m.trail[m.trail.length - 1] = { ...m.cmd };   // the crumb it last reached follows it back: held on the way, the trail ends where it is (pressed again, it does not go forward first)
  await txrx(syncWriteGoalsPacket(IDS, goals), 0xFE, 0);
  if (lag) { const fwd = m.mode && m.mode !== 'backoff'; hold(`${lag.replace('_', ' ')} fell more than ${TRACK_DEG[lag]}° behind its goal: blocked or too heavy`, true); if (fwd) trailBehind(present, lagJ); }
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
  for (const j of JOINTS) A.robot.setJointValue(j, A.rad[j]);   // as read, past the URDF's limits too (see init)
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
  for (const tr of A.host.tracks()) tr.j.forEach((w, i) => { if (w && Math.hypot(w[0] - b[0], w[1] - b[1]) < REACH_M && w[2] - (b[3] || 0) < REACH_H && w[2] > (b[3] || 0) - 0.15) inside.push(`person ${tr.id} ${KPN[i]}`); });
  if (inside.length && !A.reach.inside.length) A.reach.entries = (A.reach.entries || 0) + 1;
  A.reach.inside = inside;
  const red = inside.length > 0;
  A.reachMat.color.setHex(red ? 0xef4444 : 0xf59e0b); A.reachMat.opacity = red ? 0.12 : 0; A.reachMat.visible = red; A.ringMat.color.setHex(red ? 0xef4444 : 0xf59e0b);   // walls only while something is inside
}
export function reachLive() { return !!(A.ready && A.root.visible); }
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
           gripper_position: r3(g), joints_position: A.chainW.map(r3), holding: !!A.holding,
           nearest_person: A.nearest ? { target: `person ${A.nearest.person}`, joint: KP[A.nearest.joint], distance: Math.round(A.nearest.d * 100) / 100 } : null,
           reach: { radius_m: REACH_M, stop_on: stopOn.people, height_m: REACH_H, inside: A.reach ? A.reach.inside : [], entries: A.reach ? A.reach.entries || 0 : 0 } };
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
export function baseWorld() { return A.ready ? baseNow().b : null; }   // [x, y, yaw degrees, surface height]
export function setVisible(v) { if (A.root) A.root.visible = v; }
export function stop() {
  if (A.motion.armed || A.motion.arming || A.motion.pending) throw new Error('the arm is armed: press STOP, then Release (torque off) or untick Allow motion first');
  stopSource(); A.src = 'sim';
}
export function stats() { return { ready: A.ready, src: A.src, rate: rate(), reads: A.reads, misses: A.misses, raw: A.raw, err: A.err, nearest: A.nearest && A.nearest.d, chain: A.chainW.length, base: baseNow() }; }
