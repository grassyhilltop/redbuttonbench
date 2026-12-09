/* Fast Eyes world view, stage 1: people in 3D.
   The webcam stays on the left; on the right, a live 3D guess of the scene in the style of a car's driver display:
   each person as a grey capsule mannequin on a floor or table grid. Fast beats pretty.

   Per frame: YOLO26n-pose (17 joints, several people) on every frame, Depth Anything V2 Small (relative depth) every
   Nth frame, both on WebGPU through the page's ONNX Runtime and GPU queue. Depth becomes metric with a one-time
   calibration: an AprilTag 36h11 lying on the table gives the camera's focal length and pose, the table plane and the
   scale; each depth map is then fitted to the known depth of table pixels around the tag. With no tag in view the page
   says so and assumes a camera height above a plane it finds in the depth (or a level camera).
   Each joint is lifted along its pixel's ray to that depth, smoothed with a one-euro filter and drawn with three.js.

   A visualisation only: the safety guard is the tested deterministic code and does not read anything from here.
   The room map (roommap.md; mapworker.js, tsdf.js, mapscale.js, mapmask.js) is built here and can be queried, but the
   arm's stops never read it: nothing from it flows back into S.fit, the people, the things or the graph's positions. */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { fillBoxDepth, paintCapsules, capsuleDepth, cellClass, deskMotion, deskRays, toBase } from './mapmask.js?v=2026-12-08r';
import { ThingMemory, PeopleMemory, EventLog, liveSnapshot, TH as OM, PH, occlusionVerdict, quantile, eventText, etTime, poseShift, obsToMemPose, askChanges } from './objmem.js?v=2026-12-08r';
export { askChanges };   // the Ask card's changes filter (index.html skMemCard)

export const WORLD_MODELS = {
  pose: { name: 'YOLO26n-pose, 640×384', files: ['models/yolo26n-pose-640x384.onnx'], bytes: 12018579, w: 640, h: 384 },
  depth: { name: 'Depth Anything V2 Small (fp16)', bytes: 49642442,
           files: ['models/depth-anything-v2-small-fp16.onnx.partaa', 'models/depth-anything-v2-small-fp16.onnx.partab'] },
  // Apple's Depth Pro 2 S (Nov 2026; research-only licence, see models/): metric inverse depth, steady from frame to frame
  // (each run also attends to the last 3 depth frames, kept on the GPU). WebGPU only. Depth memory 1-4 run in this 4-frame
  // graph. Since r15.1 it is our export of Apple's own streaming step (Apple repo aa389cbb, the same interface as obraia's
  // hf.co/obraia/depthpro2-s-onnx-webgpu, which 15.0 ran) with its 4 cross-frame attention blocks in fp32: ONNX Runtime
  // WebGPU's fp16 attention over the memory put the depth 2.5% too far on a still view (2.7% in research); this one is
  // within 0.14% of the CPU (r15.1 check), for about 2.4 ms more a map (28.7 against 26.3). One weights file for 4, 8 and 16 frames, split in two for
  // Pages. obraia's files stay in models/ for pages cached before r15.1, unused.
  dp2: { name: 'Depth Pro 2 S (fp16, 4-frame memory)', w: 672, h: 384, graph: 'models/depthpro2-s_384x672_w4_fp16_mha_f32attn.onnx', graphBytes: 980036,
         data: 'depthpro2-s_384x672_fp16_mha.onnx.data', bytes: 48875904,
         files: ['models/depthpro2-s_384x672_fp16_mha.onnx.data.partaa', 'models/depthpro2-s_384x672_fp16_mha.onnx.data.partab'], win: 4 },
  dp2w8: { name: 'Depth Pro 2 S (fp16, 8-frame memory)', w: 672, h: 384, win: 8, graph: 'models/depthpro2-s_384x672_w8_fp16_mha_f32attn.onnx', graphBytes: 980036,
           data: 'depthpro2-s_384x672_fp16_mha.onnx.data', bytes: 48875904,
           files: ['models/depthpro2-s_384x672_fp16_mha.onnx.data.partaa', 'models/depthpro2-s_384x672_fp16_mha.onnx.data.partab'] },
  dp2w16: { name: 'Depth Pro 2 S (fp16, 16-frame memory)', w: 672, h: 384, win: 16, graph: 'models/depthpro2-s_384x672_w16_fp16_mha_f32attn.onnx', graphBytes: 980073,
            data: 'depthpro2-s_384x672_fp16_mha.onnx.data', bytes: 48875904,
            files: ['models/depthpro2-s_384x672_fp16_mha.onnx.data.partaa', 'models/depthpro2-s_384x672_fp16_mha.onnx.data.partab'] },
  // Depth Pro 2 B (8 Dec, picked in Depth model): christianengel's ONNX of the same streaming step for B (4-frame memory,
  // one file, no external data), loaded from Hugging Face at a pinned revision and not stored here (research-only licence,
  // Model Derivative). Its interface differs from S: RGB float32 in, the focal length f_px in, depth in metres out (inf for
  // sky); the page feeds its own focal length and turns the metres back into S's inverse depth, so the rest is unchanged.
  // About twice S's time (51 ms against 29), at 4 frames about 1.7 times steadier than S at 4 on a still view in the
  // page, not sharper. Its fp16 attention over the memory puts the depth about 3% too far on WebGPU (r15.1 check:
  // 3.2% against the CPU on a still view); ours of B in fp32 attention is not shipped (B stays christianengel's file).
  dp2b: { name: 'Depth Pro 2 B (fp16, 4-frame memory)', w: 672, h: 384, win: 4, b: true, bytes: 198569641,
          url: 'https://huggingface.co/christianengel/DepthPro2-B-ONNX/resolve/ff8dceef904da6e026011760bc162bede72bbf61/onnx/384x672/model_stream4_fp16.onnx',
          sha256: '83afa6765e97ebde122a9dd2db5111034657253503bbe9da82331c2e12f6859d' },
  // its focal-length network (christianengel's ONNX of apple/DepthPro2-focal): run on a few frames when no tag has
  // measured the camera, so the depth is in metres without a tag; the estimate is remembered for that camera
  dp2focal: { name: 'Depth Pro 2 focal length (fp16)', bytes: 52689803,
              files: ['models/depthpro2-focal-384x672-fp16.onnx.partaa', 'models/depthpro2-focal-384x672-fp16.onnx.partab', 'models/depthpro2-focal-384x672-fp16.onnx.partac'] },
};
const DP2_LAYERS = [5, 7, 9, 11];
// a Depth Pro 2 graph's memory (window W): its inputs and shapes, and the output each comes back as (S: name_out; B: present_)
const dp2St = m => m.st || (m.st = m.b
  ? { past_filled: [4], ...Object.fromEntries(DP2_LAYERS.flatMap(l => [[`past_keys_${l}`, [1, 12, 4032, 64]], [`past_values_${l}`, [1, 12, 4032, 64]], [`past_prefixes_${l}`, [4, 5, 768]]])) }
  : { filled: [m.win, 32], ...Object.fromEntries(DP2_LAYERS.flatMap(l => [[`keys_${l}`, [1, 6, m.win * 1008, 64]], [`values_${l}`, [1, 6, m.win * 1008, 64]], [`prefixes_${l}`, [m.win, 5, 384]]])) });
const dp2Out = (m, k) => m.b ? k.replace('past_', 'present_') : k + '_out';
const isDP2 = k => k === 'dp2' || k === 'dp2b';
// Depth memory: frames of memory (this one plus k-1 past). Up to a graph's window W any k runs in it: the oldest W-k+1
// slots of its "filled" input are zeroed before each run, which gives Apple's window k exactly (research, 8 Dec: 1-4 in
// the 4-frame graphs; 8 and 16 have their own S graphs). Same cost as W.
const DP2_MEMS = [1, 2, 3, 4, 8, 16];
const DP2B_GPU_TIMEOUT = 60000;  // Depth Pro 2 B's compile and each first run (the page's GPU_TIMEOUT, 15 s, for the rest)
const DP2_STALE_MS = 1500;         // a gap this long (tab hidden, depth paused) starts the memory afresh
const FOCAL_SAMPLES = 5;           // focal-length estimates (one every 10th depth run) whose median is used
// float16 <-> float32 (the model's input and output are float16)
const f2h = (() => { const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  return v => { f[0] = v; const x = u[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff;
    if (e <= 0) return s; if (e >= 31) return s | 0x7c00; const h = s | (e << 10) | (m >>> 13); return (m & 0x1000) ? h + 1 : h; }; })();
const F16_OF_BYTE = Uint16Array.from({ length: 256 }, (_, i) => f2h(i / 255));
let H2F = null;
function halfToFloat(a) {
  if (!(a instanceof Uint16Array)) return Float32Array.from(a);      // a Float16Array: already numbers
  if (!H2F) { H2F = new Float32Array(65536); for (let h = 0; h < 65536; h++) { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; H2F[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15); } }
  const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) o[i] = H2F[a[i]]; return o;
}
const ARUCO = ['cv.js', 'aruco.js', 'dictionaries/apriltag_36h11.js'].map(f => `https://cdn.jsdelivr.net/npm/js-aruco2@2.0.0/src/${f}`);
export const DEPTH_SIZES = { s: [364, 210], m: [476, 266], l: [644, 364] };     // width, height: multiples of 14
const KP = ['nose', 'left eye', 'right eye', 'left ear', 'right ear', 'left shoulder', 'right shoulder', 'left elbow',
  'right elbow', 'left wrist', 'right wrist', 'left hip', 'right hip', 'left knee', 'right knee', 'left ankle', 'right ankle'];
// limbs: joint a, joint b, radius (m)
const BONES = [[5, 7, 0.042], [7, 9, 0.036], [6, 8, 0.042], [8, 10, 0.036], [11, 13, 0.058], [13, 15, 0.046],
  [12, 14, 0.058], [14, 16, 0.046], [5, 6, 0.045], [11, 12, 0.055]];
const TORSO = [5, 6, 11, 12];
const ARMS = new Set([7, 8, 9, 10]);   // elbows and wrists: the only joints off the body's upright plane
const ASSUMED_HFOV = 65;           // degrees, used only when no tag gives the focal length
const ASSUMED_SCENE_Z = 2.5;       // metres, used only when neither a tag, a person nor a plane gives the scale
// Body size, for the scale without a tag: adult averages. Eyes (pupil to pupil) about 63 mm (Dodgson 2004, mean 63 mm);
// shoulder points about 37 cm (ANSUR II biacromial breadth, about 39 cm men, 35 cm women). A turned head or body only
// shrinks them in the image, so the nearer of the two distances is used; children come out too far away.
const EYE_M = 0.063, SHOULDER_M = 0.37;
const TAG_WAIT_MS = 1500;          // without a tag in this long, start with assumptions (the tag is still looked for)
const POSE_MIN = 0.4, VIS_MIN = 0.35;
const now = () => performance.now();

let api = null, el = null;
const S = {
  loaded: false, pose: null, depth: null, ep: '-', frameN: 0,
  opt: { depthEvery: 2, depthSize: 'm', depthModel: 'dp2', tagSide: 0.16, camH: 1.2, staticS: 1.5, zone: [0.35, 0.35, 0.65, 0.95], band: [0, 0.35], zoneShow: false, cloud: true, depthOn: false, view: 'camera', labels: 'hover', mapOn: true, wristHfov: 90,
    pointScale: 1, pointAlpha: 0.9, cloudStep: 2, maskPeople: false, poseTiles: 0, people: 'stick', meshW: 'medium', meshN: 3, meshSkel: true, meshShare: 0.5,
    headDir: true,      // the head's facing on live people (stick figures and the depth skeleton): face dots and a blue ray
    // object memory (memory.md): things kept while hidden; memShow: hidden things in 3D ('faint' or 'off'); memForgetS:
    // how long a hidden thing is kept (the page sets 60 s for videos); memPeople: people memory (grey figures for
    // hidden people; the arm's people stop never reads it): on, as the identical-tracks proof (U18, P5) passed (S9)
    memOn: true, memShow: 'faint', memForgetS: 1800, memPeople: true,
    // the room map (roommap.md 6.1): off at load. roomDraw: what the room is drawn as ('points' the live depth, 'map' the
    // fused map, 'both'); roomMaxM: fused out to 2 m (4 m: coarse); mapAnchor: the map's scale ('auto' and 'none': the
    // live depth's own, every frame; 'map': held to the first view, an experiment); mapAllowed: the page's "a fixed
    // webcam" (a video's camera moves and cuts)
    roomMap: false, roomDraw: 'points', roomMaxM: 2, mapAnchor: 'auto', maskArmMap: true, maskPeopleMap: true, appearGate: true, mapAllowed: true,
    // the "Level webcam" box: the fixed webcam's floor frame by levelPlane's rules (and zSteady); off: fix14's, as 14.2
    levelCam: true },
  objs: [], nextObj: 1, mem: null, memMs: 0, memBorrowN: 0, zone: { alert: false, hits: [] }, graph: null, rec: null,
  // people memory (memory.md 5): S.pmem's entries (S.ptracks) are its own objects, in the camera frame; S.pplLow: low-score
  // poses (0.20-0.40, the whole-frame run); S.pplExtra: low poses and coasting people for the room map's person mask (S-5)
  pmem: null, ptracks: [], pplLow: [], pplExtra: [], memLog: null,
  disp: null, dW: 0, dH: 0, dispFrame: -1, depthRuns: [],
  K: null, calib: null, tag: { obs: [], since: 0, tries: 0, last: null, lastAt: 0 }, plane: { normals: [], n: null, found: 0 },
  fit: null, people: [], tracks: [], nextId: 1, hist: {}, lastHud: 0, err: '',
  // shared with the room map (memory.md / roommap.md section 3): view epochs, calibration and base changes, test hooks
  viewEpoch: { n: 0, cam: 0, why: '', t: 0 }, calibVersion: 0, calibWhy: '', baseEpoch: { n: 0, t: 0 }, vidWH: null,
  // how far the picture has shifted (video px, summed over pans: camMotion); seg changes where that is not known (a cut,
  // a new source or video size); object memory moves a thing's last webcam box by the shift since it was seen (camPic)
  camShift: { seg: 0, x: 0, y: 0, cut: false },
  fitDrawn: [],          // the drawn, placed detections of the last second, newest per thing: the floor fit's thing boxes (fitThingBoxes)
  memDead: { people: false },   // memFail('people') fired: the low poses are not lifted until the box is ticked again
  test: { depthGain: null, depthGainScope: 'map', depthPaint: null, tapLive: 0, mapPaint: null, mapGain: null, dispPaint: null },
  // the room map's own restarts (cleared, settings, scale source, scale drift/jump), apart from S.viewEpoch (memory.md S-1)
  mapEpoch: { n: 0, why: '', t: 0 }, mapErr: '',
};

/* ---------- small linear algebra ---------- */
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = a => Math.hypot(a[0], a[1], a[2]);
const unit = a => mul(a, 1 / (norm(a) || 1));
function median(a) { if (!a.length) return NaN; const s = Float64Array.from(a).sort(); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; }

/* ---------- shared with the room map (memory.md and roommap.md, section 3) ----------
   S-1 view epochs: n counts every change of what the webcam's pixels mean; cam only those where the picture itself
   changed (the webcam moved, a new source, a new video size): webcam boxes and depth references from before are void.
   S-2 calibration: every write to S.calib, its Rw / o / hEst, or S.K is followed by calibChanged (tests/memory/
   calib_sites.mjs checks it), so a reader keyed on calibVersion never misses one. S-3 base: a base typed by the user.
   S-6 test hooks (tests only; the page never calls setTest): inert while null or 0. */
function bumpViewEpoch(why, camChanged) {
  const e = S.viewEpoch; e.n++; if (camChanged) e.cam++; e.why = why; e.t = now();
  // the picture's shift: a pan adds to it (camMotion); any other change of the picture is a cut (a new segment)
  if (camChanged && (why !== 'the webcam moved' || S.camShift.cut)) { S.camShift.seg++; S.camShift.cut = false; }
}
/* The picture's shift now, for object memory's ctx.pic (objmem _wboxNow: a box seen at shift a is at b - a now, within one
   segment; review, 8 Dec). Null while a cut is being handled. w: the picture's width (the re-id test's motion step). */
function camPic() { const c = S.camShift; return c.cut ? null : { seg: c.seg, x: c.x, y: c.y, w: S.vidWH ? S.vidWH[0] : 0 }; }
function calibChanged(why) { S.calibVersion++; S.calibWhy = why; }
function scaleClass() { return !S.fit ? 'none' : S.calib && S.calib.mode === 'tag' ? 'tag' : S.fit.how === 'tof' ? 'tof' : S.fit.how === 'model' ? 'model' : 'assumed'; }
function calibSnap() { const c = S.calib; return c && c.Rw ? { v: S.calibVersion, Rw: c.Rw.map(r => r.slice()), o: c.o.slice(), f: S.K ? S.K.f : c.f, mode: c.mode, scale: scaleClass() } : null; }
export function baseSet() { S.baseEpoch.n++; S.baseEpoch.t = now(); }
export function setTest(o) { Object.assign(S.test, o); if (o && o.tapLive > 0) S.test.tap = null; }   // tests only; index.html never calls it
export function testTap() { return S.test.tap || null; }   // the live people block's recorded input and output (tapLive)
const testHooks = () => Object.keys(S.test).filter(k => k !== 'depthGainScope' && k !== 'tap' && S.test[k]);
/* depthGain (scope 'disp') and depthPaint: applied to this frame's depth map right after the depth run, so everything
   downstream (fit, cloud, lift, things) sees it. depthGain multiplies depth (divides the disparity). */
function testDepth() {
  const T = S.test; if (!S.disp) return;
  if (T.depthGain && T.depthGainScope === 'disp') { const g = +T.depthGain(S.frameN, now()); if (g > 0 && g !== 1) { const D = S.disp; for (let i = 0; i < D.length; i++) D[i] /= g; } }
  if (T.depthPaint) T.depthPaint(S.disp, S.dW, S.dH, S.frameN);
  if (T.dispPaint) T.dispPaint(S.disp, S.dW, S.dH, { frameN: S.frameN, tS: now() / 1000 });   // roommap.md 14.6's name: the same scope
}
function solve(A, b) {                       // Gaussian elimination with partial pivoting, small dense systems
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
/* Homography from 4 plane points (X, Y) to 4 pixels (u, v), h33 = 1. */
function homography(P, U) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [X, Y] = P[i], [u, v] = U[i];
    A.push([X, Y, 1, 0, 0, 0, -u * X, -u * Y]); b.push(u);
    A.push([0, 0, 0, X, Y, 1, -v * X, -v * Y]); b.push(v);
  }
  const h = solve(A, b); if (!h) return null;
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
}
/* Focal length (square pixels, principal point at the image centre) from one plane homography: the two constraints
   that the plane's axes are orthogonal and of equal length in the camera, solved for 1/f^2 by least squares. */
function focalFromH(H, cx, cy) {
  const h = H.map(r => r.slice());
  for (let j = 0; j < 3; j++) { h[0][j] -= cx * h[2][j]; h[1][j] -= cy * h[2][j]; }
  const A1 = h[0][0] * h[0][1] + h[1][0] * h[1][1], B1 = h[2][0] * h[2][1];
  const A2 = h[0][0] ** 2 + h[1][0] ** 2 - h[0][1] ** 2 - h[1][1] ** 2, B2 = h[2][0] ** 2 - h[2][1] ** 2;
  const a = -(A1 * B1 + A2 * B2) / (A1 * A1 + A2 * A2);
  return a > 0 ? 1 / Math.sqrt(a) : NaN;
}
/* Pose of the plane (tag frame: X right, Y up the tag, Z out of the tag towards the camera) in the camera frame
   (x right, y down, z forward): p_cam = X r1 + Y r2 + t. */
function poseFromH(H, K) {
  const inv = c => [(c[0] - K.cx * c[2]) / K.f, (c[1] - K.cy * c[2]) / K.f, c[2]];
  const col = j => [H[0][j], H[1][j], H[2][j]];
  const m1 = inv(col(0)), m2 = inv(col(1)), m3 = inv(col(2));
  let l = 2 / (norm(m1) + norm(m2));
  if (m3[2] * l < 0) l = -l;
  let r1 = unit(mul(m1, l)); const r2raw = mul(m2, l);
  const r2 = unit(sub(r2raw, mul(r1, dot(r1, r2raw))));
  return { r1, r2, r3: cross(r1, r2), t: mul(m3, l) };
}

/* ---------- loading ---------- */
function loadScript(src) {
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = src; s.async = false; s.onload = res; s.onerror = () => rej(new Error(`could not load ${src.split('/').slice(-2).join('/')}`)); document.head.appendChild(s); });
}
async function makeSession(m, warm) {
  const buf = await api.fetchInto(m.files, m.bytes, m.name);
  let lastErr = null;
  for (const ep of api.epOrder()) {
    let sess = null;
    try {
      api.status(`World view: compiling ${m.name} for ${api.ep2name(ep)}…`);
      // compiled under the page's lock: ONNX Runtime Web fails ("memory access out of bounds") if a session is created while
      // the detector is running, which is the case when the world view is switched on with the webcam already going
      sess = (await api.gpuGuard(ep, api.lock.run(() => api.ort.InferenceSession.create(buf, { executionProviders: [ep], graphOptimizationLevel: 'all' })), `creating the ${m.name} session`)).value;
      for (let i = 0; i < 2; i++) await api.gpuGuard(ep, api.lock.run(() => sess.run(warm())), `first run of ${m.name}`);
      return { sess, ep };
    } catch (e) { lastErr = e; if (sess) api.lock.run(() => sess.release()).catch(() => {}); }
  }
  throw lastErr || new Error('no backend');
}

export async function init(apiIn, elIn) {
  api = apiIn; el = elIn;
  setupScene();
  el.hud.addEventListener('click', () => { S.hudFull = !S.hudFull; hud(); });
  const dm = isDP2(depthWanted()) ? dp2Model() : WORLD_MODELS.depth;
  api.status(`World view: downloading ${WORLD_MODELS.pose.name} (${(WORLD_MODELS.pose.bytes / 1e6).toFixed(1)} MB) and ${dm.name} (${(dm.bytes / 1e6).toFixed(1)} MB)…`);
  await api.ensureRuntime();
  const [pw, ph] = [WORLD_MODELS.pose.w, WORLD_MODELS.pose.h];
  const pose = await makeSession(WORLD_MODELS.pose, () => ({ images: new api.ort.Tensor('float32', new Float32Array(3 * pw * ph), [1, 3, ph, pw]) }));
  S.pose = pose.sess; S.ep = pose.ep;
  if (S.opt.depthOn) await loadDepth();         // otherwise loaded when switched on (people are placed by body size and feet)
  try { for (const u of ARUCO) await loadScript(u); S.detector = new AR.Detector({ dictionaryName: 'APRILTAG_36h11' }); }
  catch (e) { S.err = (S.err ? S.err + ' ' : '') + `Tag detector did not load (${e.message || e}); using the assumed camera height.`; }
  S.loaded = true;
  resetCalibration();
  return { ep: S.ep, depthEp: S.depthEp || '-', err: S.err };
}

/* A disk of the frame to leave out of the scene points, [centre x, centre y, radius] as fractions of the frame's width
   and height (the radius of its width), or null. */
export function setUiMask(m) { S.uiMask = m && m.length === 3 ? m : null; }   // the page clears it when the source changes
export function setOptions(o) {
  const before = { ...S.opt };
  Object.assign(S.opt, o);
  if (o.tagSide && o.tagSide !== before.tagSide && S.calib && S.calib.mode === 'tag') resetCalibration('the tag size changed');
  if (o.camH && o.camH !== before.camH && S.calib && S.calib.mode !== 'tag') resetCalibration('the camera height changed');
  // object memory switched on or off: a new memory (built at the next sighting) and no things; the people tracks
  // (S.tracks, S.people: the arm's people stop reads them) are never touched here
  if ('memOn' in o && !!o.memOn !== !!before.memOn) { S.opt.memOn = !!o.memOn; S.mem = null; S.objs = []; }
  // people memory switched on or off: only its own entries go (S.tracks and S.people stay, so the stop's input is never
  // emptied by a toggle)
  if ('memPeople' in o && o.memPeople) S.memDead.people = false;   // ticked again after an error: low poses are lifted again
  if ('memPeople' in o && !!o.memPeople !== !!before.memPeople) { S.opt.memPeople = !!o.memPeople; S.pmem = null; S.ptracks = []; S.pplExtra = S.pplExtra.filter(x => x.why === 'low'); }
  if (o.memForgetS && S.mem) S.mem.setForget(o.memForgetS);
  // the room map (roommap.md 6.1): its worker only while it is ticked and the source is a fixed webcam; a new map on
  // a change of its settings; ticked again after an error, it tries again
  if ('roomMap' in o && o.roomMap && !before.roomMap) S.mapErr = '';
  if ('roomMap' in o || 'mapAllowed' in o) { if (S.opt.roomMap && S.opt.mapAllowed !== false) mapStart(); else roomOff(); }
  if ('mapOn' in o && o.mapOn === false) deskOff();     // the desk map unticked (the worker starts at its first reading)
  if ('mapOn' in o && o.mapOn && !before.mapOn) S.mapErr = '';   // ticked again after an error: it tries again
  if (['mapAnchor', 'roomMaxM', 'maskPeopleMap', 'maskArmMap', 'appearGate'].some(k => k in o && o[k] !== before[k])) mapRestart('map settings changed');
  if (o.depthSize && o.depthSize !== before.depthSize && S.depthKind === 'dav2') { S.disp = null; }
  if (o.depthModel === 'dp2b' && before.depthModel !== 'dp2b') S.dp2bFailed = '';   // picked again after a failed load: it tries again
  if ('depthMem' in o && +o.depthMem !== +(before.depthMem || 4) && S.dp2MemFailed) { S.dp2MemFailed = ''; if (/-frame Depth Pro 2 S did not load/.test(S.err)) S.err = ''; }
  // switched model (or a memory that needs another graph): the new one loads below; a memory length within the same graph
  // starts the memory afresh at once
  if ((o.depthModel && o.depthModel !== before.depthModel) || ('depthMem' in o && +o.depthMem !== +(before.depthMem || 4))) {
    // while a model loads (its 2 first runs) it is not dropped here: the check at the end of loadDepth drops it and loads
    // the one picked now (review 8 Dec: a drop mid-warm-up failed the second first run, counted as a failed load)
    const memWhy = !(o.depthModel && o.depthModel !== before.depthModel);
    if (S.depth && !S.depthLoading && !depthMatches()) dropDepth(memWhy ? 'depth memory changed' : 'depth model changed');
    // the room map starts once on a Depth Pro 2 memory change within the same graph too (r15.1; another graph or model
    // does through dropDepth's view epoch): the first maps, before the memory fills, wander in scale by about 2%. Not
    // while a model loads: the check at the end of loadDepth drops it (with the reason) if the graph no longer matches
    // (review 15.1: a restart here as well gave 2-3 restarts with mixed reasons)
    else { if (S.depth && isDP2(S.depthKind)) dp2Reset(); if (memWhy && isDP2(depthWanted()) && S.depth && !S.depthLoading) mapRestart('depth memory changed'); }
    S.hist.depth = []; S.hist.depthInf = [];         // the HUD's depth times: the new model's or memory's only
  }
  zoneDirty = true;
  if (cloud && (!S.opt.cloud || !S.opt.depthOn)) { cloud.visible = cloudHeld.visible = false; S.cloudN = S.cloudHeldN = 0; manAlpha(1); }   // no scene points: solid mannequins
  if (S.opt.maskPeople) manAlpha(1);
  if (o.view && o.view !== before.view && renderer) { userMovedView = false; placeView(); }
  // the "Level webcam" box changed: its own state starts again (the frame stays where it is until a map moves it)
  if ('levelCam' in o && o.levelCam !== before.levelCam) { S.level = null; S.plane.lhist = []; S.plane.hist = []; S.plane.lost = 0; S.plane.jump = 0; }
  if ('headDir' in o && o.headDir && !before.headDir) { S.hdDead = false; S.hdErr = ''; }   // ticked again after an error: it tries again
  if (o.people && o.people !== before.people) { dsTracks.clear(); S.dsHands = []; S.hands3d = []; meshTracks.clear(); if (scene) drawHands3d(); dirty = true; S.peopleErr = ''; if (o.people === 'mesh') { S.meshFailed = false; S.meshErr = ''; } }
  if (S.opt.people === 'mesh' && !S.meshFailed && S.loaded) meshEnsure();     // loads (or swaps the weights) only when picked
  if (S.opt.depthOn && !S.depth && !S.depthLoading && S.loaded) loadDepth();
  if (!S.opt.depthOn && before.depthOn) { S.disp = null; S.fit = S.calib && S.calib.mode === 'tag' ? S.fit : null; }
}
/* Which depth model: Depth Pro 2 S or B need WebGPU (float16 attention); without it, Depth Anything V2 Small. B that did
   not load (no connection to Hugging Face) falls back to S. */
function depthWanted() {
  if (S.opt.depthModel === 'dav2' || S.dp2Failed || !navigator.gpu || !api.epOrder().includes('webgpu')) return 'dav2';
  return S.opt.depthModel === 'dp2b' && !S.dp2bFailed ? 'dp2b' : 'dp2';
}
/* The Depth Pro 2 graph for the picked model and memory, and the memory frames it runs with (B: 4 at most). */
function dp2Model() {
  if (depthWanted() === 'dp2b') return WORLD_MODELS.dp2b;
  const k = dp2Mem(WORLD_MODELS.dp2w16); return k > 8 ? WORLD_MODELS.dp2w16 : k > 4 ? WORLD_MODELS.dp2w8 : WORLD_MODELS.dp2;
}
function dp2Mem(m) { const k = DP2_MEMS.includes(+S.opt.depthMem) ? +S.opt.depthMem : 4; return Math.min(k, m.win, S.dp2MemFailed ? 4 : 99); }
const depthMatches = () => depthWanted() === S.depthKind && (!isDP2(S.depthKind) || dp2Model() === S.dpModel);
function dropDepth(why = 'depth model changed') {
  const s = S.depth; S.depth = null; S.depthKind = ''; dp2Reset(); S.dpModel = null; S.disp = null;
  if (S.fit && !(S.calib && S.calib.mode === 'tag')) S.fit = null;
  bumpViewEpoch(why, false);
  if (s) api.lock.run(() => s.release()).catch(() => {});
}
/* The depth model (50 MB) loads only when it is switched on. */
async function loadDepth() {
  S.depthLoading = true;
  const want = depthWanted();
  let mTry = null, mine = null;
  try {
    if (isDP2(want)) {
      const m = mTry = dp2Model();
      let g, ext = null;
      if (m.b) g = await dp2bBytes(m);
      else { const [gb, data] = await Promise.all([api.fetchInto([m.graph], m.graphBytes, `${m.name} (graph)`), api.fetchInto(m.files, m.bytes, m.name)]); g = gb; ext = [{ path: m.data, data }]; }
      const outs = Object.keys(dp2St(m)).map(k => dp2Out(m, k));
      api.status(`World view: compiling ${m.name} for ${api.ep2name('webgpu')}…`);
      // B (199 MB) gets 60 s for its compile and each first run, not the page's 15 s: a slower GPU than the M5 Max (3.6 s)
      // would otherwise fail it (review 8 Dec)
      const tmo = m.b ? DP2B_GPU_TIMEOUT : undefined;
      const sess = (await api.gpuGuard('webgpu', api.lock.run(() => api.ort.InferenceSession.create(g, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all',
        ...(ext ? { externalData: ext } : {}), preferredOutputLocation: Object.fromEntries(outs.map(o => [o, 'gpu-buffer'])) })), `creating the ${m.name} session`, tmo)).value;
      g = ext = null;
      S.depth = mine = sess; S.depthKind = want; S.dpModel = m;
      const grey = m.b ? new Float32Array(3 * m.w * m.h).fill(128 / 255) : new Uint16Array(3 * m.w * m.h).fill(F16_OF_BYTE[128]);
      for (let i = 0; i < 2; i++) {
        await api.gpuGuard('webgpu', dp2Run(grey, 0.8 * m.w, sess, m), `first run of ${m.name}`, tmo);
        if (S.depth !== sess) { S.depthLoading = false; return; }   // dropped meanwhile (the world view released): not a failure
      }
      dp2Reset();
      S.depthEp = 'webgpu'; S.err = S.dp2bFailed && S.opt.depthModel === 'dp2b' ? `Depth Pro 2 B did not load (${S.dp2bFailed}); using Depth Pro 2 S.`
        : S.dp2MemFailed ? `The ${S.opt.depthMem}-frame Depth Pro 2 S did not load (${S.dp2MemFailed}); using a 4-frame memory.` : '';
    } else {
      const [dw, dh] = DEPTH_SIZES[S.opt.depthSize];
      const depth = await makeSession(WORLD_MODELS.depth, () => ({ pixel_values: new api.ort.Tensor('float32', new Float32Array(3 * dw * dh), [1, 3, dh, dw]) }));
      S.depth = depth.sess; S.depthEp = depth.ep; S.depthKind = 'dav2'; S.err = '';
    }
    S.disp = null;
    api.status(`World view: depth model ready (${isDP2(S.depthKind) ? S.dpModel.name : WORLD_MODELS.depth.name}) on ${api.ep2name(S.depthEp)}.`);
    // the model or the memory was changed while this one loaded: the one picked now loads instead
    if (!depthMatches()) { dropDepth(S.depthKind !== depthWanted() ? 'depth model changed' : 'depth memory changed'); S.depthLoading = false; if (S.opt.depthOn) return loadDepth(); return; }
  } catch (e) {
    // this load's model was dropped while it ran its first runs (released): not a failed load
    if (mine && S.depth !== mine) { S.depthLoading = false; return; }
    if (S.depth) dropDepth();
    S.err = `Depth model did not load (${e.message || e}).`;
    // the 8- or 16-frame S graph did not load: S with a 4-frame memory (not Depth Anything)
    if (want === 'dp2' && mTry && mTry.win > 4) { S.dp2MemFailed = String(e.message || e); S.err += ' Using a 4-frame memory.'; S.depthLoading = false; return loadDepth(); }
    if (want === 'dp2b') { S.dp2bFailed = String(e.message || e); S.err += ' Falling back to Depth Pro 2 S.'; S.depthLoading = false; return loadDepth(); }
    if (want === 'dp2') { S.dp2Failed = String(e.message || e); S.err += ' Falling back to Depth Anything V2 Small.'; S.depthLoading = false; return loadDepth(); }
  }
  S.depthLoading = false;
}
/* Depth Pro 2 B's 199 MB file, from Hugging Face (its redirect to the CDN is not cached by the browser, so the file is kept
   in the page's Cache Storage for the next switch or visit). Size and sha256 checked. ?dp2bUrl= (same origin only) loads a
   copy from the page's own server instead (tests). */
async function dp2bBytes(m) {
  let url = m.url;
  try { const v = new URLSearchParams(location.search).get('dp2bUrl'); if (v) { const u = new URL(v, location.href); if (u.origin === location.origin) url = u.href; } } catch (e) { /* the pinned URL */ }
  const sha = async b => crypto.subtle ? [...new Uint8Array(await crypto.subtle.digest('SHA-256', b))].map(x => x.toString(16).padStart(2, '0')).join('') : m.sha256;
  const cache = typeof caches !== 'undefined' ? await caches.open('fasteyes-models-1').catch(() => null) : null;
  if (cache) {
    // a cached copy is checked like a download (size and sha256, about 0.3 s): a bad one is deleted and downloaded again,
    // not hit at every later pick of B (review 15.1)
    const hit = await cache.match(url).catch(() => null);
    if (hit) { const b = new Uint8Array(await hit.arrayBuffer()); if (b.length === m.bytes && await sha(b) === m.sha256) return b; await cache.delete(url).catch(() => {}); }
  }
  const buf = await api.fetchInto([url], m.bytes, `${m.name} (${url === m.url ? 'from Hugging Face' : 'local copy'})`);
  if (buf.length !== m.bytes) throw new Error(`${m.name}: ${buf.length} bytes downloaded, ${m.bytes} expected`);
  const h = await sha(buf);
  if (h !== m.sha256) throw new Error(`${m.name}: sha256 ${h.slice(0, 12)}… is not the pinned file's`);
  if (cache) await cache.put(url, new Response(buf)).catch(() => {});   // storage full or blocked: downloaded again next time
  return buf;
}
/* Depth Pro 2's memory (4 frames; 1-4, 8 or 16 in Depth memory): the keys, values and prefixes of its temporal attention,
   fed back each run (on the GPU); S.dpN counts the runs since it started afresh.
   A reset while a run uses the memory (a new source, Recalibrate, stop: resetCalibration) leaves it to that run, which
   frees it when it ends: its GPU buffers are that run's inputs (r14 test, 7 Dec: the reset used to free them mid-run and
   the run then read the memory as null, a TypeError that stopped the analysis on a YouTube hand-off). */
const dp2Free = st => { if (st) for (const t of Object.values(st)) if (t && t.location === 'gpu-buffer') { try { t.dispose(); } catch (e) { /* already gone */ } } };
function dp2Reset() {
  if (S.dpState !== S.dpUsing) dp2Free(S.dpState);
  S.dpState = null; S.dpLast = 0; S.dpN = 0;
}
/* One run. frame: S float16 / B float32, [3, 384, 672] RGB in [0, 1]; f672 (B only): the focal length of the 672-wide frame.
   With fewer memory frames k than the graph's window, "filled" is fed fresh: ones in its last min(runs so far, k-1) slots. */
async function dp2Run(frame, f672, sess = S.depth, m = S.dpModel) {
  const { w, h } = m, ort = api.ort, spec = dp2St(m);
  if (!S.dpState) { S.dpState = Object.fromEntries(Object.entries(spec).map(([k, s]) => [k, new ort.Tensor('float16', new Uint16Array(s.reduce((a, b) => a * b, 1)), s)])); S.dpN = 0; }
  const st = S.dpState, k = dp2Mem(m), fk = m.b ? 'past_filled' : 'filled';
  const feeds = m.b ? { pixel_values: new ort.Tensor('float32', frame, [1, 3, h, w]), f_px: new ort.Tensor('float32', Float32Array.of(f672), [1]), ...st }
    : { frame: new ort.Tensor('float16', frame, [1, 3, h, w]), ...st };
  if (k < m.win) {
    const shp = spec[fk], n = shp.reduce((a, b) => a * b, 1), row = n / shp[0], on = Math.min(S.dpN || 0, k - 1);
    feeds[fk] = new ort.Tensor('float16', new Uint16Array(n).fill(0x3c00, n - on * row), shp);
  }
  S.dpUsing = st; let res;
  try { res = await api.lock.run(() => sess.run(feeds)); }
  catch (e) { S.dpUsing = null; if (S.dpState !== st) dp2Free(st); throw e; }
  S.dpUsing = null;
  const r = res.value;
  if (S.depth !== sess || S.dpState !== st) {          // the model dropped, or the memory started afresh, while it ran
    for (const key of Object.keys(spec)) try { r[dp2Out(m, key)].dispose(); } catch (e) { /* gone */ }
    if (S.dpState !== st) dp2Free(st);                  // reset meanwhile: freed now that the run is done with it
    return res;
  }
  S.dpState = Object.fromEntries(Object.keys(spec).map(key => [key, r[dp2Out(m, key)]]));
  dp2Free(st);
  S.dpN = (S.dpN || 0) + 1; S.dpLast = now();
  return res;
}
export function resetCalibration(why = 'Recalibrate') {
  dp2Reset(); S.fEst = null;
  S.calib = null; S.K = null; S.tag = { obs: [], since: now(), tries: 0, last: null, lastAt: 0 }; S.plane = { normals: [], n: null, found: 0 }; S.level = null;
  calibChanged('recalibrated'); bumpViewEpoch('recalibrated', false);
  S.fit = null; S.tracks = []; S.objs = []; S.bg = null; userMovedView = false; zoneDirty = true; for (const m of mannequins.values()) m.group.visible = false;
  dsTracks.clear(); S.dsHands = []; meshTracks.clear();
  S.tilt = null; S.tiltBuf = null; S.tiltInfo = null;
  omClear(why);
}
// (the source changing also comes through here: the scene points' memory and the camera-motion reference go with it)
export function stop(why = 'the source stopped') { dp2Reset(); dsTracks.clear(); hdClear(); meshTracks.clear(); S.dsHands = []; S.tracks = []; S.people = []; S.objs = []; S.bg = null; S.mot = null; S.zone = { alert: false, hits: [] }; for (const m of mannequins.values()) m.group.visible = false; bumpViewEpoch('the source changed', true); omClear(why); }
export function release() { mapStop(); dp2Reset(); focalDrop(); if (meshRun) { meshRun.release(); meshRun = null; } meshTracks.clear(); for (const s of [S.pose, S.depth]) if (s) api.lock.run(() => s.release()).catch(() => {}); S.pose = S.depth = null; S.depthKind = ''; S.dpModel = null; S.loaded = false; }

/* ---------- per frame ---------- */
const poseCanvas = document.createElement('canvas'), pctx = poseCanvas.getContext('2d', { willReadFrequently: true });
const depthCanvas = document.createElement('canvas'), dctx = depthCanvas.getContext('2d', { willReadFrequently: true });
let poseIn = null, depthIn = null;

function rec(k, v) { const h = S.hist[k] || (S.hist[k] = []); h.push(v); if (h.length > 90) h.shift(); }

export async function frame(src, W, H, T, det) {
  if (!S.loaded) return;
  S.frameN++;
  if (S.room.on) mapWatch();         // the room map's epochs (roommap.md 9): note the first reason of a change
  // the room map's stage rows (roommap.md 12): main thread on depth frames (0 on the others, as wDepth); the worker's
  // latest fusion and the latest upload to the 3D view, held from frame to frame (they run off the frame loop)
  if (mapWants()) { T.wRoom = 0; T.wRoomW = S.room.ms.length ? S.room.ms[S.room.ms.length - 1] : 0; T.wRoomUp = S.room.upMs || 0; }
  if (!S.K || S.K.W !== W || S.K.H !== H) { S.K = intrinsics(W, H, S.calib && S.calib.mode === 'tag' ? S.calib.f : null); calibChanged('the intrinsics were rebuilt'); }
  if (!S.vidWH || S.vidWH[0] !== W || S.vidWH[1] !== H) { if (S.vidWH) bumpViewEpoch('video size changed', true); S.vidWH = [W, H]; }
  let t = now();
  // 1. calibration: look for the tag until it is locked (and now and then afterwards when no tag was found)
  T.wTag = 0;
  if (S.detector && (!S.calib || (S.calib.mode !== 'tag' && S.frameN % 15 === 0))) {
    findTag(src, W, H); T.wTag = now() - t; rec('tag', T.wTag);
  }
  if (!S.calib && now() - S.tag.since > TAG_WAIT_MS) assumeCalibration(W, H);
  // 2. pose, every frame
  t = now();
  const ppl = await runPose(src, W, H, T);
  T.wPose = now() - t; rec('pose', T.wPose); rec('poseInf', T.wPoseInf);
  if (S.calib && S.calib.mode !== 'tag') { tiltLines(ppl); if (S.frameN % 15 === 0) estimateTilt(); }
  camMotion(src, W, H, ppl);         // is the webcam itself moving? (4 times a second, well under a millisecond)
  // 3. depth, every Nth frame; not while the model loads (Depth Pro 2's two first runs) or while a Depth Pro 2 run is
  // still going (another frame's): two runs fed the same memory, the first one's end freed it while the second still
  // had it as inputs, and its outputs got the same GPU buffers, a WebGPU error that stopped the analysis at its second
  // frame (r14 test, 7 Dec: head_check with the camera started while the model compiled)
  T.wDepth = 0;
  if (S.depth && !S.depthLoading && !(isDP2(S.depthKind) && S.dpUsing) && S.opt.depthOn && (S.frameN % S.opt.depthEvery === 0 || !S.disp)) {
    t = now(); await (isDP2(S.depthKind) ? runDepthDP2 : runDepth)(src, W, H, T); T.wDepth = now() - t; rec('depth', T.wDepth);
    if (S.test.depthGain || S.test.depthPaint || S.test.dispPaint) testDepth();   // tests only (S-6); inert otherwise
    if (!S.opt.depthOn) S.disp = null;   // switched off while the model ran: setOptions has already hidden the points and dropped the fit
    else {
      S.depthRuns.push(now()); while (S.depthRuns.length && now() - S.depthRuns[0] > 3000) S.depthRuns.shift();
      t = now(); fitDepth(W, H, ppl); const tc = now(); updateCloud(src, W, H, ppl); rec('cloud', now() - tc); T.wFit = now() - t;
      T.wRoom = S.room.mainFrame === S.frameN ? S.room.mainMs : 0;   // the room map's share (masks, fields, post), inside wLift
    }
  }
  // 4. lift, filter, track (the people memory step, with memPeople, runs at its end: T.wMem counts it and the things step)
  S.memMs = 0;
  t = now(); lift(ppl, W, H); T.wLift = now() - t + (T.wFit || 0); T.wFit = 0; rec('lift', T.wLift);
  try {                              // display only (People in 3D): an error here never stops the frame loop (nor S.poseT)
    if (S.testFault === 'frame' && dsOn()) throw new Error('test: the depth skeleton failed');
    if (dsOn()) { t = now(); liftDepthSkel(ppl, W, H); T.wDs = now() - t; rec('ds', T.wDs); }
    if (peopleMode() === 'mesh') { t = now(); meshSchedule(src, W, H, ppl); T.wMesh = now() - t; rec('meshCrop', T.wMesh); }   // crops now, the runs queue behind
  } catch (e) { peopleFail(e, 'placing'); }
  try { if (hdOn()) { t = now(); hdFrame(ppl); rec('hd', now() - t); } } catch (e) { hdFail(e); }   // display only (the head's facing)
  if (S.dsLogBuf) dsLogFrame(ppl);
  if (T.detInf > 0) rec('masks', T.detInf + (T.boxPost || 0));   // only frames where the detector ran (it skips depth frames)
  S.people = ppl; S.poseT = now();
  // 5. things: each mask a box at its depth, tracked; still ones frozen into the map; stop zone; scene graph
  // (object memory on: tracked by objmem.js, kept while hidden, and gone only when they should have been seen)
  t = now();
  if (det && det.fresh) liftObjects(det, W, H);
  if (!S.opt.memOn) ageObjects();
  zoneCheck(); S.graph = buildGraph();
  if (S.rec) recordFrame();
  T.wObj = now() - t; rec('objects', T.wObj);
  T.wMem = S.memMs; if (S.opt.memOn || S.opt.memPeople) rec('mem', T.wMem);   // part of the lift and things rows (not added to the total again)
  dirty = true;
}

/* The things' boxes the floor fit leaves out (round 14: every thing with a drawn detection in the last 1 s, its last
   box). The floor fit feeds people's depth, so the people stop's input. With object memory on, S.objs is the memory's
   things (kept alive by low-score sightings and borrowed places too), so the boxes come from S.fitDrawn instead: the
   drawn detections that were placed (liftObjects), the last second's, the newest of each thing (a newer box of the same
   class over it at IoU > 0.2, round 14's own box gate, replaces it). No memory state is read here (review, 7 Dec:
   safety-1; 8 Dec: by construction; safety_grep checks it). S.test.fitBoxes (tests only) counts the calls and boxes. */
function fitThingBoxes() {
  const tS = now() / 1000;
  if (!S.opt.memOn) return S.objs.filter(o => o.box && tS - o.lastSeen < 1).map(o => o.box);
  const out = S.fitDrawn.filter(d => tS - d.t < 1).map(d => d.box);
  if (S.test.fitBoxes) { const c = S.test.fitBoxes; c.calls++; c.boxes += out.length; }
  return out;
}
/* liftObjects (memory on): this frame's drawn, placed detections into S.fitDrawn (fitThingBoxes). */
function fitDrawnAdd(obs, tS) {
  const keep = S.fitDrawn.filter(d => tS - d.t < 1 && !obs.some(o => o.name === d.name && iou(o.box, d.box) > 0.2));
  S.fitDrawn = keep.concat(obs.map(o => ({ box: o.box.slice(), name: o.name, t: tS })));
}
/* True when the next frame runs depth: the page then skips its detector on that frame and keeps the last boxes. */
export function depthDue() { return !!(S.loaded && S.depth && S.opt.depthOn && S.disp && S.opt.depthEvery > 1 && (S.frameN + 1) % S.opt.depthEvery === 0); }

/* A tag calibration's focal length is remembered in this browser for that camera (by its name and the frame's shape),
   so a later visit without the tag starts from the measured field of view instead of the assumed one. Apple publishes no
   field of view for the MacBook cameras, so there is no table to look it up in. */
const camKey = (W, H) => { const l = api && api.camLabel ? api.camLabel() : ''; return l ? `fasteyes.world.hfov|${l}|${(W / H).toFixed(2)}` : ''; };
function memGet(k) { try { return k ? JSON.parse(localStorage.getItem(k) || 'null') : null; } catch (e) { return null; } }
function memSet(k, v) { try { if (k) localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage blocked */ } }
function intrinsics(W, H, f) {
  let hfov = ASSUMED_HFOV, src = 'assumed';
  if (f) { hfov = 2 * Math.atan(W / 2 / f) * 180 / Math.PI; src = 'tag'; }
  else {
    const r = memGet(camKey(W, H)), e = memGet(camKey(W, H) && camKey(W, H) + '|est');
    if (r && r.hfov > 30 && r.hfov < 120) { hfov = r.hfov; src = `remembered from a tag on ${r.at}`; }
    else if (S.fEst && S.fEst.done && S.fEst.W === W && S.fEst.H === H) { hfov = S.fEst.hfov; src = 'estimated by Depth Pro 2'; }
    else if (e && e.hfov > 30 && e.hfov < 120 && isDP2(S.opt.depthModel)) { hfov = e.hfov; src = `estimated by Depth Pro 2 on ${e.at}`; }
  }
  return { W, H, cx: W / 2, cy: H / 2, f: f || (W / 2) / Math.tan(hfov * Math.PI / 360), measured: !!f, hfov, src };
}

/* People: YOLO26n-pose on the whole frame, scaled into its 640x384 input (a 1280x720 frame at half size, so a person
   under about 60 px tall is often missed: the back rows of a crowd). With poseTiles 4 or 6 it also runs on 2x2 or 3x2
   overlapping tiles of the frame at about twice the scale, one run after another (the model takes one image a run),
   and merges: on the Army Harlem Shake frames this finds 15-25 people where the whole frame finds 5-10 (posecheck).
   A tile's person cut by an inner tile edge counts at 0.7 of its score (the neighbour sees them whole). */
async function runPose(src, W, H, T) {
  const nt = S.opt.poseTiles | 0, runs = [[0, 0, W, H]];
  if (nt === 4 || nt === 6) {
    const nx = nt === 6 ? 3 : 2, ny = 2, ov = 0.2, tw = W / (nx - (nx - 1) * ov), th = H / (ny - (ny - 1) * ov);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const x0 = Math.round(i * tw * (1 - ov)), y0 = Math.round(j * th * (1 - ov));
      runs.push([x0, y0, Math.min(W, Math.round(x0 + tw)) - x0, Math.min(H, Math.round(y0 + th)) - y0]);
    }
  }
  let all = [], inf = 0, low = [];
  for (let r = 0; r < runs.length; r++) {
    const [sx, sy, sw, sh] = runs[r], o = await poseOnce(src, sx, sy, sw, sh);
    inf += o.inf;
    for (const d of o.out) {
      if (r > 0) {                   // a tile: cut by an inner edge?
        const b = d.box, e = 3, cut = (sx > 0 && b[0] < sx + e) || (sy > 0 && b[1] < sy + e) || (sx + sw < W && b[2] > sx + sw - e) || (sy + sh < H && b[3] > sy + sh - e);
        if (cut) d.score *= 0.7;
      }
      if (d.score >= POSE_MIN) { d.src = r; all.push(d); }
      else if (r === 0) low.push(d);  // people memory's low-score poses: the whole-frame run only (never in the list returned)
    }
  }
  T.wPoseInf = inf; S.poseRuns = runs.length;
  if (runs.length === 1) { S.pplLow = lowPoses(low, all); return all; }
  all.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of all) if (keep.every(k => k.src === d.src ? iou(k.box, d.box) < 0.7 : iou(k.box, d.box) < 0.45 && ios(k.box, d.box) < 0.7)) keep.push(d);
  S.pplLow = lowPoses(low, keep);
  return keep;
}
/* Low-score poses (memory.md 5.1): 0.20 to 0.40 from the whole-frame run, overlapping no person in the list (IoU < 0.5)
   nor each other, at most 8. They keep a remembered person alive and mark where someone may be standing; they never
   enter the people list, so the feet, the fit, the cloud, the tilt, the camera-motion test and the arm see today's. */
function lowPoses(low, high) {
  low.sort((a, b) => b.score - a.score);
  const out = [];
  for (const d of low) {
    if (high.every(h => iou(h.box, d.box) < PH.LOW_NMS) && out.every(k => iou(k.box, d.box) < PH.LOW_NMS)) out.push(d);
    if (out.length >= PH.LOW_MAX) break;
  }
  return out;
}
async function poseOnce(src, sx, sy, sw, sh) {
  const { w: pw, h: ph } = WORLD_MODELS.pose;
  if (poseCanvas.width !== pw) { poseCanvas.width = pw; poseCanvas.height = ph; }
  const r = Math.min(pw / sw, ph / sh), nw = Math.round(sw * r), nh = Math.round(sh * r), dx = (pw - nw) >> 1, dy = (ph - nh) >> 1;
  pctx.fillStyle = 'rgb(114,114,114)'; pctx.fillRect(0, 0, pw, ph);
  pctx.drawImage(src, sx, sy, sw, sh, dx, dy, nw, nh);
  const px = pctx.getImageData(0, 0, pw, ph).data, n = pw * ph;
  if (!poseIn) poseIn = new Float32Array(3 * n);
  for (let i = 0, j = 0; i < n; i++, j += 4) { poseIn[i] = px[j] / 255; poseIn[n + i] = px[j + 1] / 255; poseIn[2 * n + i] = px[j + 2] / 255; }
  const t = now();
  const res = await api.lock.run(() => S.pose.run({ images: new api.ort.Tensor('float32', poseIn, [1, 3, ph, pw]) }));
  const o = res.value.output0.data, out = [];
  for (let i = 0; i < 300; i++) {
    const b = i * 57, sc = o[b + 4];
    if (sc < PH.POSE_LO) continue;   // 0.20: people memory's low band too (runPose returns only scores >= POSE_MIN, as before)
    const kp = new Float32Array(51);
    for (let k = 0; k < 17; k++) { kp[3 * k] = (o[b + 6 + 3 * k] - dx) / r + sx; kp[3 * k + 1] = (o[b + 7 + 3 * k] - dy) / r + sy; kp[3 * k + 2] = o[b + 8 + 3 * k]; }
    out.push({ box: [(o[b] - dx) / r + sx, (o[b + 1] - dy) / r + sy, (o[b + 2] - dx) / r + sx, (o[b + 3] - dy) / r + sy], score: sc, kp });
  }
  return { out, inf: now() - t - res.waited };
}

async function runDepth(src, W, H, T) {
  const [dw, dh] = DEPTH_SIZES[S.opt.depthSize];
  if (depthCanvas.width !== dw || depthCanvas.height !== dh) { depthCanvas.width = dw; depthCanvas.height = dh; depthIn = null; }
  dctx.drawImage(src, 0, 0, W, H, 0, 0, dw, dh);
  const px = dctx.getImageData(0, 0, dw, dh).data, n = dw * dh;
  if (!depthIn) depthIn = new Float32Array(3 * n);
  const M = [0.485, 0.456, 0.406], SD = [0.229, 0.224, 0.225];
  for (let i = 0, j = 0; i < n; i++, j += 4) for (let c = 0; c < 3; c++) depthIn[c * n + i] = (px[j + c] / 255 - M[c]) / SD[c];
  const t = now();
  const res = await api.lock.run(() => S.depth.run({ pixel_values: new api.ort.Tensor('float32', depthIn, [1, 3, dh, dw]) }));
  T.wDepthInf = now() - t - res.waited; rec('depthInf', T.wDepthInf);
  const d = res.value.predicted_depth;
  S.disp = d.data; S.dH = d.dims[1]; S.dW = d.dims[2]; S.dispFrame = S.frameN; S.dispKind = 'dav2';
}
/* Depth Pro 2 S: the frame squeezed to 672x384 (a 16:9 frame by 1.6% vertically), RGB in [0, 1] as float16; out comes
   inverse depth over the focal length, 1/z = inv * 672 / f672 (f672: the focal length in pixels of the 672-wide frame).
   B: the same frame as float32 and f672 (the page's focal: tag, remembered, estimated or the 65° assumption) in, metres
   out, turned into S's inverse depth (inv = f672 / (672 z), 0 for the sky's inf). A new f672 (the focal estimate landed,
   a tag locked) starts B's memory afresh. */
let dp2In = null, dp2In32 = null;
async function runDepthDP2(src, W, H, T) {
  const m = S.dpModel, sess = S.depth, kind = S.depthKind, { w: dw, h: dh } = m;
  // the focal read here, not after frame()'s awaits: Recalibrate (or a new source) meanwhile nulls S.K, and B then threw a
  // TypeError that stopped the analysis (review 8 Dec); the same intrinsics frame() builds at its next frame
  const K = S.K || intrinsics(W, H, null);
  if (depthCanvas.width !== dw || depthCanvas.height !== dh) { depthCanvas.width = dw; depthCanvas.height = dh; }
  dctx.drawImage(src, 0, 0, W, H, 0, 0, dw, dh);
  const px = dctx.getImageData(0, 0, dw, dh).data, n = dw * dh;
  let inp, f672 = 0;
  if (m.b) {
    if (!dp2In32) dp2In32 = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { dp2In32[i] = px[j] / 255; dp2In32[n + i] = px[j + 1] / 255; dp2In32[2 * n + i] = px[j + 2] / 255; }
    inp = dp2In32; f672 = K.f * dw / W;
    if (S.dpF && Math.abs(f672 / S.dpF - 1) > 0.002) dp2Reset();
    S.dpF = f672;
  } else {
    if (!dp2In) dp2In = new Uint16Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { dp2In[i] = F16_OF_BYTE[px[j]]; dp2In[n + i] = F16_OF_BYTE[px[j + 1]]; dp2In[2 * n + i] = F16_OF_BYTE[px[j + 2]]; }
    inp = dp2In;
  }
  if (S.dpLast && now() - S.dpLast > DP2_STALE_MS) dp2Reset();
  const t = now();
  const res = await dp2Run(inp, f672, sess, m);
  T.wDepthInf = now() - t - res.waited; rec('depthInf', T.wDepthInf);
  if (m.b) {
    const z = res.value.depth_meters, zd = z.data, d = new Float32Array(zd.length), c = f672 / dw;
    for (let i = 0; i < zd.length; i++) { const v = zd[i]; d[i] = v > 0 && v < Infinity ? c / v : 0; }
    S.disp = d; S.dH = z.dims[1]; S.dW = z.dims[2];
  } else { const d = res.value.inverse_depth; S.disp = halfToFloat(d.data); S.dH = d.dims[1]; S.dW = d.dims[2]; }
  S.dispFrame = S.frameN; S.dispKind = kind;
  focalStep(px, dw, dh, W, H);
}
/* The focal length when no tag measured it (and none is remembered): Depth Pro 2's focal network on FOCAL_SAMPLES frames
   (every 10th depth run), median, remembered for this camera. Without it the depth is in metres only up to the assumed
   65 degree field of view. The network loads once (53 MB) and is released after. */
async function focalStep(px, dw, dh, W, H) {
  const fsrc = S.K && S.K.src;
  if (!S.calib || S.calib.mode === 'tag' || !fsrc || fsrc !== 'assumed' || !isDP2(S.opt.depthModel)) return;
  const fe = S.fEst || (S.fEst = { n: 0, f: [], busy: false, sess: null, failed: false, W, H });
  if (fe.busy || fe.failed || fe.W !== W || fe.H !== H || (fe.n++ % 10) !== 0) return;
  fe.busy = true;
  try {
    if (!fe.sess) {
      const m = WORLD_MODELS.dp2focal, buf = await api.fetchInto(m.files, m.bytes, m.name);
      fe.sess = (await api.gpuGuard('webgpu', api.lock.run(() => api.ort.InferenceSession.create(buf, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' })), `creating the ${m.name} session`)).value;
    }
    const n = dw * dh, x = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { x[i] = px[j] / 255; x[n + i] = px[j + 1] / 255; x[2 * n + i] = px[j + 2] / 255; }
    const r = (await api.lock.run(() => fe.sess.run({ pixel_values: new api.ort.Tensor('float32', x, [1, 3, dh, dw]) }))).value;
    const f672 = r.f_px.data[0];
    if (f672 > 150 && f672 < 3000) fe.f.push(f672);
    if (fe.f.length >= FOCAL_SAMPLES && S.fEst === fe) {
      const hfov = 2 * Math.atan(dw / 2 / median(fe.f)) * 180 / Math.PI;
      fe.hfov = +hfov.toFixed(1); fe.done = true; focalDrop();
      memSet(camKey(W, H) && camKey(W, H) + '|est', { hfov: fe.hfov, at: new Date().toISOString().slice(0, 10) });
      if (S.calib && S.calib.mode !== 'tag' && S.K && S.K.src === 'assumed') { S.K = intrinsics(W, H, null); S.calib.f = S.K.f; S.calib.hfov = S.K.hfov; S.calib.fSrc = S.K.src; calibChanged('focal length estimated'); bumpViewEpoch('focal length estimated', false); zoneDirty = true; resetView(); }
    }
  } catch (e) { fe.failed = true; S.err = `Focal-length network failed (${e.message || e}); the depth uses the assumed field of view.`; focalDrop(); }
  fe.busy = false;
}
function focalDrop() { const fe = S.fEst; if (fe && fe.sess) { const s = fe.sess; fe.sess = null; api.lock.run(() => s.release()).catch(() => {}); } }

/* Disparity (relative inverse depth) near a pixel of the analysed frame: the 70th percentile of a small window, so a
   joint on a limb's edge reads the limb rather than the wall behind it (nearer = larger disparity). */
function dispAt(u, v, W, H, rad = 2) {
  if (!S.disp) return NaN;
  const x0 = Math.round(u * S.dW / W), y0 = Math.round(v * S.dH / H), vals = [];
  for (let y = y0 - rad; y <= y0 + rad; y++) for (let x = x0 - rad; x <= x0 + rad; x++) {
    if (x >= 0 && y >= 0 && x < S.dW && y < S.dH) vals.push(S.disp[y * S.dW + x]);
  }
  if (!vals.length) return NaN;
  vals.sort((a, b) => a - b); return vals[Math.min(vals.length - 1, Math.floor(vals.length * 0.7))];
}
const zFromDisp = d => { if (!S.fit || !(d > 0)) return NaN; const w = S.fit.a * d + S.fit.b; return w > 0.02 ? 1 / w : NaN; };

/* ---------- calibration ---------- */
function findTag(src, W, H) {
  S.tag.tries++;
  let img; try { img = src.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, W, H); } catch (e) { return; }
  const ms = S.detector.detect(img);
  // only tag #0 (the one on the "Print a tag" page): the 36h11 family has 587 ids, and textures in a room can pass for
  // one of them (a real room gave a #191 on a toy); a tag smaller than 16 px a side is too small to measure anything
  const m = ms.find(x => x.id === 0);
  if (!m) return;
  const c = m.corners, sides = [0, 1, 2, 3].map(i => Math.hypot(c[i].x - c[(i + 1) % 4].x, c[i].y - c[(i + 1) % 4].y));
  if (Math.min(...sides) < 16) return;
  S.tag.last = m.corners.map(c => [c.x, c.y]); S.tag.lastAt = now(); S.tag.id = m.id;
  S.tag.obs.push(S.tag.last);
  if (S.tag.obs.length >= 12 || (S.tag.obs.length >= 5 && now() - S.tag.since > 2500)) lockTag(W, H);
}

function lockTag(W, H) {
  const obs = S.tag.obs, s = S.opt.tagSide, h = s / 2;
  const U = [0, 1, 2, 3].map(i => [median(obs.map(o => o[i][0])), median(obs.map(o => o[i][1]))]);
  const P = [[-h, h], [h, h], [h, -h], [-h, -h]];
  const Hm = homography(P, U);
  if (!Hm) return;
  const f = focalFromH(Hm, W / 2, H / 2), hfov = 2 * Math.atan(W / 2 / f) * 180 / Math.PI;
  const fOk = isFinite(f) && hfov > 30 && hfov < 120;
  const K = intrinsics(W, H, fOk ? f : null);
  const p = poseFromH(Hm, K);
  const tilt = Math.acos(Math.min(1, Math.abs(p.r3[2]))) * 180 / Math.PI;     // 0 = tag faces the camera squarely
  // reprojection error of the averaged corners, in pixels
  const proj = ([X, Y]) => { const q = add(add(mul(p.r1, X), mul(p.r2, Y)), p.t); return [K.f * q[0] / q[2] + K.cx, K.f * q[1] / q[2] + K.cy]; };
  const rpe = Math.max(...P.map((X, i) => Math.hypot(proj(X)[0] - U[i][0], proj(X)[1] - U[i][1])));
  // a lock must hold together: corners reproject within 4 px, the camera is above the plane and the tag not seen edge-on;
  // otherwise the sightings are dropped and the search goes on (the assumptions stand in meanwhile)
  const camH = -dot(p.r3, p.t), dist = norm(p.t), grazing = Math.acos(Math.min(1, Math.abs(dot(p.r3, unit(p.t))))) * 180 / Math.PI;
  const bad = !(rpe < 4) ? `corners do not fit a square (${rpe.toFixed(0)} px)` : !(camH > 0.05) ? 'camera not above the tag plane'
    : !(dist > 0.1 && dist < 20) ? `tag ${dist.toFixed(2)} m away` : !(grazing < 82) ? `tag seen edge-on (${grazing.toFixed(0)}° from the line of sight)` : '';
  if (bad) { S.tag.obs = []; S.tag.rejected = (S.tag.rejected || 0) + 1; S.tag.why = bad; return; }
  const Rw = [p.r1, p.r2, p.r3], o = p.t;
  S.K = K;
  S.calib = { mode: 'tag', f: K.f, fMeasured: fOk, hfov: 2 * Math.atan(W / 2 / K.f) * 180 / Math.PI, Rw, o, side: s, n: obs.length,
              id: S.tag.id, tilt, rpe, corners: U, camHeight: -dot(p.r3, p.t), dist: norm(p.t) };   // height: camera above the tag plane (m)
  calibChanged('the tag locked'); bumpViewEpoch('tag locked', false);
  // table pixels with a known metric depth: a grid on the plane around the tag (up to 2.5 tag sides away)
  const samples = [];
  for (let gy = -5; gy <= 5; gy++) for (let gx = -5; gx <= 5; gx++) {
    const X = gx * s / 2, Y = gy * s / 2, q = add(add(mul(p.r1, X), mul(p.r2, Y)), p.t);
    if (q[2] < 0.05) continue;
    const u = K.f * q[0] / q[2] + K.cx, v = K.f * q[1] / q[2] + K.cy;
    if (u > 2 && v > 2 && u < W - 3 && v < H - 3) samples.push({ u, v, z: q[2] });
  }
  S.calib.samples = samples;
  if (fOk) memSet(camKey(W, H), { hfov: +S.calib.hfov.toFixed(1), at: new Date().toISOString().slice(0, 10) });
  S.fit = null; S.bg = null; resetView();          // the scale changes: the scene points' memory goes
}

function assumeCalibration(W, H) {
  S.K = intrinsics(W, H, null);
  S.calib = { mode: 'assumed', f: S.K.f, fMeasured: false, hfov: S.K.hfov, fSrc: S.K.src, camHeight: S.opt.camH, plane: 'pending', Rw: null, o: null };
  calibChanged('calibration assumed'); bumpViewEpoch('calibration assumed', false);
  S.sizeK = null; S.objK = null; S.objCue = null; S.hHist = []; S.bg = null; S.tilt = null; S.tiltBuf = null; S.tiltInfo = null;
  setPlaneFrame([0, -1, 0]);           // level camera until the depth shows a plane
  S.calib.plane = 'level (assumed)';
  resetView();
}
function setPlaneFrame(n) {          // world frame from a plane normal n (camera frame, pointing at the camera)
  n = unit(n);
  const X = unit(sub([1, 0, 0], mul(n, n[0]))), Y = cross(n, X);
  S.calib.Rw = [X, Y, n]; S.calib.o = mul(n, -S.opt.camH); S.calib.nrm = n; calibChanged('the plane changed');
}

/* ---------- the camera's tilt, from people standing upright (no tag) ----------
   A camera looking down on a square (from a window above it) sees upright bodies lean outwards towards the top of the
   frame: their lines meet below the picture, at the vanishing point of the vertical. Each person standing straight
   (ankles, knees, hips and shoulders seen; hips and knees on the ankle-to-shoulder line) gives one line, ankles to
   shoulders. The pitch and roll whose vertical best fits the last 400 lines (angle error capped at 12 degrees, so the
   few dancers who pass the straightness test do not pull it) give the floor's up direction in place of a level camera.
   A level camera's lines come out parallel and the fit says so (pitch near 0). The pitch is relative to the assumed
   field of view: a wider lens than assumed reads as a steeper tilt.
   The tilt shows only in how the lean changes across the frame, so it is used only when the lines come from across it
   (the middle 80% of their positions spanning at least 0.3 of the focal length, about a quarter of a 65° frame), when
   it fits clearly better than a level camera (RMS error under 4° and at most half the level camera's, which is over
   3.5°), and with the roll within ±10°. People at one spot (the room clip of Fig. 1: two people by a chair) cannot
   tell a tilted camera from a person leaning, and there a fit gave pitch -22° and roll 15° for a level camera. */
const TILT_LINES = 400, TILT_MIN_LINES = 24, TILT_MIN_FRAMES = 6;
function tiltLines(ppl) {
  if (!S.K) return;
  const K = S.K, T = S.tiltBuf || (S.tiltBuf = { lines: [], frames: 0 });
  let got = 0;
  for (const p of ppl) {
    const kp = p.kp, ok = j => kp[3 * j + 2] > 0.5;
    if (![5, 6, 11, 12, 13, 14, 15, 16].every(ok)) continue;
    const mid = (a, b) => [((kp[3 * a] + kp[3 * b]) / 2 - K.cx) / K.f, ((kp[3 * a + 1] + kp[3 * b + 1]) / 2 - K.cy) / K.f];
    const A = mid(15, 16), B = mid(5, 6), Hp = mid(11, 12), Kn = mid(13, 14);
    const dx = B[0] - A[0], dy = B[1] - A[1], L = Math.hypot(dx, dy);
    if (L * K.f < 30) continue;                        // under 30 px: too short to give a direction
    const off = P => Math.abs((P[0] - A[0]) * dy - (P[1] - A[1]) * dx) / (L * L);   // off the line, in body lengths
    if (off(Hp) > 0.08 || off(Kn) > 0.1) continue;     // bent: dancing, sitting, bowing
    T.lines.push([A[0], A[1], dx / L, dy / L]); got++;
  }
  if (got) T.frames++;
  if (T.lines.length > TILT_LINES) T.lines.splice(0, T.lines.length - TILT_LINES);
}
// the floor's up direction in the camera frame (x right, y down, z forward) for a camera pitched down and rolled
function upFrom(pitch, roll) { const c = Math.cos(pitch); return [c * Math.sin(roll), -c * Math.cos(roll), -Math.sin(pitch)]; }
function tiltCost(n, lines, cap) {
  let c = 0;
  for (const [ax, ay, dx, dy] of lines) {        // the vertical through the ankles' point, as seen in the image
    const tx = n[0] - ax * n[2], ty = n[1] - ay * n[2], tl = Math.hypot(tx, ty) || 1;
    c += Math.min(Math.acos(Math.max(-1, Math.min(1, (tx * dx + ty * dy) / tl))), cap) ** 2;
  }
  return c / lines.length;
}
function estimateTilt() {
  const T = S.tiltBuf; if (!T || T.lines.length < TILT_MIN_LINES || T.frames < TILT_MIN_FRAMES) return;
  const D = Math.PI / 180, cap = 12 * D, L = T.lines;
  let best = null;
  const at = (p, r) => { const c = tiltCost(upFrom(p, r), L, cap); if (!best || c < best.c) best = { c, p, r }; };
  for (let p = -20; p <= 80; p += 2) for (let r = -10; r <= 10; r += 2) at(p * D, r * D);
  const p0 = best.p, r0 = best.r;
  for (let p = -2; p <= 2; p += 0.25) for (let r = -2; r <= 2; r += 0.25) if (Math.abs(r0 / D + r) <= 10) at(p0 + p * D, r0 + r * D);
  const t = { pitch: best.p / D, roll: best.r / D, n: upFrom(best.p, best.r), lines: L.length, frames: T.frames,
              rmsDeg: Math.sqrt(best.c) / D, levelRmsDeg: Math.sqrt(tiltCost([0, -1, 0], L, cap)) / D };
  // used only when the lines agree (RMS error under 4°), beat a level camera clearly, and come from across the frame:
  // once dancers, bowing or a camera cut fill the buffer the fit gets loose (6° on the Army video's dance) and the last
  // good tilt stays until the lines agree again
  const xs = L.map(l => l[0]), span = quant(xs, 0.9) - quant(xs, 0.1);
  const good = t.rmsDeg < 4 && t.levelRmsDeg > 3.5 && t.levelRmsDeg >= 2 * t.rmsDeg && span >= 0.3;
  if (good) S.tilt = t;
  S.tiltInfo = { pitch: +t.pitch.toFixed(1), roll: +t.roll.toFixed(1), lines: L.length, rms: +t.rmsDeg.toFixed(1), levelRms: +t.levelRmsDeg.toFixed(1), span: +span.toFixed(2), used: good,
                 held: S.tilt && !good ? +S.tilt.pitch.toFixed(1) : null };
}
const upGuess = () => (S.tilt ? S.tilt.n : [0, -1, 0]);
const tiltOn = () => !!(S.tilt && S.calib && S.calib.nrm && dot(S.calib.nrm, S.tilt.n) > 0.9998);   // applied, not only measured
const tiltSay = () => (tiltOn() ? `tilted ${S.tilt.pitch.toFixed(0)}° down${Math.abs(S.tilt.roll) >= 1 ? `, rolled ${S.tilt.roll.toFixed(0)}°` : ''} (from ${S.tilt.lines} upright bodies)` : 'level, ASSUMED');
// the ray of pixel (u, v) and how steeply it points at the floor (its component down the floor's normal n)
const rayUV = (u, v) => [(u - S.K.cx) / S.K.f, (v - S.K.cy) / S.K.f, 1];
const downness = (n, r) => -(n[0] * r[0] + n[1] * r[1] + n[2] * r[2]);

/* ---------- the level webcam (Depth Pro 2, no tag) ----------
   Joel's live test (8 Dec): the scene and the people tipped, the horizon off level, when the laptop moved a little or
   he leaned in; it often snapped back after a few seconds, not always. Measured on a painted room (pw/level_probe.mjs):
   the plane test (any plane facing up within 45°, fitted within 4% of the band's depth) took a near slanted surface
   (rolled 25°) and the corner of a wall and the floor (pitched 40°, rolled 12°) as the floor, a lost floor put the frame
   back to level and the next lock took whatever came next, each with a jump and a re-placed 3D view.
   A webcam (the page's fixed webcam: not a video, not the wrist camera; a tag never comes here) sits on a laptop or a
   desk and points about level, so its floor frame follows one small set of rules (the "Level webcam" box, on by
   default; unticked, the floor search is fix14's, as 14.2):
   - level until the depth shows a floor clearly: a plane in the lower band fitted within 2% of the band's median depth
     and holding 45% of its points, rolled under 5°, pitched between 5° up and 45° down, 0.1-3 m below the camera; and
     8 of the last 12 such passing maps (within 4 s; a rejected map does not count against it) agree within 3°;
   - nothing new is taken while the webcam moves (and 1 s after) or while people cover half the lower band; after a move
     the maps from before it no longer count and the frame is free to find the new floor;
   - the frame turns towards what the maps agree on at most 2° a second (8° a second until it first gets there), so it
     never jumps, and it is never put back to level because the floor went out of view: the last frame is held;
   - once it has got there (settled) and the webcam has not moved, the floor cannot have changed (review rev15, a lean-in
     with a lap or an arm in view took the frame 16° and the height 1 m and did not always come back): a new aim within
     4° of the frame and of where it settled (and a height within 20%) only after it has held 2 s with 80% of the maps
     agreeing; a bigger one only after 10 s at 80%, and never to a plane nearer the camera than 0.8 of the floor's
     height (a lap, a desk edge); the height's "10 maps in a row" jump only before it settles;
   - the camera's height follows only maps whose plane passes and lies within 4° of the frame.
   The 3D view is never re-placed by it (the view places itself every 30 frames unless the user moved it). People are
   rebuilt upright on the frame's up (lift), so with the frame steady they stand steady. */
const LV = { roll: 5, pitchUp: 5, pitchDown: 45, tol: 0.02, inliers: 0.45, agree: 3, need: 8, of: 12, win: 4, slew: 2, slewFirst: 8, cover: 0.5, hNear: 4,
             dead: 1, deadLock: 2, near: 4, holdNear: 2, holdFar: 10, holdFrac: 0.8, hFar: 0.8, settleS: 3 };
const levelCam = () => S.opt.mapAllowed !== false && S.opt.levelCam !== false;   // the page's "a fixed webcam" (index.html mapAllowed) and the box
const pitchRoll = n => [Math.asin(Math.max(-1, Math.min(1, -n[2]))) * 180 / Math.PI, Math.atan2(n[0], -n[1]) * 180 / Math.PI];   // degrees down, degrees of roll
function levelPlane(mp, cover) {
  const P = S.plane, c = S.calib, tS = now() / 1000;
  const L = S.level || (S.level = { maps: 0, used: 0, changes: 0, why: '', reject: '', hold: '', settled: false, fresh: false, atAim: 0, t: tS, moves: 0, cand: null, reaims: 0, refused: 0 });
  const dt = Math.min(0.5, Math.max(0, tS - L.t)); L.t = tS; L.maps++;
  const ang = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b)))) * 180 / Math.PI;
  const med = ns => unit([median(ns.map(q => q[0])), median(ns.map(q => q[1])), median(ns.map(q => q[2]))]);
  const moves = (S.mot ? S.mot.moves : 0) + (S.test.levelMoves | 0);   // (levelMoves: tests only, a webcam move the painted depth cannot show)
  if (moves !== L.moves) { L.moves = moves; P.lhist = []; L.cand = null; L.settled = false; L.fresh = false; L.atAim = 0; P.jump = 0; L.hold = ''; }   // the webcam moved: free to find the new floor
  L.why = !camSteady() ? 'the webcam is moving' : cover > LV.cover ? 'people cover the lower part of the view' : mp.length <= 30 ? 'too little depth in the lower part of the view' : '';
  if (L.why) return;                                                 // held: nothing changes
  const tol = 0.04 * median(mp.map(p => p[2]));
  const hOf = n => { const hs = mp.map(p => -dot(n, p)).filter(x => x > 0), h0 = median(hs); return median(hs.filter(x => Math.abs(x - h0) < tol)); };
  const pl = ransacPlane(mp, 0.7, LV.tol);
  let n = null, hn = NaN;
  if (!pl) L.reject = 'no plane facing up';
  else {
    const [p, r] = pitchRoll(pl.n), h = hOf(pl.n);
    L.reject = pl.inliers < LV.inliers ? `a loose plane (${Math.round(100 * pl.inliers)}% of the points)` : Math.abs(r) > LV.roll ? `a plane rolled ${r.toFixed(0)}°`
      : p < -LV.pitchUp || p > LV.pitchDown ? `a plane pitched ${p.toFixed(0)}°` : !(h > 0.1 && h < 3) ? `a plane ${isFinite(h) ? h.toFixed(2) + ' m' : 'not'} below the camera` : '';
    if (!L.reject) { n = pl.n; hn = h; L.used++; }
  }
  // the passing maps of the last 4 s (at most 12): a rejected map neither counts for nor against the floor
  const H = P.lhist || (P.lhist = []);
  if (n) H.push({ t: tS, n, h: hn });
  while (H.length > LV.of || (H.length && tS - H[0].t > LV.win)) H.shift();
  let t = null, tH = NaN, nAg = 0;
  if (H.length >= LV.need) {
    const m = med(H.map(q => q.n)), ag = H.filter(q => ang(q.n, m) < LV.agree);
    if (ag.length >= LV.need) { t = med(ag.map(q => q.n)); tH = median(ag.map(q => q.h)); nAg = ag.length; }
  }
  const h0 = c.hFrom === 'plane' && c.hEst > 0 ? c.hEst : null;
  if (L.cand) { L.cand.all++; if (t && ang(t, L.cand.n) < LV.agree) L.cand.ok++; }   // a candidate: is it agreed on, map after map?
  if (t) {
    if (!(L.settled && P.n)) {                                       // finding the floor (first, after a move or a re-aim)
      if (!P.n || ang(t, P.n) > LV.dead) P.n = t;
      L.fresh = true; P.found++; c.plane = `found in the depth (${nAg} of the last ${H.length} passing maps agree)`; L.cand = null; L.hold = '';
    } else {                                                         // settled, the webcam not moved: the floor stays unless...
      const d = ang(t, P.n);
      if (d <= LV.deadLock) { L.cand = null; L.hold = ''; }
      else {
        if (!L.cand || ang(t, L.cand.n) > LV.agree) L.cand = { n: t, since: tS, ok: 0, all: 0 };
        L.cand.h = tH;
        const near = d < LV.near && ang(t, L.anchor || P.n) < LV.near, held = tS - L.cand.since;   // near: of this frame and of where it first settled (no walking off by steps)
        const agreeOk = L.cand.all > 0 && L.cand.ok >= LV.holdFrac * L.cand.all;
        const hOk = h0 == null || (near ? Math.abs(tH - h0) / h0 < 0.2 : tH >= LV.hFar * h0);
        L.hold = !hOk ? `a plane ${d.toFixed(0)}° off ${tH < h0 ? 'nearer than the floor' : 'at another height'} (${tH.toFixed(2)} m): not taken without a webcam move`
          : `a plane ${d.toFixed(0)}° off: taken if it holds ${near ? LV.holdNear : LV.holdFar} s (${held.toFixed(1)} s)`;
        if (hOk && agreeOk && held >= (near ? LV.holdNear : LV.holdFar)) {
          P.n = t; L.cand = null; L.hold = '';
          c.plane = `found in the depth (${nAg} of the last ${H.length} passing maps agree${near ? '' : `, held ${held.toFixed(0)} s`})`;
          if (!near) { L.settled = false; L.fresh = true; L.atAim = 0; P.jump = 0; L.reaims++; }      // a re-aim: the height may follow it
        } else if (!hOk) L.refused++;
      }
    }
  }
  if (P.n) {                                                         // turn towards it, slowly
    const a = ang(c.nrm, P.n);
    if (a > 0.05) {
      const step = Math.min(a, (L.settled ? LV.slew : LV.slewFirst) * dt), k = step / a;
      const nn = a - step < 0.05 ? P.n : unit(add(mul(c.nrm, Math.sin((1 - k) * a * Math.PI / 180)), mul(P.n, Math.sin(k * a * Math.PI / 180))));
      const h = h0 != null ? h0 : S.opt.camH;
      setPlaneFrame(nn); c.o = mul(c.nrm, -h); c.camHeight = h; calibChanged('the plane changed'); zoneDirty = true; L.changes++;
    } else if (!L.settled && L.fresh) {                              // there (an aim from maps since the last move): settled once
      L.atAim = L.atAim || tS;                                       // the height has been taken too (or 3 s on)
      if ((h0 != null && !P.jump) || tS - L.atAim > LV.settleS) { L.settled = true; L.anchor = P.n; }
    }
  }
  // the height: only from a map whose plane passed and lies along the frame (as fix14: slowly, single maps 20% off
  // ignored); 10 such maps in a row move it only before the frame settles (a fixed webcam's floor does not move)
  if (n && P.n && ang(n, c.nrm) < LV.hNear) {
    const h = hOf(c.nrm);
    if (h > 0.1 && h < 3) {
      let hN = h0;
      if (h0 == null) { hN = h; P.jump = 0; }
      else if (Math.abs(h - h0) / h0 < 0.2) { hN = 0.9 * h0 + 0.1 * h; P.jump = 0; }
      else if (!L.settled && (P.jump = (P.jump || 0) + 1) >= 10) { hN = h; P.jump = 0; }
      if (h0 == null || Math.abs(hN - h0) >= 0.005) { c.hEst = hN; c.o = mul(c.nrm, -hN); c.camHeight = hN; c.hFrom = 'plane'; calibChanged('the camera height moved'); zoneDirty = true; }
    }
  }
}

// the level webcam's state for stats() (tests, the HUD): on, the frame's and the agreed plane's pitch and roll, why held
function levelStats() {
  const L = S.level, c = S.calib, r = x => +x.toFixed(2);
  if (!levelCam() || !isDP2(S.dispKind) || !c || c.mode === 'tag') return { on: false, box: S.opt.levelCam !== false };
  const f = c.nrm ? pitchRoll(c.nrm) : null, t = S.plane.n ? pitchRoll(S.plane.n) : null;
  return { on: true, pitch: f && r(f[0]), roll: f && r(f[1]), target: t && [r(t[0]), r(t[1])], maps: L ? L.maps : 0, used: L ? L.used : 0, changes: L ? L.changes : 0, held: L ? L.why : '', reject: L ? L.reject : '',
           settled: !!(L && L.settled), hold: L ? L.hold : '', reaims: L ? L.reaims : 0, refused: L ? L.refused : 0, zHeld: S.zHeld || 0, zMatch: S.zMatch || null, zApply: !zStopLive() };
}
// one line for the calibration text: the frame's state and why a map was last turned down
function levelSay() {
  const s = levelStats(); if (!s.on) return '';
  const st = !S.plane.n ? 'level (no floor found yet)' : `pitched ${s.pitch.toFixed(0)}° down, rolled ${s.roll.toFixed(0)}°, ${s.settled ? 'settled' : 'finding the floor'}`;
  return ` Level webcam: ${st}${s.held ? `; held: ${s.held}` : ''}${s.hold ? `; ${s.hold}` : ''}${s.reject ? `; last map turned down: ${s.reject}` : ''}; ${s.used} of ${s.maps} maps passed.`;
}

/* Fit metric depth to this depth map. Tag: w = 1/z = a*d + b on table pixels around the tag (both terms when the
   pixels span enough depth, else b = 0), one pass of outlier removal. No tag: z = k/d, with k from the assumed camera
   height above the plane found in the lower part of the image, else from an assumed scene depth. */
function fitDepth(W, H, ppl) {
  if (!S.calib || !S.disp) return;
  const inBox = (u, v) => ppl.some(p => u > p.box[0] - 10 && u < p.box[2] + 10 && v > p.box[1] - 10 && v < p.box[3] + 10);
  if (S.calib.mode === 'tag') {
    const pts = [];
    for (const s of S.calib.samples) { if (inBox(s.u, s.v)) continue; const d = dispAt(s.u, s.v, W, H, 1); if (d > 0) pts.push([d, 1 / s.z, s.z]); }
    const f = fitAB(pts);
    S.fit = f ? { ...f, stale: false } : S.fit && { ...S.fit, stale: true };
    return;
  }
  // no tag, but the 8x8 depth sensor: its measured distances give the scale and the offset (preferred to any assumption)
  if (S.tof && S.tof.where() === 'webcam') {
    const pts = [];
    for (const s of S.tof.samples(S.K)) { const d = dispAt(s.u, s.v, W, H, 2); if (d > 0) pts.push([d, 1 / s.z, s.z]); }
    const f = fitAB(pts);
    if (f) { S.fit = { ...f, how: 'tof', stale: false }; return; }
  }
  // no tag, Depth Pro 2: the depth is metric already (1/z = inv * W / f, f the focal length of the full frame, as the
  // network's frame spans its whole width); the floor or table plane then gives the tilt and the camera's height in metres
  if (isDP2(S.dispKind)) {
    S.fit = { a: W / S.K.f, b: 0, n: 0, err: NaN, terms: 1, how: 'model', stale: false };
    const K = S.K, mp = [];
    let cut = 0, cells = 0;            // how much of the lower band people cover (the level webcam's pause)
    for (let v = H * 0.6; v < H * 0.98; v += H / 40) for (let u = W * 0.04; u < W * 0.96; u += W / 48) {
      cells++; if (inBox(u, v)) { cut++; continue; } const z = zFromDisp(dispAt(u, v, W, H, 0)); if (!(z > 0.1 && z < 30)) continue;
      mp.push([z * (u - K.cx) / K.f, z * (v - K.cy) / K.f, z]);
    }
    if (levelCam()) { levelPlane(mp, cut / (cells || 1)); return; }
    // The floor (or the table) is taken only when it looks like one, map after map (fix14, Joel's live test of 7 Dec:
    // a close webcam view gave the white wall behind a face as a "floor" tilted 55°, 5 m below the camera, and the whole
    // scene and the virtual arm swung with it): it faces up within 45° of a level camera's up (a camera tilted further
    // down than that is not expected here), lies 0.1-3 m below the camera, and 8 of the last 12 maps agree on it within
    // 8°. Locked, it is checked on every map: lost for 20 maps in a row (the camera turned, a video cut to another
    // scene), the frame goes back to level and the search starts again. The height follows the plane slowly and
    // ignores single maps more than 20% off (only 10 such maps in a row move it), so the scene does not bob.
    const P = S.plane, c = S.calib;
    if (mp.length <= 30) return;
    const tol = 0.04 * median(mp.map(p => p[2]));
    const hOf = n => { const hs = mp.map(p => -dot(n, p)).filter(x => x > 0), h0 = median(hs); return median(hs.filter(x => Math.abs(x - h0) < tol)); };
    const ang = (a, b) => Math.acos(Math.max(-1, Math.min(1, dot(a, b)))) * 180 / Math.PI;
    const pl = ransacPlane(mp, 0.7), hPl = pl ? hOf(pl.n) : NaN;
    const good = !!pl && pl.inliers > 0.35 && hPl > 0.1 && hPl < 3;
    if (!P.n) {
      (P.hist = P.hist || []).push(good ? pl.n : null); if (P.hist.length > 12) P.hist.shift();
      if (good) P.found++;
      const ns = P.hist.filter(Boolean);
      if (ns.length >= 8) {
        const n = unit([median(ns.map(q => q[0])), median(ns.map(q => q[1])), median(ns.map(q => q[2]))]), agree = ns.filter(q => ang(q, n) < 8);
        if (agree.length >= 8) {
          const n2 = unit([median(agree.map(q => q[0])), median(agree.map(q => q[1])), median(agree.map(q => q[2]))]);
          P.n = n2; P.normals = agree; P.lost = 0; P.jump = 0; setPlaneFrame(n2); c.hEst = null; c.hFrom = null; calibChanged('the plane changed');
          c.plane = `found in the depth (${agree.length} of the last ${P.hist.length} maps)`; resetView();
        }
      }
    } else {
      P.lost = good && ang(pl.n, P.n) < 10 ? 0 : (P.lost || 0) + 1;
      if (P.lost >= 20) {
        P.n = null; P.normals = []; P.hist = []; P.lost = 0; P.jump = 0; setPlaneFrame(upGuess());
        c.hEst = null; c.hFrom = null; c.camHeight = S.opt.camH; c.o = mul(c.nrm, -S.opt.camH); calibChanged('the plane was reset');
        c.plane = 'level (assumed): the floor went out of view'; zoneDirty = true; resetView(); return;
      }
    }
    if (P.n) {
      const h = hOf(c.nrm), h0 = c.hFrom === 'plane' && c.hEst > 0 ? c.hEst : null;
      if (h > 0.1 && h < 3) {
        let hN = h0;
        if (h0 == null) { hN = h; P.jump = 0; }
        else if (Math.abs(h - h0) / h0 < 0.2) { hN = 0.9 * h0 + 0.1 * h; P.jump = 0; }
        else if (++P.jump >= 10) { hN = h; P.jump = 0; }      // a real change (a different floor in view)
        // written (and calibChanged) only when it moves by 5 mm or more: the memory re-expresses places on each change
        if (h0 == null || Math.abs(hN - h0) >= 0.005) { c.hEst = hN; c.o = mul(c.nrm, -hN); c.camHeight = hN; c.hFrom = 'plane'; calibChanged('the camera height moved'); zoneDirty = true; }
      }
    }
    return;
  }
  // no tag: relative points in the lower band of the image (z_rel = 1/d)
  const K = S.K, pts = [];
  for (let v = H * 0.6; v < H * 0.98; v += H / 40) for (let u = W * 0.04; u < W * 0.96; u += W / 48) {
    if (inBox(u, v)) continue; const d = dispAt(u, v, W, H, 0); if (!(d > 0)) continue;
    const z = 1 / d; pts.push([z * (u - K.cx) / K.f, z * (v - K.cy) / K.f, z]);
  }
  // the plane's tilt is searched for only while nobody is in view: once a person sets the scale the camera is taken as
  // level (a plane fitted to depth with a guessed scale tilts by several degrees, which lifts or sinks a person far away)
  if (!S.plane.n && !S.sizeK && pts.length > 30) {
    const pl = ransacPlane(pts);
    if (pl && pl.inliers > 0.35) { S.plane.normals.push(pl.n); S.plane.found++; }
    if (S.plane.normals.length >= 8) {
      const n = unit([median(S.plane.normals.map(q => q[0])), median(S.plane.normals.map(q => q[1])), median(S.plane.normals.map(q => q[2]))]);
      S.plane.n = n; setPlaneFrame(n); S.calib.plane = `found in the depth (${S.plane.found} of ${S.plane.normals.length} maps)`; resetView();
    }
  }
  // first choice: body size. Each person's distance from the size of their eyes or shoulders, z = f * size / pixels,
  // pins the depth map's scale at that person (z = k / d); smoothed over depth maps and held when nobody is in view
  const ks = [];
  for (const p of ppl) { const zs = sizeZ(p), d = personDisp(p, W, H); if (isFinite(zs) && d > 0) ks.push(zs * d); }
  if (ks.length) { const kNow = median(ks); S.sizeK = S.sizeK ? Math.exp(0.75 * Math.log(S.sizeK) + 0.25 * Math.log(kNow)) : kNow; }
  // the camera's tilt from people standing upright, once there is one: the floor frame follows it (by more than 0.5°)
  if (S.tilt && S.sizeK && !S.plane.n) {
    const c = S.calib, n = S.tilt.n, turn = c.nrm ? Math.acos(Math.min(1, dot(c.nrm, n))) * 180 / Math.PI : 99;
    if (turn > 0.5) { setPlaneFrame(n); if (c.hEst) c.o = mul(n, -c.hEst); calibChanged('the tilt changed'); c.plane = tiltSay(); zoneDirty = true; if (turn > 5) resetView(); }
  }
  // better, when people's feet are in view: the floor in front of them. The camera level at height h above the floor
  // (h from the feet, at the body-size scale) puts a floor pixel at row v at depth z = h f / (v - cy): hundreds of metric
  // points, so the fit gets the depth map's offset as well as its scale and far walls stop running away. The people
  // stay in the fit as anchors at their body-size distance. Used only if the fit holds together (median error < 12%).
  // the camera's height straight from the image: a person's body-size distance and the row their ankles are on
  // (h = z (v - cy) / f + 8 cm), so it does not wait on the depth fit it feeds
  // (with the camera tilted, the ankle's ray dotted with the floor's normal in place of the row: h = z (-n.r) + 8 cm)
  const hs = [], nUp = S.calib.nrm || [0, -1, 0];
  for (const p of ppl) {
    const zs = sizeZ(p), an = [15, 16].filter(j => p.kp[3 * j + 2] > 0.5);
    if (!isFinite(zs) || !an.length) continue;
    const j = an.reduce((a, b) => (p.kp[3 * b + 1] > p.kp[3 * a + 1] ? b : a)), dn = downness(nUp, rayUV(p.kp[3 * j], p.kp[3 * j + 1]));
    if (dn > 0.05 * H / S.K.f) hs.push(zs * dn + 0.08);
  }
  if (hs.length) { (S.hHist = S.hHist || []).push(median(hs)); if (S.hHist.length > 40) S.hHist.shift(); }
  // trusted only when steady (the last 40 depth maps agree within 15%); otherwise the typed (assumed) camera height
  const hh = S.hHist || [], hq = hh.length >= 10 ? [quant(hh, 0.25), quant(hh, 0.5), quant(hh, 0.75)] : null;
  const steady = hq && (hq[2] - hq[0]) / hq[1] < 0.15 && hq[1] > 0.3 && hq[1] < 12;
  if (S.sizeK || steady) {
    const h = steady ? hq[1] : S.opt.camH, K = S.K, fp = [];
    { const c = S.calib; c.hEst = h; c.o = mul(c.nrm, -h); c.camHeight = h; c.hFrom = steady ? 'feet' : 'typed'; calibChanged('the camera height moved'); zoneDirty = true; }
    const feet = ppl.flatMap(p => [15, 16].filter(j => p.kp[3 * j + 2] > 0.5).map(j => p.kp[3 * j + 1]));
    const v0 = Math.max(2, feet.length ? Math.min(...feet) - 0.02 * H : K.cy + 0.25 * H), nF = S.calib.nrm || [0, -1, 0], dMin = 0.06 * H / K.f;
    const boxes = [...ppl.map(p => p.box), ...fitThingBoxes()];
    for (let v = v0; v < H - 2; v += H / 60) for (let u = W * 0.03; u < W * 0.97; u += W / 64) {
      if (boxes.some(b => u > b[0] && u < b[2] && v > b[1] - 4 && v < b[3] + 4)) continue;
      const dn = downness(nF, rayUV(u, v)); if (!(dn > dMin)) continue;   // above the horizon (or just under it)
      const z = h / dn; if (!(z > 0.3 && z < 40)) continue;
      const d = dispAt(u, v, W, H, 1); if (d > 0) fp.push([d, 1 / z, z]);
    }
    if (fp.length >= 40) {
      for (const p of ppl) { const zs = sizeZ(p), d = personDisp(p, W, H); if (isFinite(zs) && d > 0) for (let i = 0; i < 8; i++) fp.push([d, 1 / zs, zs]); }
      const f = fitAB(fp);
      if (f && f.terms === 2 && f.err < 0.12) {
        if (S.fit && S.fit.how === 'floor') { f.a = 0.8 * S.fit.a + 0.2 * f.a; f.b = 0.8 * S.fit.b + 0.2 * f.b; }   // smoothed: the scene does not breathe
        S.fit = { ...f, how: 'floor', stale: false }; return;
      }
    }
  }
  const n = S.calib.nrm;
  let k = NaN, how = '', hRel = NaN;
  if (S.plane.n && pts.length > 30) hRel = median(pts.map(p => -dot(n, p)).filter(x => x > 0));
  // second choice: the typical sizes of the things in view (a cup, a book, a teddy...)
  if (S.objCue && S.calib.mode !== 'tag') {
    const kNow = S.objCue.k * median(S.objCue.ratios); S.objN = S.objCue.ratios.length; S.objCue = null;
    if (kNow > 0 && isFinite(kNow)) S.objK = S.objK ? Math.exp(0.7 * Math.log(S.objK) + 0.3 * Math.log(kNow)) : kNow;
  }
  if (S.sizeK) {                     // the floor then comes from a person's feet (in lift), else the assumed height
    k = S.sizeK; how = 'person';
    if (S.plane.n) { S.plane.n = null; S.plane.normals = []; setPlaneFrame(upGuess()); if (S.calib.hEst) S.calib.o = mul(S.calib.nrm, -S.calib.hEst); calibChanged('the plane was reset'); S.calib.plane = S.tilt ? tiltSay() : 'level (assumed)'; resetView(); }
  }
  else if (S.objK) {                 // the plane found in the depth then gets its height from this scale
    k = S.objK; how = 'objects';
    if (hRel > 0) { const h = hRel * k, c = S.calib; c.hEst = c.hEst ? 0.8 * c.hEst + 0.2 * h : h; if (c.hEst > 0.05 && c.hEst < 4) { c.o = mul(n, -c.hEst); c.camHeight = c.hEst; c.hFrom = 'plane'; zoneDirty = true; } calibChanged('the camera height moved'); }
  }
  else if (hRel > 0) { k = S.opt.camH / hRel; how = 'plane'; }
  if (!isFinite(k)) {                // scene median depth assumed
    const ds = []; for (let v = H * 0.3; v < H * 0.7; v += H / 20) for (let u = W * 0.3; u < W * 0.7; u += W / 20) { const d = dispAt(u, v, W, H, 0); if (d > 0) ds.push(1 / d); }
    const m = median(ds); if (m > 0) { k = ASSUMED_SCENE_Z / m; how = 'scene'; }
  }
  if (isFinite(k)) S.fit = { a: 1 / k, b: 0, n: pts.length, err: NaN, terms: 1, how, stale: false };
}
/* A person's distance from their size in the image (NaN when neither the eyes nor the shoulders are clear enough). */
function sizeZ(p) {
  const kp = p.kp, f = S.K.f, vis = j => kp[3 * j + 2] > 0.5, px = (a, b) => Math.hypot(kp[3 * a] - kp[3 * b], kp[3 * a + 1] - kp[3 * b + 1]);
  const zs = [];
  if (vis(1) && vis(2) && px(1, 2) > 8) zs.push(f * EYE_M / px(1, 2));
  if (vis(5) && vis(6) && px(5, 6) > 24) zs.push(f * SHOULDER_M / px(5, 6));
  return zs.length ? Math.min(...zs) : NaN;
}
/* Body-size distance only when the eyes and the shoulders agree on it (within 25%), else null. */
function sizeZBoth(p) {
  const kp = p.kp, f = S.K.f, vis = j => kp[3 * j + 2] > 0.5, px = (a, b) => Math.hypot(kp[3 * a] - kp[3 * b], kp[3 * a + 1] - kp[3 * b + 1]);
  if (!(vis(1) && vis(2) && vis(5) && vis(6)) || px(1, 2) < 8 || px(5, 6) < 24) return null;
  const ze = f * EYE_M / px(1, 2), zs = f * SHOULDER_M / px(5, 6);
  return Math.max(ze, zs) / Math.min(ze, zs) < 1.25 ? (ze + zs) / 2 : null;
}
function personDisp(p, W, H) {       // the depth map at the joints whose size was measured (eyes, nose, shoulders)
  const kp = p.kp, ds = [];
  for (const j of [0, 1, 2, 5, 6]) if (kp[3 * j + 2] > 0.5) { const d = dispAt(kp[3 * j], kp[3 * j + 1], W, H); if (d > 0) ds.push(d); }
  return median(ds);
}
/* Fit 1/z = a*d + b to points [disparity, 1/z, z] (both terms when the depths spread enough, else b = 0), one pass of
   outlier removal; null when fewer than 8 points or the fit is not usable. Used for the tag and the 8x8 sensor. */
function fitAB(pts) {
  if (pts.length < 8) return null;
  const zs = pts.map(p => p[2]), spread = Math.max(...zs) / Math.min(...zs) > 1.15;
  const solveAB = P => {
    if (!spread) { let num = 0, den = 0; for (const [d, w] of P) { num += d * w; den += d * d; } return { a: num / den, b: 0 }; }
    let sd = 0, sw = 0, sdd = 0, sdw = 0; const n = P.length;
    for (const [d, w] of P) { sd += d; sw += w; sdd += d * d; sdw += d * w; }
    const a = (n * sdw - sd * sw) / (n * sdd - sd * sd); return { a, b: (sw - a * sd) / n };
  };
  let f = solveAB(pts);
  const res = pts.map(([d, w]) => w - (f.a * d + f.b)), mad = median(res.map(Math.abs)) * 1.4826 + 1e-6;
  const kept = pts.filter((_, i) => Math.abs(res[i]) < 3 * mad);
  if (kept.length >= 8) { f = solveAB(kept); pts = kept; }
  if (!(f.a > 0)) return null;
  const err = median(pts.map(([d, , z]) => Math.abs(1 / (f.a * d + f.b) - z) / z));
  return { ...f, n: pts.length, err, terms: spread ? 2 : 1 };
}
function ransacPlane(P, minUp = 0.3, tolK = 0.04) {   // minUp: how much the plane must face up (-n.y); 0.3 is 72° from up at most; tolK: the fit's band, of the median depth
  let best = null; const zs = median(P.map(p => p[2])), tol = tolK * zs;
  for (let it = 0; it < 80; it++) {
    const a = P[(Math.random() * P.length) | 0], b = P[(Math.random() * P.length) | 0], c = P[(Math.random() * P.length) | 0];
    let n = cross(sub(b, a), sub(c, a)); const l = norm(n); if (l < 1e-9) continue; n = mul(n, 1 / l);
    let d = -dot(n, a); if (d < 0) { n = mul(n, -1); d = -d; }          // n points at the camera
    if (n[1] > -minUp) continue;                                     // a floor or table seen from above faces up (-y)
    let cnt = 0; for (const p of P) if (Math.abs(dot(n, p) + d) < tol) cnt++;
    if (!best || cnt > best.cnt) best = { n, d, cnt };
  }
  return best && { n: best.n, inliers: best.cnt / P.length };
}

/* ---------- the scene: the depth map as coloured points ---------- */
// Every 2nd depth pixel (about 31,000 points at 476x266; option cloudStep 1: every pixel, about 127,000) back-projected
// with the current depth fit and coloured from the video, rebuilt on each depth map. Each point is a round dot about as
// big as the patch of image it stands for (1.4 grid cells as seen from the webcam, times pointScale, so its size grows
// with its distance from it), a little see-through (pointAlpha): near and far surfaces both look solid.
// People are drawn as points too, inside see-through mannequins. With the option maskPeople the cells on a person's
// body are left out instead (they are the mannequins): capsules round the pose skeleton,
// a little generous for the depth model's soft edges, and only where the depth is not clearly behind the person
// (0.45 m + 8% of their distance), so a wall seen between an arm and the body is drawn live. Behind a person the scene
// is drawn from memory: each cell keeps the last point seen there while nobody was in the way, drawn fainter and greyer
// while someone covers it (held over, not seen). The memory is dropped when the webcam moves, a calibration starts or
// locks, or the source changes.
// Dropped: points nearer than 15 cm or farther than CLOUD_MAX_M; "flying" points between a near and a far surface (the
// depth model blurs each edge into a ramp, which back-projects as streaks); points far below the floor (no tag: more than
// 0.5 m or 15% of their distance below it, depth noise; with a tag the plane is the table, so the room's floor under it
// stays, down to 2.5 m).
const CLOUD_STEP = 2, CLOUD_MAX_M = 30, CLOUD_CELL = 1.4, HELD_OPACITY = 0.4;
let cloud = null, cloudHeld = null, cloudCv = null, cloudCtx = null, cloudMask = null, cloudHist = null;
const SRGB = Float32Array.from({ length: 256 }, (_, i) => { const c = i / 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); });
const cloudEye = { value: new THREE.Vector3() };   // the webcam in three.js coordinates (the points' sizes grow with the distance from it)
/* Points of a fixed angular size as seen from the webcam (world size = size x distance from it); three.js's own points
   have one world size for all, which left far surfaces as sparse dots. Drawn as plain points if the shader differs. */
function cloudMaterial(held) {
  const m = new THREE.PointsMaterial({ size: 0.04, vertexColors: true, sizeAttenuation: true, ...(held ? { transparent: true, opacity: HELD_OPACITY, depthWrite: false } : {}) });
  m.transparent = true;
  m.onBeforeCompile = sh => {
    if (sh.fragmentShader.includes('void main() {')) sh.fragmentShader = sh.fragmentShader.replace('void main() {', 'void main() {\n\tif ( length( gl_PointCoord - vec2( 0.5 ) ) > 0.5 ) discard;');   // round dots
    if (!sh.vertexShader.includes('gl_PointSize = size;') || !sh.vertexShader.includes('#include <logdepthbuf_vertex>')) { m.userData.scaled = false; return; }
    sh.uniforms.cloudEye = cloudEye;
    sh.vertexShader = 'uniform vec3 cloudEye;\n' + sh.vertexShader
      .replace('gl_PointSize = size;', 'gl_PointSize = size * distance( cloudEye, transformed ) * projectionMatrix[ 1 ][ 1 ];')
      .replace('#include <logdepthbuf_vertex>', 'gl_PointSize = clamp( gl_PointSize, 1.0, 64.0 );\n\t#include <logdepthbuf_vertex>');
    m.userData.scaled = true;
  };
  m.customProgramCacheKey = () => held ? 'fasteyes-cloud-held-r' : 'fasteyes-cloud-r';
  return m;
}
function cloudPoints(n, held) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
  const p = new THREE.Points(g, cloudMaterial(held)); p.frustumCulled = false; p.userData.n = n; scene.add(p); return p;
}
function personZ(p, W, H) {          // a person's depth from the depth map: the median over the face, shoulders and hips
  const zs = [];
  for (const j of [0, 1, 2, 3, 4, 5, 6, 11, 12]) if (p.kp[3 * j + 2] > VIS_MIN) { const z = zFromDisp(dispAt(p.kp[3 * j], p.kp[3 * j + 1], W, H)); if (z > 0) zs.push(z); }
  return median(zs);
}
// a body as capsules: joint a, joint b, radius in shoulder widths (0.37 m on an adult: an upper arm's radius is about
// 0.05 m = 0.14, a thigh's 0.08 m = 0.22), with some room for clothes
const BODY_CAPS = [[5, 7, 0.16], [7, 9, 0.14], [6, 8, 0.16], [8, 10, 0.14], [11, 13, 0.24], [13, 15, 0.18], [12, 14, 0.24], [14, 16, 0.18],
  [5, 6, 0.22], [11, 12, 0.26], [5, 11, 0.2], [6, 12, 0.2]];
/* People on the cloud's grid (gw x gh cells of step depth pixels): bit 128 inside a person's box (2 cells of margin),
   the person's index + 1 in the low 7 bits on their body (the nearest person wins where bodies overlap). */
function bodyMask(M, ppl, zp, W, H, gw, gh, step) {
  M.fill(0);
  const k = S.dW / W / step, gx = u => u * k - 1.5 / step, gy = v => (v * S.dH / H - 1.5) / step;   // frame pixel -> grid cell
  const cap = (ax, ay, bx, by, rad, id) => {
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - rad)), x1 = Math.min(gw - 1, Math.ceil(Math.max(ax, bx) + rad));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by) - rad)), y1 = Math.min(gh - 1, Math.ceil(Math.max(ay, by) + rad));
    const ex = bx - ax, ey = by - ay, ee = ex * ex + ey * ey || 1e-9, r2 = rad * rad;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const t = Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / ee)), dx = x - ax - t * ex, dy = y - ay - t * ey;
      if (dx * dx + dy * dy <= r2) M[y * gw + x] = (M[y * gw + x] & 128) | id;
    }
  };
  for (const p of ppl) {
    const x0 = Math.max(0, Math.floor(gx(p.box[0])) - 2), x1 = Math.min(gw - 1, Math.ceil(gx(p.box[2])) + 2);
    const y0 = Math.max(0, Math.floor(gy(p.box[1])) - 2), y1 = Math.min(gh - 1, Math.ceil(gy(p.box[3])) + 2);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) M[y * gw + x] |= 128;
  }
  const Z = i => isFinite(zp[i]) ? zp[i] : 1e9;
  const order = ppl.map((_, i) => i).filter(i => i < 127).sort((a, b) => Z(b) - Z(a));     // far first: the nearer overwrite
  for (const i of order) {
    const kp = ppl[i].kp, box = ppl[i].box, id = i + 1, vis = j => kp[3 * j + 2] > VIS_MIN;
    const X = j => gx(kp[3 * j]), Y = j => gy(kp[3 * j + 1]), mid = (a, b) => [(X(a) + X(b)) / 2, (Y(a) + Y(b)) / 2];
    // a shoulder width in cells: the shoulders, the torso's length (about 1.4 shoulder widths) or a fifth of the box,
    // whichever is largest (a body turned sideways has narrow shoulders)
    let sw = 0.2 * Math.max(box[2] - box[0], box[3] - box[1]) * k;
    if (vis(5) && vis(6)) sw = Math.max(sw, Math.hypot(X(5) - X(6), Y(5) - Y(6)));
    const torso = [5, 6, 11, 12].every(vis) ? [mid(5, 6), mid(11, 12)] : null;
    if (torso) sw = Math.max(sw, 0.71 * Math.hypot(torso[0][0] - torso[1][0], torso[0][1] - torso[1][1]));
    const R = r => 1.15 * r * sw + 1;                    // a little wider and one cell more: the depth model's edges are soft
    for (const [a, b, r] of BODY_CAPS) if (vis(a) && vis(b)) cap(X(a), Y(a), X(b), Y(b), R(r), id);
    if (torso) cap(torso[0][0], torso[0][1], torso[1][0], torso[1][1], R(0.4), id);
    for (const [w, e] of [[9, 7], [10, 8]]) if (vis(w) && vis(e)) cap(X(w), Y(w), X(w) + 0.35 * (X(w) - X(e)), Y(w) + 0.35 * (Y(w) - Y(e)), R(0.15), id);   // hands
    for (const a of [15, 16]) if (vis(a)) cap(X(a), Y(a), X(a), Y(a), R(0.18), id);                                         // feet
    const face = [0, 1, 2, 3, 4].filter(vis);
    if (face.length) {
      const hx = face.reduce((s, j) => s + X(j), 0) / face.length, hy = face.reduce((s, j) => s + Y(j), 0) / face.length;
      cap(hx, hy, hx, hy, R(0.34), id);                                                                                     // head
      if (vis(5) && vis(6)) { const m = mid(5, 6); cap(m[0], m[1], hx, hy, R(0.18), id); }                                  // neck
    }
  }
}
// a "flying" point: its neighbours two depth pixels either side are a near and a far surface (their disparities differ
// by more than 30% of its own) and it lies between them, more than 10% from both
const flying = (d, a, b) => (a - d) * (d - b) > 0 && Math.abs(a - b) > 0.3 * d && Math.abs(a - d) > 0.1 * d && Math.abs(b - d) > 0.1 * d;
function updateCloud(src, W, H, ppl) {
  // the live points are drawn unless the room is drawn as the map alone; the loop also runs, without drawing, to feed
  // the room map (roommap.md 6.2): F is this depth map's frame for the map's worker, or null. A depth map of a model
  // already switched away from (its run was in flight at the switch) is not fused: it would start the new map in the
  // old model's scale class, and the map would start again 10 depth maps later (step 7, P1)
  const drawLive = S.opt.cloud && roomDrawn() !== 'map', fuse = mapWants() && S.dispKind === S.depthKind;
  if ((!drawLive && !fuse) || !S.disp || !S.fit || !S.calib || !S.calib.Rw) { if (cloud) cloud.visible = cloudHeld.visible = false; S.cloudN = S.cloudHeldN = 0; S.cloudP90 = 0; manAlpha(1); return; }
  const step = S.opt.cloudStep === 1 ? 1 : CLOUD_STEP, gw = Math.floor(S.dW / step), gh = Math.floor(S.dH / step), n = gw * gh;
  if (!cloud || cloud.userData.n !== n) {
    for (const p of [cloud, cloudHeld]) if (p) { scene.remove(p); p.geometry.dispose(); p.material.dispose(); }
    cloud = cloudPoints(n, false); cloudHeld = cloudPoints(n, true); cloudMask = new Uint8Array(n);
  }
  if (!cloudCv) { cloudCv = document.createElement('canvas'); cloudCtx = cloudCv.getContext('2d', { willReadFrequently: true }); }
  if (cloudCv.width !== gw || cloudCv.height !== gh) { cloudCv.width = gw; cloudCv.height = gh; }
  cloudCtx.drawImage(src, 0, 0, W, H, 0, 0, gw, gh);
  const px = cloudCtx.getImageData(0, 0, gw, gh).data, pos = cloud.geometry.attributes.position.array, col = cloud.geometry.attributes.color.array;
  const hpos = cloudHeld.geometry.attributes.position.array, hcol = cloudHeld.geometry.attributes.color.array;
  const K = S.K, c = S.calib, R = c.Rw, o = c.o, D = S.disp, dW = S.dW, dH = S.dH, tag = c.mode === 'tag';
  // what was last seen in each cell with nobody in the way: depth along the camera axis and colour (camera frame, so a
  // change of the floor's height or tilt does not stale it)
  if (!S.bg || S.bg.n !== n || S.bg.W !== W || S.bg.H !== H) S.bg = { n, W, H, z: new Float32Array(n), col: new Float32Array(3 * n) };
  const bz = S.bg.z, bc = S.bg.col, M = cloudMask, zp = ppl.map(p => personZ(p, W, H));
  bodyMask(M, ppl, zp, W, H, gw, gh, step);
  let F = null; if (fuse) try { F = mapFrameStart(W, H, ppl, zp); } catch (e) { mapFail(e); }
  const keepBg = S.opt.cloud;   // S.bg as before: only while the points are on
  // black bars (a 4:3 or upright video in a 16:9 player, a letterboxed film): edge rows and columns that are black all
  // along are left out, one more cell inside for the blurred edge; a dark scene (bars over most of the frame) is kept
  const dark = j => px[j] < 20 && px[j + 1] < 20 && px[j + 2] < 20;
  let y0 = 0, y1 = gh - 1, x0 = 0, x1 = gw - 1;
  const rowDark = y => { let c = 0; for (let x = 0; x < gw; x++) if (!dark(4 * (y * gw + x))) c++; return c <= gw * 0.02; };
  const colDark = x => { let c = 0; for (let y = y0; y <= y1; y++) if (!dark(4 * (y * gw + x))) c++; return c <= (y1 - y0 + 1) * 0.02; };
  while (y0 < y1 && rowDark(y0)) y0++; while (y1 > y0 && rowDark(y1)) y1--;
  while (x0 < x1 && colDark(x0)) x0++; while (x1 > x0 && colDark(x1)) x1--;
  if (y1 - y0 < gh * 0.3 || x1 - x0 < gw * 0.3) { y0 = 0; y1 = gh - 1; x0 = 0; x1 = gw - 1; }
  else { if (y0 > 0) y0++; if (y1 < gh - 1) y1--; if (x0 > 0) x0++; if (x1 < gw - 1) x1--; }
  S.bars = [x0, y0, gw - 1 - x1, gh - 1 - y1];        // cells cut at the left, top, right, bottom
  // a disk the page asks to leave out (YouTube's round play button, for a few seconds after the video starts or jumps)
  const um = S.uiMask, ucx = um ? um[0] * gw : 0, ucy = um ? um[1] * gh : 0, ur2 = um ? (um[2] * gw) ** 2 : -1;
  const hist = cloudHist || (cloudHist = new Uint32Array(Math.ceil(CLOUD_MAX_M * 4)));   // distances in 25 cm bins (for the fog)
  hist.fill(0);
  // the world point (X, Y, Z up) of pixel (u, v) at depth z, written as three.js (x, y up, z) at index k of arr; returns Z
  const put = (arr, k, u, v, z) => {
    const qx = z * (u - K.cx) / K.f - o[0], qy = z * (v - K.cy) / K.f - o[1], qz = z - o[2];
    arr[3 * k] = R[0][0] * qx + R[0][1] * qy + R[0][2] * qz; arr[3 * k + 2] = -(R[1][0] * qx + R[1][1] * qy + R[1][2] * qz);
    return (arr[3 * k + 1] = R[2][0] * qx + R[2][1] * qy + R[2][2] * qz);
  };
  let k = 0, kh = 0;
  for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
    if (gx < x0 || gx > x1 || gy < y0 || gy > y1 || (gx - ucx) ** 2 + (gy - ucy) ** 2 < ur2) continue;
    const x = Math.min(dW - 1, gx * step + (step > 1 ? 1 : 0)), y = Math.min(dH - 1, gy * step + (step > 1 ? 1 : 0)), i = y * dW + x, cell = gy * gw + gx, u = (x + 0.5) * W / dW, v = (y + 0.5) * H / dH;
    const d = D[i], m = M[cell], who = m & 127;
    let z = zFromDisp(d);
    if (!(z > 0.15 && z < CLOUD_MAX_M)) z = NaN;
    else if (flying(d, x >= 2 ? D[i - 2] : d, x + 2 < dW ? D[i + 2] : d) || flying(d, y >= 2 ? D[i - 2 * dW] : d, y + 2 < dH ? D[i + 2 * dW] : d)) z = NaN;
    const zq = who ? zp[who - 1] : NaN, behind = who > 0 && z > zq + 0.45 + 0.08 * zq;
    if (F || !drawLive) {            // world Z for the below-floor test (put() does the same sum when it draws)
      const qx = z * (u - K.cx) / K.f - o[0], qy = z * (v - K.cy) / K.f - o[1], qz = z - o[2], Zw = R[2][0] * qx + R[2][1] * qy + R[2][2] * qz;
      const below = Zw < (tag ? -2.5 : -Math.max(0.5, 0.15 * z));
      if (F && (x & 1) && (y & 1)) { // the cell lands on the map's half grid: its depth, colour and class (section 4.3)
        const hx = x >> 1, hy = y >> 1;
        if (hx < F.gw && hy < F.gh) {
          const hc = hy * F.gw + hx, j = 4 * cell, ok = z > 0 && !below;
          F.z[hc] = ok ? z : NaN; F.rgb[3 * hc] = px[j]; F.rgb[3 * hc + 1] = px[j + 1]; F.rgb[3 * hc + 2] = px[j + 2];
          F.cls[hc] = cellClass(ok ? z : NaN, F.people && who > 0 && !behind, F.people ? F.BZ[hc] : NaN, F.armOn ? F.arm[hc] : 0);
        }
      }
      if (!drawLive) {               // nothing drawn: only the remembered room behind people, as before
        if (keepBg && z > 0 && !below && !(who && !behind) && (!(m & 128) || behind)) { const j = 4 * cell; bz[cell] = z; bc[3 * cell] = SRGB[px[j]]; bc[3 * cell + 1] = SRGB[px[j + 1]]; bc[3 * cell + 2] = SRGB[px[j + 2]]; }
        continue;
      }
    }
    if (who && !behind && !S.opt.maskPeople && z > 0) {   // on a person's body: drawn as seen (not remembered as the room)
      if (put(pos, k, u, v, z) < (tag ? -2.5 : -Math.max(0.5, 0.15 * z))) continue;
      const j = 4 * cell; col[3 * k] = SRGB[px[j]]; col[3 * k + 1] = SRGB[px[j + 1]]; col[3 * k + 2] = SRGB[px[j + 2]]; k++;
      hist[Math.min(hist.length - 1, (z * 4) | 0)]++;
      continue;
    }
    if (who && !behind) {            // on a person's body: drawn from memory, if something was seen behind them
      const zb = bz[cell];
      if (zb > 0 && !(zb < zq + 0.15)) {
        put(hpos, kh, u, v, zb);
        const r = bc[3 * cell], g = bc[3 * cell + 1], b = bc[3 * cell + 2], l = 0.55 * (0.2126 * r + 0.7152 * g + 0.0722 * b);
        hcol[3 * kh] = 0.8 * (0.45 * r + l); hcol[3 * kh + 1] = 0.8 * (0.45 * g + l); hcol[3 * kh + 2] = 0.8 * (0.45 * b + l);   // greyer and darker
        kh++;
      }
      continue;
    }
    if (!(z > 0)) continue;
    if (put(pos, k, u, v, z) < (tag ? -2.5 : -Math.max(0.5, 0.15 * z))) continue;   // far below the floor: depth noise
    const j = 4 * cell, r = SRGB[px[j]], g = SRGB[px[j + 1]], b = SRGB[px[j + 2]];
    col[3 * k] = r; col[3 * k + 1] = g; col[3 * k + 2] = b; k++;
    hist[Math.min(hist.length - 1, (z * 4) | 0)]++;
    if (!(m & 128) || behind) { bz[cell] = z; bc[3 * cell] = r; bc[3 * cell + 1] = g; bc[3 * cell + 2] = b; }   // nobody in the way: remembered
  }
  if (F) try { mapFeed(F, W, H); } catch (e) { mapFail(e); }   // a map error stops the map only
  const size = CLOUD_CELL * step * W / (dW * K.f);    // the angle a grid cell spans from the webcam, with some overlap
  for (const [p, cnt] of [[cloud, k], [cloudHeld, kh]]) {
    const g = p.geometry; g.setDrawRange(0, cnt);
    for (const a of [g.attributes.position, g.attributes.color]) { if (a.clearUpdateRanges) { a.clearUpdateRanges(); a.addUpdateRange(0, 3 * cnt); } a.needsUpdate = true; }
    p.material.size = (p.material.userData.scaled === false ? 0.04 : size) * (S.opt.pointScale || 1); p.visible = drawLive && cnt > 0;
    p.material.opacity = (p === cloudHeld ? HELD_OPACITY : 1) * Math.max(0.1, Math.min(1, S.opt.pointAlpha ?? 0.9));
  }
  manAlpha(k > 0 && !S.opt.maskPeople ? 0.35 : 1);   // with the people's own points drawn, they are see-through mannequins round them
  cloudEye.value.copy(W3(toWorld([0, 0, 0])));
  let acc = 0, p90 = 0;
  for (let b = 0; b < hist.length; b++) { acc += hist[b]; if (acc >= 0.9 * k) { p90 = (b + 1) / 4; break; } }
  S.cloudP90 = k > 200 ? p90 : 0; S.cloudN = k; S.cloudHeldN = kh; dirty = true;
}

/* ---------- the room map (roommap.md): main-thread side ----------
   Each depth map's half grid (floor(dW/2) × floor(dH/2) cells, frame pixel u = (2·gx + 1.5)·W/dW) goes to a module
   worker (mapworker.js) that fuses it into a TSDF in the webcam's own camera frame. Here: the cells' depth (the live
   depth, S.fit's scale), colour and class (0 static, 1 person, 2 arm, 255 invalid; section 4.3), filled in
   updateCloud's loop; the epochs (section 9); the frame pool and its transfers (section 5); stats and the HUD.
   One way only: nothing the map makes is read by S.fit, lift, the people, the things, the graph's positions or any of
   the arm's stops. The map's scale (the opt-in 'map' experiment) scales the worker's own input; it is never written
   anywhere else. A worker error stops the map, says so, and changes nothing else. */
const MAP_V = '2026-12-08r';   // the room map's landing tag (mapworker.js; it imports tsdf.js and mapscale.js with the same)
const ARM_BOARD_R = 0.035;           // m: the wrist camera's board, from the wrist point to the camera (roommap.md 14.3)
const R0 = () => ({ on: false, busy: false, pool: [], seq: 0, epoch: 0, key: '', why: '', t0: 0, frames: 0, posted: 0,
             dropped: 0, stale: 0, ms: [], live: 1, gain: 1, anchor: null, restarts: 0, restart: null, restartAt: 0, stat: null,
             ptsNext: null, ptsN: 0, upMs: 0, ups: 0, cls: '', clsNext: '', clsN: 0, armOut: false, armSim: false, cells: 0, BZ: null, arm: null,
             refWant: 0, ref: null, mainMs: 0, mainFrame: -1, whyNext: '', hist: [], probe: 0 });   // a fresh object each time (its arrays are not shared)
S.room = R0();
/* the desk layer (roommap.md 4.5, 6.3): fed from wristTick while wMap (mapOn) is ticked and the angles are real */
const D0 = () => ({ on: false, epoch: 0, why: '', t0: 0, readings: 0, fused: 0, skippedMoving: 0, skippedGap: 0, prev: null, last: null,
             stat: null, ptsNext: null, ptsN: 0, seq: 0, legacy: 0, ms: [], fov: 60 });
S.desk = D0();
/* the map worker, shared by both layers: created when the room map or the desk map first needs it, terminated when
   neither does (or the world view is released); { w, ready } */
let MW = null;
const mapWants = () => !!(S.opt.roomMap && S.opt.mapAllowed && S.room.on && MW && MW.ready && !S.mapErr);
/* what the room is drawn as now: the chosen roomDraw only while the map runs (ticked, a fixed webcam, no error); else
   the live points as before, so a video source or a map error never leaves the 3D view without its points */
const roomDrawn = () => S.opt.roomMap && S.opt.mapAllowed !== false && !S.mapErr && ['map', 'both'].includes(S.opt.roomDraw) ? S.opt.roomDraw : 'points';
/* the map's own restarts (cleared, settings changed, the scale source changed, scale drift or jump) */
function mapRestart(why) { const M = S.mapEpoch; M.n++; M.why = why; M.t = now(); }
/* any map error (main thread or worker): both layers stop, the error is shown, nothing else changes */
function mapFail(e) {
  S.mapErr = String((e && e.message) || e || 'unknown error');
  mapStop();
}
function mapWorker() {
  if (MW) return MW;
  if (S.mapErr) return null;
  let w;
  try { w = new Worker(new URL(`./mapworker.js?v=${MAP_V}`, import.meta.url), { type: 'module' }); }
  catch (e) { mapFail(e); return null; }
  MW = { w, ready: false };
  w.onmessage = e => { try { mapMessage(e.data); } catch (err) { mapFail(err); } };
  w.onerror = e => { e.preventDefault(); mapFail(e.message || 'the map worker failed to load'); };
  w.onmessageerror = () => mapFail('a message to the map worker could not be read');
  w.postMessage({ t: 'init' });
  return MW;
}
/* the room layer on (ticked, a fixed webcam) */
function mapStart() {
  if (S.room.on || S.mapErr || !mapWorker()) return;
  S.room = { ...R0(), on: true, t0: now(), why: 'the room map was switched on' };
}
/* the room layer off; the worker too unless the desk layer still uses it (its room layer is then emptied) */
function roomOff() {
  if (!S.room.on) return;
  S.room = R0(); roomPtsHide();
  if (S.desk.on && MW) MW.w.postMessage({ t: 'clear', layer: 'room', epoch: -1, why: 'the room map was switched off' });
  else mapStop();
}
/* the desk layer off; the worker too unless the room layer still uses it */
function deskOff() {
  if (!S.desk.on) return;
  const keep = S.room.on && MW;
  S.desk = { ...D0(), epoch: S.desk.epoch + 1 }; deskPtsHide();
  if (keep) MW.w.postMessage({ t: 'clear', layer: 'desk', epoch: S.desk.epoch, why: 'the desk map was switched off' });
  else mapStop();
}
/* both layers off and the worker gone (unticked, an error, the world view released) */
function mapStop() {
  if (MW) { const w = MW.w; w.onmessage = w.onerror = w.onmessageerror = null; w.terminate(); }
  MW = null;
  for (const f of mapReplies.values()) f({ error: S.mapErr || 'the map was switched off' });
  mapReplies.clear();
  S.room = R0(); S.desk = { ...D0(), epoch: S.desk.epoch + 1 };
  roomPtsHide(); deskPtsHide();
}
function mapMessage(m) {
  const R = S.room, D = S.desk;
  switch (m.t) {
    case 'ready': if (MW) MW.ready = true; return;
    case 'buffers':                  // the frame's arrays back, with what the worker did with it
      R.busy = false;
      if (m.z && R.pool.length < 2) R.pool.push({ z: m.z, cls: m.cls, rgb: m.rgb });
      if (m.stale || !R.on) return;
      R.frames = m.frames; R.anchor = { how: m.how, s: m.s, held: m.held, rejected: m.rejected, restarts: m.restarts }; R.live = m.live || 1;
      if (m.ms > 0) { R.ms.push(m.ms); if (R.ms.length > 90) R.ms.shift(); rec('wRoomW', m.ms); }
      R.hist.push({ t: Math.round(now()) / 1000, how: m.how, s: m.s, held: !!m.held, gain: R.gain, live: R.live, rejected: m.rejected, restart: m.restart || null });
      if (R.hist.length > 600) R.hist.shift();
      if (m.probe) R.probeLast = m.probe;
      if (m.restart) {               // the scale left the live depth's (map experiment only): start again
        R.restart = m.restart; R.restartAt = now(); R.restarts = m.restarts;
        mapRestart(m.restart === 'scale drift' ? "scale drift (the map's scale left the live depth's by over 5% for 2 s)" : 'scale jump (the live depth jumped by over 3% for 12 depth maps)');
      }
      return;
    case 'stat':
      if (m.layer === 'room' && R.on) R.stat = m;
      if (m.layer === 'desk' && D.on && m.epoch === D.epoch) D.stat = m;
      return;
    case 'points':                   // drawn in loop3 (mapUploads): the newest waits there, an older one goes back now
      if (m.layer === 'desk') {
        if (D.ptsNext) pointsBack('desk', D.ptsNext.pos, D.ptsNext.col);
        if (!D.on || m.epoch !== D.epoch) { D.ptsNext = null; pointsBack('desk', m.pos, m.col); return; }
        D.ptsNext = m; D.ptsN = m.n; return;
      }
      if (R.ptsNext) pointsBack('room', R.ptsNext.pos, R.ptsNext.col);
      if (!R.on) { R.ptsNext = null; pointsBack('room', m.pos, m.col); return; }
      R.ptsNext = m; R.ptsN = m.n; return;
    case 'ref': R.ref = m; return;
    case 'reply': { const f = mapReplies.get(m.id); if (f) { mapReplies.delete(m.id); f(m); } return; }
    case 'error': mapFail(`the map worker stopped (${m.message})`); return;
  }
}
const mapReplies = new Map();
let mapAsks = 0;
/* ask the worker (query, surface, probe): a Promise of its reply; { error } if the map is off, stops or takes over 5 s */
function mapAsk(msg, transfer = []) {
  if (!MW || !MW.ready) return Promise.resolve({ error: S.mapErr || 'the map is off' });
  const id = ++mapAsks;
  return new Promise(res => {
    const to = setTimeout(() => { if (mapReplies.delete(id)) res({ error: 'the map worker did not answer within 5 s' }); }, 5000);
    mapReplies.set(id, r => { clearTimeout(to); res(r); });
    MW.w.postMessage({ ...msg, id }, transfer);
  });
}
/* used point buffers back to the worker's pool (transferred: nothing is garbage-collected per post) */
function pointsBack(layer, pos, col) {
  if (MW && pos && pos.byteLength && col && col.byteLength) MW.w.postMessage({ t: 'points-back', layer, pos, col }, [pos.buffer, col.buffer]);
}
/* ---------- the room map in the 3D view (roommap.md 2 and 7) ----------
   One THREE.Points per layer, allocated at capacity (room 100k, desk 40k), its colour a normalised Uint8 RGBA attribute
   (sRGB bytes, turned linear in the shader; alpha 0.35-1 by how often a cell was seen: unsure surfaces look faint).
   The worker's buffers are swapped in (the used ones go back), so an upload is one bufferSubData of the drawn range. */
const ROOM_PTS = 100000, ROOM_VOX = 0.04, DESK_PTS = 40000, DESK_VOX = 0.02;
let roomGroup = null, roomPts = null, deskGroup = null, deskPts = null, wristLive = null;
function roomPtsHide() { if (roomPts) { roomPts.geometry.setDrawRange(0, 0); roomPts.userData.n = 0; roomGroup.visible = false; } }   // nothing drawn from a stopped map
function deskPtsHide() { if (deskPts) { deskPts.geometry.setDrawRange(0, 0); deskPts.userData.n = 0; deskGroup.visible = false; } }
function mapPointsObj(n, vox) {
  const g = new THREE.BufferGeometry();
  const pos = new THREE.BufferAttribute(new Float32Array(3 * n), 3), col = new THREE.BufferAttribute(new Uint8Array(4 * n), 4, true);
  pos.setUsage(THREE.DynamicDrawUsage); col.setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('position', pos); g.setAttribute('color', col); g.setDrawRange(0, 0);
  const m = new THREE.PointsMaterial({ size: vox * 1.25, sizeAttenuation: true, vertexColors: true, transparent: true, depthWrite: false });
  m.onBeforeCompile = sh => { sh.vertexShader = sh.vertexShader.replace('#include <color_vertex>', '#include <color_vertex>\n\tvColor.rgb = pow( vColor.rgb, vec3( 2.2 ) );'); };   // sRGB bytes -> linear
  const p = new THREE.Points(g, m); p.frustumCulled = false; p.userData.n = 0;
  return p;
}
/* a points message into its THREE.Points: swap the arrays in, the old ones back to the worker; ms spent */
function pointsSwap(P, m, layer) {
  const t0 = now(), g = P.geometry, pa = g.attributes.position, ca = g.attributes.color, n = m.n;
  if (m.pos.length === pa.array.length && m.col.length === ca.array.length) {
    const op = pa.array, oc = ca.array;
    pa.array = m.pos; ca.array = m.col;
    pointsBack(layer, op, oc);
  } else {                           // not a pool buffer (never expected): copy, and hand the message's arrays back
    pa.array.set(m.pos.subarray(0, 3 * n)); ca.array.set(m.col.subarray(0, 4 * n));
    pointsBack(layer, m.pos, m.col);
  }
  for (const [a, k] of [[pa, 3], [ca, 4]]) { a.clearUpdateRanges(); a.addUpdateRange(0, k * n); a.needsUpdate = true; }
  g.setDrawRange(0, n); P.userData.n = n; P.userData.epoch = m.epoch;
  return now() - t0;
}
/* the pending point uploads (loop3, before the render that sends them to the GPU); -1 when there was none */
function mapUploads() {
  const R = S.room, D = S.desk; let ms = -1;
  if (R.ptsNext && roomPts) { const m = R.ptsNext; R.ptsNext = null; ms = pointsSwap(roomPts, m, 'room'); R.ups++; }
  if (D.ptsNext && deskPts) { const m = D.ptsNext; D.ptsNext = null; rec('wDeskUp', pointsSwap(deskPts, m, 'desk')); }
  return ms;
}
/* the layers' matrices (roommap.md 2), every loop3 tick. Room: camera frame (map scale) -> world -> three.js:
   x = R0·(p/L) - R0·o, y = R2·(p/L) - R2·o, z = -(R1·(p/L) - R1·o), L = map depth ÷ live depth of the latest fused
   frame (1 unless the 'map' experiment or a test gain is on), so the map sits in the live depth's scale. */
function mapPlace() {
  if (!roomGroup) return;
  deskPlace();
  const R = S.room, c = S.calib, how = roomDrawn();
  const on = how !== 'points' && R.on && roomPts.userData.n > 0 && roomPts.userData.epoch === R.epoch && !!(c && c.Rw);
  roomGroup.visible = on;
  if (!on) return;
  const Rw = c.Rw, o = c.o, Li = 1 / (R.live > 0 ? R.live : 1), ro = i => Rw[i][0] * o[0] + Rw[i][1] * o[1] + Rw[i][2] * o[2];
  roomGroup.matrix.set(Rw[0][0] * Li, Rw[0][1] * Li, Rw[0][2] * Li, -ro(0),
                       Rw[2][0] * Li, Rw[2][1] * Li, Rw[2][2] * Li, -ro(2),
                       -Rw[1][0] * Li, -Rw[1][1] * Li, -Rw[1][2] * Li, ro(1),
                       0, 0, 0, 1);
  roomGroup.matrixWorldNeedsUpdate = true;
  roomPts.material.opacity = how === 'both' ? 0.6 : 1;
}
/* Desk: base frame -> world -> three.js, M = W3 · T(b0, b1, b3) · Rz(yaw), b = baseWorld() (yaw in degrees): the
   desk layer is pure FK in the arm's base frame, so it follows the drawn arm wherever its base is placed */
function deskPlace() {
  const D = S.desk, b = S.arm && S.arm.baseWorld ? S.arm.baseWorld() : null;
  const on = D.on && S.opt.mapOn !== false && deskPts.userData.n > 0 && deskPts.userData.epoch === D.epoch && !!b;
  deskGroup.visible = on;
  if (!on) return;
  const y = b[2] * Math.PI / 180, c = Math.cos(y), sn = Math.sin(y);
  deskGroup.matrix.set(c, -sn, 0, b[0],
                       0, 0, 1, b[3] || 0,
                       -sn, -c, 0, -b[1],
                       0, 0, 0, 1);
  deskGroup.matrixWorldNeedsUpdate = true;
}
/* the arm as camera-frame capsules for the map's arm mask (roommap.md 14.3): the same chain points, radii and "only with
   real angles" rule as memory's armCapsulesCam (S-4), in metres instead of pixels, plus the wrist camera's board. Null
   with simulated angles: the drawn arm is not in the picture. */
function armCapsules3d() {
  const P = S.arm && S.arm.wristPose ? S.arm.wristPose() : null;
  if (!P || !P.live || !S.calib || !S.calib.Rw) return null;
  const g = S.arm.graph([]), J = g && g.joints_position; if (!J || J.length < 2) return null;
  const pc = J.map(toCam), caps = [];
  for (let i = 0; i + 1 < pc.length && i < ARM_LINK_R.length; i++) caps.push({ a: pc[i], b: pc[i + 1], r: ARM_LINK_R[i] });
  if (pc.length > 4 && P.pos) caps.push({ a: pc[4], b: toCam(P.pos), r: ARM_BOARD_R });
  return caps;
}
/* the half-grid frame for this depth map, or null (the worker busy: newest wins, this one is counted as dropped) */
function mapFrameStart(W, H, ppl, zp) {
  const R = S.room, t0 = now();
  if (R.busy) { R.dropped++; return null; }
  const gw = Math.floor(S.dW / 2), gh = Math.floor(S.dH / 2), nm = gw * gh;
  R.pool = R.pool.filter(b => b.z.length === nm);   // a new depth size: new buffers (a pool of 2, refilled as frames come back)
  const F = R.pool.pop() || { z: new Float32Array(nm), cls: new Uint8Array(nm), rgb: new Uint8Array(3 * nm) };
  F.cls.fill(255); F.z.fill(NaN);
  F.gw = gw; F.gh = gh; F.W = W; F.H = H; F.t0 = t0;
  F.grid = { gw, gh, su: 2 * W / S.dW, ou: 1.5 * W / S.dW, sv: 2 * H / S.dH, ov: 1.5 * H / S.dH, f: S.K.f, cx: S.K.cx, cy: S.K.cy };
  // people (section 4.3): the high-score poses' boxes at their depth, plus memory's low-score poses and coasting people
  // (S.pplExtra, from the frame before; memory.md S-5). bodyMask itself is not changed.
  F.people = S.opt.maskPeopleMap !== false;
  if (!R.BZ || R.BZ.length !== nm) { R.BZ = new Float32Array(nm); R.arm = new Uint8Array(nm); }
  F.BZ = R.BZ; F.BZ.fill(NaN);
  if (F.people) fillBoxDepth(F.BZ, ppl.map((p, i) => ({ box: p.box, z: zp[i] })).concat(S.pplExtra || []), F.grid);
  // the arm: its capsules plus 2 cm, whatever the depth, only while its angles are real
  F.arm = R.arm; F.arm.fill(0); F.caps = null;
  const caps = S.arm ? armCapsules3d() : null;
  R.armSim = !!S.arm && !caps && !!(S.arm.wristPose && S.arm.wristPose());
  F.armOn = !!caps && S.opt.maskArmMap !== false;
  if (caps) F.caps = caps;
  if (F.armOn) paintCapsules(F.arm, caps, F.grid, 0.02);
  R.armOut = F.armOn;
  F.ms0 = now() - t0;
  return F;
}
/* after the loop: the epoch, the test hooks (map input only), the scale class, then the post (transferred) */
function mapFeed(F, W, H) {
  const R = S.room, t0 = now(), T = S.test;
  // the scale class (tag / tof / model / assumed) changed and held for 10 depth maps: start again (section 9)
  // A new epoch first: it takes the scale class it starts in, so one change (a depth model change, which also changes
  // the class) starts the map once, with its own reason (step 7, P1: it used to start again 10 depth maps later)
  const cl = scaleClass();
  mapWatch();
  if (R.whyNext) { R.epoch++; R.why = R.whyNext; R.whyNext = ''; R.t0 = now(); R.cls = cl; R.clsN = 0; }
  if (!R.cls) R.cls = cl;
  else if (cl !== R.cls) { if (cl !== R.clsNext) { R.clsNext = cl; R.clsN = 0; } if (++R.clsN >= 10) { mapRestart(`scale source changed: ${R.cls} to ${cl}`); R.cls = cl; R.clsN = 0; } }
  else R.clsN = 0;
  // test hooks, the map's input only (memory.md S-6, roommap.md 14.6): never S.fit, the people, the things or the cloud
  let gain = 1;
  if (T.depthGain && T.depthGainScope === 'map') { const g = +T.depthGain(S.frameN, now()); if (g > 0 && isFinite(g)) gain = g; }
  if (T.mapGain) { const g = +T.mapGain(now() / 1000, S.frameN); if (g > 0 && isFinite(g)) gain *= g; }   // roommap.md 14.6: (tS, frameN), map input only
  if (T.mapPaint) {
    if (T.mapPaint === 'armCaps') {   // the undilated capsules' near side as depth; arm and person cells keep their class
      if (F.caps) { const D = capsuleDepth(F.caps, F.grid); for (let i = 0; i < D.length; i++) if (D[i] > 0) { if (F.cls[i] === 1 || F.cls[i] === 2) continue; F.z[i] = D[i]; F.cls[i] = 0; } }
    } else T.mapPaint(F, F.grid);
  }
  if (gain !== 1) { const z = F.z; for (let i = 0; i < z.length; i++) z[i] *= gain; }
  R.gain = gain;
  const msg = { t: 'frame', epoch: R.epoch, why: R.why, seq: ++R.seq, tMs: now(), grid: F.grid, z: F.z, cls: F.cls, rgb: F.rgb,
                base: cl, stale: !!(S.fit && S.fit.stale), anchor: S.opt.mapAnchor || 'auto', zMax: S.opt.roomMaxM === 4 ? 4 : 2, gain,
                appearGate: S.opt.appearGate !== false, wantRef: now() - R.refWant < 5000, probe: now() - R.probe < 5000 };
  const tr = [F.z.buffer, F.cls.buffer, F.rgb.buffer];
  if (msg.probe) { msg.people = peopleSegs(); tr.push(msg.people.buffer); }   // tests (mapProbe): the people's bones, camera frame
  R.busy = true; R.posted++;
  MW.w.postMessage(msg, tr);
  const ms = F.ms0 + (now() - t0);
  R.mainMs = ms; R.mainFrame = S.frameN; rec('wRoom', ms);
}
/* Called every frame while the worker runs (and before each post): a view or map epoch since the last look means a new
   map. Its reason is the first change since the last fused depth map: Recalibrate, then "calibration assumed" 1.5 s
   later with no depth fused in between, starts the map once, "recalibrated". */
function mapWatch() {
  const R = S.room, key = `${S.viewEpoch.n}/${S.mapEpoch.n}`;
  if (key === R.key) return;
  if (R.key && !R.whyNext) R.whyNext = S.mapEpoch.t > S.viewEpoch.t ? S.mapEpoch.why : S.viewEpoch.why;
  R.key = key;
}
/* the scale the map is in, in words (section 8): measured only with a tag seen now or the 8×8 by the webcam */
function mapScaleLabel() {
  const c = S.calib, f = S.fit; if (!c || !f) return { text: 'no depth yet', measured: false };
  let t;
  if (c.mode === 'tag') t = f.stale ? "from the tag's last fit (the tag is not seen now)" : 'measured with the tag';
  else if (f.how === 'tof') t = 'measured by the 8×8 sensor by the webcam';
  else if (f.how === 'model') t = `model: Depth Pro 2's own metres (not measured, typically 4-9% off); focal ${c.fSrc === 'assumed' ? 'ASSUMED (65° field of view; a focal error passes straight into depth)' : /^estimated/.test(c.fSrc || '') ? 'ESTIMATED by its network' : 'measured with the tag'}`;
  else t = `ASSUMED: from ${f.how === 'person' ? 'body size' : f.how === 'objects' ? 'object sizes' : f.how === 'floor' ? 'the floor at the typed height' : 'a 2.5 m scene'} (Depth Anything)`;
  const measured = (c.mode === 'tag' && !f.stale) || f.how === 'tof';
  if (S.opt.mapAnchor === 'map' && !measured) t += ', held to the first view (experiment: steadier, not more accurate)';
  return { text: t, measured };
}
/* the room map's state, for stats(), the HUD and tests. Counts in the map's cells; live: map depth ÷ live depth. */
export function roomMapStats() {
  const R = S.room, st = R.stat, sc = mapScaleLabel(), q = (a, p) => quant(a.length ? a : [NaN], p);
  return { on: !!S.opt.roomMap, allowed: S.opt.mapAllowed !== false, worker: !!(MW && R.on), workerAlive: !!MW, ready: !!(MW && MW.ready), err: S.mapErr || '',
           epoch: R.epoch, why: R.why, startedS: R.t0 ? Math.round((now() - R.t0) / 100) / 10 : null, mapEpoch: S.mapEpoch.n, viewEpoch: S.viewEpoch.n,
           frames: R.frames, posted: R.posted, dropped: R.dropped, droppedFrac: R.posted + R.dropped ? R.dropped / (R.posted + R.dropped) : 0,
           workerMs: q(R.ms, 0.5), workerP90: q(R.ms, 0.9), mainMs: med('wRoom'), mainP90: quant(S.hist.wRoom || [NaN], 0.9), cloudMs: med('cloud'),
           surface: st ? st.surface : 0, free: st ? st.free : 0, coarse: st ? st.coarse : 0, bricks: st ? st.bricks : 0, cap: st ? st.cap : 0,
           full: !!(st && st.full), nearlyFull: !!(st && st.nearlyFull), people: st ? st.peopleCells : 0, peopleDropped: st ? st.peopleDropped : 0,
           bytes: st ? st.bytes : 0, points: R.ptsN, p90Z: st ? st.p90Z / (R.live || 1) : 0,
           draw: roomDrawn(), drawn: !!(roomGroup && roomGroup.visible), drawnN: roomPts ? roomPts.userData.n : 0,
           upMs: med('wRoomUp'), upP90: quant(S.hist.wRoomUp || [NaN], 0.9), uploads: R.ups,
           live: R.live, gain: R.gain, anchor: R.anchor, mode: S.opt.mapAnchor, restarts: R.restarts, restart: R.restart && now() - R.restartAt < 10000 ? R.restart : null,
           scale: sc.text, scaleMeasured: sc.measured, scaleClass: R.cls, maxM: S.opt.roomMaxM === 4 ? 4 : 2,
           armLeftOut: R.armOut, armSimulated: R.armSim, test: testHooks().length > 0 };
}
/* the HUD's desk line (roommap.md 12); [] until the desk map has had a reading with real angles */
function deskHud() {
  const D = S.desk;
  if (!D.on || S.opt.mapOn === false) return [];   // an error: the map line says it (roomHud)
  const d = deskMapStats(), k = n => n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`, ago = s => s == null ? '' : s < 90 ? `${Math.round(s)} s ago` : `${Math.round(s / 60)} min ago`;
  const full = d.full ? ` · desk map full (${d.cap.toLocaleString('en-US')} bricks): far surfaces skipped` : d.nearlyFull ? ` · desk map nearly full (${d.bricks.toLocaleString('en-US')} of ${d.cap.toLocaleString('en-US')} bricks)` : '';
  return [`desk   ${k(d.surface)} surface cells (2 cm, arm base) · ${d.fused.toLocaleString('en-US')} 8×8 readings fused, ${d.skippedMoving.toLocaleString('en-US')} skipped (wrist turning over 30°/s)${S.selfHits ? ` · ${S.selfHits} zones on the gripper ignored` : ''}${full} · started ${ago(d.startedS)}: ${d.why}`];
}
/* the HUD's map lines (roommap.md 12); [] when the room map is off */
function roomHud(full) {
  if (!S.opt.roomMap && !(S.mapErr && (S.opt.roomMap || S.opt.mapOn !== false))) return [];
  if (S.mapErr) return [`map    ERROR: the map worker stopped (${S.mapErr}). The rest of the world view runs as before.`];
  const r = roomMapStats(), out = [], k = n => n >= 1000 ? `${(n / 1000).toFixed(1)}k` : `${n}`, ago = s => s == null ? '' : s < 90 ? `${Math.round(s)} s ago` : `${Math.round(s / 60)} min ago`;
  if (!r.allowed) return ['map    paused: the source is a video (needs a fixed webcam)'];
  if (!r.worker || !r.ready) return ['map    starting the map worker…'];
  if (!full) return r.restart ? [`map    started again: ${r.restart}`] : [];   // the one-line view has ' · map N cells'
  out.push(`map    room ${k(r.surface)} surface cells (4 cm, to ${r.maxM} m) · ${r.frames.toLocaleString('en-US')} depth maps fused (${r.dropped} skipped while busy) · ${f1(r.workerMs)} ms each (worker), ${f1(r.mainMs)} ms main · scale: ${r.scale} · ${r.armLeftOut ? 'arm left out' : r.armSimulated ? 'arm not left out (its angles are simulated)' : 'no arm'} · started ${ago(r.startedS)}: ${r.why || 'the room map was switched on'}`);
  if (r.mode === 'map' && !r.scaleMeasured) out.push(`map    scale held to the first view (experiment): the map differs from the live depth by ${(100 * (r.live - 1)).toFixed(1)}% (${r.restarts} restarts)`);
  if (r.restart) out.push(`map    started again: ${r.restart === 'scale drift' ? "scale drift (the map's scale left the live depth's by over 5% for 2 s)" : 'scale jump'}`);
  if (r.full) out.push(`map    full (${r.cap.toLocaleString('en-US')} bricks): far surfaces skipped`);
  else if (r.nearlyFull) out.push(`map    nearly full (${r.bricks.toLocaleString('en-US')} of ${r.cap.toLocaleString('en-US')} bricks)`);
  if (r.peopleDropped) out.push('map    people layer full: oldest dropped');
  if (r.test) out.push('map    TEST HOOKS ON');
  out.push(`map    worker ~${(r.bytes / 1e6).toFixed(1)} MB · ${r.people} people cells now · display and planning aid only: the arm's stops never read it`);
  return out;
}

/* ---------- the room map: the scene graph's block and the exports (roommap.md 8, 14.5) ----------
   Counts and labels only (no points, colours or depth images: privacy, 14.10). Display and planning aid: the arm's
   stops read none of it (13). */
const r1 = v => Math.round(v * 10) / 10;
function roomMapGraph() {
  const R = S.room, st = R.stat, D = S.desk, ds = D.stat, sc = mapScaleLabel(), tNow = now();
  const room = S.opt.roomMap ? {
    frame: "the webcam's own (x right, y down, z forward); drawn in this graph's frame through the calibration, in the live depth's scale",
    cell_m: ROOM_VOX, range_m: [0.3, S.opt.roomMaxM === 4 ? 4 : 2], counted_to_m: 1.5,
    surface_cells: st ? st.surface : 0, free_cells: st ? st.free : 0, coarse_cells_beyond_1_5_m: st ? st.coarse : 0, bricks: st ? st.bricks : 0, full: !!(st && st.full),
    fused_depth_maps: R.frames, skipped_busy: R.dropped,
    started_s_ago: R.t0 ? r1((tNow - R.t0) / 1000) : null, started_because: R.why || (R.on ? 'the room map was switched on' : ''),
    scale: sc.text, scale_measured: sc.measured, scale_held_to_first_view: S.opt.mapAnchor === 'map' && !sc.measured,
    map_vs_live_pct: r1(100 * ((R.live || 1) - 1)), drift_restarts: R.restarts,
    people_cells_now: st ? st.peopleCells : 0, arm_left_out: !!R.armOut,
    ...(S.mapErr ? { error: S.mapErr } : S.opt.mapAllowed === false ? { paused: 'the source is not a fixed webcam' } : {}),
  } : null;
  const desk = S.opt.mapOn !== false ? {
    frame: "the arm's base: x, y on the desk, z up, origin on the desk under the base",
    cell_m: DESK_VOX, surface_cells: ds ? ds.surface : 0, fused_8x8_readings: D.fused, skipped_moving: D.skippedMoving,
    started_s_ago: D.t0 ? r1((tNow - D.t0) / 1000) : null, started_because: D.why || 'not started: no 8×8 reading with the arm\'s real angles yet',
  } : null;
  return { display_and_planning_only: true, read_by_the_arm_stops: false, webcam_layer: room, desk_layer: desk,
           query: 'world.mod.mapQuery({min:[x,y,z], max:[x,y,z]}) gives surface / free / unknown / people cell counts in a box within 1.5 m of the webcam; display and planning only' };
}
/* the people's bones in the camera frame (live scale), 6 numbers a bone, for mapProbe's peopleInStatic (tests only) */
function peopleSegs() {
  const out = [];
  if (S.calib && S.calib.Rw) for (const tr of S.tracks) for (const [a, b] of BONES) { const A = tr.j[a], B = tr.j[b]; if (A && B) out.push(...toCam(A), ...toCam(B)); }
  return Float32Array.from(out);
}
/* points between frames: 'camera' (the webcam's, live scale), 'world' (this graph's), 'base' (the arm's) */
function frameTo(p, from, to) {
  if (from === to) return p;
  const b = S.arm && S.arm.baseWorld ? S.arm.baseWorld() : null;
  const w = from === 'world' ? p : from === 'camera' ? toWorld(p) : b ? fromBaseW(p, b) : null;
  if (!w) return null;
  return to === 'world' ? w : to === 'camera' ? toCam(w) : b ? toBase(w, b) : null;
}
function fromBaseW(q, b) { const y = b[2] * Math.PI / 180, c = Math.cos(y), sn = Math.sin(y); return [b[0] + c * q[0] - sn * q[1], b[1] + sn * q[0] + c * q[1], q[2] + (b[3] || 0)]; }
/* Cell counts in a box (roommap.md 4.7): box { min, max } in frame 'world' (default), 'camera' or 'base'; layer 'room',
   'desk' or both that are on. A box in another frame is turned into the layer's frame by its 8 corners, so the cells
   counted are those of the axis-aligned box round them there. Room: in the live scale (the box goes to the map's scale
   by L); cells beyond 1.5 m from the webcam only with includeCoarse (then coarse: true). A Promise. */
export async function mapQuery(box, { frame = 'world', layer = null, includeCoarse = false } = {}) {
  const out = { frame };
  const ok = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  if (!box || !ok(box.min) || !ok(box.max)) return { ...out, error: 'mapQuery: box must be { min: [x, y, z], max: [x, y, z] } in metres' };
  const corners = [];
  for (let i = 0; i < 8; i++) corners.push([(i & 1 ? box.max : box.min)[0], (i & 2 ? box.max : box.min)[1], (i & 4 ? box.max : box.min)[2]]);
  const aabb = (to, k) => {
    const q = corners.map(c => frameTo(c, frame, to)); if (q.some(v => !v)) return null;
    return { min: [0, 1, 2].map(a => k * Math.min(...q.map(v => v[a]))), max: [0, 1, 2].map(a => k * Math.max(...q.map(v => v[a]))) };
  };
  const want = layer ? [layer] : [...(S.room.on ? ['room'] : []), ...(S.desk.on ? ['desk'] : [])];
  for (const L of want) {
    const on = L === 'room' ? S.room.on : S.desk.on;
    if (!on || !(S.calib && S.calib.Rw)) { out[L] = { error: `the ${L === 'room' ? 'room' : 'desk'} map is off` }; continue; }
    const bx = aabb(L === 'room' ? 'camera' : 'base', L === 'room' ? (S.room.live || 1) : 1);
    if (!bx) { out[L] = { error: 'no arm base to place the box' }; continue; }
    const r = await mapAsk({ t: 'query', layer: L, min: bx.min, max: bx.max, includeCoarse });
    if (r.error) { out[L] = { error: r.error }; continue; }
    out[L] = { cell_m: L === 'room' ? ROOM_VOX : DESK_VOX, surface: r.surface, occupied: r.occupied, free: r.free, unknown: r.unknown, people: r.people || 0,
               coarse: (r.coarse || 0) > 0, coarse_cells: r.coarse || 0, cells: r.cells, ...(r.note ? { note: r.note } : {}) };
  }
  return out;
}
/* The surface points of a layer (positions only, never colours; not wired to any download): { pos, n, layer, frame },
   in the live scale. mapSurface(maxN, layer, frame) or mapSurface(layer, frame). A Promise. */
export async function mapSurface(a = 100000, b = 'room', c = 'world') {
  let maxN = a, layer = b, frame = c;
  if (typeof a === 'string') { layer = a; frame = typeof b === 'string' && b !== 'room' && b !== 'desk' ? b : 'world'; maxN = 100000; }
  const L = layer === 'desk' ? 'desk' : 'room', on = L === 'room' ? S.room.on : S.desk.on;
  if (!on) return { pos: new Float32Array(0), n: 0, layer: L, frame, error: `the ${L} map is off` };
  const r = await mapAsk({ t: 'surface', layer: L, maxN });
  if (r.error) return { pos: new Float32Array(0), n: 0, layer: L, frame, error: r.error };
  const k = L === 'room' ? 1 / (S.room.live || 1) : 1, from = L === 'room' ? 'camera' : 'base', pos = r.pos;
  for (let i = 0; i < r.n; i++) {
    const p = frameTo([pos[3 * i] * k, pos[3 * i + 1] * k, pos[3 * i + 2] * k], from, frame) || [NaN, NaN, NaN];
    pos[3 * i] = p[0]; pos[3 * i + 1] = p[1]; pos[3 * i + 2] = p[2];
  }
  return { pos: pos.subarray(0, 3 * r.n), n: r.n, layer: L, frame };
}
/* (tests) the map's health in numbers (roommap.md 8): calling it turns on, for 5 s, the per-frame copies the worker
   needs (the last depth map, the people's bones). opts.pixels: frame pixels [[u, v], ...] for refZAt (live scale). */
export async function mapProbe(opts = {}) {
  const R = S.room, first = now() - R.probe > 5000;
  R.probe = now();
  const q = a => ({ med: a.length ? quant(a, 0.5) : null, p90: a.length ? quant(a, 0.9) : null });
  const base = { epoch: R.epoch, why: R.why, frames: R.frames, anchorHist: R.hist.slice(), restarts: R.restarts, live: R.live,
                 ms: q(R.ms), mainMs: q(S.hist.wRoom || []), desk: deskMapStats(), warming: first };
  if (!R.on) return { ...base, error: S.mapErr || 'the room map is off' };
  const r = await mapAsk({ t: 'probe', pixels: opts.pixels || null });
  if (r.error) return { ...base, error: r.error };
  return { ...base, surface: r.surface, floating: r.floating, floatingFrac: r.floatingFrac, peopleInStatic: r.peopleInStatic,
           armCellsLastFrame: r.armCellsLastFrame, armCellsUsedStatic: r.armCellsUsedStatic, armUnionFloating: r.armUnionFloating,
           armUnion: r.armUnion, fillIn: r.fillIn, fillInOf: r.fillInOf, refZAt: r.refZAt, probedFrames: r.probedFrames, workerEpoch: r.epoch };
}
/* the map's scale for others (roommap.md 14.5): live = map depth ÷ live depth for the latest fused frame */
export function mapScaleNow() {
  const R = S.room; if (!R.on || !R.frames) return null;
  return { s: R.anchor ? R.anchor.s : 1, live: R.live, how: R.anchor ? R.anchor.how : 'none', epoch: R.epoch };
}
/* the reference depth image in S.fit's scale (refZ ÷ live), NaN where refW < 3; asks the worker for it for the next 5 s
   (at most 2 Hz). Null until one of this epoch has come. Nothing uses it this round. */
export function mapRefDepth() {
  const R = S.room; if (!R.on) return null;
  R.refWant = now();
  const f = R.ref; if (!f || f.epoch !== R.epoch) return null;
  return { epoch: f.epoch, tMs: f.tMs, gw: f.gw, gh: f.gh, grid: f.grid, z: f.z };
}

/* ---------- lifting and tracking ---------- */
function toWorld(p) { const c = S.calib, q = sub(p, c.o); return [dot(c.Rw[0], q), dot(c.Rw[1], q), dot(c.Rw[2], q)]; }
const iou = (a, b) => { const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]); const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9); };
// intersection over the smaller box: a tile's partial view of a person mostly inside the whole-frame box of that person
const ios = (a, b) => { const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]), x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]); const i = Math.max(0, x2 - x1) * Math.max(0, y2 - y1); return i / (Math.min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9); };

class OneEuro {                      // Casiez et al. 2012; t in seconds
  constructor(minCut = 1.2, beta = 0.8, dCut = 1.0) { this.minCut = minCut; this.beta = beta; this.dCut = dCut; this.x = null; this.dx = 0; this.t = 0; }
  f(x, t) {
    if (this.x === null) { this.x = x; this.t = t; return x; }
    const dt = Math.max(1e-3, t - this.t), al = c => 1 / (1 + 1 / (2 * Math.PI * c * dt));
    const dx = (x - this.x) / dt; this.dx += al(this.dCut) * (dx - this.dx);
    this.x += al(this.minCut + this.beta * Math.abs(this.dx)) * (x - this.x); this.t = t; return this.x;
  }
}

/* Body limits: the longest a bone can plausibly be, for an adult with 0.37 m shoulders (ANSUR II-like means: upper arm
   0.30, forearm 0.26, thigh 0.43, shin 0.42, COCO hip points 0.25 apart, the face's middle about 0.24 above the shoulder
   line), with room for keypoint noise; scaled by the person's size s. A joint farther from its parent than that is pulled
   back towards it along the same line, and the joints below it move with it. Only too-long bones are corrected: a short
   one is usually foreshortened (pointing at the camera), so its true direction is unknown. A very long neck or arm meant
   a wrong depth (an arm's depth comes from the depth map) or a keypoint from someone else in a crowd.
   s: the shoulders' width / 0.37 or the torso's length / 0.52, whichever is larger (turning sideways narrows the
   shoulders, leaning shortens the torso), the largest seen lately (decaying 0.2% a frame), 0.45..1.25: children get
   tighter limits; at least 0.8 while the hips are hidden (only the shoulders, maybe turned, give the size). */
const LIMB_MAX = [[5, 7, 0.40, [9]], [7, 9, 0.35, []], [6, 8, 0.40, [10]], [8, 10, 0.35, []],
  [11, 13, 0.58, [15]], [13, 15, 0.55, []], [12, 14, 0.58, [16]], [14, 16, 0.55, []]];   // parent, child, max (m at s = 1), the child's children
const SHOULDERS_MAX = 0.47, HIPS_MAX = 0.38, TORSO_MAX = 0.66, NECK_MAX = 0.33;
function limitBody(J, tr, update) {
  const mid = (a, b) => mul(add(J[a], J[b]), 0.5), move = (js, d) => { for (const j of js) if (J[j]) J[j] = add(J[j], d); };
  const hips = !!(J[11] && J[12]), shoulders = !!(J[5] && J[6]);
  if (update && shoulders) {
    const cue = Math.max(norm(sub(J[5], J[6])) / SHOULDER_M, hips ? norm(sub(mid(5, 6), mid(11, 12))) / 0.52 : 0);
    const sNow = Math.min(1.25, Math.max(hips ? 0.45 : 0.8, cue));
    tr.sc = Math.max(sNow, (tr.sc || 0) * 0.998);
  }
  const s = tr.sc; if (!s) return;
  const pair = (a, b, max, ka, kb) => {      // both ends towards their middle
    if (!J[a] || !J[b]) return; const v = sub(J[b], J[a]), L = norm(v); if (L <= max) return;
    const d = mul(v, (L - max) / (2 * L)); J[a] = add(J[a], d); move(ka, d); J[b] = sub(J[b], d); move(kb, mul(d, -1)); tr.limited = (tr.limited || 0) + 1;
  };
  pair(5, 6, SHOULDERS_MAX * s, [7, 9], [8, 10]);
  pair(11, 12, HIPS_MAX * s, [13, 15], [14, 16]);
  if (shoulders && hips) {                   // the shoulders (with the head and arms) towards the hips
    const v = sub(mid(5, 6), mid(11, 12)), L = norm(v);
    if (L > TORSO_MAX * s) { move([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], mul(v, TORSO_MAX * s / L - 1)); tr.limited = (tr.limited || 0) + 1; }
  }
  const face = [0, 1, 2, 3, 4].filter(j => J[j]);
  if (shoulders && face.length) {            // the head (the middle of the face points) towards the shoulders' middle
    const v = sub(mul(face.map(j => J[j]).reduce(add), 1 / face.length), mid(5, 6)), L = norm(v);
    if (L > NECK_MAX * s) { move(face, mul(v, NECK_MAX * s / L - 1)); tr.limited = (tr.limited || 0) + 1; }
  }
  for (const [a, b, max, kids] of LIMB_MAX) {
    if (!J[a] || !J[b]) continue; const v = sub(J[b], J[a]), L = norm(v); if (L <= max * s) continue;
    const d = mul(v, max * s / L - 1); J[b] = add(J[b], d); move(kids, d); tr.limited = (tr.limited || 0) + 1;
  }
}

/* zSteady (the level webcam, Depth Pro 2): one bad depth map does not throw a person, and a real move shows at once.
   Each person keeps their raw distance of the last 3 depth maps (p.zMaps; p.zMapF, the last map's number), carried
   from the last frame's person matched one to one by box (zPrev: IoU over 0.3, the best pairs first, a box height
   within 0.8-1.25x, and none for a box overlapping two of them about as well), so a person stepping in front of
   another does not take their history. This map's value is replaced by the last map's only when the 2 maps before
   agree within 10% and it is over 25% from both (review rev15: the median of 3 put someone walking in one map late).
   Never while the arm is armed, arming or moving (zStopLive, asked fresh each frame, not armBusy's 0.1 s cache): the
   people stop then reads round 14's distance. (Not armed, the stop has nothing to stop, and arming needs nobody in view.) */
function zStopLive() {
  let m = null; try { m = S.arm && S.arm.motionState ? S.arm.motionState() : null; } catch (e) { return true; }
  return !!(m && (m.armed || m.arming || m.pending || m.mode));
}
function zPrev(ppl) {
  const prev = S.people.filter(o => o.zMaps), pairs = [], ov = new Map(), m = new Map(), usedO = new Set();
  const bh = b => b[3] - b[1];
  for (const p of ppl) for (const o of prev) {
    const v = iou(p.box, o.box); if (!(v > 0.3)) continue;
    (ov.get(p) || ov.set(p, []).get(p)).push(v); const hr = bh(p.box) / bh(o.box);
    if (hr > 0.8 && hr < 1.25) pairs.push([v, p, o]);
  }
  // ambiguous: a box overlapping two of the last frame's people about as well (the second within 0.1 of the best)
  const amb = p => { const v = ov.get(p).slice().sort((a, b) => b - a); return v.length > 1 && v[1] > v[0] - 0.1; };
  pairs.sort((a, b) => b[0] - a[0]);
  for (const [, p, o] of pairs) { if (m.has(p) || usedO.has(o) || amb(p)) continue; m.set(p, o); usedO.add(o); }
  S.zMatch = [m.size, ppl.length];
  return m;
}
function zSteady(p, zp, q, apply) {
  const zs = q ? q.zMaps.slice() : [];
  if (q && q.zMapF === S.dispFrame) zs.pop();                        // the same map as last frame: its newest value
  const a = zs[zs.length - 1], b = zs[zs.length - 2];
  zs.push(zp); if (zs.length > 3) zs.shift();
  p.zMaps = zs; p.zMapF = S.dispFrame;
  const off = x => Math.abs(zp - x) / x;
  const out = apply && a > 0 && b > 0 && Math.abs(a - b) / Math.max(a, b) < 0.1 && off(a) > 0.25 && off(b) > 0.25 ? a : zp;
  if (out !== zp) S.zHeld = (S.zHeld || 0) + 1;
  if (S.test.zLog && S.test.zLog.length < 5000) S.test.zLog.push([S.frameN, S.dispFrame, zp, out, apply ? 1 : 0]);   // tests only (zsteady_check)
  return out;
}
function lift(ppl, W, H) {
  const tS = now() / 1000;
  if (!S.calib || !S.calib.Rw) { for (const p of ppl) p.track = null; S.pplExtra = []; return; }
  const K = S.K, flat = !S.fit;      // no depth scale yet (or no depth model): each person flat at the distance their size gives
  S.flat = flat;
  const zq = !flat && S.fit && S.fit.how === 'model' && levelCam() ? zPrev(ppl) : null, zApply = zq && !zStopLive();
  for (const p of ppl) {
    const kp = p.kp, z = new Float32Array(17).fill(NaN), zs = flat ? sizeZ(p) : NaN;
    for (let j = 0; j < 17; j++) if (kp[3 * j + 2] > VIS_MIN) z[j] = flat ? zs : zFromDisp(dispAt(kp[3 * j], kp[3 * j + 1], W, H));
    let zp = median(TORSO.map(j => z[j]).filter(v => isFinite(v)));
    if (!isFinite(zp)) zp = median([...z].filter(v => isFinite(v)));
    // No tag: where a person stands is better read off the floor than off the depth model (a white coat on a white wall
    // blends into it). With the floor fitted and the camera level at height h, the row of the ankles gives the distance,
    // z = (h - 8 cm) f / (v - cy); a seated person's hips are a thigh (0.42 m) behind their feet. Feet hidden: the body
    // size, when the eyes and the shoulders agree on it (within 25%) and it disagrees with the depth by more than 25%.
    const pxd = (a, b) => Math.hypot(kp[3 * a] - kp[3 * b], kp[3 * a + 1] - kp[3 * b + 1]);
    const visj = j => kp[3 * j + 2] > VIS_MIN;
    const sit = [11, 12, 13, 14, 15, 16].every(visj) && (pxd(11, 13) + pxd(12, 14)) < 0.55 * (pxd(13, 15) + pxd(14, 16));
    p.zFrom = 'depth';
    if (!flat && S.calib.mode !== 'tag' && !(S.fit && S.fit.how === 'model') && isFinite(zp)) {
      // (tilted camera: the ankle's ray meets the floor 8 cm up at F = r (h - 8 cm) / (-n.r); the hips are 0.82 m up from
      // there, so nearer the camera by 0.82 n_z; level, n_z is 0 and this is the row formula)
      const an = [15, 16].filter(j => kp[3 * j + 2] > 0.5), h = S.calib.camHeight, nA = S.calib.nrm || [0, -1, 0];
      const jA = an.length ? an.reduce((a, b) => (kp[3 * b + 1] > kp[3 * a + 1] ? b : a)) : -1, rA = jA >= 0 ? rayUV(kp[3 * jA], kp[3 * jA + 1]) : null, dA = rA ? downness(nA, rA) : NaN;
      if (S.fit && S.fit.how === 'floor' && h > 0.2 && dA > 0.04 * H / K.f) { zp = (h - 0.08) / dA + (sit ? 0.42 : 0.82 * nA[2]); p.zFrom = 'feet'; }
      else { const sz = sizeZBoth(p); if (sz && Math.abs(zp / sz - 1) > 0.25) { zp = sz; p.zFrom = 'body size'; } }
    }
    // the level webcam (Depth Pro 2): a single depth map far off the two before is not taken (zSteady; not while the
    // arm is armed or moving: then this is round 14's distance)
    if (zq && isFinite(zp)) zp = zSteady(p, zp, zq.get(p), zApply);
    p.z = zp;
    if (!isFinite(zp)) { p.q = null; continue; }
    // Upright: the person is rebuilt on a vertical plane through where they stand, facing the camera. Each joint is where
    // its pixel's ray meets that plane, so heights come straight from the image and depth errors cannot tip the body
    // over (the depth model alone made people lean back by 15-20 degrees). Only the elbows and wrists take their depth
    // from the depth map (an arm reaching forward), within 0.35 m of the body.
    const up = S.calib.Rw[2], vis = j => kp[3 * j + 2] > VIS_MIN, ray = j => [(kp[3 * j] - K.cx) / K.f, (kp[3 * j + 1] - K.cy) / K.f, 1];
    const anchor = [11, 12].every(vis) ? [11, 12] : [5, 6].every(vis) ? [5, 6] : [...Array(17).keys()].filter(vis);
    const ar = mul(anchor.map(ray).reduce(add), 1 / anchor.length), P = mul(ar, zp);
    const m = unit(sub(P, mul(up, dot(up, P)))), pd = dot(m, P);      // plane: points X with m·X = pd (m: level, camera to person)
    p.q = [];                        // camera-frame joints
    for (let j = 0; j < 17; j++) {
      if (!vis(j)) { p.q.push(null); continue; }
      const r = ray(j), den = dot(m, r);
      if (!(den > 0.05)) { p.q.push(null); continue; }
      let q = mul(r, pd / den);
      if (ARMS.has(j) && !flat && isFinite(z[j])) q = add(q, mul(m, Math.max(-0.35, Math.min(0.35, z[j] - zp))));
      p.q.push(q);
    }
    // sitting (thighs pointing at the camera look short next to the shins): the knees and feet come forward by a
    // thigh's length (0.42 m, towards the camera) instead of hanging under the hips
    if (sit) for (const j of [13, 14, 15, 16]) if (p.q[j]) {
      const r = ray(j), fwd = mul(m, -0.42), t = dot(m, add(mul(m, pd), fwd)) / dot(m, r);   // on the plane 0.42 m nearer
      p.q[j] = mul(r, t);
    }
    p.sitting = sit;
  }
  // no tag: when someone's feet are in view, the floor is 8 cm below their ankles (that sets the camera's height above it)
  if (S.calib.mode !== 'tag' && !(S.fit && S.fit.how === 'floor') && !(S.fit && S.fit.how === 'model' && S.calib.hFrom === 'plane')) {
    const hs = [];
    for (const p of ppl) if (p.q) for (const j of [15, 16]) if (p.q[j] && p.kp[3 * j + 2] > 0.5) hs.push(0.08 - dot(S.calib.nrm, p.q[j]));
    if (hs.length) {
      const h = median(hs);
      if (h > 0.1 && h < 12) { const c = S.calib; c.hEst = c.hEst ? 0.85 * c.hEst + 0.15 * h : h; c.o = mul(c.nrm, -c.hEst); c.camHeight = c.hEst; c.hFrom = 'feet'; calibChanged('the camera height moved'); zoneDirty = true; }
    }
  }
  for (const p of ppl) p.w = p.q ? p.q.map(q => q && toWorld(q)) : null;
  const tapIn = S.test.tapLive > 0 ? tapBefore(ppl) : null;   // tests only (S-6): a copy of the block's input
  // <live-people-tracks> read by the arm's people stop (armHost().tracks): keep exactly as round 14
  // match to tracks (box IoU), then smooth each joint
  const used = new Set();
  for (const p of ppl) {
    if (!p.w) continue;
    let best = null, bi = 0.3;
    for (const tr of S.tracks) { if (used.has(tr)) continue; const v = iou(p.box, tr.box); if (v > bi) { bi = v; best = tr; } }
    if (!best) { best = { id: S.nextId++, f: Array.from({ length: 17 }, () => [new OneEuro(), new OneEuro(), new OneEuro()]), j: new Array(17).fill(null), seen: 0 }; S.tracks.push(best); }
    used.add(best); best.box = p.box; best.seen = tS; p.track = best.id; best.sitting = p.sitting;
    limitBody(p.w, best, true);                  // body limits on what was seen (the filter gets sane joints)...
    for (let j = 0; j < 17; j++) best.j[j] = p.w[j] ? p.w[j].map((v, a) => best.f[j][a].f(v, tS)) : null;
    limitBody(best.j, best, false);              // ...and on the smoothed joints that the drawing and the scene graph use
    const pel = best.j[11] && best.j[12] ? mul(add(best.j[11], best.j[12]), 0.5) : null;   // for the person's position and speed
    if (pel) { (best.hist = best.hist || []).push([tS, pel]); while (tS - best.hist[0][0] > 0.5) best.hist.shift(); }
  }
  S.tracks = S.tracks.filter(tr => tS - tr.seen < 0.6);
  // </live-people-tracks>
  if (tapIn) tapAfter(tapIn, ppl, tS);
  // people memory (5.1): low-score poses lifted (camera frame), then, with memPeople, a step on plain copies of the live
  // tracks. Nothing here writes S.tracks, S.people or anything they hold.
  // An error here never stops the frame: frame() still writes S.people and S.poseT, as round 14 (memFail)
  try {
    if (S.memDead.people) { S.pplLow = []; S.pplExtra = []; return; }   // after a people-memory error, until ticked again
    liftLow(S.pplLow, W, H);
    const lows = S.pplLow.map(p => ({ box: p.box.slice(), z: p.z, why: 'low' }));
    if (S.opt.memPeople) {
      const t0 = now();
      if (S.test.memThrow === 'people') throw new Error('test: people memory error (S.test.memThrow)');
      pmStep(tS, W, H, ppl);
      S.pplExtra = lows.concat(S.pmem.missingBoxes());
      S.memMs += now() - t0;
    } else S.pplExtra = lows;
  } catch (e) { S.pplLow = []; S.pplExtra = []; memFail('people', e); }
}
/* A memory error (things or people) never stops the frame or the people stop (review, 7 Dec: safety-2): the layer is
   switched off as its checkbox would (setOptions: the things go, S.tracks and S.people stay), the error is kept for the
   HUD and the panel (memory().err, stats().memErr), and the frame goes on as round 14 with that layer off. */
function memFail(layer, e) {
  S.memErr = { layer, msg: String((e && e.message) || e).slice(0, 160), t: now() / 1000, wall: Date.now() };
  if (layer === 'people') S.memDead.people = true;
  S.memFailN = (S.memFailN || 0) + 1;   // liftLow is skipped too until the box is ticked again (it would fail every frame)
  try { console.error(`Fast Eyes: ${layer === 'people' ? 'people' : 'object'} memory stopped after an error`, e); } catch (_) { /* no console */ }
  try { setOptions(layer === 'people' ? { memPeople: false } : { memOn: false }); } catch (_) { S.opt[layer === 'people' ? 'memPeople' : 'memOn'] = false; }
}
/* Low-score poses in the camera frame (5.1), only with a depth fit: z the median depth over the visible torso joints
   (else any visible joint), the pelvis on the ray through the hips' middle (else the shoulders', else the visible
   joints') at that depth. Never touches S.calib. */
function liftLow(low, W, H) {
  const K = S.K;
  if (S.test.memThrow === 'lift') throw new Error('test: low pose lift error (S.test.memThrow)');
  for (const p of low) {
    p.z = NaN; p.pelC = null;
    if (!S.fit || !S.disp || !K) continue;
    const kp = p.kp, vis = j => kp[3 * j + 2] > VIS_MIN, seen = [...Array(17).keys()].filter(vis);
    if (!seen.length) continue;
    const zOf = js => median(js.map(j => zFromDisp(dispAt(kp[3 * j], kp[3 * j + 1], W, H))).filter(z => z > 0));
    let z = zOf(TORSO.filter(vis)); if (!(z > 0)) z = zOf(seen);
    if (!(z > 0)) continue;
    const anchor = [11, 12].every(vis) ? [11, 12] : [5, 6].every(vis) ? [5, 6] : seen;
    const u = anchor.reduce((a, j) => a + kp[3 * j], 0) / anchor.length, v = anchor.reduce((a, j) => a + kp[3 * j + 1], 0) / anchor.length;
    p.z = z; p.pelC = [z * (u - K.cx) / K.f, z * (v - K.cy) / K.f, z];
    // shoulders (or other joints) only: the pelvis 0.5 m lower, as people memory guesses it for live tracks (pelvisGuess)
    if (anchor[0] !== 11 && S.calib && S.calib.Rw) { const w = toWorld(p.pelC); p.pelC = toCam([w[0], w[1], w[2] - 0.5]); }
  }
}
/* One people-memory step (5.2): S.pmem keeps its own entries (S.ptracks), from liveSnapshot's plain copies of S.tracks
   (ids, boxes, joints in the camera frame) and the low poses. Its events go to the memory's log (the panel). */
function omLog() { return S.memLog || (S.memLog = new EventLog(OM.EVENTS)); }
function pmStep(tS, W, H, ppl) {
  if (!S.pmem) S.pmem = new PeopleMemory({ clock: () => now() / 1000, events: omLog() });
  const snap = liveSnapshot(S.tracks, tS, toCam), vw = viewPrep();
  // this frame's people (S.people is still last frame's here), with their live track ids: a person's own box is never
  // their occluder
  vw.pp = ppl.map(p => ({ box: p.box, z: p.z, track: p.track ?? null })).concat(S.pplLow.map(p => ({ box: p.box, z: p.z, track: null })));
  const lows = S.pplLow.filter(p => p.pelC).map(p => ({ box: p.box.slice(), pelC: p.pelC.slice(), score: p.score }));
  S.pmem.step(snap, lows, { t: tS, camE: S.viewEpoch.cam, view: e => viewPerson(e, vw), W, H });
  S.ptracks = S.pmem.list;
}
/* The tap (tests only, S-6 tapLive: N): the live people block's input and output for the next N frames that run it,
   from a frame with no live tracks (so a replay through the same code from empty tracks must give the same tracks:
   tests/memory/mem_unit.mjs U18b). Read with testTap(). Copies only: the block's own objects are never kept. */
function tapBefore(ppl) {
  if (!S.test.tap) { if (S.tracks.length) return null; S.test.tap = { nextId0: S.nextId, started: new Date().toISOString(), frames: [] }; }
  return ppl.map(p => ({ w: p.w ? p.w.map(q => q && q.slice()) : null, box: p.box.slice(), sitting: p.sitting }));
}
function tapAfter(inn, ppl, tS) {
  S.test.tap.frames.push({ tS, in: inn, out: { tracks: S.tracks.map(tr => ({ id: tr.id, j: tr.j.map(w => w && w.slice()), sc: tr.sc })), track: ppl.map(p => p.track ?? null) } });
  S.test.tapLive--;
}

/* ---------- people in 3D, display mode "Depth skeleton" (8 Dec) ----------
   DISPLAY ONLY. The arm's people stop (armHost: tracks, the reach ring) keeps reading the round-14 joints above (S.tracks,
   tr.j); nothing here writes to them. This builds a second set of joints per track, drawn when "People in 3D" is set to
   "Depth skeleton":
   - each joint's depth is the median of the depth map over a small patch round it (its radius a share of the person's
     shoulder width), only inside the person's box and the eroded capsules of the limbs that meet at that joint (the
     shoulders' and hips' patches pulled a quarter of the way into the torso), and not on a nearer person whose box
     overlaps (their body capsules); samples more than 0.45 m + 8% behind the
     torso's own depth (the wall between the limbs) or well in front of it (someone passing in front) are left out;
   - the joint sits behind the visible surface by a per-joint thickness (hips 9 cm, shoulders 7, wrists 3);
   - it is back-projected along its pixel's ray with the focal length the page has locked (S.K), into the floor frame;
   - bone lengths are learned per track from good frames (both ends confident and measured, within plausible human
     ranges; the median of 15+ samples over 1 s or of 40) and then locked (left and right averaged when they agree). A
     joint whose bone to its parent then breaks the locked length by more than 20% is moved along its own ray to the
     depth that fits that length (the solution nearer where it was drawn); before the lock, to the plausible range; a
     hidden joint keeps its last depth relative to its parent; the joints drawn keep locked bones within 10%;
   - one-euro filters per joint, on the ray's direction (light: keypoints are precise) and on the depth (heavier: the
     depth is what jitters), so a standing person is steady and a moving arm does not lag much;
   - a joint with low confidence is drawn faded; one lost from view is held faded for 0.4 s, then dropped.
   Without a depth map (depth model off, or no scale yet) the round-14 joints are drawn in the same style. */
const DS_BONES = [[5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16], [5, 6], [11, 12], [5, 11], [6, 12]];
// plausible 3D lengths (m) between COCO keypoints, a child (about 0.45 of an adult) to a tall adult
const DS_RANGE = [[0.14, 0.40], [0.12, 0.36], [0.14, 0.40], [0.12, 0.36], [0.22, 0.58], [0.22, 0.56], [0.22, 0.58], [0.22, 0.56],
  [0.18, 0.47], [0.12, 0.38], [0.28, 0.66], [0.28, 0.66]];
const DS_MIRROR = [[0, 2], [1, 3], [4, 6], [5, 7], [10, 11]];
const DS_CHAIN = [[7, 5, 0], [9, 7, 1], [8, 6, 2], [10, 8, 3], [13, 11, 4], [15, 13, 5], [14, 12, 6], [16, 14, 7]];   // child, parent, bone
// per joint: patch radius (shoulder widths), thickness behind the surface (m), pull of the patch towards the torso centre
const DS_PATCH = [0.10, 0.07, 0.07, 0.07, 0.07, 0.12, 0.12, 0.09, 0.09, 0.07, 0.07, 0.13, 0.13, 0.10, 0.10, 0.08, 0.08];
const DS_OFF = [0.02, 0.03, 0.03, 0.02, 0.02, 0.07, 0.07, 0.05, 0.05, 0.03, 0.03, 0.09, 0.09, 0.06, 0.06, 0.05, 0.05];
const DS_PULL = [0, 0, 0, 0, 0, 0.25, 0.25, 0, 0, 0, 0, 0.25, 0.25, 0, 0, 0, 0];
const DS_ERODE = 0.6, DS_TOL = 0.2, DS_HOLD = 0.1, DS_COAST_S = 0.4, DS_GOOD = 0.6, DS_FADE = 0.55;
const DS_HEAD_BACK = 0.05;
const DS_EURO = [[1.0, 6], [0.3, 1.5], [0.6, 1.5]];   // one-euro (min cutoff Hz, beta): the ray's direction (radians), a joint's depth relative to the torso, the torso's depth (m)           // the head's centre behind the face's points
const dsTracks = new Map();          // track id -> depth-skeleton state
const dsBuf = new Float32Array(1024), dsCaps = new Float32Array(5 * 8), dsOcc = new Float32Array(5 * 96);
let dsCapN = 0, dsOccN = 0;
// 'mesh' runs the depth skeleton too (the mesh is placed by it); a mesh that failed falls back to the skeleton
const peopleMode = () => (S.opt.people === 'mesh' && !S.meshFailed ? 'mesh' : S.opt.people === 'depth' || S.opt.people === 'mesh' ? 'depth' : 'stick');
const dsOn = () => peopleMode() !== 'stick';
function dsNew() {
  const [a, z, t] = S.opt.dsTune || DS_EURO;     // (dsTune: for tests)
  return { fz: new OneEuro(t[0], t[1], 1.0), f: Array.from({ length: 17 }, () => [new OneEuro(a[0], a[1], 1.0), new OneEuro(a[0], a[1], 1.0), new OneEuro(z[0], z[1], 1.0)]),
    w: new Array(17).fill(null), qf: new Array(17).fill(null), fade: new Array(17).fill(false), tv: new Float64Array(17).fill(-1e9),
    zr: new Float64Array(17).fill(NaN), tz: new Float64Array(17).fill(-1e9),
    bl: Array.from({ length: 12 }, () => []), bt: new Float64Array(12), lk: new Float64Array(12).fill(NaN),
    head: null, headFade: false, zt: NaN, seenZt: -1e9, seen: 0, fixed: 0, fixB: new Uint32Array(12), miss: 0, frames: 0, depth: false };
}
function dsCap(ax, ay, bx, by, r) { if (dsCapN >= 8) return; const o = 5 * dsCapN++; dsCaps[o] = ax; dsCaps[o + 1] = ay; dsCaps[o + 2] = bx; dsCaps[o + 3] = by; dsCaps[o + 4] = r; }
/* Someone nearer whose box overlaps: their body (BODY_CAPS round their pose, the head as a disc) is left out of the
   samples, so a joint hidden behind them reads nothing (and is then placed from its parent) instead of their depth. */
function dsOccluders(p, ppl, k, ky) {
  dsOccN = 0;
  for (const o of ppl) {
    if (o === p || !(o.z < p.z - 0.3) || o.box[0] > p.box[2] || o.box[2] < p.box[0] || o.box[1] > p.box[3] || o.box[3] < p.box[1]) continue;
    const kp = o.kp, vis = j => kp[3 * j + 2] > VIS_MIN, X = j => kp[3 * j] * k - 0.5, Y = j => kp[3 * j + 1] * ky - 0.5;
    let sw = 0.2 * Math.max((o.box[2] - o.box[0]) * k, (o.box[3] - o.box[1]) * ky);
    if (vis(5) && vis(6)) sw = Math.max(sw, Math.hypot(X(5) - X(6), Y(5) - Y(6)));
    const add5 = (ax, ay, bx, by, r) => { if (dsOccN >= 96) return; const i = 5 * dsOccN++; dsOcc[i] = ax; dsOcc[i + 1] = ay; dsOcc[i + 2] = bx; dsOcc[i + 3] = by; dsOcc[i + 4] = r; };
    for (const [a, b, r] of BODY_CAPS) if (vis(a) && vis(b)) add5(X(a), Y(a), X(b), Y(b), r * sw);
    if ([5, 6, 11, 12].every(vis)) add5((X(5) + X(6)) / 2, (Y(5) + Y(6)) / 2, (X(11) + X(12)) / 2, (Y(11) + Y(12)) / 2, 0.4 * sw);
    const face = [0, 1, 2, 3, 4].filter(vis);
    if (face.length) { const hx = face.reduce((s, j) => s + X(j), 0) / face.length, hy = face.reduce((s, j) => s + Y(j), 0) / face.length; add5(hx, hy, hx, hy, 0.34 * sw); }
  }
}
function dsInOcc(x, y) {
  for (let i = 0; i < dsOccN; i++) {
    const o = 5 * i, ax = dsOcc[o], ay = dsOcc[o + 1], ex = dsOcc[o + 2] - ax, ey = dsOcc[o + 3] - ay, ee = ex * ex + ey * ey;
    const t = ee > 1e-9 ? Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / ee)) : 0, dx = x - ax - t * ex, dy = y - ay - t * ey;
    if (dx * dx + dy * dy <= dsOcc[o + 4] * dsOcc[o + 4]) return true;
  }
  return false;
}
function dsInCaps(x, y) {
  for (let i = 0; i < dsCapN; i++) {
    const o = 5 * i, ax = dsCaps[o], ay = dsCaps[o + 1], ex = dsCaps[o + 2] - ax, ey = dsCaps[o + 3] - ay, ee = ex * ex + ey * ey;
    const t = ee > 1e-9 ? Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / ee)) : 0, dx = x - ax - t * ex, dy = y - ay - t * ey;
    if (dx * dx + dy * dy <= dsCaps[o + 4] * dsCaps[o + 4]) return true;
  }
  return dsCapN === 0;
}
/* The median depth (m) over the depth-map pixels within r of (cx, cy) (depth-map pixel units), inside box b and the
   capsules set with dsCap, between lo and hi; NaN when fewer than 3 (or under 30% of those tried) pass. */
function dsPatch(cx, cy, r, b, lo, hi) {
  const D = S.disp, dW = S.dW, dH = S.dH, r2 = r * r;
  const x0 = Math.max(0, Math.floor(cx - r), Math.floor(b[0])), x1 = Math.min(dW - 1, Math.ceil(cx + r), Math.ceil(b[2]));
  const y0 = Math.max(0, Math.floor(cy - r), Math.floor(b[1])), y1 = Math.min(dH - 1, Math.ceil(cy + r), Math.ceil(b[3]));
  let n = 0, tried = 0;
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const dx = x - cx, dy = y - cy; if (dx * dx + dy * dy > r2 || !dsInCaps(x, y) || (dsOccN && dsInOcc(x, y))) continue;
    tried++;
    const z = zFromDisp(D[y * dW + x]); if (!(z > lo && z < hi)) continue;
    if (n < dsBuf.length) dsBuf[n++] = z;
  }
  if (n < 3 || n < 0.3 * tried) return NaN;
  const a = dsBuf.subarray(0, n).sort(); return n % 2 ? a[n >> 1] : (a[n / 2 - 1] + a[n / 2]) / 2;
}
function liftDepthSkel(ppl, W, H) {
  if (!S.calib || !S.calib.Rw || !S.K) return;
  const tS = now() / 1000, depth = !!(S.disp && S.fit && !S.flat);
  for (const p of ppl) {
    if (p.track == null) continue;
    const tr = S.tracks.find(t => t.id === p.track); if (!tr) continue;
    let ds = dsTracks.get(tr.id); if (!ds) { ds = dsNew(); dsTracks.set(tr.id, ds); }
    ds.seen = tS; ds.depth = depth; ds.frames++;
    if (depth) { dsOccluders(p, ppl, S.dW / W, S.dH / H); dsPerson(p, ds, tS, W, H); }
    else {                           // no depth map: the round-14 joints, in this style
      for (let j = 0; j < 17; j++) { ds.w[j] = tr.j[j] && tr.j[j].slice(); ds.fade[j] = !!tr.j[j] && p.kp[3 * j + 2] < DS_FADE; }
      const face = [0, 1, 2, 3, 4].filter(j => tr.j[j]);
      ds.head = face.length ? mul(face.map(j => tr.j[j]).reduce(add), 1 / face.length) : null; ds.headFade = false; ds.zt = p.z; ds.seenZt = -1e9;
    }
  }
  for (const id of dsTracks.keys()) if (!S.tracks.some(t => t.id === id)) dsTracks.delete(id);
}
function dsPerson(p, ds, tS, W, H) {
  const kp = p.kp, K = S.K, k = S.dW / W, ky = S.dH / H, conf = j => kp[3 * j + 2], vis = j => conf(j) > VIS_MIN;
  const X = j => kp[3 * j] * k - 0.5, Y = j => kp[3 * j + 1] * ky - 0.5;          // frame pixel -> depth-map pixel
  const box = [p.box[0] * k - 0.5, p.box[1] * ky - 0.5, p.box[2] * k - 0.5, p.box[3] * ky - 0.5];
  // a shoulder width in depth-map pixels (as bodyMask): the shoulders, 0.71 x the torso or a fifth of the box, the largest
  let sw = 0.2 * Math.max(box[2] - box[0], box[3] - box[1]);
  if (vis(5) && vis(6)) sw = Math.max(sw, Math.hypot(X(5) - X(6), Y(5) - Y(6)));
  const torsoJ = TORSO.filter(vis), torso4 = torsoJ.length === 4;
  const mid = (a, b) => [(X(a) + X(b)) / 2, (Y(a) + Y(b)) / 2];
  const spine = torso4 ? [mid(5, 6), mid(11, 12)] : null;
  if (spine) sw = Math.max(sw, 0.71 * Math.hypot(spine[0][0] - spine[1][0], spine[0][1] - spine[1][1]));
  const face = [0, 1, 2, 3, 4].filter(vis);
  const fc = face.length ? [face.reduce((s, j) => s + X(j), 0) / face.length, face.reduce((s, j) => s + Y(j), 0) / face.length] : null;
  const tc = torsoJ.length >= 2 ? [torsoJ.reduce((s, j) => s + X(j), 0) / torsoJ.length, torsoJ.reduce((s, j) => s + Y(j), 0) / torsoJ.length] : null;
  // the torso's own depth: a patch in the middle of the torso (else the face, else round 14's person depth)
  // (near the last one, when there is one: someone in front of the torso, as a seated person's head in front of the one
  // standing behind, is left out instead of pulling the depth to them)
  const torsoZ = (lo, hi) => {
    let z = NaN;
    if (tc) { dsCapN = 0; if (spine) dsCap(spine[0][0], spine[0][1], spine[1][0], spine[1][1], DS_ERODE * 0.4 * sw); z = dsPatch(tc[0], tc[1], Math.max(1.5, Math.min(9, 0.2 * sw)), box, lo, hi); }
    if (!isFinite(z) && fc) { dsCapN = 0; z = dsPatch(fc[0], fc[1], Math.max(1.5, Math.min(7, 0.12 * sw)), box, lo, hi); }
    return z;
  };
  const prev = tS - ds.seenZt < 0.5 && isFinite(ds.zt) ? ds.zt : NaN;
  let zt = isFinite(prev) ? torsoZ(prev - 0.6, prev + 0.6) : NaN;
  if (!isFinite(zt)) zt = torsoZ(0.15, 30);
  if (!isFinite(zt)) zt = p.z;
  if (!isFinite(zt)) return;
  ds.zt = zt; ds.seenZt = tS;
  const far = zt + 0.45 + 0.08 * zt;
  const un = j => (kp[3 * j] - K.cx) / K.f, vn = j => (kp[3 * j + 1] - K.cy) / K.f;
  const q = new Array(17).fill(null), meas = new Array(17).fill(false);
  for (let j = 0; j < 17; j++) {
    if (!vis(j)) continue;
    // the capsules this joint's samples must fall in: the limbs that meet here, eroded; the torso's middle; the head
    dsCapN = 0;
    for (const [a, b, r] of BODY_CAPS) if ((a === j || b === j) && vis(a) && vis(b)) dsCap(X(a), Y(a), X(b), Y(b), DS_ERODE * r * sw);
    if (spine && (j === 5 || j === 6 || j === 11 || j === 12)) dsCap(spine[0][0], spine[0][1], spine[1][0], spine[1][1], DS_ERODE * 0.4 * sw);
    if (j <= 4 && fc) dsCap(fc[0], fc[1], fc[0], fc[1], DS_ERODE * 0.34 * sw);
    if (j === 9 || j === 10) { const e = j - 2; if (vis(e)) dsCap(X(j), Y(j), X(j) + 0.35 * (X(j) - X(e)), Y(j) + 0.35 * (Y(j) - Y(e)), DS_ERODE * 0.15 * sw); }   // the hand
    let cx = X(j), cy = Y(j);
    if (DS_PULL[j] && tc) { cx += (tc[0] - cx) * DS_PULL[j]; cy += (tc[1] - cy) * DS_PULL[j]; }
    const core = j <= 6 || j === 11 || j === 12, r = Math.max(1.5, Math.min(7, DS_PATCH[j] * sw));
    const z = dsPatch(cx, cy, r, box, zt - (core ? 0.4 : 0.9), far);
    let zj = NaN;
    if (isFinite(z)) { zj = z + DS_OFF[j]; meas[j] = true; ds.zr[j] = zj; ds.tz[j] = tS; }
    else if (tS - ds.tz[j] < 0.5 && isFinite(ds.zr[j])) zj = ds.zr[j];             // a moment without a reading: the last one
    else if (core) zj = zt + DS_OFF[j];
    if (isFinite(zj)) q[j] = [un(j) * zj, vn(j) * zj, zj];
  }
  ds.meas = meas;
  // learn the bone lengths (then locked)
  const len = b => norm(sub(q[DS_BONES[b][0]], q[DS_BONES[b][1]]));
  for (let b = 0; b < 12; b++) {
    if (ds.lk[b] > 0) continue;
    const [a, c] = DS_BONES[b];
    if (meas[a] && meas[c] && conf(a) > DS_GOOD && conf(c) > DS_GOOD) {
      const L = len(b); if (L >= DS_RANGE[b][0] && L <= DS_RANGE[b][1]) { if (!ds.bl[b].length) ds.bt[b] = tS; ds.bl[b].push(L); }
    }
    const n = ds.bl[b].length;
    if (n >= 40 || (n >= 15 && tS - ds.bt[b] >= 1.0)) {
      ds.lk[b] = median(ds.bl[b]); ds.bl[b] = [];
      for (const [l, r] of DS_MIRROR) if ((l === b || r === b) && ds.lk[l] > 0 && ds.lk[r] > 0 && Math.max(ds.lk[l], ds.lk[r]) / Math.min(ds.lk[l], ds.lk[r]) < 1.25) ds.lk[l] = ds.lk[r] = (ds.lk[l] + ds.lk[r]) / 2;
    }
  }
  // gate: a joint whose bone breaks the locked length (or the plausible range, before the lock) goes along its ray to the
  // depth that fits, the solution nearer where it was drawn last (else nearer its measured depth)
  const ray = j => unit([un(j), vn(j), 1]);
  const place = (c, from, L, bi) => {
    const d = ray(c), P = q[from], b = dot(d, P), disc = b * b - dot(P, P) + L * L;
    const pref = ds.qf[c] && tS - ds.tv[c] < DS_COAST_S ? norm(ds.qf[c]) : q[c] ? norm(q[c]) : norm(P);   // the side it was on (no flipping)
    let t = b; if (disc >= 0) { const s = Math.sqrt(disc); t = Math.abs(b - s - pref) < Math.abs(b + s - pref) ? b - s : b + s; } else ds.miss++;
    if (!(t > 0.15)) return; q[c] = mul(d, t); ds.fixed++; ds.fixB[bi]++;
  };
  const target = (b, L) => {          // null: fine; else the length to put it at
    const lk = ds.lk[b];
    if (lk > 0) return Math.abs(L / lk - 1) > DS_TOL ? lk : null;
    const [lo, hi] = DS_RANGE[b]; return L < lo ? lo : L > hi ? hi : null;
  };
  for (const [a, c, b] of [[5, 6, 8], [11, 12, 9]]) if (q[a] && q[c]) {
    const L = target(b, len(b)); if (L != null) { const [lo, hi] = conf(a) < conf(c) ? [a, c] : [c, a]; place(lo, hi, L, b); }
  }
  // the floor's up direction in the camera frame (for legs hidden behind something: below)
  const up = S.calib && S.calib.Rw ? S.calib.Rw[2] : null;
  for (const [c, par, b] of DS_CHAIN) {
    if (!vis(c) || !q[par]) continue;
    const leg = c >= 13, legUp = leg && up && !meas[c] && meas[c === 13 || c === 15 ? 11 : 12];
    if (legUp) {                     // a knee or ankle with no reading under a measured hip (legs behind someone seated, a
      // table): hung straight down from its parent, the point of its ray nearest the vertical line under the parent
      // (not the parent's relative depth, which drew a standing person sitting on an invisible chair)
      const d = ray(c), P = q[par], du = dot(d, up), dh = sub(d, mul(up, du)), Ph = sub(P, mul(up, dot(P, up))), hh = dot(dh, dh);
      const t = hh > 1e-4 ? dot(dh, Ph) / hh : NaN;
      if (t > 0.15) { q[c] = mul(d, t); ds.up = (ds.up || 0) + 1; }
    }
    if (!q[c]) {                     // no reading (hidden behind something): its last depth relative to the parent, else the parent's depth
      const z = q[par][2] + (ds.qf[c] && ds.qf[par] && tS - ds.tv[c] < 1.0 ? ds.qf[c][2] - ds.qf[par][2] : 0); q[c] = [un(c) * z, vn(c) * z, z];
    }
    const L = target(b, len(b)); if (L != null) place(c, par, L, b);
  }
  // filter (ray direction lightly, depth more: the torso's depth, and each joint's depth relative to it, which is what
  // the small patches make noisy) and hand out
  const ztF = ds.fz.f(zt, tS);
  for (let j = 0; j < 17; j++) {
    const F = ds.f[j];
    if (!q[j] && !(vis(j) && isFinite(zt))) {
      if (ds.qf[j] && tS - ds.tv[j] < DS_COAST_S) { ds.fade[j] = true; continue; }   // held, faded
      ds.qf[j] = null; ds.w[j] = null; F[0].x = F[1].x = F[2].x = null; continue;
    }
    const qj = q[j] || [un(j) * (zt + DS_OFF[j]), vn(j) * (zt + DS_OFF[j]), zt + DS_OFF[j]];
    const z = ztF + F[2].f(qj[2] - zt, tS), u = F[0].f(qj[0] / qj[2], tS), v = F[1].f(qj[1] / qj[2], tS);
    ds.qf[j] = [u * z, v * z, z]; ds.tv[j] = tS;
    ds.fade[j] = conf(j) < DS_FADE || !meas[j];
  }
  // drawn: the filtered joints with the locked bones held to within 10% (each child along its own ray, to the nearest
  // length in that band; the filters keep their own state)
  const qd = ds.qf.map((v, j) => (v && tS - ds.tv[j] < DS_COAST_S ? v : null));
  const hold = (c, par, lk) => {
    if (!(lk > 0) || !qd[c] || !qd[par]) return;
    const L = norm(sub(qd[c], qd[par])); if (Math.abs(L / lk - 1) <= DS_HOLD) return;
    const Lt = L > lk ? lk * (1 + DS_HOLD) : lk * (1 - DS_HOLD), d = unit(qd[c]), P = qd[par], b = dot(d, P), disc = b * b - dot(P, P) + Lt * Lt, t0 = norm(qd[c]);
    let t = b; if (disc >= 0) { const s = Math.sqrt(disc); t = Math.abs(b - s - t0) < Math.abs(b + s - t0) ? b - s : b + s; }
    if (t > 0.15) qd[c] = mul(d, t);
  };
  for (const [a, c, b] of [[5, 6, 8], [11, 12, 9]]) hold(conf(a) < conf(c) ? a : c, conf(a) < conf(c) ? c : a, ds.lk[b]);
  for (const [c, par, b] of DS_CHAIN) hold(c, par, ds.lk[b]);
  for (let j = 0; j < 17; j++) if (ds.qf[j]) ds.w[j] = qd[j] ? toWorld(qd[j]) : ds.w[j];
  const fq = [0, 1, 2, 3, 4].filter(j => ds.qf[j] && tS - ds.tv[j] < DS_COAST_S);
  if (fq.length) { const c = mul(fq.map(j => ds.qf[j]).reduce(add), 1 / fq.length); ds.head = toWorld(add(c, mul(unit(c), DS_HEAD_BACK))); ds.headFade = fq.every(j => ds.fade[j]); }
  else ds.head = null;
}

/* ---------- people in 3D, display mode "Body mesh (InstantHMR)" (8 Dec) ----------
   DISPLAY ONLY, like the depth skeleton (which runs alongside: the mesh is placed by it). The arm's people stop keeps
   reading the round-14 joints (S.tracks); nothing here writes to them.
   - hmr.js (loaded only when the mode is picked) holds InstantHMR medium (fit1) and the MHR body layer on WebGPU.
   - Each frame, if no mesh job is running and the last one's rest is over (a job of J ms is followed by J (1/share - 1)
     ms, share 50% by default: the GPU is already busy with the pose, depth and detector models): up to meshN tracked people (3 by default) of the 8 largest (boxes at least 8%
     of the frame tall), those meshed longest ago first (round robin when there are more), are cropped from this frame
     at once (the frame's canvas is reused), then the network runs one person at a time and the body layer once for all
     of them, each run a separate turn in the page's GPU queue, so the frame loop's pose and depth runs slot in between;
     the frame loop never waits for a mesh.
   - Per track: the pose (root and body angles, mhr_params 3..135) through a one-euro filter that wraps angles; the
     shape (shape_params, and the bone-scale part 136..203) averaged over the first 8 runs and then locked.
   - Placed at draw time (meshPlace, review fixes 8 Dec): scaled by the depth ratio and moved so that its measured torso
     and leg joints (else face and shoulders) sit on the depth skeleton's, which follows the depth map every frame; not
     placeable (no anchor, a ratio outside 0.5..2): faded out, the skeleton drawn. Without a depth map, the model's own
     translation (it uses the page's focal length). Then the camera-to-floor transform, as for everything else; parts
     outside the webcam's picture are cut (clipping planes). A new mesh morphs in from the one shown over 60..150 ms (no
     jumps at a few updates a second); an old one fades with its age (round robin in a crowd does not blink).
   - Never while the arm is armed or moving (armBusy): no runs, no loads.
   Tug clip, 2 people (7 Dec, headless Chrome, M5 Max): about 25 ms a person in the page (network 17, body layer 14 for
   both), each mesh updated 5-6 times a second at the 50% share; joints steadier than the skeleton for the half-hidden
   person, bone lengths 3x steadier; the mesh's joints trail a moving keypoint by about 22 px (the skeleton 5).
   - Drawn see-through, one colour per person, with the depth skeleton inside (or alone, an option); a person not
     meshed (yet) is drawn as their depth skeleton. If WebGPU or the model fails: back to the depth skeleton, and the
     page says why. */
const MESH_SHAPE_N = 8, MESH_STALE_S = 0.6, MESH_DROP_S = 1.5, MESH_MIN_H = 0.08, MESH_POOL = 8, MESH_CAND = 8;
const MESH_EURO = [[6, 0.5], [1.2, 1.5]];   // one-euro (min cutoff Hz, beta): the pose angles (rad), the placement (m)
const MESH_TORSO = [5, 6, 11, 12];
const meshTracks = new Map();        // track id -> mesh state
let meshRun = null, meshLoading = null, meshBusy = false, MeshRunnerCls = null, COCO2MHR = null;
/* While the arm is armed (or arming, or moving) the body mesh does not run at all: its loads and runs share the GPU
   queue with the pose model, so they would slow the people stop's input (13-35% fewer updates measured, 7 Dec; a
   first load held it up to 0.4 s). The meshes fade out, the depth skeleton is drawn, the HUD says why; a load waits. */
let armBusyT = -1e9, armBusyV = false;
function armBusy() {
  if (now() - armBusyT < 100) return armBusyV;
  armBusyT = now();
  let m = null; try { m = S.arm && S.arm.motionState ? S.arm.motionState() : null; } catch (e) { m = null; }
  armBusyV = !!(m && (m.armed || m.arming || m.pending || m.mode));
  return armBusyV;
}
function meshEnsure() {
  const w = S.opt.meshW === 'medium-commercial' ? 'medium-commercial' : 'medium';
  if (meshLoading || (meshRun && meshRun.weights === w)) return;     // (a load in flight checks again when it ends)
  if (armBusy()) { S.meshWait = true; if (!meshRun) { S.meshState = 'waiting'; S.meshMsg = 'loads when the arm is idle'; } return; }   // meshSchedule retries
  S.meshWait = false;
  if (meshRun) { meshRun.release(); meshRun = null; meshTracks.clear(); }
  S.meshState = 'loading'; const say = m => { S.meshMsg = m; api.status(`World view, body mesh: ${m}`); };
  meshLoading = (async () => {
    if (!MeshRunnerCls) { const mod = await import('./hmr.js?v=2026-12-08p'); MeshRunnerCls = mod.MeshRunner; COCO2MHR = mod.COCO2MHR; S.meshCredit = mod.HMR_CREDIT; }
    const r = new MeshRunnerCls(api); await r.load(w, say); return r;
  })().then(r => {
    meshLoading = null; meshRun = r; S.meshState = 'ready'; S.meshMsg = '';
    api.status(`Body mesh ready: ${r.name} on WebGPU${r.nc ? ' (non-commercial weights)' : ''}; about 25-30 ms of GPU time a person, up to ${S.opt.meshN} people a frame. Paused while the arm is armed.`);
    if (S.opt.people === 'mesh') meshEnsure();                        // the weights were switched while it loaded
  }, e => { meshLoading = null; meshFail(e, 'could not load'); });
}
function meshFail(e, when) {
  const why = (e && e.message) || String(e);
  S.meshErr = `Body mesh (InstantHMR) ${when}: ${why}. Showing the depth skeleton instead.`;
  S.meshFailed = true; S.meshState = 'failed'; S.meshFails = (S.meshFails || 0) + 1;
  const wasMesh = S.opt.people === 'mesh';                           // the user may have switched away during the load
  if (wasMesh) S.opt.people = 'depth';                               // as the page's selector now shows (picking Body mesh again retries)
  if (meshRun) { meshRun.release(); meshRun = null; }
  meshTracks.clear(); dirty = true;
  api.status(S.meshErr, true);
  if (wasMesh && api.peopleFallback) api.peopleFallback('depth', S.meshErr);   // only when Body mesh was the mode: never override another pick
}
function meshSchedule(src, W, H, ppl) {
  S.meshPaused = armBusy();
  if (S.meshPaused) return;                                          // the arm is armed: no mesh work at all (above)
  if (S.meshWait && !meshLoading && !S.meshFailed) meshEnsure();     // a load (or weights swap) that waited for the arm
  if (!meshRun || meshRun.dead || meshBusy || !S.K || !S.calib || !S.calib.Rw || now() < (S.meshNextT || 0)) return;
  const area = b => (b[2] - b[0]) * (b[3] - b[1]);
  const cand = ppl.filter(p => p.track != null && p.box[3] - p.box[1] >= MESH_MIN_H * H).sort((a, b) => area(b.box) - area(a.box)).slice(0, (S.opt.poseTiles | 0) > 0 ? MESH_CAND_TILES : MESH_CAND);
  if (!cand.length) return;
  const asked = p => { const m = meshTracks.get(p.track); return m ? m.asked : -1; };
  const pick = cand.map((p, i) => [p, i]).sort((a, b) => asked(a[0]) - asked(b[0]) || a[1] - b[1]).slice(0, Math.max(1, S.opt.meshN | 0)).map(x => x[0]);
  const r = meshRun, f = S.K.f, job = [];
  for (const p of pick) {
    let m = meshTracks.get(p.track); if (!m) { m = meshNew(); meshTracks.set(p.track, m); }
    m.asked = now(); job.push({ id: p.track, c: r.crop(src, W, H, p.box, f) });
  }
  meshBusy = true; const t0 = now();
  meshJob(r, job).then(() => {
    const J = now() - t0, share = meshShareNow();
    rec('meshJob', J); S.meshJobs = (S.meshJobs || 0) + 1;
    S.meshNextT = now() + J * (1 / share - 1);       // the GPU share: a job of J ms is followed by a rest, so the pose and depth keep their pace
  }, e => { if (r === meshRun && !r.dead) meshFail(e, 'stopped with an error'); }).finally(() => { meshBusy = false; });
}
/* The GPU share: as picked; but the default 50% becomes 30% while the pose model runs on tiles (YouTube crowds: the
   pose model already runs several times a frame there; 50% cost 28% of the frame rate on a dance video, 7 Dec). */
const MESH_SHARE_TILES = 0.3, MESH_CAND_TILES = 4;     // (and only the 4 largest people meshed: drawing 8 meshes cost frames too)
function meshShareNow() {
  const sh = Math.min(1, Math.max(0.05, +S.opt.meshShare || 0.5));
  return sh === 0.5 && (S.opt.poseTiles | 0) > 0 ? MESH_SHARE_TILES : sh;
}
function meshNew() {
  return { asked: -1, n: 0, shape: new Float64Array(45), scale: new Float64Array(68), shapeL: new Float32Array(45), pose: { x: null, dx: null, t: 0 },
    P: new Float32Array(204), ft: [0, 1, 2].map(() => new OneEuro(MESH_EURO[1][0], MESH_EURO[1][1], 1.0)), verts: null, joints: null, trans: null,
    t: -1e9, ver: 0, runs: 0, ms: 0, Tc: null, ratio: 1, how: '', gap: 0.2, sc: 1, sF: 0, sT: 0, vis: 0, visT: 0, op: 0,
    vShow: null, vFrom: null, jShow: new Float32Array(3 * 70), jFrom: new Float32Array(3 * 70), tShow: new Float32Array(3), tFrom: new Float32Array(3), mt0: 0, mdur: 0, mver: -1, sver: 0 };
}
// a one-euro filter over a vector of angles (each residual wrapped to -pi..pi, so crossing +-pi is not a jump)
function euroAngles(st, x, i0, i1, t, minCut, beta) {
  const n = i1 - i0;
  if (!st.x) { st.x = Float64Array.from(x.subarray(i0, i1)); st.dx = new Float64Array(n); st.t = t; return; }
  const dt = Math.max(1e-3, t - st.t), al = c => 1 / (1 + 1 / (2 * Math.PI * c * dt)), ad = al(1.0); st.t = t;
  for (let i = 0; i < n; i++) {
    let r = x[i0 + i] - st.x[i]; r -= 2 * Math.PI * Math.round(r / (2 * Math.PI));
    st.dx[i] += ad * (r / dt - st.dx[i]); st.x[i] += al(minCut + beta * Math.abs(st.dx[i])) * r;
  }
}
async function meshJob(r, job) {
  const [pc, pb] = (S.opt.meshTune || MESH_EURO)[0];     // (meshTune: for tests)
  const done = [];
  for (const it of job) {                                 // the network, one person a call
    if (r.dead) return;
    const o = await r.runNet(it.c);
    const m = meshTracks.get(it.id); if (!m || r.dead) continue;   // the person left (or the mode changed) meanwhile
    const tS = now() / 1000;
    // shape and bone scales: the mean of the first runs, then locked
    if (m.n < MESH_SHAPE_N) { for (let i = 0; i < 45; i++) m.shape[i] += o.shape[i]; for (let i = 0; i < 68; i++) m.scale[i] += o.params[136 + i]; m.n++; }
    for (let i = 0; i < 45; i++) m.shapeL[i] = m.shape[i] / m.n;
    euroAngles(m.pose, o.params, 3, 136, tS, pc, pb);
    const P = m.P; P[0] = o.params[0]; P[1] = o.params[1]; P[2] = o.params[2];
    for (let i = 3; i < 136; i++) P[i] = m.pose.x[i - 3];
    for (let i = 0; i < 68; i++) P[136 + i] = m.scale[i] / m.n;
    done.push({ m, o }); rec('meshNet', o.ms);
  }
  if (!done.length || r.dead) return;
  const B = done.length, P = new Float32Array(204 * B), SH = new Float32Array(45 * B);    // the body layer, everyone at once
  done.forEach(({ m }, i) => { P.set(m.P, 204 * i); SH.set(m.shapeL, 45 * i); });
  const b = await r.runBody(P, SH, B);
  if (r.dead) return;
  rec('meshBody', b.ms); const tS = now() / 1000;
  done.forEach(({ m, o }, i) => {
    if (m.runs) m.gap = 0.7 * m.gap + 0.3 * Math.min(1, tS - m.t);   // the time between this track's updates (for the morph)
    m.verts = b.out[i].verts; m.joints = b.out[i].joints; m.trans = o.trans; m.t = tS; m.ver++; m.runs++; m.ms = o.ms + b.ms / B;
    rec('meshPerson', o.ms + b.ms / B);
    (S.meshUpd || (S.meshUpd = [])).push(now());
  });
  while (S.meshUpd.length && now() - S.meshUpd[0] > 3000) S.meshUpd.shift();
  dirty = true;
}
/* A new mesh is not swapped in at once (at a few updates a second the body would jump): the shown vertices and joints
   morph from what was shown to the new ones over the time between updates (60..150 ms; so at most that much lag). */
function meshMorph(m, tS) {
  if (!m.verts) return false;
  const n = m.verts.length;
  if (!m.vShow) { m.vShow = Float32Array.from(m.verts); m.vFrom = new Float32Array(n); m.jShow.set(m.joints); m.tShow.set(m.trans); m.mver = m.ver; m.sver++; return true; }
  if (m.mver !== m.ver) { m.vFrom.set(m.vShow); m.jFrom.set(m.jShow); m.tFrom.set(m.tShow); m.mt0 = tS; m.mdur = Math.max(0.06, Math.min(0.15, m.gap)); m.mver = m.ver; }
  if (m.mdur <= 0) return false;
  const a = Math.min(1, (tS - m.mt0) / m.mdur), V = m.vShow, F = m.vFrom, T = m.verts, J = m.jShow, JF = m.jFrom, JT = m.joints;
  for (let i = 0; i < n; i++) V[i] = F[i] + a * (T[i] - F[i]);
  for (let i = 0; i < 210; i++) J[i] = JF[i] + a * (JT[i] - JF[i]);
  for (let i = 0; i < 3; i++) m.tShow[i] = m.tFrom[i] + a * (m.trans[i] - m.tFrom[i]);
  if (a >= 1) m.mdur = 0;
  m.sver++; return true;
}
/* Where a track's mesh goes, from the depth skeleton (fix 8 Dec): the model's mesh (pelvis-local) scaled by s and moved
   by T (camera frame: q = s v + T), so that the anchor joints the skeleton measured sit on the skeleton's. The anchor:
   the torso (shoulders and hips) when 2 or more of them were measured, with the measured knees and ankles, else the face and shoulders when one of them was
   (a desk webcam's head and shoulders: often only the nose has its own reading), else the torso joints held a moment. s is the depth ratio (the skeleton's anchor depth over the
   model's own), which keeps the mesh where the model saw it in the image and brings it to the room's scale (the model's
   own body size put feet through the floor on a crowd video); smoothed. With no anchor, or a ratio outside 0.5-2 (a
   wrong depth reading), the mesh is not placed: it fades out and the skeleton is drawn. Without a depth map at all:
   the model's own translation, unscaled. Returns false when it cannot be placed. */
const MESH_FACE = [0, 1, 2, 3, 4, 5, 6], MESH_BODY = [5, 6, 11, 12, 13, 14, 15, 16], MESH_RATIO = [0.5, 2.0], MESH_SCALE_TAU = 0.35;
function meshPlace(id, m, tS) {
  const ds = dsTracks.get(id), J = m.jShow, tr = m.tShow;
  let T = [tr[0], tr[1], tr[2]], sc = 1, how = 'model';
  if (ds && ds.depth) {
    const ok = j => ds.qf[j] && tS - ds.tv[j] < DS_COAST_S, meas = j => ok(j) && !ds.fade[j];
    let A = MESH_TORSO.filter(meas);
    if (A.length >= 2) { how = 'torso'; A = MESH_BODY.filter(meas); }      // with the measured legs (feet on the skeleton's feet)
    else if (MESH_FACE.some(meas) && (A = MESH_FACE.filter(ok)).length >= 2) how = 'face';   // (the eyes and ears at the face's depth)
    else if ((A = MESH_TORSO.filter(ok)).length >= 2) how = 'torso, held';
    else { m.how = 'no anchor'; m.sig = null; return false; }   // (when it is placed again it glides back: m.off)
    const D = [0, 0, 0], M = [0, 0, 0];
    for (const j of A) { const q = ds.qf[j], k = 3 * COCO2MHR[j]; for (let a = 0; a < 3; a++) { D[a] += q[a] / A.length; M[a] += J[k + a] / A.length; } }
    const zm = M[2] + tr[2], ratio = zm > 0.05 ? D[2] / zm : NaN; m.ratio = ratio;
    if (!(ratio >= MESH_RATIO[0] && ratio <= MESH_RATIO[1])) { m.how = 'ratio out of range'; m.sig = null; return false; }
    const dt = Math.max(0, Math.min(1, tS - (m.sT || 0))); m.sT = tS;
    m.sF = m.sF > 0 && dt < 1 ? Math.exp(Math.log(m.sF) + (1 - Math.exp(-dt / MESH_SCALE_TAU)) * (Math.log(ratio) - Math.log(m.sF))) : ratio;
    sc = m.sF;
    // T is not filtered: the model's anchor M moves with every new mesh (morphed), and T must follow it in the same
    // frame or the head shakes (a filtered T lagged it: 8 mm a frame on a desk webcam); the skeleton's joints are
    // filtered already. When the anchor's joints change (an ankle read or lost), the jump that would make is taken up
    // by an offset that fades over 0.25 s.
    const Tr = sub(D, mul(M, sc)), sig = A.join(',');
    if (m.sig !== sig && m.Tc && m.vis > 0) m.off = sub(m.Tc, Tr);
    m.sig = sig; m.off = m.off ? mul(m.off, Math.exp(-dt / 0.25)) : [0, 0, 0];
    m.how = how; m.sc = sc; m.Tc = add(Tr, m.off);
    return true;
  }
  m.how = how; m.sc = sc; m.Tc = T.map((v, a) => m.ft[a].f(v, tS));
  return true;
}

/* ---------- things: masks to boxes, tracking, static memory ---------- */
// Person-like classes are drawn as mannequins from the pose model, not as boxes.
const PERSONISH = new Set(['person', 'man', 'woman', 'boy', 'girl', 'child', 'baby', 'people', 'human', 'lady', 'gentleman', 'kid']);
// Things a person wears (or is) are not drawn as boxes when they sit inside a person's box: they would bury the mannequin.
const WORN = new Set(['shirt', 't-shirt', 'jersey', 'sweater', 'jacket', 'coat', 'hoodie', 'vest', 'dress', 'skirt', 'pants', 'jeans', 'shorts',
  'trousers', 'shoe', 'shoes', 'sneaker', 'boot', 'sock', 'hat', 'cap', 'helmet', 'hair', 'beard', 'face', 'head', 'hand', 'arm', 'leg', 'glasses',
  'sunglasses', 'eyeglasses', 'glove', 'tie', 'scarf', 'belt', 'watch', 'necklace', 'earring', 'uniform', 'clothing', 'clothes', 'outfit']);
// Typical size (largest side, metres) of things whose size varies little, for the scale without a tag or a person:
// the median of (typical size / seen size) over the things in view rescales the depth. Rough household values, assumed.
const SIZE_PRIOR = { cup: 0.10, mug: 0.10, wine: 0.20, bottle: 0.25, can: 0.12, bowl: 0.16, plate: 0.26, spoon: 0.17, fork: 0.19,
  knife: 0.22, laptop: 0.33, keyboard: 0.44, mouse: 0.11, monitor: 0.60, television: 1.0, tablet: 0.25, phone: 0.15, smartphone: 0.15,
  camera: 0.12, book: 0.23, notebook: 0.25, pen: 0.14, pencil: 0.18, scissors: 0.20, stapler: 0.15, envelope: 0.24, folder: 0.31,
  clock: 0.30, chair: 0.90, couch: 1.9, bed: 2.0, pillow: 0.55, door: 2.0, vase: 0.25, backpack: 0.45, handbag: 0.30, key: 0.06,
  remote: 0.18, cat: 0.45, apple: 0.08, banana: 0.19, orange: 0.08, lemon: 0.07, donut: 0.10, teddy: 0.30, toy: 0.25, ball: 0.22,
  guitar: 1.0, umbrella: 0.9, toothbrush: 0.19, microwave: 0.50, toaster: 0.28 };
const MAX_THING_M = 20;            // farther than this (a guessed scale runs away on the background): not placed
/* Still or moving. It is not a difference of pixel values: it is where each thing's box is.
   With the webcam steady (camMotion), a thing is judged in the image, where it is measured best: it is still while its
   box (smoothed, half of each new sighting) keeps its centre within 6% of the box's diagonal (at least 3 px) of where the
   still spell began and its diagonal within 15%; two sightings in a row outside that and it moved (the spell restarts).
   3D is the second check, for a move straight towards or away from the camera: the median of the last 0.6 s of 3D
   sightings more than 0.3 m or 12% of the distance from the spell's start, AND the box's size changed by more than 5%
   (a change of the depth scale moves everything in 3D but changes no box). The monocular depth wobbles by 5-10% of the
   distance from map to map, which is why the earlier 3D-only test (10 cm or 4%) called a still vase "moving".
   With the webcam moving (and for 1 s after), and for things placed from the wrist camera, boxes say nothing about the
   world: then the median of the last 0.6 s of 3D sightings must stay within 10 cm or 6% of the distance.
   Still for S.opt.staticS (1.5 s by default) and seen at least 3 times: static, frozen into the map. A static thing is
   unfrozen by three sightings in a row that moved by the same tests (with the webcam moving: 20 cm, or 2.5 times the
   still tolerance, from where it was frozen).
   Unseen: a moving thing is dropped after 1.5 s; one that had been still for 0.5 s when last seen is kept 5 s (a
   detection that flickers carries on with its still spell instead of coming back as a new, "moving" thing); a static
   one 5 minutes (the arm looks away and back). Shown as "moving" for 1.5 s after a move, else "still" until frozen. */
const IMG_STILL = 0.06, IMG_SIZE = 0.15, IMG_MIN_PX = 3, STILL_M = 0.10, STILL_FRAC = 0.06, MOVE_M = 0.20;
const LOST_MOVING_S = 1.5, LOST_STILL_S = 5, FORGET_STATIC_S = 300, MOVING_SHOW_S = 1.5;
const camPos = () => S.calib && S.calib.Rw ? toWorld([0, 0, 0]) : [0, 0, 0];
const stillM = p => Math.max(STILL_M, STILL_FRAC * norm(sub(p, camPos())));   // the 3D test's tolerance (webcam moving, wrist camera)
const far3 = p => Math.max(0.3, 0.12 * norm(sub(p, camPos())));                // the 3D second check's (webcam steady)
const imgBox = b => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, Math.hypot(b[2] - b[0], b[3] - b[1])];   // centre and diagonal
const imgMoved = (a, ref) => Math.hypot(a[0] - ref[0], a[1] - ref[1]) > Math.max(IMG_MIN_PX, IMG_STILL * ref[2]) || Math.abs(a[2] / ref[2] - 1) > IMG_SIZE;
const stateOf = tr => tr.static ? 'static' : now() / 1000 - (tr.lastMoveT ?? -1e9) < MOVING_SHOW_S ? 'moving' : 'still';
// a thing's name on the video and in 3D: its id (object memory: the word it was first seen with and its number, with
// what it looks like now when that differs, 'toy 612 = cat')
const thingName = tr => { if (!tr.eid) return `${tr.name} ${tr.id}`; const w0 = tr.eid.replace(/ \d+$/, ''); return tr.name !== w0 ? `${tr.eid} = ${tr.name}` : tr.eid; };
const quant = (a, p) => { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.round(p * (s.length - 1)))]; };

/* Is the webcam itself moving? Four times a second a 48 x 27 grey copy of the frame is compared with the one before
   (0.25 s earlier), people's boxes left out (they move by themselves) and each copy's mean brightness taken off (auto
   exposure). A pan or tilt shows as the copies fitting clearly better shifted by one or two cells (2-4% of the frame)
   than in place; a shake, zoom or cut as most of the picture changing at once. While it moves and for 1 s after, things
   are judged in 3D only and lose their image anchors, and the scene points' memory of what is behind people is dropped. */
const MOT_W = 48, MOT_H = 27, MOT_EVERY_S = 0.25, MOT_STEADY_S = 1.0;
let motCv = null, motCtx = null;
const camSteady = () => !S.mot || now() / 1000 - S.mot.movedAt > MOT_STEADY_S;
function camMotion(src, W, H, ppl) {
  const tS = now() / 1000, M = S.mot || (S.mot = { ref: null, refT: -1e9, movedAt: -1e9, why: '', moves: 0 });
  if (tS - M.refT < MOT_EVERY_S) return;
  if (!motCv) { motCv = document.createElement('canvas'); motCv.width = MOT_W; motCv.height = MOT_H; motCtx = motCv.getContext('2d', { willReadFrequently: true }); }
  motCtx.drawImage(src, 0, 0, W, H, 0, 0, MOT_W, MOT_H);
  const px = motCtx.getImageData(0, 0, MOT_W, MOT_H).data, n = MOT_W * MOT_H, g = new Float32Array(n), ok = new Uint8Array(n).fill(1);
  for (let i = 0; i < n; i++) g[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
  for (const p of ppl) {
    const x0 = Math.max(0, Math.floor(p.box[0] * MOT_W / W) - 1), x1 = Math.min(MOT_W - 1, Math.ceil(p.box[2] * MOT_W / W) + 1);
    const y0 = Math.max(0, Math.floor(p.box[1] * MOT_H / H) - 1), y1 = Math.min(MOT_H - 1, Math.ceil(p.box[3] * MOT_H / H) + 1);
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) ok[y * MOT_W + x] = 0;
  }
  const prev = M.ref; M.ref = { g, ok }; M.refT = tS;
  if (!prev) return;
  const r = motionCheck(prev, M.ref, MOT_W, MOT_H); M.last = r;
  // the shift of a pan, finer and wider than motionCheck's (a cut: not known); also the start and end of a pan that
  // fit better shifted without counting as a move
  const pan = r.moving ? /^picture shifted/.test(r.why) : r.e1 < 0.85 * r.e0 && r.e0 > 2;
  if (r.moving || pan) {
    const p = pan ? panShift(prev, M.ref, MOT_W, MOT_H) : null, c = S.camShift;
    if (p) { c.x += p[0] * W / MOT_W; c.y += p[1] * H / MOT_H; r.shift = p; } else if (r.moving) c.cut = true;
  }
  if (r.moving) { M.movedAt = tS; M.why = r.why; M.moves++; S.bg = null; for (const tr of S.objs) { tr.ia = tr.ib = tr.fbox = null; tr.iOut = 0; } bumpViewEpoch('the webcam moved', true); }
}
/* The comparison: copies a (earlier) and b (now) of w x h grey levels, with masks ok of the cells to use. */
function motionCheck(a, b, w, h) {
  let sa = 0, sb = 0, na = 0, nb = 0;
  for (let i = 0; i < w * h; i++) { if (a.ok[i]) { sa += a.g[i]; na++; } if (b.ok[i]) { sb += b.g[i]; nb++; } }
  const ma = sa / (na || 1), mb = sb / (nb || 1), need = 0.25 * (w - 4) * (h - 4);
  const sad = (dx, dy) => {          // mean |b(x, y) - a(x + dx, y + dy)| over the inner cells both copies use
    let s = 0, c = 0, big = 0;
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      const i = y * w + x, j = i + dy * w + dx; if (!b.ok[i] || !a.ok[j]) continue;
      const e = Math.abs(b.g[i] - mb - (a.g[j] - ma)); s += e; c++; if (e > 30) big++;
    }
    return { e: c ? s / c : NaN, c, big: c ? big / c : 0 };
  };
  const z = sad(0, 0);
  if (z.c < need) return { moving: false, why: 'too little background in view', e0: z.e };
  let best = { e: Infinity, dx: 0, dy: 0 };
  for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) if (dx || dy) { const s = sad(dx, dy); if (s.c >= need && s.e < best.e) best = { e: s.e, dx, dy }; }
  const pan = z.e > 4 && best.e < 0.7 * z.e, cut = z.big > 0.45;
  return { moving: pan || cut, why: pan ? `picture shifted ${best.dx}, ${best.dy} cells` : cut ? `${Math.round(100 * z.big)}% of the picture changed` : '', e0: z.e, e1: best.e, big: z.big };
}

/* The picture's shift between copies a (earlier) and b (now), in cells, for a pan (camMotion): where a's content is in
   b. As motionCheck's search but over +-4 cells and refined to a fraction of a cell (a parabola through the best and its
   neighbours), so 8 such steps over a 2 s pan add up to within a cell or two. Null when no shift fits clearly. */
function panShift(a, b, w, h) {
  let sa = 0, sb = 0, na = 0, nb = 0;
  for (let i = 0; i < w * h; i++) { if (a.ok[i]) { sa += a.g[i]; na++; } if (b.ok[i]) { sb += b.g[i]; nb++; } }
  const ma = sa / (na || 1), mb = sb / (nb || 1), R = 4, need = 0.2 * (w - 2 * R) * (h - 2 * R), E = new Map();
  const sad = (dx, dy) => {
    const k = dx * 100 + dy; if (E.has(k)) return E.get(k);
    let s = 0, c = 0;
    for (let y = R; y < h - R; y++) for (let x = R; x < w - R; x++) {
      const i = y * w + x, j = i + dy * w + dx; if (!b.ok[i] || !a.ok[j]) continue;
      s += Math.abs(b.g[i] - mb - (a.g[j] - ma)); c++;
    }
    const v = c >= need ? s / c : Infinity; E.set(k, v); return v;
  };
  let bx = 0, by = 0, be = sad(0, 0);
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) { const e = sad(dx, dy); if (e < be) { be = e; bx = dx; by = dy; } }
  if (!isFinite(be) || (!bx && !by) || be > 0.8 * sad(0, 0)) return null;
  const sub1 = (m, c, p) => { const d = m - 2 * c + p; return isFinite(d) && d > 0 ? Math.max(-0.5, Math.min(0.5, 0.5 * (m - p) / d)) : 0; };
  const fx = Math.abs(bx) < R ? sub1(sad(bx - 1, by), be, sad(bx + 1, by)) : 0, fy = Math.abs(by) < R ? sub1(sad(bx, by - 1), be, sad(bx, by + 1)) : 0;
  // b(x, y) matches a(x + dx, y + dy): what was at x + dx is now at x, so the picture moved by -dx, -dy
  return [-(bx + fx), -(by + fy)];
}

function liftObjects(det, W, H) {
  if (!S.calib || !S.calib.Rw) return;
  if (!S.fit) return liftObjectsBySize(det, W, H);
  const tS = now() / 1000, obs = [], ratios = [];
  if (S.opt.memOn) {                                   // object memory: up to 16 high detections and 12 low ones (4.1)
    const { hiD, loD } = memDets(det), hi = [], lo = [], taken = new Set(), drawn = [];
    for (let i = 0; i < hiD.length; i++) {
      // the drawn detections on 8 x 8 as round 14 (the floor fit's boxes are theirs), the rest past the 10th on 6 x 6
      let o = liftDet(det, hiD[i], W, H, i < 10 || i < det.dets.length ? 8 : 6, 4, i < det.dets.length ? ratios : null);
      if (o && i < det.dets.length) { o.drawn = true; drawn.push(o); }   // one of the drawn detections, placed: round 14's floor-fit mask (fitThingBoxes)
      if (!o) o = borrowPlace(det, hiD[i], taken);
      if (o) hi.push(o);
    }
    for (const d of loD) { const o = liftDet(det, d, W, H, 4, 3, null) || borrowPlace(det, d, taken); if (o) lo.push(o); }
    // drawn detections past the memory's 16 (a "show at most" over 16): placed for the floor fit's boxes and the scale only
    for (let i = hiD.length; i < det.dets.length; i++) { const o = liftDet(det, det.dets[i], W, H, 8, 4, ratios); if (o) drawn.push(o); }
    if (ratios.length && S.fit.b === 0) S.objCue = { k: 1 / S.fit.a, ratios };   // from today's drawn detections only, as before
    fitDrawnAdd(drawn.filter(o => o.box), tS);
    omStep('webcam', hi, lo);
    return;
  }
  for (const d of det.dets) { const o = liftDet(det, d, W, H, 8, 4, ratios); if (o) obs.push(o); }
  if (ratios.length && S.fit.b === 0) S.objCue = { k: 1 / S.fit.a, ratios };   // read by the next depth fit (no tag)
  matchObjects(obs, tS);
}
/* One detection's place: the world points of its mask, sampled on an n x n grid in its box (8 x 8 as always; object
   memory also lifts its 11th to 16th high detections on 6 x 6 and its low ones on 4 x 4), at least minPts with a depth.
   ratios (or null) collects typical / seen size for the scale without a tag. z: the median camera-axis depth (m). */
function liftDet(det, d, W, H, n, minPts, ratios) {
  const K = S.K, name = String(det.names[d.c] ?? d.c);
  if (PERSONISH.has(name.toLowerCase())) return null;
  const cu = (d.x1 + d.x2) / 2, cv = (d.y1 + d.y2) / 2;
  if (WORN.has(name.toLowerCase()) && S.people.some(p => cu > p.box[0] && cu < p.box[2] && cv > p.box[1] && cv < p.box[3])) return null;
  const pts = [], zc = [];
  for (let gy = 1; gy <= n; gy++) for (let gx = 1; gx <= n; gx++) {
    const u = d.x1 + (d.x2 - d.x1) * gx / (n + 1), v = d.y1 + (d.y2 - d.y1) * gy / (n + 1);
    if (!det.maskHit(d, u, v)) continue;
    const z = zFromDisp(dispAt(u, v, W, H, 1)); if (!isFinite(z)) continue;
    pts.push(toWorld([z * (u - K.cx) / K.f, z * (v - K.cy) / K.f, z])); zc.push(z);
  }
  if (pts.length < minPts) return null;
  const zm = median(zc);
  if (zm > MAX_THING_M) return null;
  const prior = SIZE_PRIOR[name.toLowerCase()];
  if (prior && ratios) ratios.push(prior / (zm * Math.max(d.x2 - d.x1, d.y2 - d.y1) / K.f));   // typical / seen size (largest side)
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), zs = pts.map(p => p[2]);
  const lo = [quant(xs, 0.1), quant(ys, 0.1), quant(zs, 0.1)], hi = [quant(xs, 0.9), quant(ys, 0.9), quant(zs, 0.9)];
  if (lo[2] < 0.06) lo[2] = 0;                        // touches the plane: stands on it
  const foot = Math.max(0.05, Math.min(hi[0] - lo[0] + 0.05, (d.x2 - d.x1) * zm / K.f));   // one face seen: a square footprint as wide as the image box at its distance
  const size = [foot, foot, Math.max(0.03, hi[2] - lo[2])];
  return { name, box: [d.x1, d.y1, d.x2, d.y2], pos: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + size[2] / 2], size, score: d.s, n: pts.length, z: zm, cam: 'webcam' };
}
/* The detections object memory takes: the page's high list (score >= its conf, at most 16) and low list (0.12 up to
   conf, at most 12). Without them (a replay, or an old test calling frame directly) the drawn list is high, no low. */
function memDets(det) {
  const hiD = (det.hi || det.dets).slice(0, OM.HI_MAX), loD = det.hi ? (det.lo || []).slice(0, OM.LO_MAX) : [];
  return { hiD, loD };
}
/* A sighting the page cannot place (no depth map and no typical size, or too few depth points on its mask): when its
   box covers a remembered thing's last webcam box (IoU >= 0.5, the same webcam epoch, webcam steady, a label the thing
   has had), it borrows that thing's place. So a thing in plain view is not marked gone for want of depth. It keeps the
   thing alive or brings it back (same eid); it never starts a new thing (objmem), never moves or unfreezes one (omHit)
   and never sets a depth reference (omRing). People and worn things are left out, as in the lift. */
function borrowPlace(det, d, taken) {
  const m = S.mem; if (!m || !camSteady()) return null;
  const name = String(det.names[d.c] ?? d.c), ln = name.toLowerCase();
  if (PERSONISH.has(ln)) return null;
  const cu = (d.x1 + d.x2) / 2, cv = (d.y1 + d.y2) / 2;
  if (WORN.has(ln) && S.people.some(p => cu > p.box[0] && cu < p.box[2] && cv > p.box[1] && cv < p.box[3])) return null;
  const box = [d.x1, d.y1, d.x2, d.y2], tS = now() / 1000, e = S.viewEpoch.cam;
  let best = null, bv = 0.5;
  for (const tr of m.live.concat(m.gone)) {
    if (taken.has(tr) || !tr.wbox || tr.wEpoch !== e || tr.relift || tr.seen === 'held' || !tr.size) continue;
    if (tr.goneAt != null && tS - tr.goneAt > m.P.REVIVE_S) continue;
    if (tr.name !== name && !(tr.votes && tr.votes[name] > 0)) continue;
    const v = iou(box, tr.wbox); if (v >= bv) { bv = v; best = tr; }
  }
  if (!best) return null;
  taken.add(best); S.memBorrowN++;
  return { name, box, pos: (best.static && best.frozen ? best.frozen : best.pos).slice(), size: best.size.slice(), score: d.s, n: 0,
           z: best.vref ? best.vref.z : NaN, cam: 'webcam', borrowed: true };
}
function matchObjects(obs, tS) {
  obs.sort((a, b) => b.score - a.score);
  const used = new Set();
  for (const o of obs) {
    let best = null, bs = 0;
    for (const tr of S.objs) {
      if (used.has(tr) || tr.name !== o.name) continue;
      const v = o.box && tr.box ? iou(o.box, tr.box) : 0, dist = norm(sub(o.pos, tr.static ? tr.frozen : tr.pos));
      const s = Math.max(v, dist < 0.35 ? 1 - dist / 0.35 : 0);
      if (s > bs && (v > 0.2 || dist < 0.35)) { bs = s; best = tr; }
    }
    if (!best) {
      best = { id: S.nextObj++, name: o.name, pos: o.pos, size: o.size, vel: [0, 0, 0], hist: [], firstSeen: tS, lastSeen: tS,
               stillSince: tS, anchor: o.pos.slice(), static: false, frozen: null, moveVotes: 0, seenN: 0 };
      S.objs.push(best);
    }
    used.add(best); updateObj(best, o, tS);
  }
}
/* No depth map: a thing with a typical size (a cup, a book, a teddy...) is placed at the distance that size gives,
   z = f * size / pixels (its largest side); things without a typical size are not placed. Marked by size in the graph. */
function liftObjectsBySize(det, W, H) {
  const K = S.K, tS = now() / 1000;
  const one = d => {
    const name = String(det.names[d.c] ?? d.c), prior = SIZE_PRIOR[name.toLowerCase()];
    if (!prior || PERSONISH.has(name.toLowerCase())) return null;
    const cu = (d.x1 + d.x2) / 2, cv = (d.y1 + d.y2) / 2;
    if (WORN.has(name.toLowerCase()) && S.people.some(p => cu > p.box[0] && cu < p.box[2] && cv > p.box[1] && cv < p.box[3])) return null;
    const bw = d.x2 - d.x1, bh = d.y2 - d.y1, z = K.f * prior / Math.max(bw, bh);
    if (!(z > 0.15 && z < MAX_THING_M)) return null;
    const c = toWorld([z * (cu - K.cx) / K.f, z * (cv - K.cy) / K.f, z]), w = bw * z / K.f, h = bh * z / K.f;
    return { name, box: [d.x1, d.y1, d.x2, d.y2], pos: c, size: [w, w, h], score: d.s, n: 1, bySize: true, z, cam: 'webcam' };
  };
  if (S.opt.memOn) {
    const { hiD, loD } = memDets(det), taken = new Set(), f = d => one(d) || borrowPlace(det, d, taken);
    const drawn = [], hi = hiD.map((d, i) => { const o = one(d); if (o && i < det.dets.length) { o.drawn = true; drawn.push(o); } return o || borrowPlace(det, d, taken); }).filter(Boolean);
    fitDrawnAdd(drawn, tS);   // round 14's floor-fit boxes (fitThingBoxes)
    omStep('webcam', hi, loD.map(f).filter(Boolean)); return;
  }
  matchObjects(det.dets.map(one).filter(Boolean), tS);
}
function updateObj(tr, o, tS) {
  tr.box = o.box; tr.lastSeen = tS; tr.seenN++; tr.score = o.score;
  const ib = o.box ? imgBox(o.box) : null, steady = !!ib && camSteady();   // judged in the image: the webcam's boxes, webcam steady
  tr.p3 = (tr.p3 || []).filter(h => tS - h[0] <= 0.6); tr.p3.push([tS, o.pos]);
  const m3 = [0, 1, 2].map(a => median(tr.p3.map(h => h[1][a])));         // the median 3D sighting of the last 0.6 s
  if (!steady) tr.ia = tr.ib = null;
  tr.judged = steady ? 'image' : '3D';
  if (tr.static) {             // frozen in the map: not re-estimated, unless three sightings in a row moved
    let moved;
    if (steady) {
      if (!tr.fbox) tr.fbox = ib;                                            // (taken again after the webcam moved)
      moved = imgMoved(ib, tr.fbox) || (norm(sub(m3, tr.frozen)) > far3(tr.frozen) && Math.abs(ib[2] / tr.fbox[2] - 1) > 0.05);
    } else moved = norm(sub(o.pos, tr.frozen)) > Math.max(MOVE_M, 2.5 * stillM(tr.frozen));
    if (!moved) tr.moveVotes = 0;
    else if (++tr.moveVotes >= 3) {
      tr.static = false; tr.pos = o.pos; tr.anchor = m3; tr.stillSince = tr.lastMoveT = tS; tr.hist = []; tr.moveVotes = 0; tr.unfrozen = (tr.unfrozen || 0) + 1;
      tr.ia = tr.ib = steady ? ib : null; tr.iOut = 0; tr.fbox = null;
    }
    return;
  }
  let settled = false;
  if (steady) {
    if (!tr.ia) { tr.ia = ib; tr.ib = ib; tr.anchor = m3; tr.iOut = 0; }   // the still spell's start in the image (new, or after the webcam moved)
    else tr.ib = tr.ib.map((v, i) => v + 0.5 * (ib[i] - v));
    const out = imgMoved(tr.ib, tr.ia) || (norm(sub(m3, tr.anchor)) > far3(tr.anchor) && Math.abs(tr.ib[2] / tr.ia[2] - 1) > 0.05);
    tr.iOut = out ? (tr.iOut || 0) + 1 : 0;
    if (tr.iOut >= 2) { tr.ia = tr.ib.slice(); tr.anchor = m3; tr.stillSince = tr.lastMoveT = tS; tr.iOut = 0; }   // moved: the still clock restarts
    settled = tS - tr.stillSince > 0.5;
  } else if (norm(sub(m3, tr.anchor)) > stillM(tr.anchor)) { tr.anchor = m3; tr.stillSince = tr.lastMoveT = tS; }
  const a = settled ? 0.15 : 0.5;    // still in the image: the 3D position settles slowly instead of following the depth's wobble
  tr.pos = tr.pos.map((v, i) => v + a * (o.pos[i] - v)); tr.size = tr.size.map((v, i) => v + 0.3 * (o.size[i] - v));
  tr.hist.push([tS, tr.pos.slice()]); while (tr.hist.length && tS - tr.hist[0][0] > 1.0) tr.hist.shift();
  if (tr.hist.length >= 2 && tS - tr.hist[0][0] > 0.2) tr.vel = mul(sub(tr.pos, tr.hist[0][1]), 1 / (tS - tr.hist[0][0]));
  if (tS - tr.stillSince >= S.opt.staticS && tr.seenN >= 3) {
    tr.static = true; tr.frozen = tr.pos.slice(); tr.vel = [0, 0, 0]; tr.frozenAt = tS; tr.fbox = steady ? tr.ib.slice() : null; tr.moveVotes = 0;
  }
}
function ageObjects() {
  const tS = now() / 1000;
  S.objs = S.objs.filter(tr => tS - tr.lastSeen < (tr.static ? FORGET_STATIC_S : tr.lastSeen - tr.stillSince >= 0.5 ? LOST_STILL_S : LOST_MOVING_S));
}

/* ---------- object memory (memory.md sections 4 and 6; the tracker is objmem.js) ----------
   With S.opt.memOn each thing keeps one track whatever its label, while it is hidden behind something or out of view;
   it is marked gone only when the webcam should have seen it (in the frame, a clear line of sight by the depth) and did
   not. S.objs is then the memory's confirmed live things (hidden ones included). updateObj (still / moving / static)
   runs on each high-score sighting as before. Memory never feeds the arm's stops: armHost() reads none of it. */
const SEEN_TEXT = { visible: 'in view', occluded: 'behind something', out_of_view: 'out of view', missing: 'not seen where it was', held: 'in the gripper' };
const agoText = s => (s < 60 ? `${Math.max(0, Math.round(s))} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
function omMem() {
  if (!S.mem) {
    S.mem = new ThingMemory({ clock: () => now() / 1000, nextId: () => S.nextObj++, events: omLog() });
    S.mem.setForget(S.opt.memForgetS); if (S.memKind) S.mem.setKind(S.memKind);
    S.objs = S.mem.live;
  }
  return S.mem;
}
function omClear(why) {
  S.objs = [];
  const hadP = S.pmem && S.pmem.list.length;
  if (S.pmem) { S.pmem.clear(null); S.ptracks = S.pmem.list; }   // people memory too (its 'cleared' is the things' one)
  S.pplLow = []; S.pplExtra = [];
  const m = S.mem; if (!m) { if (hadP) omLog().add(now() / 1000, null, '', 'cleared', { why }); return; }
  // a new source comes through stop and then resetCalibration: one 'cleared' event, not two
  if (!(!m.live.length && !m.tent.length && !m.gone.length && m.lastCleared && now() / 1000 - m.lastCleared.t < 2)) m.clear(why);
  if (S.opt.memOn) S.objs = m.live;
}
/* One memory step: webcam (each fresh detector frame) or wrist (every pass with a live pose and the 8x8's rays, also
   with no detections: those are the passes where misses count). omSync first, so the stored places and this step's
   observations are in the same frame. Both carry the arm's gripper, whether its jaws hold something, its base and the
   typed-base epoch (held things follow the gripper; wrist-anchored places are kept relative to the base). */
function omStep(cam, hi, lo, camPos, wv) {
  try { omStep1(cam, hi, lo, camPos, wv); } catch (e) { memFail('things', e); }   // never stops the frame (memFail)
}
function omStep1(cam, hi, lo, camPos, wv) {
  const t0 = now(), t = t0 / 1000, m = omMem();
  if (S.test.memThrow === 'things') throw new Error('test: object memory error (S.test.memThrow)');
  const held = omSync(t);
  // the memory's pose held back (settle gate): this step's webcam places into it, so a seen thing is not moved twice
  if (held && cam === 'webcam') { hi = obsToMemPose(m.cref, held, hi); lo = obsToMemPose(m.cref, held, lo); S.memHeldN = (S.memHeldN || 0) + 1; }
  const a = armCtx();
  let ctx;
  if (cam === 'webcam') { const vw = viewPrep(); ctx = { t, steady: camSteady(), camE: S.viewEpoch.cam, view: tr => viewWebcam(tr, vw), hit: omHit, ring: omRing, toCam, pic: camPic(), ...a }; }
  else ctx = { t, steady: false, camE: S.viewEpoch.cam, hit: omHit, camPos, view: wv ? tr => viewWrist(tr, wv) : null, ...a };
  m.step(cam, hi, lo, ctx);
  S.objs = m.live;
  if (cam === 'webcam') S.memMs += now() - t0; else S.memWristMs = now() - t0;
}
/* The arm as memory needs it (read only): the gripper's world position, whether the jaws hold something, the base
   ([x, y, yaw deg, surface height]) and the typed-base epoch. {} without an arm drawn (holding then says nothing). */
function armCtx() {
  const a = S.arm; if (!a || !a.graph) return {};
  const g = a.graph([]); if (!g) return {};
  return { gripper: g.gripper_position, holding: !!g.holding, base: a.baseWorld ? a.baseWorld() : null, baseE: S.baseEpoch.n };
}
function omHit(tr, o, high, t) {   // a low-score sighting never moves or unfreezes a thing; nor does one with a borrowed place
  if (!high) return;
  if (o.borrowed) { tr.box = o.box; tr.lastSeen = t; tr.seenN++; tr.score = o.score; return; }
  if (o.drawn && o.box) { tr.drawnT = t; tr.drawnBox = o.box; }
  updateObj(tr, o, t);
}
const omRing = o => (o.box && !o.borrowed && depthFresh() ? ringDepths(o.box) : null);
/* Calibration changes (6.3): a new pose keeps every webcam-anchored place where the camera saw it; a new focal length or
   scale class lifts it again from its next sighting (objmem syncCalib). The why names a tag lock or a focal estimate.
   The pose goes to the memory once it has settled: it stayed within OM_SETTLE_M (at any place in objmem's SYNC_BOX)
   for OM_SETTLE_S, and it is more than OM_SETTLE_M from the memory's own. The camera height from people's feet (no
   depth) can swing by metres from one frame to the next, and Depth Pro 2's plane height by a few cm: followed at every
   step, a static thing would jump with it (round 14 freezes it in place). A focal or scale change (a tag lock) goes at
   once, with the pose of the moment, so a place lifted again is never moved a second time. */
const OM_SETTLE_M = 0.05, OM_SETTLE_S = 1.0;
let omCal = null;                    // the pose the calibration has stayed near, and since when
function omSync(t) {
  const snap = calibSnap(); if (!snap) return;
  const e = S.viewEpoch.why, why = e === 'tag locked' ? 'the tag locked' : e === 'focal length estimated' ? 'the focal length was estimated' : '';
  const m = S.mem, c = m.cref, P = m.P;
  if (!omCal || poseShift(omCal, snap, P.SYNC_BOX) > OM_SETTLE_M) omCal = { Rw: snap.Rw, o: snap.o, t };
  let use = snap;
  if (c && c.Rw) {
    const fCh = c.f > 0 && snap.f > 0 && Math.abs(snap.f / c.f - 1) > P.RELIFT_F, sCh = (c.scale || '') !== (snap.scale || '');
    const settled = t - omCal.t >= OM_SETTLE_S && poseShift(c, snap, P.SYNC_BOX) > OM_SETTLE_M;
    if (!fCh && !sCh && !settled) use = { ...snap, v: c.v, Rw: c.Rw, o: c.o };   // the memory keeps its pose for now
  }
  m.syncCalib(use, why, t);
  const held = use !== snap && m.cref && poseShift(m.cref, snap, P.SYNC_BOX) > P.SYNC_MIN_M ? snap : null;
  // the arm's base (S-3): typed (baseSet) -> its wrist-anchored things are out of view until seen again; moved by itself
  // (the desk follows the camera height without a tag) -> they move with it
  const b = S.arm && S.arm.baseWorld ? S.arm.baseWorld() : null;
  if (b) m.syncBase(b, S.baseEpoch.n, t);
  return held;   // the calibration the step's observations are lifted in, while the memory keeps another pose; else null
}
const depthFresh = () => !!(S.disp && S.fit && !S.fit.stale && S.frameN - S.dispFrame <= 3);
/* The depths round a box: its corners and edge middles, grown by 35% (clamped to the frame); NaN where invalid. */
function ringDepths(b) {
  const W = S.K.W, H = S.K.H, cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, hw = 0.675 * (b[2] - b[0]), hh = 0.675 * (b[3] - b[1]);
  const x0 = Math.max(0, cx - hw), x1 = Math.min(W - 1, cx + hw), y0 = Math.max(0, cy - hh), y1 = Math.min(H - 1, cy + hh);
  const P = [x0, y0, cx, y0, x1, y0, x1, cy, x1, y1, cx, y1, x0, y1, x0, cy], r = new Float32Array(8);
  for (let k = 0; k < 8; k++) { const z = zFromDisp(dispAt(P[2 * k], P[2 * k + 1], W, H, 1)); r[k] = isFinite(z) ? z : NaN; }
  return r;
}
/* The depth's drift round a thing since its reference (as occlusionVerdict works it out): the upper quartile of the ring
   ratios, 1 when it cannot tell or it is outside 0.8-1.25. */
function driftOf(ring0, ringNow) {
  const q = []; for (let k = 0; k < 8; k++) { const a = ringNow[k], b = ring0[k]; if (a > 0 && b > 0) q.push(a / b); }
  const s = q.length >= 4 ? quantile(q, 0.75) : NaN;
  return s >= 0.8 && s <= 1.25 ? s : 1;
}
/* What every view check of one step shares: the frame, the letterbox bars and the UI disk in pixels, the people boxes
   (the pose's people, and its low-score ones once people memory adds them), the arm's capsules. */
function viewPrep() {
  const K = S.K, W = K.W, H = K.H;
  let bars = null;
  if (S.bars && S.dW && (S.bars[0] || S.bars[1] || S.bars[2] || S.bars[3])) {
    const step = S.opt.cloudStep === 1 ? 1 : CLOUD_STEP, gw = Math.floor(S.dW / step), gh = Math.floor(S.dH / step);
    bars = [S.bars[0] * W / gw, S.bars[1] * H / gh, W - S.bars[2] * W / gw, H - S.bars[3] * H / gh];
  }
  const um = S.uiMask ? [S.uiMask[0] * W, S.uiMask[1] * H, S.uiMask[2] * W] : null;
  const ppl = S.people.map(p => ({ box: p.box, z: p.z })).concat((S.pplLow || []).map(p => ({ box: p.box, z: p.z })));
  return { W, H, fresh: depthFresh(), bars, um, ppl, caps: armCapsulesCam(0.02) };
}
function inCapsule(u, v, c) {
  const dx = c.b[0] - c.a[0], dy = c.b[1] - c.a[1], L2 = dx * dx + dy * dy;
  const k = L2 > 0 ? Math.max(0, Math.min(1, ((u - c.a[0]) * dx + (v - c.a[1]) * dy) / L2)) : 0;
  return Math.hypot(u - c.a[0] - k * dx, v - c.a[1] - k * dy) <= c.ra + k * (c.rb - c.ra);
}
/* Should the webcam have seen this thing now (6.1)? From its last webcam box and its depth reference, so a steady
   webcam is immune to the depth's wobble and to the no-tag frame moving. 'unknown' and 'out_of_view' take no decay,
   'occluded' neither; 'in_view' (clear line of sight) and 'in_view_nodepth' (the depth cannot tell) do. */
function viewWebcam(tr, vw) {
  if (!S.calib || !S.calib.Rw || !camSteady() || tr.wEpoch !== S.viewEpoch.cam || !tr.wbox || tr.hitsBy.webcam < 2) return 'unknown';
  const b = tr.wbox, W = vw.W, H = vw.H, cu = (b[0] + b[2]) / 2, cv = (b[1] + b[3]) / 2;
  if (cu < 0.02 * W || cu > 0.98 * W || cv < 0.02 * H || cv > 0.98 * H) return 'out_of_view';
  const area = (b[2] - b[0]) * (b[3] - b[1]), inside = Math.max(0, Math.min(W, b[2]) - Math.max(0, b[0])) * Math.max(0, Math.min(H, b[3]) - Math.max(0, b[1]));
  if (!(area > 0) || inside < 0.5 * area) return 'out_of_view';
  if (vw.bars && (cu < vw.bars[0] || cv < vw.bars[1] || cu > vw.bars[2] || cv > vw.bars[3])) return 'out_of_view';
  if (vw.um && (cu - vw.um[0]) ** 2 + (cv - vw.um[1]) ** 2 < vw.um[2] ** 2) return 'out_of_view';
  const vr = tr.vref, deep = vw.fresh && !!vr, rn = deep ? ringDepths(b) : null, zRef = vr ? (deep ? driftOf(vr.ring, rn) : 1) * vr.z : NaN;
  for (const p of vw.ppl) {          // a person in front of it (their box grown by 4%)
    const pb = p.box, gx = 0.02 * (pb[2] - pb[0]), gy = 0.02 * (pb[3] - pb[1]);
    if (cu > pb[0] - gx && cu < pb[2] + gx && cv > pb[1] - gy && cv < pb[3] + gy && (!(zRef > 0) || p.z < zRef - 0.1)) return 'occluded';
  }
  if (vw.caps) for (const c of vw.caps) if (inCapsule(cu, cv, c) && (!(zRef > 0) || Math.min(c.za, c.zb) < zRef - 0.05)) return 'occluded';   // the arm
  if (!deep) return 'in_view_nodepth';
  const w = b[2] - b[0], h = b[3] - b[1], zi = [];
  for (const [u, v] of [[cu, cv], [cu - 0.25 * w, cv], [cu + 0.25 * w, cv], [cu, cv - 0.25 * h], [cu, cv + 0.25 * h]]) zi.push(zFromDisp(dispAt(u, v, W, H, 1)));
  return occlusionVerdict(zi, vr.ring, rn, vr.z);
}
/* Should the webcam see this remembered person now (6.1, people)? From the predicted box and the Kalman depth (camera
   frame): no ring, as a coast lasts at most 3 s. Occluded by other people (never their own box), the arm, or the depth
   (2 of 5 samples nearer by max(0.15 m, 10%)). */
/* Where a remembered person's box is now: the last box, centred on the Kalman filter's predicted pelvis (projected), else
   carried on by its image velocity (objmem's pbox). The box's own velocity stops as someone walks behind something (the
   visible part shrinks against the occluder's edge), so the 3D prediction places them behind it (P5, 7 Dec). */
function personBox(e) {
  const b = e.pbox, K = S.K, p = e.pred; if (!b) return null;
  if (!K || !p || !(p[2] > 0.3)) return b;
  const u = K.cx + K.f * p[0] / p[2], c = (b[0] + b[2]) / 2;
  return isFinite(u) ? [b[0] + u - c, b[1], b[2] + u - c, b[3]] : b;
}
function viewPerson(e, vw) {
  if (!S.calib || !S.calib.Rw || !camSteady() || e.camE !== S.viewEpoch.cam || !e.pbox) return 'unknown';
  const b = personBox(e), W = vw.W, H = vw.H, cu = (b[0] + b[2]) / 2, cv = (b[1] + b[3]) / 2, z = e.pred ? e.pred[2] : NaN;
  if (cu < 0.02 * W || cu > 0.98 * W || cv < 0.02 * H || cv > 0.98 * H) return 'out_of_view';
  const area = (b[2] - b[0]) * (b[3] - b[1]), inside = Math.max(0, Math.min(W, b[2]) - Math.max(0, b[0])) * Math.max(0, Math.min(H, b[3]) - Math.max(0, b[1]));
  if (!(area > 0) || inside < 0.5 * area) return 'out_of_view';
  if (vw.bars && (cu < vw.bars[0] || cv < vw.bars[1] || cu > vw.bars[2] || cv > vw.bars[3])) return 'out_of_view';
  if (vw.um && (cu - vw.um[0]) ** 2 + (cv - vw.um[1]) ** 2 < vw.um[2] ** 2) return 'out_of_view';
  for (const p of vw.pp || []) {     // another person in front (their box grown by 4%)
    if (p.track != null && e.liveIds.includes(p.track)) continue;
    const pb = p.box, gx = 0.02 * (pb[2] - pb[0]), gy = 0.02 * (pb[3] - pb[1]);
    if (cu > pb[0] - gx && cu < pb[2] + gx && cv > pb[1] - gy && cv < pb[3] + gy && (!(z > 0) || p.z < z - 0.1)) return 'occluded';
  }
  if (vw.caps) for (const c of vw.caps) if (inCapsule(cu, cv, c) && (!(z > 0) || Math.min(c.za, c.zb) < z - 0.05)) return 'occluded';   // the arm
  if (!vw.fresh || !(z > 0)) return 'in_view_nodepth';
  const w = b[2] - b[0], h = b[3] - b[1], m = Math.max(0.15, 0.10 * z);
  let valid = 0, near = 0;
  for (const [u, v] of [[cu, cv], [cu - 0.25 * w, cv], [cu + 0.25 * w, cv], [cu, cv - 0.25 * h], [cu, cv + 0.25 * h]]) {
    const zi = zFromDisp(dispAt(u, v, W, H, 1)); if (!isFinite(zi)) continue;
    valid++; if (zi < z - m) near++;
  }
  // 2 of 5 nearer is enough for a person (not for a thing): a person half behind something is not found by the pose
  // model, and their predicted box straddles the occluder's edge (P5, 7 Dec: walkers lost at a pillar's edges at 1.0 s).
  // It only keeps a grey figure up to 3 s instead of 1 s; no stop reads it.
  return valid < 3 ? 'in_view_nodepth' : near >= 2 ? 'occluded' : 'in_view';
}
/* The graph's memory section (8): with memory off, { on: false }. */
const CONF_IS = 'a rough existence score from 0 to 1 (how sure the page is the thing is still there), not a probability';
function memGraph(tS) {
  if (!S.opt.memOn) return { on: false };
  const m = S.mem, sm = m ? m.summary(tS) : { counts: { visible: 0, occluded: 0, out_of_view: 0, missing: 0, held: 0, gone_10min: 0 }, gone_recent: [], full: false, last_cleared: null };
  return { on: true, people: !!S.opt.memPeople, forget_hidden_after_s: m ? m.forgetS : S.opt.memForgetS, conf_is: CONF_IS,
           counts: { ...sm.counts, people_coasting: S.opt.memPeople && S.pmem ? S.pmem.stats().coasting : 0 }, gone_recent: sm.gone_recent, full: sm.full, last_cleared: sm.last_cleared };
}
/* People memory's entries with their place in the world frame (they are kept in the camera frame and converted on
   read, so a calibration change needs no reframe). [] with memPeople off. */
function pmEntries(t) {
  if (!S.opt.memPeople || !S.pmem) return [];
  const ok = S.calib && S.calib.Rw;
  return S.pmem.entries(t).map(e => { const { position_cam, ...o } = e; return { ...o, position: ok && position_cam ? r3(toWorld(position_cam)) : null }; });
}
/* A remembered person's joints now, world frame: the last seen joints (camera frame) shifted by the Kalman filter's
   displacement since then (the ghost mannequin and the graph). Null without joints or a calibration. */
function ghostJoints(e, t) {
  if (!e.jC || !S.calib || !S.calib.Rw) return null;
  const J = e.jC, h = [11, 12].every(j => isFinite(J[3 * j + 2])) ? [0, 1, 2].map(a => (J[33 + a] + J[36 + a]) / 2) : null;
  const p = e.kf && e.kf.ready ? e.kf.pos(t) : null, d = h && p ? sub(p, h) : [0, 0, 0];
  const out = [];
  for (let j = 0; j < 17; j++) out.push(isFinite(J[3 * j + 2]) ? toWorld([J[3 * j] + d[0], J[3 * j + 1] + d[1], J[3 * j + 2] + d[2]]) : null);
  return out;
}
const memBase = () => (S.arm && S.arm.baseWorld ? S.arm.baseWorld() : null);
const evOut = (e, t) => ({ ...e, at_et: etTime(e.wall), text: eventText(e, t) });
/* Queries (4.6), for the page, the Ask card and the tests. */
export function memOn() { return !!S.opt.memOn; }
export function memory() {
  const m = S.mem, t = now() / 1000, b = memBase(), ppl = pmEntries(t), events = S.memLog ? S.memLog.last(50).map(e => evOut(e, t)) : [];
  const pplFull = !!(S.opt.memPeople && S.pmem && S.pmem.full);
  if (!S.opt.memOn || !m) return { on: !!S.opt.memOn, people: !!S.opt.memPeople, things: [], gone: [], ppl, events, counts: m ? m.stats() : null, full: false, pplFull, lastCleared: m ? m.lastCleared : null, err: S.memErr || null };
  return { on: true, people: !!S.opt.memPeople, things: m.live.map(tr => m.entry(tr, t, b)), gone: m.gone.map(tr => m.entry(tr, t, b)), ppl,
           events, counts: m.stats(), full: m.full, pplFull, lastCleared: m.lastCleared && { ...m.lastCleared, at_et: etTime(m.lastCleared.wall) }, err: S.memErr || null };
}
export function memEvents(sinceT = 0) { const t = now() / 1000; return S.memLog ? S.memLog.since(sinceT).map(e => evOut(e, t)) : []; }
export function memEntity(id) { return S.mem ? S.mem.entity(id, now() / 1000, memBase()) : null; }
export function memRecall(word) { return S.mem ? S.mem.recall(word, now() / 1000, memBase()) : []; }
export function memWhereWas(id, agoS) { return S.mem ? S.mem.whereWas(id, agoS, now() / 1000) : null; }
export function memView(id) {     // tests only: the last verdicts per camera, the last webcam box and its epoch, L, seen
  const m = S.mem, tr = m && m.find(id);
  return tr ? { ...m.view(id), wbox: tr.wbox ? tr.wbox.slice() : null, wEpoch: tr.wEpoch, camE: S.viewEpoch.cam, L: tr.L, seen: tr.seen, static: !!tr.static, name: tr.name, placeLost: m.placeLost(tr), shift: tr.wPic && tr.wPic.seg === S.camShift.seg ? [S.camShift.x - tr.wPic.x, S.camShift.y - tr.wPic.y] : null } : null;
}
export function memPeopleDebug() {   // tests only: people memory's entries (camera frame, image boxes) and why new live tracks were not re-linked
  const t = now() / 1000;
  return S.pmem ? { refused: S.pmem.refused.slice(), entries: S.pmem.list.map(e => ({ pid: e.pid, live: e.live, liveIds: e.liveIds.slice(), seen: e.seen, why: e.why, edge: e.edge,
    ago: Math.round(100 * (t - e.lastSeen)) / 100, pbox: e.pbox && e.pbox.map(Math.round), pred: e.pred && e.pred.map(v => Math.round(1000 * v) / 1000) })) } : null;
}
export function memClear(why = 'Forget everything') {
  if (S.pmem) { S.pmem.clear(null); S.ptracks = S.pmem.list; }   // never S.tracks: the stop's input
  if (S.mem) { S.mem.clear(why); S.objs = S.opt.memOn ? S.mem.live : []; } else omLog().add(now() / 1000, null, '', 'cleared', { why });
}
/* Could a sighting labelled name be the remembered thing id? objmem's own label test (a label it has had, or the kind
   matcher); null when the memory does not know id. Ask's pick_up of a thing not in view uses it for the wrist camera. */
export function memLabelOk(id, name) { const m = S.mem, tr = m && S.opt.memOn ? m.find(String(id)) : null; return tr ? m._labelOk(tr, String(name), m.kind) : null; }
export function setMemKind(fn) { S.memKind = typeof fn === 'function' ? fn : null; if (S.mem) S.mem.setKind(S.memKind); }
/* What the Ask skills learned (design 7.6): 'found', 'verified' (a wrist lock: information only, never used to plan),
   'not_found' ({ strong }), 'picked', 'placed'. False for an unknown id (grip's fake scenes), with memory off, and for a
   not_found while the jaws hold something (objmem refuses it too: the look may have seen the held thing). */
export function memNote(id, ev, data = {}) {
  if (!S.opt.memOn || !S.mem || !id) return false;
  const a = armCtx(), r = S.mem.note(String(id), ev, data, { t: now() / 1000, holding: a.holding, gripper: a.gripper, base: a.base, baseE: a.baseE });
  if (r) S.objs = S.mem.live;
  return r;
}

/* ---------- stop zone (display only: it controls nothing) ----------
   Same form as stop-zone v2: an image rectangle (fractions of the frame) and a height band above the plane. A point
   is inside when it projects into the rectangle and its height is in the band. */
function toCam(w) { const c = S.calib; return add(c.o, add(add(mul(c.Rw[0], w[0]), mul(c.Rw[1], w[1])), mul(c.Rw[2], w[2]))); }
function inZone(w) {
  const b = S.opt.band, r = S.opt.zone;
  if (!(w[2] >= b[0] && w[2] <= b[1])) return false;
  const p = toCam(w); if (p[2] <= 0.05) return false;
  const K = S.K, u = (K.f * p[0] / p[2] + K.cx) / K.W, v = (K.f * p[1] / p[2] + K.cy) / K.H;
  return u >= r[0] && u <= r[2] && v >= r[1] && v <= r[3];
}
function hands(J) {           // a hand: 35% of the forearm beyond the wrist (COCO has wrists, not hands)
  return [[9, 7, 'left hand'], [10, 8, 'right hand']].filter(([w, e]) => J[w] && J[e]).map(([w, e, n]) => [add(J[w], mul(sub(J[w], J[e]), 0.35)), n]);
}
function zoneCheck() {
  if (!S.opt.zoneShow) { S.zone = { ...S.zone, alert: false, hits: [] }; return; }   // the uncalibrated v2-form zone is off by default
  const hits = [];
  if (S.calib && S.calib.Rw) for (const tr of S.tracks) {
    tr.j.forEach((w, i) => { if (w && inZone(w)) hits.push(`person ${tr.id} ${KP[i]}`); });
    for (const [w, n] of hands(tr.j)) if (inZone(w)) hits.push(`person ${tr.id} ${n}`);
  }
  if (hits.length && !S.zone.alert) S.zone.alerts = (S.zone.alerts || 0) + 1;
  S.zone = { ...S.zone, alert: hits.length > 0, hits };
}

/* ---------- scene graph ---------- */
const r3 = v => v.map(x => Math.round(x * 1000) / 1000);
function personInfo(tr) {
  const J = tr.j, pel = J[11] && J[12] ? mul(add(J[11], J[12]), 0.5) : null, h = tr.hist || [];
  const vel = h.length > 1 && h[h.length - 1][0] - h[0][0] > 0.15 ? mul(sub(h[h.length - 1][1], h[0][1]), 1 / (h[h.length - 1][0] - h[0][0])) : [0, 0, 0];
  return { pel, vel };
}
function buildGraph() {
  const c = S.calib; if (!c) return null;
  const tS = now() / 1000, plane = c.mode === 'tag' ? 'table (tag plane)' : 'floor or table (assumed plane)';
  const livePerson = tr => {
    const { pel, vel } = personInfo(tr), rel = [];
    if ([15, 16].some(i => tr.j[i] && tr.j[i][2] < 0.15)) rel.push({ type: 'on', target: plane });
    const hit = S.zone.hits.filter(h => h.startsWith(`person ${tr.id} `)).map(h => h.slice(`person ${tr.id} `.length));
    if (hit.length) rel.push({ type: 'inside', target: 'stop zone', parts: hit });
    const joints = {}; tr.j.forEach((w, i) => { if (w) joints[KP[i]] = r3(w); });
    return { id: `person ${tr.id}`, class: 'person', position: pel && r3(pel), velocity: r3(vel), speed: Math.round(norm(vel) * 1000) / 1000,
             state: norm(vel) > 0.15 ? 'moving' : 'still', source: 'pose, every frame', joints, relations: rel };
  };
  // people memory on: one entry per remembered person, named by their memory number (pid), with the live track's joints
  // while linked and the ghost's while hidden; off: exactly today's list. pidOf: live track id -> the name used
  const pidOf = new Map();
  let people;
  if (S.opt.memPeople && S.pmem) {
    people = [];
    const byId = new Map(S.tracks.map(tr => [tr.id, tr])), taken = new Set();
    for (const e of S.ptracks) {
      const tr = e.live != null ? byId.get(e.live) : null;
      if (tr) {
        taken.add(tr.id); pidOf.set(tr.id, e.pid);
        people.push(Object.assign(livePerson(tr), { id: `person ${e.pid}`, seen: e.seen, seen_s_ago: Math.round((tS - e.lastSeen) * 10) / 10, live_track: tr.id }));
        continue;
      }
      const J = ghostJoints(e, tS), joints = {}; if (J) J.forEach((w, i) => { if (w) joints[KP[i]] = r3(w); });
      const pc = e.kf && e.kf.ready ? e.kf.pos(tS) : e.pred, vc = e.kf && e.kf.ready ? e.kf.vel(tS) : [0, 0, 0], Rw = c.Rw;
      const vel = Rw ? [dot(Rw[0], vc), dot(Rw[1], vc), dot(Rw[2], vc)] : [0, 0, 0];
      people.push({ id: `person ${e.pid}`, class: 'person', position: Rw && pc ? r3(toWorld(pc)) : null, velocity: r3(vel), speed: Math.round(norm(vel) * 1000) / 1000,
        state: norm(vel) > 0.15 ? 'moving' : 'still', source: 'remembered', joints, relations: [], seen: e.seen, ...(e.why ? { why: e.why } : {}),
        seen_s_ago: Math.round((tS - e.lastSeen) * 10) / 10, live_track: null });
    }
    for (const tr of S.tracks) if (!taken.has(tr.id)) people.push(Object.assign(livePerson(tr), { seen: 'visible', seen_s_ago: Math.round((tS - tr.seen) * 10) / 10, live_track: tr.id }));
  } else people = S.tracks.map(livePerson);
  const objects = S.objs.map(tr => {
    // object memory: a place lost at a webcam move (no tag) is sent without a position or relations (review, 8 Dec)
    const lost = S.opt.memOn && !!S.mem && S.mem.placeLost(tr), pos = lost ? null : tr.static ? tr.frozen : tr.pos, rel = [];
    if (pos) {
      if (pos[2] - tr.size[2] / 2 < 0.08) rel.push({ type: 'on', target: plane });
      if (inZone(pos)) rel.push({ type: 'inside', target: 'stop zone' });
      let near = null;
      for (const p of S.tracks) for (const w of p.j) if (w) { const dd = norm(sub(w, pos)); if (dd < 0.6 && (!near || dd < near.distance)) near = { type: 'near', target: `person ${pidOf.get(p.id) ?? p.id}`, distance: Math.round(dd * 100) / 100 }; }
      if (near) rel.push(near);
    }
    const st = stateOf(tr);            // static (frozen into the map), still (not yet frozen) or moving (moved in the last 1.5 s)
    const g = { id: tr.eid || `${tr.name} ${tr.id}`, class: tr.name, position: pos ? r3(pos) : null, size: r3(tr.size), velocity: r3(st === 'moving' ? tr.vel : [0, 0, 0]),
             state: st, judged_in: tr.judged || null, seen_s_ago: Math.round((tS - tr.lastSeen) * 10) / 10,
             since_s: Math.round((tS - (tr.static ? tr.frozenAt : tr.firstSeen)) * 10) / 10, relations: rel };
    return S.opt.memOn && S.mem && tr.eid ? Object.assign(g, S.mem.fields(tr, tS)) : g;   // memory: seen, seen_by, conf, labels...
  });
  return {
    schema: 'fast-eyes-scene/1', time: new Date().toISOString(), frame: S.frameN,
    frame_of_reference: c.mode === 'tag' ? 'origin at the tag centre; x right and y up the tag, z up from the table; metres'
      : 'origin on the plane below the camera; z up; metres (the camera height is ASSUMED)',
    calibration: { mode: c.mode, focal_px: Math.round(c.f), focal_measured: !!c.fMeasured, camera_height_m: Math.round((c.mode === 'tag' ? c.camHeight : S.opt.camH) * 1000) / 1000,
                   camera_height_assumed: c.mode !== 'tag', depth_fit_median_error: S.fit && isFinite(S.fit.err) ? Math.round(S.fit.err * 1000) / 1000 : null },
    stop_zone: { display_only: true, source: 'stop-zone v2 default form (image rectangle + height band); not calibrated to the real guard',
                 shown: S.opt.zoneShow, rect: S.opt.zone, band_m: S.opt.band, alert: S.zone.alert, inside: S.zone.hits },
    people, objects,
    ...(S.arm ? { arm: S.arm.graph(KP) } : {}),
    memory: memGraph(tS),
    ...(S.opt.roomMap || S.opt.mapOn !== false ? { room_map: roomMapGraph() } : {}),
  };
}

/* ---------- download and the 10-second recorder ---------- */
function save(name, obj) {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 1)], { type: 'application/json' }));
  a.download = name; document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 2000);
}
const stamp = () => new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
export function sceneGraph() { return S.graph; }
/* "Memory (JSON)": what the page remembers now (things, gone things, people, the last 50 events), saved by the user's
   press only (memory.md S-11: memory never leaves the tab otherwise). False when there is nothing to save. */
export function downloadMemory() {
  const m = memory(); if (!m.things.length && !m.gone.length && !m.ppl.length && !m.events.length) return false;
  save(`fast-eyes-memory-${stamp()}.json`, { schema: 'fast-eyes-memory/1', saved_at_et: etTime(Date.now()), conf_is: CONF_IS, ...m, graph_memory: memGraph(now() / 1000) });
  return true;
}
export function downloadGraph() { if (!S.graph) return false; save(`fast-eyes-scene-${stamp()}.json`, S.graph); return true; }
export function record(secs, onStatus) {
  if (S.rec) return false;
  S.rec = { secs, until: now() + secs * 1000, frames: [], started: new Date().toISOString(), onStatus, last: 0 };
  onStatus(`Recording ${secs} s…`); return true;
}
function recordFrame() {
  const r = S.rec; if (S.graph) r.frames.push(S.graph);
  if (now() >= r.until) {
    S.rec = null;
    const fps = r.frames.length / r.secs;
    save(`fast-eyes-scene-${r.secs}s-${stamp()}.json`, { schema: 'fast-eyes-scene-recording/1', started: r.started, seconds: r.secs, frames_n: r.frames.length, frames: r.frames });
    r.onStatus(`Saved ${r.frames.length} scene graphs (${fps.toFixed(1)} per s).`);
  } else if (now() - r.last > 250) { r.last = now(); r.onStatus(`Recording… ${((r.until - now()) / 1000).toFixed(1)} s left, ${r.frames.length} frames`); }
}

/* ---------- 2D overlay on the video (skeletons, the tag) ---------- */
const LINKS = [[0, 1], [0, 2], [1, 3], [2, 4], ...BONES.map(b => [b[0], b[1]]), [5, 11], [6, 12]];
export function draw2d(ctx, k = 1) {
  if (!S.loaded) return;
  ctx.save(); ctx.lineWidth = 2 * k; ctx.lineCap = 'round';
  // people memory on: live people are labelled by their memory number; remembered people hidden now get a dashed box
  // where they are predicted (not when out of view), 'person 3 · behind something'
  const pid2d = new Map();
  if (S.opt.memPeople) for (const e of S.ptracks) {
    if (e.live != null) { pid2d.set(e.live, e.pid); continue; }
    if (!e.pbox || e.seen === 'out_of_view' || e.seen === 'visible') continue;
    const b = personBox(e), s = `person ${e.pid} · ${SEEN_TEXT[e.seen] || e.seen}`;
    ctx.setLineDash([6 * k, 5 * k]); ctx.strokeStyle = 'rgba(160,170,184,.9)'; ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); ctx.setLineDash([]);
    ctx.font = `600 ${12 * k}px ui-monospace, Menlo, monospace`; const w = ctx.measureText(s).width + 8 * k;
    ctx.fillStyle = 'rgba(60,66,76,.75)'; ctx.fillRect(b[0], b[1] - 18 * k, w, 18 * k); ctx.fillStyle = '#fff'; ctx.fillText(s, b[0] + 4 * k, b[1] - 5 * k);
  }
  for (const p of S.people) {
    const kp = p.kp; ctx.strokeStyle = 'rgba(230,232,235,.9)';
    ctx.beginPath();
    for (const [a, b] of LINKS) if (kp[3 * a + 2] > VIS_MIN && kp[3 * b + 2] > VIS_MIN) { ctx.moveTo(kp[3 * a], kp[3 * a + 1]); ctx.lineTo(kp[3 * b], kp[3 * b + 1]); }
    ctx.stroke(); ctx.fillStyle = '#fff';
    for (let j = 0; j < 17; j++) if (kp[3 * j + 2] > VIS_MIN) { ctx.beginPath(); ctx.arc(kp[3 * j], kp[3 * j + 1], 2.5 * k, 0, 7); ctx.fill(); }
    if (p.track != null && isFinite(p.z)) {
      ctx.font = `600 ${12 * k}px ui-monospace, Menlo, monospace`; ctx.fillStyle = 'rgba(0,0,0,.6)';
      const s = `person ${pid2d.get(p.track) ?? p.track} · ${p.z.toFixed(2)} m`, w = ctx.measureText(s).width + 8 * k;
      ctx.fillRect(p.box[0], p.box[1] - 18 * k, w, 18 * k); ctx.fillStyle = '#fff'; ctx.fillText(s, p.box[0] + 4 * k, p.box[1] - 5 * k);
    }
  }
  const c = S.calib && S.calib.mode === 'tag' ? S.calib.corners : (S.tag.last && now() - S.tag.lastAt < 500 ? S.tag.last : null);
  if (c) { ctx.strokeStyle = '#4ade80'; ctx.lineWidth = 2 * k; ctx.beginPath(); c.forEach((q, i) => i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1])); ctx.closePath(); ctx.stroke(); }
  if (S.arm) S.arm.draw2d(ctx, k, project);       // where the 3D view puts the arm, on the video
  if (S.tof && S.tof.where() === 'webcam') S.tof.draw2d(ctx, k, S.K);   // the 8x8 sensor's zones on this video when it sits by the webcam
  // tracked things: id and state at the top of their last box
  ctx.font = `600 ${11 * k}px ui-monospace, Menlo, monospace`;
  const placed = [];                 // labels pushed down until they do not overlap
  for (const tr of S.objs) {
    if (!tr.box || now() / 1000 - tr.lastSeen > 0.5) continue;
    const s = `${thingName(tr)} · ${stateOf(tr)}`, w = ctx.measureText(s).width + 8 * k, x = tr.box[0];
    let y = tr.box[3];
    for (let guard = 0; guard < 8 && placed.some(r => x < r[0] + r[2] && x + w > r[0] && y < r[1] + 16 * k && y + 16 * k > r[1]); guard++) y += 17 * k;
    placed.push([x, y, w]);
    ctx.fillStyle = tr.static ? 'rgba(51,78,104,.85)' : 'rgba(0,0,0,.6)'; ctx.fillRect(x, y, w, 16 * k);
    ctx.fillStyle = '#fff'; ctx.fillText(s, x + 4 * k, y + 12 * k);
  }
  // object memory (9.3): things hidden now (behind something, or not seen where they were), dashed at their last webcam
  // box when that box is from this view (the webcam has not moved since); out of view: not drawn. At most 12.
  if (S.opt.memOn && S.opt.memShow !== 'off') {
    let n = 0; const tS = now() / 1000;
    for (const tr of S.objs) {
      if ((tr.seen !== 'occluded' && tr.seen !== 'missing') || !tr.wbox || tr.wEpoch !== S.viewEpoch.cam) continue;
      if (++n > 12) break;
      const b = tr.wbox, s = `${thingName(tr)} · ${SEEN_TEXT[tr.seen]} ${agoText(tS - tr.lastSeen)}`, w = ctx.measureText(s).width + 8 * k;
      ctx.setLineDash([6 * k, 5 * k]); ctx.lineWidth = 2 * k; ctx.strokeStyle = tr.seen === 'occluded' ? 'rgba(245,158,11,.9)' : 'rgba(248,113,113,.9)';
      ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(0,0,0,.55)'; ctx.fillRect(b[0], b[3], w, 16 * k); ctx.fillStyle = '#fff'; ctx.fillText(s, b[0] + 4 * k, b[3] + 12 * k);
    }
  }
  // the stop zone's image rectangle (its height band is only visible in 3D)
  if (S.calib && S.opt.zoneShow) {
    const r = S.opt.zone, W = ctx.canvas.width, H = ctx.canvas.height, x = r[0] * W, y = r[1] * H, w = (r[2] - r[0]) * W, h = (r[3] - r[1]) * H;
    ctx.setLineDash([8 * k, 6 * k]); ctx.lineWidth = 2 * k; ctx.strokeStyle = S.zone.alert ? '#ef4444' : 'rgba(234,179,8,.95)'; ctx.strokeRect(x, y, w, h); ctx.setLineDash([]);
    if (S.zone.alert) { ctx.fillStyle = 'rgba(239,68,68,.16)'; ctx.fillRect(x, y, w, h); }
    const s = S.zone.alert ? `STOP ZONE: ${S.zone.hits[0]}${S.zone.hits.length > 1 ? ` +${S.zone.hits.length - 1}` : ''} (display only)` : 'stop zone (display only)';
    ctx.font = `600 ${12 * k}px ui-monospace, Menlo, monospace`; const tw = ctx.measureText(s).width + 8 * k;
    ctx.fillStyle = S.zone.alert ? 'rgba(185,28,28,.9)' : 'rgba(0,0,0,.55)'; ctx.fillRect(x, y, tw, 18 * k);
    ctx.fillStyle = '#fff'; ctx.fillText(s, x + 4 * k, y + 13 * k);
  }
  ctx.restore();
}

/* ---------- the 3D panel ---------- */
let renderer = null, scene = null, cam3 = null, controls = null, grid = null, tagMesh = null, frustum = null, dirty = true, userMovedView = false, raf = 0, running3 = false;
let zoneDirty = true, zoneLines = null, zoneFill = null;
const objMeshes = new Map();
const mannequins = new Map();
const W3 = w => new THREE.Vector3(w[0], w[2], -w[1]);      // world (X, Y, Z up) -> three.js (x, y up, z)
const GREY = new THREE.MeshStandardMaterial({ color: 0xa9aeb5, roughness: 0.75, metalness: 0.05 });
const JOINT = new THREE.MeshStandardMaterial({ color: 0xd4d7db, roughness: 0.6 });
// parts filled in (not seen): darker and a little see-through, so what was detected stands out
const GREY_INF = new THREE.MeshStandardMaterial({ color: 0x6f7680, roughness: 0.8, transparent: true, opacity: 0.55 });
// the head on its own material: with the scene points drawn, the face's own points show the head, and a grey ball round
// them read as a dark disc (a "shadow") on the wall behind, so it fades much further than the body
const HEAD = new THREE.MeshStandardMaterial({ color: 0xa9aeb5, roughness: 0.75, metalness: 0.05 });
const JOINT_INF = new THREE.MeshStandardMaterial({ color: 0x7c838d, roughness: 0.8, transparent: true, opacity: 0.55 });
// remembered people hidden now (people memory): grey ghosts where they are predicted, never writing depth
const GHOST = new THREE.MeshStandardMaterial({ color: 0x8a93a0, roughness: 0.85, transparent: true, opacity: 0.25, depthWrite: false });
const GHOST_JOINT = new THREE.MeshStandardMaterial({ color: 0x8a93a0, roughness: 0.85, transparent: true, opacity: 0.25, depthWrite: false });
const ghosts = new Map();            // pid -> Mannequin (ghost)
let manA = 1;
function manAlpha(a) {               // the mannequins' opacity: see-through (and not hiding points behind them) below 1
  if (a === manA) return; manA = a;
  for (const m of [GHOST, GHOST_JOINT]) { m.opacity = 0.25 * a; m.needsUpdate = true; }
  for (const [m, base] of [[GREY, 1], [JOINT, 1], [GREY_INF, 0.55], [JOINT_INF, 0.55]]) { m.transparent = a < 1 || base < 1; m.opacity = base * a; m.depthWrite = a >= 1 && base >= 1; m.needsUpdate = true; }
  HEAD.transparent = a < 1; HEAD.opacity = a < 1 ? 0.25 * a : 1; HEAD.depthWrite = a >= 1; HEAD.needsUpdate = true;
}
/* A whole plausible body from what was seen: missing hips under the shoulders, missing legs seated (hips not seen,
   as at a desk) or standing, missing arms hanging (resting forward when seated). Lengths are adult proportions scaled
   by the measured shoulder width (0.37 m adult average), so a child's body comes out smaller. */
function completeBody(tr) {
  const J = tr.j.map(w => w && w.slice()), inf = new Set(), up = [0, 0, 1];
  if (!J[5] || !J[6]) {
    // only the head (or one shoulder) seen: shoulders guessed 0.25 m below the middle of the face, 0.37 m apart, square
    // to the line between the eyes (or the ears), else facing the camera
    const face = [0, 1, 2, 3, 4].map(i => J[i]).filter(Boolean);
    if (!face.length) return { J, inf };
    const H = mul(face.reduce(add), 1 / face.length), camW = toWorld([0, 0, 0]);
    const pair = J[1] && J[2] ? [1, 2] : J[3] && J[4] ? [3, 4] : null;
    let left = pair ? sub(J[pair[0]], J[pair[1]]) : null;                          // towards the person's left
    if (left) left = [left[0], left[1], 0];
    if (!left || norm(left) < 1e-3) { const f = unit([camW[0] - H[0], camW[1] - H[1], 0]); left = [-f[1], f[0], 0]; }   // up x (towards the camera)
    left = unit(left);
    const mid = sub(H, mul(up, 0.25));
    if (J[5] && !J[6]) J[6] = sub(J[5], mul(left, 0.37)); else if (J[6] && !J[5]) J[5] = add(J[6], mul(left, 0.37));
    else { J[5] = add(mid, mul(left, 0.185)); J[6] = sub(mid, mul(left, 0.185)); }
    for (const i of [5, 6]) if (!tr.j[i]) inf.add(i);
  }
  const midS = mul(add(J[5], J[6]), 0.5), sw = norm(sub(J[5], J[6])), s = Math.min(1.25, Math.max(0.55, sw / 0.37));
  const camW = toWorld([0, 0, 0]), fwd = unit([camW[0] - midS[0], camW[1] - midS[1], 0]);   // towards the camera, level
  const hipsSeen = !!(J[11] && J[12]);
  if (!hipsSeen) {
    const hm = sub(midS, mul(up, 0.5 * s));
    J[11] = add(hm, mul(unit(sub(J[5], midS)), 0.095 * s)); J[12] = add(hm, mul(unit(sub(J[6], midS)), 0.095 * s)); inf.add(11); inf.add(12);
  }
  const seated = !hipsSeen || !!tr.sitting;
  for (const [h, k, a] of [[11, 13, 15], [12, 14, 16]]) {
    if (!J[k]) { J[k] = seated ? add(add(J[h], mul(fwd, 0.42 * s)), [0, 0, -0.03]) : sub(J[h], mul(up, 0.45 * s)); inf.add(k); }
    if (!J[a]) { J[a] = sub(J[k], mul(up, 0.42 * s)); inf.add(a); }
  }
  for (const [sh, e, w] of [[5, 7, 9], [6, 8, 10]]) {
    if (!J[e]) { J[e] = sub(J[sh], mul(up, 0.29 * s)); inf.add(e); }
    if (!J[w]) { J[w] = seated ? add(J[e], mul(fwd, 0.25 * s)) : sub(J[e], mul(up, 0.26 * s)); inf.add(w); }
  }
  return { J, inf };
}
const SPH = new THREE.SphereGeometry(1, 14, 10), CYL = new THREE.CylinderGeometry(1, 1, 1, 12, 1);

function setupScene() {
  if (renderer) return;
  renderer = new THREE.WebGLRenderer({ canvas: el.canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  scene = new THREE.Scene(); scene.background = new THREE.Color(0x0e1013);
  scene.fog = new THREE.Fog(0x0e1013, 6, 14);          // moved out to the scene's extent as it fills in (updateFog)
  cam3 = new THREE.PerspectiveCamera(50, 16 / 9, 0.05, 200);
  scene.add(new THREE.HemisphereLight(0xdfe6ee, 0x1a1c20, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(2, 5, 3); scene.add(sun);
  grid = new THREE.GridHelper(20, 80, 0x5b6470, 0x2a2f36); scene.add(grid);   // 25 cm squares, 20 m across (the fog hides its edge)
  tagMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: 0x4ade80, transparent: true, opacity: 0.35, side: THREE.DoubleSide }));
  tagMesh.rotation.x = -Math.PI / 2; tagMesh.position.y = 0.002; tagMesh.visible = false; scene.add(tagMesh);
  frustum = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x8aa4c8 })); scene.add(frustum);
  zoneLines = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xeab308 })); scene.add(zoneLines);
  zoneFill = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: 0xeab308, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false })); scene.add(zoneFill);
  controls = new OrbitControls(cam3, el.canvas); controls.enableDamping = true; controls.dampingFactor = 0.12;
  controls.addEventListener('start', () => { userMovedView = true; });
  const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
  el.canvas.addEventListener('pointermove', e => {          // labels on hover: the thing under the pointer
    const r = el.canvas.getBoundingClientRect(); ptr.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(ptr, cam3);
    const hit = ray.intersectObjects([...objMeshes.values()].map(m => m.box).filter(b => b.visible), false)[0];
    const id = hit ? hit.object.userData.id : null; if (id !== S.hoverObj) { S.hoverObj = id; dirty = true; }
  });
  el.canvas.addEventListener('pointerleave', () => { S.hoverObj = null; });
  controls.addEventListener('change', () => { dirty = true; });
  new ResizeObserver(() => { const r = el.canvas.getBoundingClientRect(); if (r.width > 0) { renderer.setSize(r.width, r.height, false); cam3.aspect = r.width / r.height; cam3.updateProjectionMatrix(); dirty = true; } }).observe(el.canvas);
  cam3.position.set(0, 2.2, 4.5); controls.target.set(0, 0.8, 0);
  // the room map (roommap.md 7): its own group, placed every tick (mapPlace); hidden until the map is drawn
  roomGroup = new THREE.Group(); roomGroup.matrixAutoUpdate = false; roomGroup.visible = false; scene.add(roomGroup);
  roomPts = mapPointsObj(ROOM_PTS, ROOM_VOX); roomGroup.add(roomPts);
  // the desk map (roommap.md 4.5, 6.4): the wrist 8×8's map in the arm's base frame, and its live points (amber, as
  // the old wrist voxel map's were); S.map is the one-round shim over them for the old call sites
  deskGroup = new THREE.Group(); deskGroup.matrixAutoUpdate = false; deskGroup.visible = false; scene.add(deskGroup);
  deskPts = mapPointsObj(DESK_PTS, DESK_VOX); deskGroup.add(deskPts);
  wristLive = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 0.022, color: 0xf59e0b, sizeAttenuation: true }));
  wristLive.frustumCulled = false; scene.add(wristLive);
  deskShim.live = wristLive; S.map = deskShim;
  running3 = true; raf = requestAnimationFrame(loop3);
}
/* Stage 3: the arm module (arm.js) draws into this scene and reads the calibration and the people. */
export function armHost() {
  return { scene, renderer, W3, calib: () => S.calib, tracks: () => S.tracks, markDirty: () => { dirty = true; },
    // what scripted motion stops on: a hand near the gripper, the nearest thing the 8x8 sensor sees (not the gripper
    // itself), a person inside the arm's reach, the tab hidden
    // Each stop also says whether it is working (live): motion refuses to start without the 8x8 sensor, and holds when a
    // stop that was working at the start goes quiet.
    safety: () => {
      const g = S.tof && S.tof.where() === 'wrist' ? S.tof.guard() : { live: false, why: S.tof ? 'it is set to sit by the webcam, not on the wrist' : 'not connected' };
      return { hidden: document.hidden, focused: document.hasFocus(),
        tofNear: g.live ? g.near : null, tofLive: !!g.live, tofWhy: g.why || '', tofSeen: g.seen, tofMasked: g.masked,
        tofLearnId: g.learnId || 0, tofLearnAuto: !!g.learnAuto, tofWatched: g.live ? g.watched : null, tofEdge: g.edge || 0, tofSwept: g.swept || 0,
        tofGrip: g.learned || 0, tofBlind: !!(g.live && g.blind), tofSweepFail: g.sweepFail || '', tofParts: g.live ? g.parts : 0, tofGone: g.live ? g.gone : 0, tofRefl: g.live ? g.refl : null,
        // which zone set tofNear (so a hold names it), and where the stop looks: 'narrow' watches only tofStopN zones
        tofNearZone: g.live ? g.nearZone || null : null, tofRegion: g.region || null, tofStopN: g.live ? g.stopN : null,
        hand: handNearGripper(), handLive: now() - (S.wristWatchT ?? -1e9) < 1000,
        handDist: wristHandNow() ? wristHandNow().d : null, handBox: wristHandNow() ? wristHandNow().box : null,   // Follow hand's own hand stop (any range)
        personInReach: S.arm && S.arm.reachAlert() ? 'a joint inside the ring' : null,
        peopleLive: now() - (S.poseT ?? -1e9) < 1000 && !!(S.calib && S.calib.Rw) && !!(S.arm && S.arm.reachLive && S.arm.reachLive()),   // the reach check can fire
        handTargetLive: now() - (S.handsMainT ?? -1e9) < 1500,
        // fix14, Explore's resume: how many people and hands the webcam sees now (null: that check is not running)
        peopleInView: now() - (S.poseT ?? -1e9) < 1000 ? S.tracks.length : null,
        handsInView: now() - (S.handsMainT ?? -1e9) < 1500 ? (S.handsN || 0) : null };
    },
    tofBaseline: () => (S.tof && S.tof.where() === 'wrist' && S.tof.setBaseline ? S.tof.setBaseline() : -1),   // -1: nothing learned (sensor off, not on the wrist, or not reporting)
    tofSweep: (on, how) => (S.tof && S.tof.sweep ? S.tof.sweep(on, how) : -1),   // while the gripper opens and closes: the jaws' path lowers the stop's floors (-2: undone)
    tofSweepLeg: i => (S.tof && S.tof.sweepLeg ? S.tof.sweepLeg(i) : 0),          // which pass, every tick (the sweep's heartbeat)
    tofSweepReuse: (id, learnId) => (S.tof && S.tof.reuseSweep ? S.tof.reuseSweep(id, learnId) : { ok: false, why: 'the 8x8 sensor is not on' }),   // at arming: the last sweep again, if the 8x8 learned the same jaws
    tofSweepKept: id => (S.tof && S.tof.sweepKept ? S.tof.sweepKept(id) : 'the 8x8 sensor is not on'),   // released: '' while that sweep is still kept for the next arming, else why not
    // Hand control: the webcam's first hand, x and y in -1..1 of the frame (as the camera gives it), open: how open (handOpen)
    handTarget: () => S.handTeleop && now() - S.handTeleop.t < 400 ? S.handTeleop : null,
    // Follow hand: the wrist camera's biggest hand ({ t, u, v, box, d, n }: setWristHands), null when none for 0.5 s
    wristHand: () => wristHandNow() };
}
function project(w) {               // world point -> pixel of the analysed frame (null behind the camera)
  if (!S.calib || !S.calib.Rw || !S.K) return null;
  const q = toCam(w); if (!(q[2] > 0.05)) return null;
  return [S.K.f * q[0] / q[2] + S.K.cx, S.K.f * q[1] / q[2] + S.K.cy];
}
/* S-4, one arm-capsule helper (shared with the room map): the drawn arm as 6 capsules in the webcam's picture, between
   the 7 chain points (base, shoulder ... jaws), [{ a: [u, v], b: [u, v], za, zb, ra, rb }] in pixels of S.K, each end's
   radius f (r + dilate) / z. Worked out once per frame (and per dilate). Null unless the arm is drawn with real angles
   (USB, the feed or set by hand): with simulated angles the drawn arm is not the real one. */
const ARM_LINK_R = [0.06, 0.05, 0.04, 0.04, 0.045, 0.04];   // m: base-shoulder ... jaws, between the 7 chain points
let armCapsAt = -1, armCapsD = NaN, armCaps = null;
function armCapsulesCam(dilate = 0) {
  if (armCapsAt === S.frameN && armCapsD === dilate) return armCaps;
  armCapsAt = S.frameN; armCapsD = dilate; armCaps = null;
  const P = S.arm && S.arm.wristPose ? S.arm.wristPose() : null;
  if (!P || !P.live || !S.calib || !S.calib.Rw || !S.K) return null;
  const g = S.arm.graph([]), J = g && g.joints_position; if (!J || J.length < 2) return null;
  const K = S.K, pc = J.map(toCam), out = [];
  for (let i = 0; i + 1 < pc.length && i < ARM_LINK_R.length; i++) {
    const a = pc[i], b = pc[i + 1]; if (!(a[2] > 0.05) || !(b[2] > 0.05)) continue;   // behind or at the camera: not in the picture
    const r = ARM_LINK_R[i] + dilate;
    out.push({ a: [K.f * a[0] / a[2] + K.cx, K.f * a[1] / a[2] + K.cy], b: [K.f * b[0] / b[2] + K.cx, K.f * b[1] / b[2] + K.cy], za: a[2], zb: b[2], ra: K.f * r / a[2], rb: K.f * r / b[2] });
  }
  return (armCaps = out);
}
/* Swing the 3D camera round the target about the vertical by deg more (for recordings and a smooth look round). The
   swing is an angle added on top of the automatic placement, so the view still follows the calibration as it settles
   (a YouTube video's camera found 6 m up and tilted 38° a few seconds in left the old swing looking at empty floor);
   once the viewer drags the view, the swing stops.
   In the camera's own view the swing orbits a focus point in the middle of the scene (swingFocus), not the fixed point
   2.5 m ahead the still view looks at: with people 4 m away that point sat in front of them, so the camera seemed to
   turn on the spot instead of travelling round them, and the parallax that shows depth was weak. The focus eases
   toward the scene's depth (about 2.5 s) so a swing that runs for a whole video (YouTube) settles on what it shows. */
let swingAcc = 0, swingFocus = null;
export function swing(deg) {
  if (userMovedView || !controls) return;
  swingAcc += deg; placeView(); dirty = true;
}
// How far ahead of the webcam the middle of the scene is: the median depth along its axis of the people's joints and
// the things within 8 m (static things where they were frozen), clamped to 1-6 m; 2.5 m with nothing in view.
function sceneDepth(camW, f) {
  const ds = [];
  for (const t of S.tracks) for (const w of t.j) if (w) ds.push(dot(sub(w, camW), f));
  for (const o of viewObjs()) { const p = o.static ? o.frozen : o.pos; if (p) ds.push(dot(sub(p, camW), f)); }
  const d = median(ds.filter(x => x > 0.3 && x < 8));
  return isFinite(d) ? Math.min(6, Math.max(1, d)) : 2.5;
}
function swingApply() {
  if (!swingAcc) return;
  const t = controls.target, p = cam3.position.clone().sub(t), a = swingAcc * Math.PI / 180;
  const x = p.x * Math.cos(a) - p.z * Math.sin(a), z = p.x * Math.sin(a) + p.z * Math.cos(a);
  cam3.position.set(t.x + x, t.y + p.y, t.z + z); controls.update();
}
export function viewArm(dist = 0.75) {   // the 3D camera close to the arm, from the real camera's side
  const ab = S.arm && S.arm.baseWorld(); if (!ab || !S.calib || !S.calib.Rw) return;
  const camW = toWorld([0, 0, 0]), d = unit([camW[0] - ab[0], camW[1] - ab[1], 0]), side = [-d[1], d[0], 0];
  const z0 = ab[3] || 0;              // the surface the arm stands on (the desk without a tag)
  const eye = add(add([ab[0], ab[1], z0 + 0.45 * dist / 0.75], mul(d, dist)), mul(side, 0.35 * dist / 0.75));
  userMovedView = true; cam3.position.copy(W3(eye)); controls.target.copy(W3([ab[0], ab[1], z0 + Math.min(0.75, 0.18 + 0.28 * (dist - 0.75))])); controls.update(); dirty = true;
}
export function setTof(m) { S.tof = m; dirty = true; if (!m && S.map) S.map.setLive([]); }
/* The wrist: the 8x8 sensor's reading becomes rays in the world (from the arm's pose), drawn live and, while the arm's
   angles are real (USB or a feed, not simulated), added to the map of the room. Colours come from the wrist camera. */
const TOF_OFFSET = [0.028, 0, 0];     // the sensor sits beside the camera's lens (camera frame, metres; from the photos)
let wristVideo = null, wcv = null, wctx = null, lastTofFrame = -1;
export function setWristVideo(v) { wristVideo = v; }
function camToWorld(P, q) { return [P.pos[0] + P.x[0] * q[0] + P.y[0] * q[1] + P.z[0] * q[2], P.pos[1] + P.x[1] * q[0] + P.y[1] * q[1] + P.z[1] * q[2], P.pos[2] + P.x[2] * q[0] + P.y[2] * q[1] + P.z[2] * q[2]]; }
function wristTick() {
  if (!S.map) return;
  S.map.setVisible(S.opt.mapOn !== false); S.map.live.visible = true;   // the map only with mapOn; the wrist 8x8's live points always (nowhere else in the 3D view)
  const P = S.tof && S.tof.where() === 'wrist' && S.arm && S.arm.wristPose();
  if (!P) { S.map.render(); return; }
  const fc = S.tof.frameCount(); if (fc === lastTofFrame) { S.map.render(); return; }
  lastTofFrame = fc;
  // the sensor's points (perpendicular distances), minus the ones that land on the gripper itself (the jaws are in view:
  // gripper_link box x ±45 mm, y ±40 mm, z -140..+15 mm)
  const raysAll = S.tof.zoneRays(), selfHit = q => { const g = S.arm.gripperLocal(q); return g && Math.abs(g[0]) < 0.045 && Math.abs(g[1]) < 0.04 && g[2] > -0.14 && g[2] < 0.015; };
  const rays = [], pts = [];
  for (const r of raysAll) { const q = camToWorld(P, [TOF_OFFSET[0] + r.p[0], TOF_OFFSET[1] + r.p[1], TOF_OFFSET[2] + r.p[2]]); if (selfHit(q)) continue; rays.push(r); pts.push(q); }
  S.wristRays = rays.length; S.selfHits = raysAll.length - rays.length;
  if (rays.length) S.tofNearFree = { d: Math.min(...rays.map(r => r.p[2])), t: now() };
  const origin = camToWorld(P, TOF_OFFSET);
  let cols = null;
  if (wristVideo && wristVideo.videoWidth) {        // colour each ray from the wrist camera where it lands in its image
    if (!wcv) { wcv = document.createElement('canvas'); wcv.width = 160; wcv.height = 90; wctx = wcv.getContext('2d', { willReadFrequently: true }); }
    wctx.drawImage(wristVideo, 0, 0, 160, 90); const px = wctx.getImageData(0, 0, 160, 90).data, f = 80 / Math.tan((S.opt.wristHfov || 90) * Math.PI / 360);
    cols = rays.map(r => { const q = [TOF_OFFSET[0] + r.p[0], r.p[1], r.p[2]], u = Math.round(80 + f * q[0] / q[2]), v = Math.round(45 + f * q[1] / q[2]);
      if (u < 0 || v < 0 || u >= 160 || v >= 90) return null; const i = 4 * (v * 160 + u); return [px[i] / 255, px[i + 1] / 255, px[i + 2] / 255]; });
  }
  S.map.setLive(pts);
  if (P.live && S.opt.mapOn !== false) { try { deskFeed(P, rays, cols); } catch (e) { mapFail(e); } }   // a map error stops the map only
  S.map.render(); dirty = true;
}
/* which: 'desk' (the default: the wrist 8×8 map, as before), 'room' (the room map starts again) or 'all'. The desk
   layer's own epochs: this (Clear desk map) and a base the user typed (index.html); nothing else clears it. */
export function clearMap(which = 'desk', why = 'cleared') {
  if (which !== 'room') deskClear(why);
  if (which === 'room' || which === 'all') mapRestart(why);
}
function deskClear(why) {
  const D = S.desk;
  D.epoch++; D.why = why; D.t0 = now(); D.fused = D.readings = D.skippedMoving = D.skippedGap = 0; D.stat = null; D.prev = null;
  if (D.ptsNext) { pointsBack('desk', D.ptsNext.pos, D.ptsNext.col); D.ptsNext = null; }
  deskPtsHide();
  if (MW && D.on) MW.w.postMessage({ t: 'clear', layer: 'desk', epoch: D.epoch, why });
}
/* One 8×8 reading into the desk layer (roommap.md 4.5): only while the wrist turns under 30°/s and moves under
   0.15 m/s (deskMotion; never the first reading after a gap of 0.3 s), without the gripper's zones (tof masks();
   the jaw-edge returns are already out by the gripper box in wristTick), as 3×3 sub-rays per zone in the arm's base
   frame (yaw in radians there). The field of view is the sensor's own (read off its zone rays). The worker fuses it;
   nothing here is read back by the arm. */
function deskFeed(P, rays, cols) {
  const D = S.desk, t = now();
  if (!D.on) {                       // the first reading with the desk map ticked: the worker (shared) and a fresh layer
    if (!mapWorker()) return;
    S.desk = { ...D0(), on: true, epoch: D.epoch + 1, t0: t, why: 'the desk map was switched on' };
    MW.w.postMessage({ t: 'clear', layer: 'desk', epoch: S.desk.epoch, why: S.desk.why });
    return deskFeed(P, rays, cols);
  }
  const b = S.arm.baseWorld(); if (!b) return;
  // the gate in the base frame: without a tag the base's surface follows the camera-height estimate from frame to frame
  // (metres at times), which moves the whole drawn arm in the world but not the real one (section 4.5)
  const y = b[2] * Math.PI / 180, c = Math.cos(y), sn = Math.sin(y), rot = v => [c * v[0] + sn * v[1], -sn * v[0] + c * v[1], v[2]];
  const Pb = { pos: toBase(P.pos, b), x: rot(P.x), y: rot(P.y), z: rot(P.z) };
  const mo = deskMotion(D.prev, Pb, t);
  D.prev = { P: Pb, tMs: t };
  D.readings++; D.last = mo;
  if (!mo.fuse) { if (mo.why === 'turning' || mo.why === 'moving') D.skippedMoving++; else D.skippedGap++; return; }
  if (!rays.length) return;
  const r0 = rays.find(r => r.ix !== 3.5 && r.p[2] > 0);
  if (r0) { const f = 8 * Math.atan(r0.p[0] / r0.p[2]) / (r0.ix - 3.5) * 180 / Math.PI; if (f > 10 && f < 120) D.fov = f; }
  const rd = deskRays(P, rays, { fovDeg: D.fov, base: b, limits: DESK_LIM, skip: S.tof.masks ? S.tof.masks() : null, offset: TOF_OFFSET });
  if (!rd.n) return;
  let rgb = null;
  if (cols) { rgb = new Uint8Array(256); rays.forEach((r, i) => { const c = cols[i]; if (c) { const q = 4 * r.zone; rgb[q] = Math.round(255 * c[0]); rgb[q + 1] = Math.round(255 * c[1]); rgb[q + 2] = Math.round(255 * c[2]); rgb[q + 3] = 255; } }); }
  if (!MW || !MW.ready) return;      // the worker still loading: this reading is not fused
  MW.w.postMessage({ t: 'rays', seq: ++D.seq, tMs: t, origin: rd.origin, ends: rd.ends, zone: rd.zone, rgb }, [rd.ends.buffer, rd.zone.buffer, ...(rgb ? [rgb.buffer] : [])]);
  D.fused++; deskShim.rays = D.fused;
}
const DESK_LIM = { box: [[-0.8, -0.8, -0.2], [0.8, 0.8, 0.9]], lMin: 0.05, lMax: 1.2 };   // tsdf.js DESK (not imported here: loaded with the worker only)
/* S.map for one round (roommap.md 6.4): the old wrist voxel map's calls on the desk layer. integrate() is gone: a call missed in a
   merge is counted and warned once instead of silently fusing nothing. */
const deskShim = {
  live: null,                        // wristLive (the 8×8's points now)
  rays: 0,                           // 8×8 readings fused (the old voxel map's rays)
  setLive(pts) {
    if (!wristLive) return;
    const a = new Float32Array(3 * pts.length);
    pts.forEach((p, i) => { const q = W3(p); a[3 * i] = q.x; a[3 * i + 1] = q.y; a[3 * i + 2] = q.z; });
    wristLive.geometry.setAttribute('position', new THREE.BufferAttribute(a, 3));
  },
  setVisible(on) { if (deskGroup) deskGroup.visible = on && deskGroup.visible; },   // mapPlace sets it each tick; the live points stay
  render() {},
  clear() { clearMap('desk'); },
  integrate() { S.desk.legacy++; if (S.desk.legacy === 1) console.warn('S.map.integrate is gone: wristTick uses deskFeed'); },
  stats() { const st = S.desk.stat; return { cells: st ? st.surface + st.free : 0, occupied: st ? st.surface : 0, rays: S.desk.fused, voxel: DESK_VOX }; },
};

/* ---------- hands with fingers (MediaPipe landmarks) ---------- */
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
let handLines = null;
const HAND_LINES_MAX = 12;           // hands drawn as lines at once (the webcam's and the wrist camera's)
/* How open a hand is (Hand control's open hand / fist): the four fingertips' mean distance from the wrist over the palm's
   length (wrist to the middle finger's knuckle). From the hand's metric 3D landmarks when it has them (a fist pointed at
   the camera reads the same), else from the image. About 1.8 open, under 1.1 as a fist; null without landmarks. */
function handOpen(h) {
  const p = h && h.world && h.world.length === 21 ? h.world : h && h.px;
  if (!p || p.length !== 21) return null;
  const d = (a, b) => Math.hypot(p[a][0] - p[b][0], p[a][1] - p[b][1], (p[a][2] || 0) - (p[b][2] || 0)), palm = d(0, 9);
  return palm > 1e-6 ? (d(8, 0) + d(12, 0) + d(16, 0) + d(20, 0)) / 4 / palm : null;
}
function camDirToWorld(v) { const R = S.calib.Rw; return [dot(R[0], v), dot(R[1], v), dot(R[2], v)]; }
/* The webcam's hands: each is attached to the wrist of the body it belongs to (the pose wrist nearest its own wrist in
   the image, within 12% of the frame width), its fingers laid out from MediaPipe's metric landmarks (camera axes)
   turned into the world frame. A hand with no body nearby is placed at the body-size distance of its own span. */
export function setHands(hands) {
  S.hands3d = []; S.handsMainT = now(); S.handsN = hands ? hands.length : 0;
  if (hands && hands.length && S.K) {             // the first hand steers Hand control (moving your hand right turns the arm to your right)
    const h = hands[0];                            // the frame as the camera gives it (the page may show it mirrored: never these numbers)
    S.handTeleop = { x: -Math.max(-1, Math.min(1, (h.px[9][0] / S.K.W - 0.5) * 2)), y: Math.max(-1, Math.min(1, (h.px[9][1] / S.K.H - 0.5) * 2)), open: handOpen(h), t: now() };
  }
  if (!hands || !S.calib || !S.calib.Rw || !S.K) return;
  if (dsOn()) { dsSetHands(hands); drawHands3d(); return; }   // on the depth skeleton's wrists, drawn with it (also in Body mesh)
  for (const h of hands) {
    if (!h.world || h.world.length !== 21) continue;
    let anchor = null, bestD = 0.12 * S.K.W;
    for (const p of S.people) if (p.track != null) for (const j of [9, 10]) {
      if (!(p.kp[3 * j + 2] > VIS_MIN)) continue;
      const d = Math.hypot(p.kp[3 * j] - h.px[0][0], p.kp[3 * j + 1] - h.px[0][1]);
      const tr = S.tracks.find(t => t.id === p.track);
      if (d < bestD && tr && tr.j[j]) { bestD = d; anchor = tr.j[j]; }
    }
    if (!anchor) {                                  // no body: the hand's span (wrist to middle knuckle, about 9.5 cm) gives its distance
      const span = Math.hypot(h.px[9][0] - h.px[0][0], h.px[9][1] - h.px[0][1]); if (span < 8) continue;
      const z = S.K.f * 0.095 / span; anchor = toWorld([z * (h.px[0][0] - S.K.cx) / S.K.f, z * (h.px[0][1] - S.K.cy) / S.K.f, z]);
    }
    const w0 = h.world[0];
    S.hands3d.push(h.world.map(p => add(anchor, camDirToWorld([p[0] - w0[0], p[1] - w0[1], p[2] - w0[2]]))));
  }
  drawHands3d();
}
/* Depth skeleton: each webcam hand kept as its shape (MediaPipe's metric landmarks, turned into the world frame) and the
   track and wrist it belongs to (the pose wrist nearest the hand's own wrist in the image, within 12% of the frame's
   width), so it follows that wrist on every frame (hands run every 3rd frame). A hand with no body nearby sits at the
   depth map's depth over its palm (else the distance its span gives). */
function dsSetHands(hands) {
  const out = [], K = S.K;
  for (const h of hands) {
    if (!h.world || h.world.length !== 21 || out.length >= DS_MAX_H) continue;
    let id = null, jj = 0, bestD = 0.12 * K.W;
    for (const p of S.people) if (p.track != null) for (const j of [9, 10]) {
      if (!(p.kp[3 * j + 2] > VIS_MIN)) continue;
      const d = Math.hypot(p.kp[3 * j] - h.px[0][0], p.kp[3 * j + 1] - h.px[0][1]), ds = dsTracks.get(p.track);
      if (d < bestD && ds && ds.w[j]) { bestD = d; id = p.track; jj = j; }
    }
    let at = null;
    if (id == null) {
      let z = S.disp && S.fit ? median([0, 5, 9, 13, 17].map(i => zFromDisp(dispAt(h.px[i][0], h.px[i][1], K.W, K.H, 1))).filter(v => v > 0.1)) + 0.02 : NaN;
      if (!(z > 0.1)) { const span = Math.hypot(h.px[9][0] - h.px[0][0], h.px[9][1] - h.px[0][1]); if (span < 8) continue; z = K.f * 0.095 / span; }
      at = toWorld([z * (h.px[0][0] - K.cx) / K.f, z * (h.px[0][1] - K.cy) / K.f, z]);
    }
    const w0 = h.world[0];
    out.push({ id, j: jj, at, rel: h.world.map(p => camDirToWorld([p[0] - w0[0], p[1] - w0[1], p[2] - w0[2]])) });
  }
  S.dsHands = out; S.dsHandsT = now(); dirty = true;
}
function drawHands3d() {
  if (!scene) return;
  // one buffer for up to HAND_LINES_MAX hands, drawn up to what is there (three's setFromPoints keeps the first
  // buffer it made: one made with no hands could never draw any)
  if (!handLines) {
    const g = new THREE.BufferGeometry(), a = new THREE.BufferAttribute(new Float32Array(HAND_LINES_MAX * HAND_EDGES.length * 6), 3);
    a.setUsage(THREE.DynamicDrawUsage); g.setAttribute('position', a); g.setDrawRange(0, 0);
    handLines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0x6ee7b7 })); handLines.frustumCulled = false; scene.add(handLines);
  }
  const arr = handLines.geometry.attributes.position.array; let n = 0;
  for (const hp of [...(S.hands3d || []), ...(S.wristHands3d || [])].slice(0, HAND_LINES_MAX)) for (const [a, b] of HAND_EDGES) for (const w of [hp[a], hp[b]]) { const v = W3(w); arr[3 * n] = v.x; arr[3 * n + 1] = v.y; arr[3 * n + 2] = v.z; n++; }
  handLines.geometry.setDrawRange(0, n); handLines.geometry.attributes.position.needsUpdate = true; S.handLineN = n; dirty = true;
}
/* The wrist camera's hands: placed in 3D at the 8x8 sensor's distance along the ray to the hand's middle; a hand
   closer than 35 cm to the gripper raises the flag that scripted motion stops on. Follow hand (S.wristHand) gets the
   biggest hand's middle (u, v: tangents of its angle off the camera's axis, x right, y down), how much of the picture
   the biggest box fills (0-1, its wider side), and the nearest hand's distance at any range. */
export function setWristHands(hands, W, H) {
  S.wristHands3d = []; S.handNear = null; S.wristWatchT = now();     // called on every check, also with no hands (watching)
  S.wristHand = null;
  if (!hands || !hands.length) { drawHands3d(); return; }
  // the distance needs only the wrist camera and the sensor; the arm's pose (to draw the hand in 3D) is optional
  const P = S.tof && S.tof.where() === 'wrist' && S.arm && S.arm.wristPose();
  const rays = S.tof && S.tof.where() === 'wrist' ? S.tof.zoneRays() : [], f = (W / 2) / Math.tan((S.opt.wristHfov || 90) * Math.PI / 360);
  const wh = { t: now(), u: 0, v: 0, box: 0, d: null, n: hands.length };
  for (const h of hands) {
    const xs = h.px.map(p => Math.max(0, Math.min(W, p[0]))), ys = h.px.map(p => Math.max(0, Math.min(H, p[1])));
    const x1 = Math.min(...xs), x2 = Math.max(...xs), y1 = Math.min(...ys), y2 = Math.max(...ys), box = Math.max((x2 - x1) / W, (y2 - y1) / H);
    if (box >= wh.box) Object.assign(wh, { box, u: ((x1 + x2) / 2 - W / 2) / f, v: ((y1 + y2) / 2 - H / 2) / f });
    const c = h.px[9], dir = unit([(c[0] - W / 2) / f, (c[1] - H / 2) / f, 1]);
    // a zone the 8x8 learned as the gripper or its edge, reading within 20 cm, may be seeing the jaws: not the hand's distance
    let best = null; for (const r of rays) { if (r.grip && r.p[2] < 0.2) continue; const d = dot(r.dir, dir); if (d > 0.99 && (!best || d > best.c)) best = { c: d, r }; }
    // no sensor reading there: the hand's own span gives the distance
    const span = Math.hypot(h.px[9][0] - h.px[0][0], h.px[9][1] - h.px[0][1]);
    const spanDist = span > 8 ? f * 0.095 / span / dir[2] : NaN, rayDist = best ? best.r.p[2] / dir[2] : NaN;
    const dist = isFinite(rayDist) && isFinite(spanDist) ? Math.min(rayDist, spanDist) : isFinite(rayDist) ? rayDist : spanDist;   // the nearer of the two (a zone may look past the hand)
    if (!isFinite(dist)) continue;
    if (wh.d == null || dist < wh.d) wh.d = dist;
    if (P && h.world.length === 21) {
      const mid = camToWorld(P, mul(dir, dist)), w9 = h.world[9] || [0, 0, 0];
      const toW = v => [P.x[0] * v[0] + P.y[0] * v[1] + P.z[0] * v[2], P.x[1] * v[0] + P.y[1] * v[1] + P.z[1] * v[2], P.x[2] * v[0] + P.y[2] * v[1] + P.z[2] * v[2]];
      S.wristHands3d.push(h.world.map(p => add(mid, toW([p[0] - w9[0], p[1] - w9[1], p[2] - w9[2]]))));
    }
    if (dist < 0.35 && (!S.handNear || dist < S.handNear.d)) S.handNear = { d: dist, t: now(), by: best ? 'the 8x8 sensor' : 'the hand\'s size' };
  }
  S.wristHand = wh;
  drawHands3d();
}
export function handNearGripper() { return S.handNear && now() - S.handNear.t < 500 ? S.handNear.d : null; }
const wristHandNow = () => (S.wristHand && now() - S.wristHand.t < 500 ? S.wristHand : null);
/* the old keys (the desk, as the old voxel map's: cells seen as surface or free, surface cells, 8×8 readings fused, cell size) plus
   both layers */
export function mapStats() { return S.map ? { ...S.map.stats(), room: roomMapStats(), desk: deskMapStats() } : null; }
export function deskMapStats() {
  const D = S.desk, st = D.stat;
  return { on: S.opt.mapOn !== false, active: D.on, epoch: D.epoch, why: D.why, startedS: D.t0 ? Math.round((now() - D.t0) / 100) / 10 : null,
           readings: D.readings, fused: D.fused, skippedMoving: D.skippedMoving, skippedGap: D.skippedGap, last: D.last && { why: D.last.why, degS: D.last.degS, mS: D.last.mS },
           surface: st ? st.surface : 0, free: st ? st.free : 0, bricks: st ? st.bricks : 0, cap: st ? st.cap : 0, full: !!(st && st.full),
           nearlyFull: !!(st && st.nearlyFull), ms: st ? st.ms : NaN, bytes: st ? st.bytes : 0, points: deskPts ? deskPts.userData.n : 0,
           drawn: !!(deskGroup && deskGroup.visible), fovDeg: D.fov, legacyIntegrate: D.legacy, err: S.mapErr || '' };
}
/* Things the wrist camera detects, placed in 3D at the 8x8 sensor's distance along their centre ray (when the sensor
   sees that direction); tracked with the other things (matched by 3D distance). */
export function setWristDets(dets, names, W, H) {
  const P = S.tof && S.tof.where() === 'wrist' && S.arm && S.arm.wristPose(); if (!P || !S.calib) return;
  const rays = S.tof.zoneRays(); if (!rays.length) return;
  const f = (W / 2) / Math.tan((S.opt.wristHfov || 90) * Math.PI / 360), tS = now() / 1000, obs = [];
  for (const d of dets) {
    const name = String(names[d.c] ?? d.c); if (PERSONISH.has(name.toLowerCase())) continue;
    const u = (d.x1 + d.x2) / 2, v = (d.y1 + d.y2) / 2, dir = unit([(u - W / 2) / f, (v - H / 2) / f, 1]);
    let best = null; for (const r of rays) { const c = dot(r.dir, dir); if (c > 0.996 && (!best || c > best.c)) best = { c, r }; }   // within about 5 degrees
    if (!best) continue;
    const dist = best.r.p[2] / dir[2], pos = camToWorld(P, mul(dir, dist)), w = (d.x2 - d.x1) * best.r.p[2] / f, h = (d.y2 - d.y1) * best.r.p[2] / f;   // perpendicular distance -> along this ray
    obs.push({ name, box: null, pos, size: [w, w, h], score: d.s, n: 1, wrist: true, z: best.r.p[2], cam: 'wrist' });
  }
  if (S.opt.memOn) {
    // every pass with the arm's measured angles steps the memory, also with nothing detected (a miss counts only where
    // viewWrist says the wrist should have seen the thing); a pass on the simulated or drawn-only arm only adds sightings
    if (obs.length || P.live) omStep('wrist', obs, [], P.pos, wristPrep(P, rays));
    return;
  }
  if (obs.length) matchObjects(obs, tS);
}
/* What every wrist view check of one pass shares: the pose, the 8x8's rays and, while the jaws hold something, how near
   the held thing reads (zones up to 2 cm beyond it see the held thing, not what is behind it). */
function wristPrep(P, rays) {
  const holding = !!(S.arm && S.arm.graph && (S.arm.graph([]) || {}).holding);
  const ms = holding && S.arm.motionState ? S.arm.motionState() : null, hn = ms && ms.heldNear != null ? ms.heldNear : 0.08;
  return { P, rays, drop: holding ? hn + 0.02 : -Infinity };
}
/* Should the wrist camera have seen this thing now (6.2)? From the arm's measured pose and the 8x8's zones: out of view
   beyond 6 cm-1 m along the camera's axis or more than 27 degrees off it (detections are placed only where a zone looks,
   and the sensor sees +-30 degrees); occluded when the zone looking at it reads nearer than it by max(4 cm, 10%); unknown
   on the simulated arm, with no rays, or with no zone left that looks at it (the gripper's own zones, and while holding,
   the zones that see the held thing). */
const WRIST_OFF_COS = Math.cos(27 * Math.PI / 180);
function viewWrist(tr, w) {
  const P = w.P; if (!P || !P.live || !w.rays || !w.rays.length || tr.hitsBy.wrist < 2) return 'unknown';
  const c = tr.static && tr.frozen ? tr.frozen : tr.pos, d = sub(c, P.pos);
  const q = [dot(d, P.x) - TOF_OFFSET[0], dot(d, P.y) - TOF_OFFSET[1], dot(d, P.z) - TOF_OFFSET[2]], n = norm(q);
  if (!(q[2] > 0.06 && q[2] < 1.0) || q[2] / n < WRIST_OFF_COS) return 'out_of_view';
  const dir = mul(q, 1 / n);
  let best = null;
  for (const r of w.rays) { if (r.grip || r.p[2] <= w.drop) continue; const cc = dot(r.dir, dir); if (cc > 0.99 && (!best || cc > best.c)) best = { c: cc, r }; }
  if (!best) return 'unknown';
  return best.r.p[2] / dir[2] < n - Math.max(0.04, 0.10 * n) ? 'occluded' : 'in_view';
}
/* The wrist camera's frame: the 8x8 sensor's zones drawn on it (the sensor sits beside its lens), with the wrist
   camera's own intrinsics (field of view assumed until measured). */
export function drawWrist2d(ctx, k, W, H) {
  if (!S.tof || S.tof.where() !== 'wrist') return;
  const f = (W / 2) / Math.tan((S.opt.wristHfov || 90) * Math.PI / 360);
  S.tof.draw2d(ctx, k, { W, H, cx: W / 2, cy: H / 2, f });
}
export function dispProbe(u, v) { return S.K && S.disp ? dispAt(u, v, S.K.W, S.K.H, 2) : NaN; }   // for tests
export function zProbe(u, v) { return S.K && S.disp ? zFromDisp(dispAt(u, v, S.K.W, S.K.H, 2)) : NaN; }   // for tests: metres
// (tests) Depth Pro 2's last input frame (float16 bits; B's bytes / 255 as float16) and depth map, the runs since its memory started, and the graph:
// the fp32-attention check compares them with ONNX Runtime on the CPU
export function dp2Probe() {
  const m = S.dpModel; if (!m || !S.disp || !isDP2(S.dispKind)) return null;
  return { n: S.dpN, graph: m.graph || m.url, win: m.win, mem: dp2Mem(m), f672: S.dpF || 0, inp: m.b ? (dp2In32 ? Uint16Array.from(dp2In32, v => F16_OF_BYTE[Math.round(v * 255)]) : null) : dp2In ? dp2In.slice() : null, disp: Float32Array.from(S.disp), dW: S.dW, dH: S.dH };
}
export function intrinsicsNow() { return S.K; }
export function setArm(m) { S.arm = m; dirty = true; zoneDirty = true; if (!userMovedView) placeView(); }
// (tests) the 3D view's camera at eye looking at at (floor frame, m), as if the user had moved it; resetView undoes it
export function testView(eye, at) { if (!renderer) return false; userMovedView = true; cam3.position.copy(W3(eye)); controls.target.copy(W3(at)); controls.update(); dirty = true; return true; }
export function resetView() { userMovedView = false; swingAcc = 0; swingFocus = null; zoneDirty = true; placeView(); dirty = true; }
/* The things the 3D view frames and fogs round: with object memory, those in view only (hidden ones may be many minutes
   old, or left from before a webcam move, and are not drawn with "Hidden things" off; review, 7 Dec). */
const viewObjs = () => (S.opt.memOn ? S.objs.filter(o => !o.seen || o.seen === 'visible' || o.seen === 'held') : S.objs);
function placeView() {
  if (!S.calib || !S.calib.Rw) return;
  const objs = viewObjs();
  const c = S.calib, camW = toWorld([0, 0, 0]), fwd = sub(toWorld([0, 0, 1]), camW);
  // look at the first person (else where the optical axis meets the plane, else 3 m ahead) from behind the real
  // camera, raised and a little to one side, so the depth of the scene shows (a driver display's chase view)
  let tgt = fwd[2] < -0.05 ? add(camW, mul(fwd, Math.min(6, -camW[2] / fwd[2]))) : add(camW, mul(fwd, 3));
  const tr = S.tracks[0], js = tr ? tr.j.filter(Boolean) : [];
  let tz = 0.7;
  if (js.length) {                   // the first person: mid-hip, else the middle of the joints in view (a person at a desk)
    const m = mul(js.reduce(add), 1 / js.length);
    tgt = tr.j[11] && tr.j[12] ? mul(add(tr.j[11], tr.j[12]), 0.5) : m;
    const zs = js.map(w => w[2]), lo = Math.min(0, ...zs), hi = Math.max(...zs); tz = (lo + hi) / 2; var extent = hi - lo;   // frame the whole body
  } else {                           // nobody in view: the middle of the things within 4 m (a tabletop scene)
    const near = objs.map(o => o.static ? o.frozen : o.pos).filter(p => p && Math.hypot(p[0] - camW[0], p[1] - camW[1]) < 4);
    if (near.length) { tgt = [median(near.map(p => p[0])), median(near.map(p => p[1])), 0]; tz = Math.max(0.05, median(near.map(p => p[2]))); }
  }
  // a room with several people or things: frame them all (their middle, far enough back for their spread)
  const allPts = [...S.tracks.flatMap(t => t.j.filter(Boolean)), ...objs.map(o => o.static ? o.frozen : o.pos).filter(p => p && Math.hypot(p[0] - camW[0], p[1] - camW[1]) < 7)];
  let spreadAll = 0;
  if (S.tracks.length + objs.length > 1 && allPts.length) {
    const cx = median(allPts.map(p => p[0])), cy = median(allPts.map(p => p[1]));
    spreadAll = Math.max(...allPts.map(p => Math.hypot(p[0] - cx, p[1] - cy))); tgt = [cx, cy, 0];
    tz = Math.min(1.0, Math.max(0.4, median(allPts.map(p => p[2]))));
  }
  const ab = S.arm && S.arm.baseWorld();     // with the arm on: between the person and the arm (or the arm alone)
  if (ab) { if (js.length) { tgt = [(tgt[0] + ab[0]) / 2, (tgt[1] + ab[1]) / 2, 0]; } else { tgt = [ab[0], ab[1], 0]; tz = 0.2; } }
  const flat = unit([fwd[0], fwd[1], 0]), side = [-flat[1], flat[0], 0];
  const spread = ab && js.length ? Math.hypot(ab[0] - tgt[0], ab[1] - tgt[1]) : 0;
  // far enough back to fit the person's height (a 50 degree view) and the arm beside them; closer for a person at a desk
  const back = spreadAll ? Math.min(4.2, Math.max(2.4, 1.2 * spreadAll + 1.3, 1.3 * (extent || 1.7) + 0.3)) : js.length ? Math.min(3.8, Math.max(1.3, 1.55 * (extent || 1.7) + 0.3 + 1.2 * spread)) : ab ? 0.9 : Math.min(2.9, Math.max(1.3, 0.8 * Math.hypot(tgt[0] - camW[0], tgt[1] - camW[1]) + 0.9));
  // from just behind and above the real camera, a little to one side: the 3D view starts out looking like the video
  const dCam = Math.hypot(tgt[0] - camW[0], tgt[1] - camW[1]);
  const eye = dCam > 0.3 && dCam < 9 ? add(add([camW[0], camW[1], 0], mul(flat, -Math.min(1.6, 0.25 * back + 0.4))), add(mul(side, -0.12 * back), [0, 0, Math.max(camW[2], 0.5) + 0.35 + 0.12 * back]))
    : add(add(add([tgt[0], tgt[1], 0], mul(flat, -back)), mul(side, -0.52 * back)), [0, 0, tz + 0.38 * back]);
  if (S.opt.view === 'camera' && S.K) {
    // from the webcam itself, pulled back 0.45 m along its axis and with its field of view: the 3D view lines up with
    // the video, so a person facing the camera faces you in 3D too
    // The pull-back is a fifth of the nearest person's distance (8-45 cm): from further back a near face looks smaller
    // than the patch of wall it hides from the webcam (no depth there), which showed as a dark disc round the head.
    const f = unit(fwd), vfov = 2 * Math.atan(S.K.H / 2 / S.K.f) * 180 / Math.PI;
    const dNear = Math.min(3, ...S.tracks.flatMap(t => t.j.filter(Boolean).map(w => norm(sub(w, camW))))), pull = Math.min(0.45, Math.max(0.08, 0.2 * dNear));
    cam3.fov = Math.min(90, vfov * 1.15); cam3.updateProjectionMatrix();
    if (swingAcc) { const d = sceneDepth(camW, f); swingFocus = swingFocus == null ? d : swingFocus + 0.02 * (d - swingFocus); }   // eased: no jumps
    const focus = swingAcc && swingFocus != null ? swingFocus : 2.5;   // the same line of sight either way: only the orbit's centre moves
    cam3.position.copy(W3(add(camW, mul(f, -pull)))); controls.target.copy(W3(add(camW, mul(f, focus)))); controls.update();
  } else {
    if (cam3.fov !== 50) { cam3.fov = 50; cam3.updateProjectionMatrix(); }
    if (S.opt.view === 'top') { cam3.position.copy(W3([tgt[0], tgt[1] - 0.01, 6])); controls.target.copy(W3([tgt[0], tgt[1], 0])); controls.update(); }
    else { cam3.position.copy(W3(eye)); controls.target.copy(W3([tgt[0], tgt[1], tz])); controls.update(); }
  }
  swingApply();
  // grid centred under the scene; tag square; camera frustum
  grid.position.copy(W3([Math.round(tgt[0]), Math.round(tgt[1]), 0]));
  if (c.mode === 'tag') { tagMesh.visible = true; tagMesh.scale.set(c.side, c.side, 1); tagMesh.position.set(0, 0.002, 0); } else tagMesh.visible = false;
  const K = S.K, d = 0.5, cs =[[0, 0], [K.W, 0], [K.W, K.H], [0, K.H]].map(([u, v]) => toWorld([d * (u - K.cx) / K.f, d * (v - K.cy) / K.f, d]));
  const pts = []; for (let i = 0; i < 4; i++) { pts.push(W3(camW), W3(cs[i]), W3(cs[i]), W3(cs[(i + 1) % 4])); }
  frustum.geometry.setFromPoints(pts);
}

class Mannequin {
  constructor(ghost = false) {         // ghost: a remembered person hidden now (one grey see-through material)
    this.ghost = ghost; const B = ghost ? GHOST : GREY, Jm = ghost ? GHOST_JOINT : JOINT;
    this.group = new THREE.Group(); scene.add(this.group);
    this.j = Array.from({ length: 17 }, (_, i) => { const m = new THREE.Mesh(SPH, Jm); const r = i <= 4 ? 0 : i >= 11 ? 0.05 : 0.04; m.scale.setScalar(r); this.group.add(m); return m; });
    this.b = BONES.map(([, , r]) => { const m = new THREE.Mesh(CYL, B); m.userData.r = r; this.group.add(m); return m; });
    this.torso = new THREE.Mesh(CYL, B); this.torso.userData.r = 0.13; this.group.add(this.torso);
    this.neck = new THREE.Mesh(CYL, B); this.neck.userData.r = 0.045; this.group.add(this.neck);
    this.head = new THREE.Mesh(SPH, ghost ? GHOST : HEAD); this.head.scale.setScalar(0.105); this.group.add(this.head);
  }
  static place(m, a, b) {
    if (!a || !b) { m.visible = false; return; }
    const A = W3(a), B = W3(b), d = B.clone().sub(A), L = d.length();
    if (L < 1e-3) { m.visible = false; return; }
    m.visible = true; m.position.copy(A).add(B).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
    m.scale.set(m.userData.r, L, m.userData.r);
  }
  update(J, inf = new Set()) {
    this.group.visible = true;
    const g = this.ghost, jm = i => g ? GHOST_JOINT : inf.has(i) ? JOINT_INF : JOINT, bm = (a, b) => g ? GHOST : inf.has(a) || inf.has(b) ? GREY_INF : GREY;
    J.forEach((w, i) => { const m = this.j[i]; if (w && i > 4) { m.visible = true; m.position.copy(W3(w)); m.material = jm(i); } else m.visible = false; });
    BONES.forEach(([a, b], i) => { Mannequin.place(this.b[i], J[a], J[b]); this.b[i].material = bm(a, b); });
    this.torso.material = bm(11, 12);
    const mid = (a, b) => J[a] && J[b] ? mul(add(J[a], J[b]), 0.5) : null;
    const sh = mid(5, 6), hp = mid(11, 12);
    Mannequin.place(this.torso, sh, hp);
    const headPts = [0, 1, 2, 3, 4].map(i => J[i]).filter(Boolean);
    const head = headPts.length ? mul(headPts.reduce(add), 1 / headPts.length) : null;
    if (head && sh) { this.head.visible = true; this.head.position.copy(W3(head)); Mannequin.place(this.neck, sh, head); }
    else { this.head.visible = false; this.neck.visible = false; }
  }
}

/* The depth skeleton drawn (People in 3D: Depth skeleton): capsule limbs of one thickness, ball joints, a round head,
   one colour per track (darker where a joint is unsure or held), the webcam's hands as thin capsules on its wrists.
   Five instanced meshes for every person and hand (no per-frame allocations); the heads see-through over the scene points. Drawn twice: once like any solid, and
   once see-through on top of everything (the scene points on a person's own front would otherwise hide it: the joints
   sit behind that surface); far people first, so the nearer one covers them. */
const DS_R = 0.03, DS_JR = 0.037, DS_HEAD_R = 0.095, DS_HAND_R = 0.006, DS_HAND_JR = 0.008;
const DS_COLORS = [0x60a5fa, 0xf59e0b, 0x34d399, 0xf472b6, 0xa78bfa, 0xf87171, 0x22d3ee, 0xa3e635].map(c => new THREE.Color(c));
const DS_DRAW = [[5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16], [5, 6], [11, 12], [5, 11], [6, 12]];
const DS_MAX_P = 24, DS_MAX_H = 6, DS_MAX_B = DS_MAX_P * 13 + DS_MAX_H * 21, DS_MAX_J = DS_MAX_P * 13 + DS_MAX_H * 21;
let dsMesh = null;
const _m4 = new THREE.Matrix4(), _pa = new THREE.Vector3(), _pb = new THREE.Vector3(), _dir = new THREE.Vector3(), _quat = new THREE.Quaternion(),
  _scl = new THREE.Vector3(), _col = new THREE.Color(), _Y = new THREE.Vector3(0, 1, 0), _BG = new THREE.Color(0x0e1013), _ord = [];
const _w3 = (v, w) => v.set(w[0], w[2], -w[1]);
function dsSetup() {
  const cyl = new THREE.CylinderGeometry(1, 1, 1, 10, 1, true), sph = new THREE.SphereGeometry(1, 16, 12);
  const solid = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55, metalness: 0.05 });
  const xray = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55, metalness: 0.05, transparent: true, opacity: 0.55, depthTest: false, depthWrite: false });
  const mk = (g, n) => {
    const a = new THREE.InstancedMesh(g, solid, n); a.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < n; i++) a.setColorAt(i, _col.setRGB(1, 1, 1));
    a.instanceColor.setUsage(THREE.DynamicDrawUsage);
    const b = new THREE.InstancedMesh(g, xray, n); b.instanceMatrix = a.instanceMatrix; b.instanceColor = a.instanceColor; b.renderOrder = 6;
    for (const m of [a, b]) { m.frustumCulled = false; m.count = 0; m.visible = false; scene.add(m); }
    return [a, b];
  };
  const [bA, bB] = mk(cyl, DS_MAX_B), [jA, jB] = mk(sph, DS_MAX_J);
  // heads on their own: see-through over the face's own scene points (a solid ball hid the face), never drawn on top
  const hm = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55, metalness: 0.05, transparent: true, opacity: 1 });
  const hA = new THREE.InstancedMesh(sph, hm, DS_MAX_P); hA.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  for (let i = 0; i < DS_MAX_P; i++) hA.setColorAt(i, _col.setRGB(1, 1, 1));
  hA.frustumCulled = false; hA.count = 0; hA.visible = false; scene.add(hA);
  dsMesh = { bA, bB, jA, jB, hA, nb: 0, nj: 0, nh: 0 };
}
function dsBone(a, b, r, c) {
  if (dsMesh.nb >= DS_MAX_B) return;
  _w3(_pa, a); _w3(_pb, b); _dir.subVectors(_pb, _pa); const L = _dir.length(); if (L < 1e-3) return;
  _quat.setFromUnitVectors(_Y, _dir.multiplyScalar(1 / L)); _pa.add(_pb).multiplyScalar(0.5); _scl.set(r, L, r);
  _m4.compose(_pa, _quat, _scl); dsMesh.bA.setMatrixAt(dsMesh.nb, _m4); dsMesh.bA.setColorAt(dsMesh.nb, c); dsMesh.nb++;
}
function dsJoint(a, r, c) {
  if (dsMesh.nj >= DS_MAX_J) return;
  _w3(_pa, a); _quat.identity(); _scl.set(r, r, r); _m4.compose(_pa, _quat, _scl);
  dsMesh.jA.setMatrixAt(dsMesh.nj, _m4); dsMesh.jA.setColorAt(dsMesh.nj, c); dsMesh.nj++;
}
const dsCol = (id, faded) => { _col.copy(DS_COLORS[id % DS_COLORS.length]); return faded ? _col.lerp(_BG, 0.7) : _col; };
function dsShow(on) {
  if (!dsMesh) { if (!on) return; dsSetup(); }
  const xr = on && manA < 1;          // scene points drawn on people: the see-through pass too
  dsMesh.bA.visible = dsMesh.jA.visible = dsMesh.hA.visible = on; dsMesh.bB.visible = dsMesh.jB.visible = xr;
  const ha = xr ? 0.3 : 1; if (dsMesh.hA.material.opacity !== ha) { dsMesh.hA.material.opacity = ha; dsMesh.hA.material.depthWrite = ha === 1; dsMesh.hA.material.needsUpdate = true; }
}
function dsDraw(skip) {             // skip: track ids drawn as a mesh alone (their skeleton left out; hands still drawn)
  dsShow(true);
  dsMesh.nb = dsMesh.nj = dsMesh.nh = 0;
  const tS = now() / 1000;
  _ord.length = 0; for (const [id, ds] of dsTracks) if (_ord.length < DS_MAX_P) _ord.push(id);
  _ord.sort((a, b) => (dsTracks.get(b).zt || 0) - (dsTracks.get(a).zt || 0));       // far first
  for (const id of _ord) {
    if (skip && skip.has(id)) continue;
    const ds = dsTracks.get(id), J = ds.w, stale = tS - ds.seen > 0.15;
    for (const [a, b] of DS_DRAW) if (J[a] && J[b]) dsBone(J[a], J[b], DS_R, dsCol(id, stale || ds.fade[a] || ds.fade[b]));
    if (ds.head && J[5] && J[6]) {
      const n = [(J[5][0] + J[6][0]) / 2, (J[5][1] + J[6][1]) / 2, (J[5][2] + J[6][2]) / 2];
      const hv = sub(ds.head, n), L = norm(hv);
      if (L > DS_HEAD_R) dsBone(n, add(n, mul(hv, (L - 0.7 * DS_HEAD_R) / L)), DS_R, dsCol(id, stale || ds.headFade));   // the neck, to the head's underside
    }
    for (let j = 5; j < 17; j++) if (J[j]) dsJoint(J[j], DS_JR, dsCol(id, stale || ds.fade[j]));
    if (ds.head && dsMesh.nh < DS_MAX_P) { _w3(_pa, ds.head); _quat.identity(); _scl.set(DS_HEAD_R, DS_HEAD_R, DS_HEAD_R); _m4.compose(_pa, _quat, _scl); dsMesh.hA.setMatrixAt(dsMesh.nh, _m4); dsMesh.hA.setColorAt(dsMesh.nh, dsCol(id, stale || ds.headFade)); dsMesh.nh++; }
  }
  // the webcam's hands, on the wrists they belong to
  for (const h of now() - (S.dsHandsT ?? -1e9) < 600 ? S.dsHands || [] : []) {
    const ds = h.id != null ? dsTracks.get(h.id) : null, base = ds ? ds.w[h.j] : h.at;
    if (!base) continue;
    const c = dsCol(h.id != null ? h.id : 7, !ds || tS - ds.seen > 0.15), P = dsHandPts;
    for (let i = 0; i < 21; i++) { const r = h.rel[i]; P[i][0] = base[0] + r[0]; P[i][1] = base[1] + r[1]; P[i][2] = base[2] + r[2]; }
    for (const [a, b] of HAND_EDGES) dsBone(P[a], P[b], DS_HAND_R, c);
    for (let i = 1; i < 21; i++) dsJoint(P[i], DS_HAND_JR, c);
  }
  for (const [A, B, n] of [[dsMesh.bA, dsMesh.bB, dsMesh.nb], [dsMesh.jA, dsMesh.jB, dsMesh.nj], [dsMesh.hA, dsMesh.hA, dsMesh.nh]]) {
    A.count = B.count = n; A.instanceMatrix.needsUpdate = true; A.instanceColor.needsUpdate = true;
  }
}
const dsHandPts = Array.from({ length: 21 }, () => [0, 0, 0]);
/* ---------- people in 3D: which way the head faces (8 Dec; Joel: "line helpers that stick out pointing forward from
   the head from the nose axis") ----------
   DISPLAY ONLY, like the depth skeleton: nothing here is read by the arm, the floor fit, the tracks or the stops (it
   reads the pose's keypoints and the drawn heads, and writes only hdTracks and its own meshes). For live people drawn
   as stick figures or the depth skeleton (not the body mesh, not the grey remembered people):
   - small dots on the head ball for the nose, eyes and ears, where a head facing that way has them (each only while its
     keypoint is seen, fainter when less sure; ears a little greyer), and a ray along the nose's direction from inside
     the ball to 13.5 cm past it, with an arrow tip. Blue: the forward axis in the usual red-green-blue axis colours of
     head-pose and camera-frame drawings (OpenCV's optical z, the head-pose papers' "out of the face" axis); a mid blue
     (#3b82f6) that reads on the dark view and against the people's own colours;
   - yaw from the 2D face points (hdFace): the nose against the ears' and against the eyes' middle, each over their
     spacing (atan2, so the person's distance drops out); one ear seen = a profile on the nose's side; ears seen with
     the nose and eyes hidden = facing away; averaged by confidence so a point coming or going does not switch it. The
     shoulders (their left-right order and width; the depth skeleton's 3D shoulders when both were measured) pull it a
     little (weights 0.1-0.4 against the face's up to 1): they settle front or back when the face says little, but a
     head turned to look sideways over a body facing the webcam stays turned;
   - pitch from the nose's height against the ears' line in metres (the head's distance over the focal length), plus
     the webcam's elevation from the head when it faces the webcam; clamped to 35 degrees; level without nose and an ear;
   - in the floor frame: turned from the level line to the webcam about the floor's up; smoothed as a unit vector
     (one-euro style: steady when still, quick on a fast turn); a flip of more than 90 degrees is taken only on its third
     frame in a row (one wrong frame does not spin the head); faded with the face points' confidence; gone 0.3 s after
     the face points are (drawn fading out over about 0.15 s).
   No allocation per frame: scalar maths into per-track typed arrays, drawn with three instanced meshes (dots, rays,
   tips) as the depth skeleton is. S.opt.headDir (the "Head direction" box) switches it; an error switches it off until
   the box is ticked again, and says so (the people and the arm carry on). */
const HD_VIS = 0.5;                  // a face point counts as seen above this confidence (joints use VIS_MIN 0.35)
const HD_TURN = 120 * Math.PI / 180, HD_TURN_W = 1.2;   // the drawn ray turns at most 120°/s unless eyes, nose and both ears agree (weight 1.2+): an ear behind hair coming and going (rev15: 29.7° in 0.2 s)
// half the ears' spacing; the nose tip ahead of the ears' line; the eyes ahead of it; half the eyes' spacing; the nose
// tip ahead of the eyes; the nose tip below the ear points, head level; the shoulders' width (m; adult means)
const HD_EAR = 0.075, HD_NOSE = 0.10, HD_EYEF = 0.08, HD_EYE = 0.031, HD_NOSE_E = 0.03, HD_NOSE_DY = 0.025, HD_SH = 0.36;
const D2R = Math.PI / 180, HD_PITCH = 35 * D2R, HD_RAY = 0.10, HD_TIP = 0.035, HD_RAY_R = 0.0075, HD_TIP_R = 0.018, HD_DOT_R = 0.013;
// the dots in the head's frame (forward, the person's left, up) from [yaw, elevation] in degrees: nose, left eye,
// right eye, left ear, right ear (COCO 0-4)
const HD_DOTS = [[0, -6], [28, 12], [-28, 12], [100, 2], [-100, 2]].map(([a, b]) => [Math.cos(b * D2R) * Math.cos(a * D2R), Math.cos(b * D2R) * Math.sin(a * D2R), Math.sin(b * D2R)]);
const HD_DOT_COL = [0xffffff, 0xffffff, 0xffffff, 0xc4ccd6, 0xc4ccd6].map(c => new THREE.Color(c)), HD_BLUE = new THREE.Color(0x3b82f6);
const hdTracks = new Map(), hdList = [];   // track id -> head state; the same states as a list (drawn without iterators)
const hdM = { th: 0, w: 0, ph: NaN, c: 0, how: '', X: 0, Y: 0 };   // one face's measure (hdFace), reused
function hdAdd(th, w) { const m = hdM; m.X += w * Math.sin(th); m.Y += w * Math.cos(th); if (w > m.w) m.w = w; }
let hdMesh = null;
const hdOn = () => S.opt.headDir !== false && !S.hdDead && peopleMode() !== 'mesh';
function hdNew(id) {
  return { id, k: new Float64Array(3), kc: new Float32Array(5), h: new Float64Array(4), c: new Float64Array(3), has: false, fresh: false, t: -1e9, flip: 0, dv: 0, cf: 0, a: 0, ta: 0, yaw: 0, pitch: 0, how: '', flips: 0, held: 0 };
}
function hdClear() { hdTracks.clear(); hdList.length = 0; }
const hdClamp = (x, a, b) => (x < a ? a : x > b ? b : x);
// the nose's pitch (rad, + up) from its height below the ear points (px) and metres per pixel at the head
const hdPitch = (dyPx, pxm) => Math.asin(hdClamp((HD_NOSE_DY - dyPx * pxm) / HD_NOSE, -1, 1));
/* One face's yaw (rad: 0 facing the webcam, + turned towards the picture's right, +-pi away), its weight (how much the
   face says, 0..1), the mean confidence of the face points seen, and the pitch when the nose and an ear give one. kp:
   COCO keypoints (x, y, conf). Each estimate's weight grows with its points' confidence from 0 at the seen threshold
   (0.5) to full at 0.8, and the estimates are averaged as unit vectors by weight, so a point coming or going (the far
   eye of a profile, an ear behind hair) moves the result smoothly instead of switching it:
   - ears: the nose against the ears' middle over their (signed) spacing, atan2 of the two (weight 1);
   - eyes: the nose against the eyes' middle over their spacing, within 80 degrees (0.7);
   - profile: one ear seen and the other not (weighted by how unsure the other is): 85 degrees to the side the nose (else
     the eyes) is on (0.6; 0.25 when the eyes estimate is there);
   - ears with the eyes but no nose: the eyes' middle against the ears' (0.8); ears with no nose and no eyes: facing
     away (0.5); one ear alone: past the profile, 115 degrees (0.4); a nose and one eye: 70 degrees to the nose's side
     (0.5); two eyes or a nose alone: facing the webcam (0.3, 0.2). */
const hdR = c => hdClamp((c - HD_VIS) / 0.3, 0, 1);
function hdFace(kp, pxm) {
  const cN = kp[2], cLE = kp[5], cRE = kp[8], cLA = kp[11], cRA = kp[14], m = hdM;
  const nV = cN > HD_VIS, leV = cLE > HD_VIS, reV = cRE > HD_VIS, laV = cLA > HD_VIS, raV = cRA > HD_VIS;
  const ex = leV && reV ? (kp[3] + kp[6]) / 2 : leV ? kp[3] : kp[6];        // the eyes' middle (or the one seen)
  m.X = m.Y = m.w = 0; m.ph = NaN; m.how = '';
  const eyes = nV && leV && reV;
  if (eyes) { hdAdd(hdClamp(Math.atan2((kp[0] - ex) / HD_NOSE_E, (kp[3] - kp[6]) / (2 * HD_EYE)), -80 * D2R, 80 * D2R), 0.7 * hdR(Math.min(cN, cLE, cRE))); m.how = 'eyes'; }
  if (laV && raV) {
    const s = (kp[9] - kp[12]) / (2 * HD_EAR), mx = (kp[9] + kp[12]) / 2;
    if (nV) { hdAdd(Math.atan2((kp[0] - mx) / HD_NOSE, s), hdR(Math.min(cN, cLA, cRA))); m.how = eyes ? 'ears+eyes' : 'ears'; m.ph = hdPitch(kp[1] - (kp[10] + kp[13]) / 2, pxm); }
    else if (leV || reV) { hdAdd(Math.atan2((ex - mx) / HD_EYEF, s), 0.8); m.how = 'ears, no nose'; }
    else { hdAdd(Math.PI, 0.5); m.how = 'away'; }
  }
  if (laV || raV) {                  // the more sure ear seen, the other less so: a profile (the left ear: turned to the picture's left)
    const e = cLA >= cRA ? 9 : 12, other = e === 9 ? cRA : cLA, wo = 1 - hdR(other);
    if (nV || leV || reV) {
      if (wo > 0) { hdAdd(((nV ? kp[0] : ex) >= kp[e] ? 1 : -1) * 85 * D2R, (eyes ? 0.25 : 0.6) * wo * Math.max(0.3, hdR(kp[e + 2]))); if (!(laV && raV)) m.how = eyes ? 'eyes+ear' : 'profile'; }
      if (nV && !isFinite(m.ph)) m.ph = hdPitch(kp[1] - kp[e + 1], pxm);
    } else if (!(laV && raV)) { hdAdd((laV ? -1 : 1) * 115 * D2R, 0.4); m.how = 'back-profile'; }
  }
  if (m.w < 0.05) {                  // nothing else to go by
    if (nV && (leV || reV) && !eyes) { hdAdd((kp[0] >= ex ? 1 : -1) * 70 * D2R, 0.5); m.how = 'eye+nose'; }
    else if (leV && reV) { hdAdd(0, 0.3); m.how = m.how || 'eyes only'; }
    else if (nV) { hdAdd(0, 0.2); m.how = 'nose only'; }
    else if (!m.how) return false;
  }
  let c = 0, n = 0; for (let j = 0; j < 5; j++) if (kp[3 * j + 2] > HD_VIS) { c += kp[3 * j + 2]; n++; }
  m.th = Math.atan2(m.X, m.Y); m.c = c / n;
  return true;
}
/* Each live person's head facing from this frame's pose (after the depth skeleton, whose head and shoulders it uses). */
function hdFrame(ppl) {
  if (!S.calib || !S.calib.Rw || !S.K) return;
  const tS = now() / 1000, R = S.calib.Rw, o = S.calib.o, f = S.K.f, ds = dsOn(), hook = S.test.headKp;
  // the webcam's centre and its picture's x axis (level part) in the floor frame
  const cx = -(R[0][0] * o[0] + R[0][1] * o[1] + R[0][2] * o[2]), cy = -(R[1][0] * o[0] + R[1][1] * o[1] + R[1][2] * o[2]), cz = -(R[2][0] * o[0] + R[2][1] * o[1] + R[2][2] * o[2]);
  const ix = R[0][0], iy = R[1][0];
  for (let i = 0; i < ppl.length; i++) {
    const p = ppl[i]; if (p.track == null) continue;
    let st = hdTracks.get(p.track); if (!st) { st = hdNew(p.track); hdTracks.set(p.track, st); hdList.push(st); }
    const kp = (hook && hook(p)) || p.kp;
    for (let j = 0; j < 5; j++) st.kc[j] = kp[3 * j + 2];
    // the head's centre: the depth skeleton's, else the mean of round 14's face joints
    let hx = 0, hy = 0, hz = 0, n = 0;
    const d = ds ? dsTracks.get(p.track) : null;
    if (d && d.head) { hx = d.head[0]; hy = d.head[1]; hz = d.head[2]; n = 1; }
    else {
      let tr = null; for (let k = 0; k < S.tracks.length; k++) if (S.tracks[k].id === p.track) { tr = S.tracks[k]; break; }
      if (tr) for (let j = 0; j < 5; j++) { const w = tr.j[j]; if (w) { hx += w[0]; hy += w[1]; hz += w[2]; n++; } }
      if (n) { hx /= n; hy /= n; hz /= n; }
    }
    const dx = cx - hx, dy = cy - hy, dz = cz - hz, rng = Math.hypot(dx, dy, dz), hl = Math.hypot(dx, dy);
    if (!n || hl < 0.05 || !hdFace(kp, rng / f)) { st.fresh = false; continue; }
    // the level line to the webcam (h) and the level direction of the picture's right at the head (r = up x h)
    const h0 = dx / hl, h1 = dy / hl; let r0 = -h1, r1 = h0;
    if (r0 * ix + r1 * iy < 0) { r0 = -r0; r1 = -r1; }
    const m = hdM; let X = m.w * Math.sin(m.th), Y = m.w * Math.cos(m.th);
    if (kp[17] > HD_VIS && kp[20] > HD_VIS) {           // the shoulders: the body's facing
      const strong = m.w >= 0.7, cs = Math.min(kp[17], kp[20]);
      let bx = NaN, by = NaN, wb = 0;
      if (d && d.meas && d.meas[5] && d.meas[6] && d.w[5] && d.w[6]) {     // measured in 3D: the full direction (left - right) x up
        const vx = d.w[5][0] - d.w[6][0], vy = d.w[5][1] - d.w[6][1], L = Math.hypot(vx, vy);
        if (L > 0.2 && L < 0.6) { const fx = vy / L, fy = -vx / L; bx = fx * r0 + fy * r1; by = fx * h0 + fy * h1; wb = (strong ? 0.2 : 0.4) * cs; }
      }
      if (!(wb > 0)) {               // 2D: the order and width give front or back and how far turned (its side from the face)
        const c = hdClamp((kp[15] - kp[18]) * rng / f / HD_SH, -1, 1), sn = Math.sqrt(1 - c * c), sx = Math.sin(m.th);
        by = c; bx = sx > 0.05 ? sn : sx < -0.05 ? -sn : 0; wb = (strong ? 0.1 : 0.3) * cs;
      }
      X += wb * bx; Y += wb * by;
    }
    const th = Math.atan2(X, Y), ct = Math.cos(th), sth = Math.sin(th);
    const P = isFinite(m.ph) ? hdClamp(m.ph + Math.asin(hdClamp(dz / rng, -1, 1)) * ct, -HD_PITCH, HD_PITCH) : 0, cP = Math.cos(P);
    const Fx = cP * (ct * h0 + sth * r0), Fy = cP * (ct * h1 + sth * r1), Fz = Math.sin(P), cf = m.w * m.c, k = st.k;
    st.h[0] = h0; st.h[1] = h1; st.h[2] = r0; st.h[3] = r1; st.c[0] = hx; st.c[1] = hy; st.c[2] = hz; st.how = m.how; st.yaw = th; st.pitch = P;
    if (!st.has || tS - st.t > 0.6) { k[0] = Fx; k[1] = Fy; k[2] = Fz; st.has = true; st.flip = 0; st.dv = 0; st.cf = cf; }
    else {
      const dt = Math.max(1e-3, Math.min(0.25, tS - st.t)), dp = Fx * k[0] + Fy * k[1] + Fz * k[2];
      if (dp < 0 && ++st.flip < 3) { st.held++; st.t = tS; st.fresh = true; continue; }    // a flip: held until its third frame
      if (dp < 0) { k[0] = Fx; k[1] = Fy; k[2] = Fz; st.dv = 0; st.flips++; st.cf = cf; }   // a flip taken: its own sureness at once (not faded from the last)
      else {
        const spd = Math.acos(Math.min(1, dp)) / dt, k0 = k[0], k1 = k[1], k2 = k[2];
        st.dv += (1 / (1 + 1 / (2 * Math.PI * dt))) * (spd - st.dv);               // the turn rate, smoothed at 1 Hz
        const al = 1 / (1 + 1 / (2 * Math.PI * (1.2 + 0.6 * st.dv) * dt));       // cutoff 1.2 Hz + 0.6 Hz per rad/s
        k[0] += al * (Fx - k[0]); k[1] += al * (Fy - k[1]); k[2] += al * (Fz - k[2]);
        let L = Math.hypot(k[0], k[1], k[2]) || 1; k[0] /= L; k[1] /= L; k[2] /= L;
        const a = Math.acos(Math.min(1, k0 * k[0] + k1 * k[1] + k2 * k[2])), aMax = HD_TURN * dt;
        if (m.w < HD_TURN_W && a > aMax) {                                        // not every face point agrees: the turn capped
          const t = aMax / a, sa = Math.sin(a), u = Math.sin((1 - t) * a) / sa, v = Math.sin(t * a) / sa;
          k[0] = u * k0 + v * k[0]; k[1] = u * k1 + v * k[1]; k[2] = u * k2 + v * k[2];
          L = Math.hypot(k[0], k[1], k[2]) || 1; k[0] /= L; k[1] /= L; k[2] /= L; st.capped = (st.capped || 0) + 1;
        }
      }
      st.flip = 0;
      st.cf += (1 - Math.exp(-dt / 0.2)) * (cf - st.cf);
    }
    st.t = tS; st.fresh = true;
  }
  if (S.frameN % 30 === 0) for (let i = hdList.length - 1; i >= 0; i--) {     // tracks gone
    const id = hdList[i].id; let live = false; for (let k = 0; k < S.tracks.length; k++) if (S.tracks[k].id === id) { live = true; break; }
    if (!live) { hdTracks.delete(id); hdList.splice(i, 1); }
  }
}
function hdSetup() {
  const mat = new THREE.MeshBasicMaterial({ color: 0xffffff });       // unlit: the same colour from every side
  const mk = (g, n) => {
    const a = new THREE.InstancedMesh(g, mat, n); a.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < n; i++) a.setColorAt(i, _col.setRGB(1, 1, 1));
    a.instanceColor.setUsage(THREE.DynamicDrawUsage); a.frustumCulled = false; a.count = 0; a.visible = false; scene.add(a); return a;
  };
  hdMesh = { dot: mk(new THREE.SphereGeometry(1, 10, 8), DS_MAX_P * 5), ray: mk(new THREE.CylinderGeometry(1, 1, 1, 8, 1), DS_MAX_P), tip: mk(new THREE.ConeGeometry(1, 1, 12, 1), DS_MAX_P), nd: 0, nr: 0 };
}
// one instance along the facing (three.js frame: _dir), from a to b metres from the head's centre (_pb)
function hdPart(mesh, i, a, b, rad) {
  _pa.copy(_dir).multiplyScalar((a + b) / 2).add(_pb); _quat.setFromUnitVectors(_Y, _dir); _scl.set(rad, b - a, rad);
  _m4.compose(_pa, _quat, _scl); mesh.setMatrixAt(i, _m4); mesh.setColorAt(i, _col);
}
function hdDraw() {
  const on = hdOn() && !!(S.calib && S.calib.Rw);
  if (!hdMesh) { if (!on) return; hdSetup(); }
  let nd = 0, nr = 0;
  if (on) {
    const tS = now() / 1000, ds = dsOn();
    for (let i = 0; i < hdList.length; i++) {
      const st = hdList[i], dt = hdClamp(tS - st.ta, 0, 0.2); st.ta = tS;
      const want = st.has && st.fresh && tS - st.t < 0.3 ? hdClamp((st.cf - 0.1) / 0.5, 0, 1) : 0;
      st.a += (1 - Math.exp(-dt / 0.06)) * (want - st.a);
      if (st.a < 0.04 || nr >= DS_MAX_P) continue;
      let rad;                       // the head ball as drawn now (three.js frame): the depth skeleton's or the stick figure's
      if (ds) { const d = dsTracks.get(st.id); if (!d || !d.head) continue; _pb.set(d.head[0], d.head[2], -d.head[1]); rad = DS_HEAD_R; }
      else { const mq = mannequins.get(st.id); if (!mq || !mq.group.visible || !mq.head.visible) continue; _pb.copy(mq.head.position); rad = mq.head.scale.x; }
      // the head's frame (floor frame): F forward, Lf the person's left (level), U = F x Lf
      const k = st.k, ln = Math.hypot(k[0], k[1]) || 1, l0 = -k[1] / ln, l1 = k[0] / ln;
      const u0 = -k[2] * l1, u1 = k[2] * l0, u2 = k[0] * l1 - k[1] * l0;
      _dir.set(k[0], k[2], -k[1]);
      _col.copy(HD_BLUE).lerp(_BG, 1 - st.a);
      hdPart(hdMesh.ray, nr, 0.5 * rad, rad + HD_RAY, HD_RAY_R); hdPart(hdMesh.tip, nr, rad + HD_RAY, rad + HD_RAY + HD_TIP, HD_TIP_R); nr++;
      for (let j = 0; j < 5; j++) {
        const c = st.kc[j]; if (!(c > HD_VIS)) continue;
        const D = HD_DOTS[j], wx = D[0] * k[0] + D[1] * l0 + D[2] * u0, wy = D[0] * k[1] + D[1] * l1 + D[2] * u1, wz = D[0] * k[2] + D[2] * u2, s = rad + 0.004;
        _pa.set(_pb.x + s * wx, _pb.y + s * wz, _pb.z - s * wy); _quat.identity(); _scl.set(HD_DOT_R, HD_DOT_R, HD_DOT_R); _m4.compose(_pa, _quat, _scl);
        _col.copy(HD_DOT_COL[j]).lerp(_BG, 1 - st.a * hdClamp((c - HD_VIS) / 0.3, 0.4, 1));
        hdMesh.dot.setMatrixAt(nd, _m4); hdMesh.dot.setColorAt(nd, _col); nd++;
      }
    }
  }
  hdMesh.nd = nd; hdMesh.nr = nr;
  hdCount(hdMesh.dot, nd); hdCount(hdMesh.ray, nr); hdCount(hdMesh.tip, nr);
}
function hdCount(M, n) { M.count = n; M.visible = n > 0; if (n) { M.instanceMatrix.needsUpdate = true; M.instanceColor.needsUpdate = true; } }
function hdFail(e) {                 // display only: the head direction off (and said) on an error; the people carry on
  S.hdDead = true; S.hdErr = `Head direction stopped (${(e && e.message) || e}); people are drawn without it. Untick and tick "Head direction" to retry.`;
  console.warn(S.hdErr, e);
  try { if (hdMesh) for (const M of [hdMesh.dot, hdMesh.ray, hdMesh.tip]) { M.visible = false; M.count = 0; } } catch (e2) { /* nothing drawn either way */ }
  if (api) api.status(S.hdErr, true);
}
/* (tests) each live person's head facing as drawn: yaw from the level line to the webcam (degrees; + towards the
   picture's right, 180 facing away), pitch (+ up), the drawn opacity, the face case, the flips held and taken; imgX and
   toCam: the ray's level direction against the picture's x axis (level part, from the calibration now) and the line to
   the webcam (cosines). */
export function headInfo() {
  const R = S.calib && S.calib.Rw, il = R ? Math.hypot(R[0][0], R[1][0]) || 1 : 1;
  return hdList.map(st => {
    const k = st.k, y = Math.atan2(k[0] * st.h[2] + k[1] * st.h[3], k[0] * st.h[0] + k[1] * st.h[1]) / D2R, fl = Math.hypot(k[0], k[1]) || 1;
    return { id: st.id, yaw: +y.toFixed(1), imgX: R ? +((k[0] * R[0][0] + k[1] * R[1][0]) / fl / il).toFixed(3) : null, toCam: +((k[0] * st.h[0] + k[1] * st.h[1]) / fl).toFixed(3), pitch: +(Math.asin(hdClamp(k[2], -1, 1)) / D2R).toFixed(1), yawNow: +(st.yaw / D2R).toFixed(1), opacity: +st.a.toFixed(2), conf: +st.cf.toFixed(2),
      fresh: st.fresh, how: st.how, held: st.held, flips: st.flips, capped: st.capped || 0, dots: Array.from(st.kc, c => c > HD_VIS ? 1 : 0).join(''), F: Array.from(k, v => +v.toFixed(3)), head: Array.from(st.c, v => +v.toFixed(3)), toCamV: [st.h[0], st.h[1]], rightV: [st.h[2], st.h[3]] };
  });
}
/* Body meshes: a pool of meshes sharing the faces; each frame a track's newest vertices (pelvis-local) are uploaded once
   and its placement goes into the object's matrix (camera frame -> floor frame -> three.js), so no per-vertex work on
   the CPU. Flat shading from screen-space derivatives (no normals to compute). See-through: front faces only, no depth
   writes; with the scene points drawn, a faint pass on top too, as the skeleton's. */
let meshPool = null, meshIndex = null;
const _mm = new THREE.Matrix4();
function meshSlot() {
  const geo = new THREE.BufferGeometry(), pos = new THREE.BufferAttribute(new Float32Array(3 * 18439), 3);
  pos.setUsage(THREE.DynamicDrawUsage); geo.setAttribute('position', pos); geo.setIndex(meshIndex);
  const mk = (xr) => {
    const mat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6, metalness: 0.0, flatShading: true, transparent: true,
      opacity: xr ? 0.14 : 0.5, depthWrite: false, depthTest: !xr, side: THREE.FrontSide, clippingPlanes: meshClip });
    const o = new THREE.Mesh(geo, mat); o.matrixAutoUpdate = false; o.frustumCulled = false; o.visible = false; o.renderOrder = xr ? 8 : 7; scene.add(o); return o;
  };
  return { geo, pos, a: mk(false), b: mk(true), id: null, ver: -1 };
}
function meshShowNone() { if (meshPool) for (const s of meshPool) { s.a.visible = s.b.visible = false; s.id = null; } }
// a track's mesh fades from MESH_STALE_S (or 2.5 x its own update gap, so a crowd's round robin does not blink) and
// is dropped later; while the arm is armed no mesh is drawn (no mesh runs then: armBusy)
const meshStaleS = m => Math.max(MESH_STALE_S, 2.5 * m.gap), meshDropS = m => Math.max(MESH_DROP_S, meshStaleS(m) + 0.9);
/* The webcam's view as 4 clipping planes (three.js frame, a 3% margin): a mesh part outside the picture (legs under a
   desk webcam's bottom edge) was never seen, so it is not drawn. */
const meshClip = [0, 1, 2, 3].map(() => new THREE.Plane());
function meshClipUpdate() {
  const K = S.K, m = 0.03, C = W3(toWorld([0, 0, 0]));
  const dir = (u, v) => W3(camDirToWorld([(u - K.cx) / K.f, (v - K.cy) / K.f, 1]));
  const x0 = -m * K.W, x1 = (1 + m) * K.W, y0 = -m * K.H, y1 = (1 + m) * K.H, c = dir(K.cx, K.cy);
  const cs = [dir(x0, y0), dir(x1, y0), dir(x1, y1), dir(x0, y1)];
  for (let i = 0; i < 4; i++) {
    const n = new THREE.Vector3().crossVectors(cs[i], cs[(i + 1) % 4]).normalize();
    if (n.dot(c) < 0) n.negate();
    meshClip[i].setFromNormalAndCoplanarPoint(n, C);
  }
}
function meshDraw() {
  if (!meshRun || !meshRun.faces) { meshShowNone(); return new Set(); }
  if (!meshPool) { meshIndex = new THREE.BufferAttribute(meshRun.faces, 1); meshPool = Array.from({ length: MESH_POOL }, meshSlot); renderer.localClippingEnabled = true; }
  const tS = now() / 1000, drawn = new Set(), Rw = S.calib && S.calib.Rw, o = S.calib && S.calib.o;
  for (const id of meshTracks.keys()) if (!S.tracks.some(t => t.id === id)) meshTracks.delete(id);
  if (!Rw || S.meshPaused) { meshShowNone(); S.meshDrawn = 0; return drawn; }
  meshClipUpdate();
  const live = [...meshTracks].filter(([, m]) => m.verts && tS - m.t < meshDropS(m)).slice(0, MESH_POOL);
  const used = new Set();
  for (const [id, m] of live) {
    meshMorph(m, tS);
    const placed = meshPlace(id, m, tS), dt = Math.max(0, Math.min(0.2, tS - (m.visT || tS))); m.visT = tS;
    m.vis = Math.max(0, Math.min(1, (m.vis || 0) + (placed ? 1 : -1) * dt / 0.25));   // fades in and out over 0.25 s (no jumps)
    if (!placed && !m.Tc) m.vis = 0;
    if (m.vis <= 0) { m.op = 0; continue; }
    let s = meshPool.find(x => x.id === id && !used.has(x)) || meshPool.find(x => !used.has(x) && !live.some(([i]) => i === x.id)) || meshPool.find(x => !used.has(x));
    used.add(s);
    if (s.id !== id) { s.id = id; s.ver = -1; }
    if (s.ver !== m.sver) { s.pos.array.set(m.vShow); s.pos.needsUpdate = true; s.ver = m.sver; }
    const T = m.Tc, k = m.sc || 1;
    // three.js <- world (x, z, -y) <- camera (Rw (q - o)), q = k v + T
    const r0 = Rw[0], r1 = Rw[2], r2 = [-Rw[1][0], -Rw[1][1], -Rw[1][2]], tq = sub(T, o);
    _mm.set(k * r0[0], k * r0[1], k * r0[2], dot(r0, tq), k * r1[0], k * r1[1], k * r1[2], dot(r1, tq), k * r2[0], k * r2[1], k * r2[2], dot(r2, tq), 0, 0, 0, 1);
    const st = meshStaleS(m), a = Math.max(0, Math.min(1, (tS - m.t - st) / (meshDropS(m) - st)));   // 0 fresh .. 1 about to drop
    for (const x of [s.a, s.b]) { x.matrix.copy(_mm); x.matrixWorld.copy(_mm); }
    dsCol(id, false); s.a.material.color.copy(_col); s.b.material.color.copy(_col);
    m.op = m.vis * (0.5 - 0.35 * a);
    s.a.material.opacity = m.op; s.b.material.opacity = 0.14 * m.vis * (1 - a);
    s.a.visible = true; s.b.visible = manA < 1 && s.b.material.opacity > 0.01;
    if (m.vis >= 0.5) drawn.add(id);           // (mesh alone: below half faded in, the skeleton is drawn too)
  }
  for (const s of meshPool) if (!used.has(s)) { s.a.visible = s.b.visible = false; }
  S.meshDrawn = drawn.size;
  return drawn;
}

/* The stop zone in 3D: the four rays through the rectangle's corners, cut by the planes at the band's two heights
   (cut at 8 m when a ray does not reach a plane). */
function buildZone() {
  zoneDirty = false;
  if (!S.calib || !S.calib.Rw || !S.opt.zoneShow) { zoneLines.visible = zoneFill.visible = false; return; }
  const K = S.K, r = S.opt.zone, b = S.opt.band, C = toWorld([0, 0, 0]), Rw = S.calib.Rw;
  const at = (fu, fv, h) => {
    const d = [(fu * K.W - K.cx) / K.f, (fv * K.H - K.cy) / K.f, 1], D = unit([dot(Rw[0], d), dot(Rw[1], d), dot(Rw[2], d)]);
    let t = (h - C[2]) / D[2]; if (!(t > 0) || t > 8) t = 8; return add(C, mul(D, t));
  };
  const cs = [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]], lo = cs.map(([u, v]) => at(u, v, b[0])), hi = cs.map(([u, v]) => at(u, v, b[1]));
  const L = []; for (let i = 0; i < 4; i++) { const j = (i + 1) % 4; L.push(W3(lo[i]), W3(lo[j]), W3(hi[i]), W3(hi[j]), W3(lo[i]), W3(hi[i])); }
  zoneLines.geometry.setFromPoints(L); zoneLines.visible = true;
  zoneFill.geometry.setFromPoints([0, 1, 2, 0, 2, 3].map(i => W3(lo[i]))); zoneFill.visible = true;
}
const BOXG = new THREE.BoxGeometry(1, 1, 1), EDGEG = new THREE.EdgesGeometry(BOXG);
/* A 3D label: a sprite with its text drawn on a canvas 48 px high and 320, 448, 576, 704, 832 or 960 px wide (the
   narrowest the text fits, so the memory's "chair 3 · static · out of view 6 s" is not cut at 19 characters; review,
   7 Dec; 832 and 960 for a relabelled thing's longer name, 8 Dec), 0.72 m per 320 px, its left edge where a 320 px
   label's was. The canvas and its texture are made again only when the width class changes. S.labelCut counts texts
   still cut (wider than 960 px). */
const LABEL_W = [320, 448, 576, 704, 832, 960];
function makeLabel() {
  const c = document.createElement('canvas'); c.width = 320; c.height = 48;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
  sp.scale.set(0.72, 0.108, 1); sp.renderOrder = 10; sp.userData = { c, text: '' }; return sp;
}
function setLabel(sp, text, bg) {
  if (sp.userData.text === text) return;
  let c = sp.userData.c, g = c.getContext('2d'); g.font = '600 26px ui-monospace, Menlo, monospace';
  const tw = g.measureText(text).width + 20, cw = LABEL_W.find(x => x >= tw) || LABEL_W[LABEL_W.length - 1];
  if (tw > cw) S.labelCut = (S.labelCut || 0) + 1;
  if (c.width !== cw) {
    c = document.createElement('canvas'); c.width = cw; c.height = 48; sp.userData.c = c;
    sp.material.map.dispose(); sp.material.map = new THREE.CanvasTexture(c); sp.material.needsUpdate = true;
    sp.scale.set(0.72 * cw / 320, 0.108, 1); sp.center.set(0.5 * 320 / cw, 0.5);
    g = c.getContext('2d'); g.font = '600 26px ui-monospace, Menlo, monospace';
  }
  g.clearRect(0, 0, cw, 48);
  const w = Math.min(cw, tw); g.fillStyle = bg; g.fillRect(0, 0, w, 48); g.fillStyle = '#fff'; g.fillText(text, 10, 33);
  sp.material.map.needsUpdate = true; sp.userData.text = text; sp.userData.w = tw; sp.userData.cw = cw;
}
// hidden things in 3D (memory.md 9.2): [edge colour, edge opacity]; their boxes at opacity 0.03
const HIDDEN_LOOK = { occluded: [0xf59e0b, 0.35], out_of_view: [0x9ca3af, 0.25], missing: [0xf87171, 0.45] };
/* The things drawn in the 3D view now (their ids; for the tests). */
function thingsDrawn() { const out = []; for (const tr of S.objs) { const m = objMeshes.get(tr.id); if (m && m.box.visible) out.push(tr.eid || `${tr.name} ${tr.id}`); } return out; }
function drawObjects() {
  const tS = now() / 1000, live = new Set();
  for (const tr of S.objs) {
    let m = objMeshes.get(tr.id);
    if (!m) {
      m = { box: new THREE.Mesh(BOXG, new THREE.MeshStandardMaterial({ color: 0xc7ccd3, roughness: 0.8, transparent: true, opacity: 0.12, depthWrite: false })),
            edges: new THREE.LineSegments(EDGEG, new THREE.LineBasicMaterial({ color: 0x9fb7cc })), label: makeLabel() };
      scene.add(m.box, m.edges, m.label); objMeshes.set(tr.id, m);
    }
    const pos = tr.static ? tr.frozen : tr.pos, unseen = tS - tr.lastSeen > 1;
    for (const o of [m.box, m.edges]) { o.position.copy(W3(pos)); o.scale.set(tr.size[0], tr.size[2], tr.size[1]); }
    m.box.material.color.setHex(tr.static ? 0x4f6d86 : 0xc7ccd3); m.box.material.opacity = unseen ? 0.03 : 0.07;
    m.edges.material.transparent = true; m.edges.material.opacity = unseen ? 0.25 : 0.55; m.edges.material.color.setHex(tr.static ? 0x7fb2e5 : 0xe5e7eb);
    // object memory: a hidden thing drawn faint by why it is hidden (9.2), or not at all with "Hidden things in 3D" off
    const look = S.opt.memOn && HIDDEN_LOOK[tr.seen];
    if (look) { m.box.material.opacity = 0.03; m.edges.material.color.setHex(look[0]); m.edges.material.opacity = look[1]; }
    m.box.userData.id = tr.id;
    // a box mostly inside one already drawn (a vase in a houseplant) is not drawn again (with object memory: among
    // things in view only, so a hidden thing never hides one in view)
    const inView = o => !S.opt.memOn || !o.seen || o.seen === 'visible';
    const dup = inView(tr) && [...live].some(id => { const o = S.objs.find(x => x.id === id); return o && o.box && tr.box && inView(o) && iou(o.box, tr.box) > 0.5; });
    // a place lost at a webcam move (no tag): not drawn at all, its old place says nothing now (listed in the panel only)
    const off = (!!look && S.opt.memShow === 'off') || (S.opt.memOn && !!S.mem && S.mem.placeLost(tr));
    m.box.visible = m.edges.visible = !dup && !off;
    m.label.visible = !dup && !off && (S.opt.labels === 'always' || (S.opt.labels === 'hover' && S.hoverObj === tr.id));
    m.label.position.copy(W3([pos[0], pos[1], pos[2] + tr.size[2] / 2 + 0.12]));
    const say = S.opt.memOn && tr.eid ? `${thingName(tr)} · ${stateOf(tr)}${tr.seen && tr.seen !== 'visible' ? ` · ${SEEN_TEXT[tr.seen] || tr.seen} ${agoText(tS - tr.lastSeen)}` : ''}`
      : `${tr.name} ${tr.id} · ${tr.static ? (unseen ? 'static, remembered' : 'static') : stateOf(tr)}`;
    setLabel(m.label, say, tr.static ? 'rgba(51,78,104,.9)' : 'rgba(14,16,19,.8)');
    if (!dup) live.add(tr.id); else live.add(tr.id);
  }
  for (const [id, m] of objMeshes) if (!live.has(id)) { scene.remove(m.box, m.edges, m.label); m.box.material.dispose(); m.label.material.map.dispose(); m.label.material.dispose(); objMeshes.delete(id); }
  const red = S.zone.alert || !!(S.arm && S.arm.reachAlert());
  zoneLines.material.color.setHex(red ? 0xef4444 : 0xeab308); zoneFill.material.color.setHex(red ? 0xef4444 : 0xeab308); zoneFill.material.opacity = red ? 0.3 : 0.12;
  el.canvas.parentElement.classList.toggle('alert', red);
}

/* The fog starts beyond what is in the scene, so a big room or a YouTube hall is not faded away: the scene's extent is
   the 90th percentile of the scene points' distance from the webcam, or the farthest person or thing if farther, plus
   how far the 3D view's camera is from the webcam. Fog from 1.15 times that to twice that + 4 m (never nearer than the
   old 6 to 14 m), eased in over about a second so it does not pump. */
function updateFog() {
  const f = scene.fog; if (!S.calib || !S.calib.Rw) return;
  const camW = toWorld([0, 0, 0]);
  let ext = cloud && cloud.visible && S.cloudP90 > 0 ? S.cloudP90 : 0;
  for (const tr of S.tracks) for (const w of tr.j) if (w) ext = Math.max(ext, norm(sub(w, camW)));
  for (const o of viewObjs()) { const p = o.static ? o.frozen : o.pos; if (p) ext = Math.max(ext, norm(sub(p, camW))); }
  if (roomGroup && roomGroup.visible && S.room.stat && S.room.stat.p90Z > 0) ext = Math.max(ext, S.room.stat.p90Z / (S.room.live > 0 ? S.room.live : 1));   // the drawn room map
  ext += cam3.position.distanceTo(W3(camW));
  const near = Math.max(6, 1.15 * ext), far = Math.max(14, 2 * ext + 4);
  if (Math.abs(near - f.near) > 0.01 || Math.abs(far - f.far) > 0.01) { f.near += 0.05 * (near - f.near); f.far += 0.05 * (far - f.far); }
  S.fogNear = f.near; S.fogFar = f.far;
}
/* People in 3D failing at run time (a bug, a GPU result gone wrong): said in the status line, the world card and the
   HUD, and the view drops back to stick figures (the remembered choice is kept: the page tries it again next time).
   Display only: the arm's reach ring is computed before any of it, in loop3, from S.tracks. */
function peopleFail(e, where) {
  const was = peopleMode(), why = (e && e.message) || String(e);
  S.peopleErrs = (S.peopleErrs || 0) + 1; S.peopleErrT = now();
  if (was === 'stick') { S.peopleErr = `People in 3D: stick figures ${where} failed (${why}).`; return; }
  S.peopleErr = `People in 3D: ${was === 'mesh' ? 'Body mesh' : 'Depth skeleton'} stopped while ${where} (${why}); showing stick figures. Pick it again to retry.`;
  console.warn(S.peopleErr, e);
  S.opt.people = 'stick';
  try { dsTracks.clear(); S.dsHands = []; meshTracks.clear(); meshShowNone(); if (dsMesh) dsShow(false); } catch (e2) { /* the stick figures still draw */ }
  dirty = true;
  if (api) { api.status(S.peopleErr, true); if (api.peopleFallback) api.peopleFallback('stick', S.peopleErr); }
}
// (tests) make the People in 3D code throw: 'draw' (drawn in depth or mesh), 'drawAll' (also stick figures), 'frame'
export function testFault(f) { S.testFault = f || null; }
function drawPeople() {             // People in 3D: the round-14 mannequins (stick figures), the depth skeleton or body meshes
  if (S.testFault === 'drawAll' || (S.testFault === 'draw' && peopleMode() !== 'stick')) throw new Error('test: drawing failed');
  const ds = dsOn(), mesh = peopleMode() === 'mesh';
  const meshed = mesh ? meshDraw() : (meshShowNone(), null);
  if (ds) dsDraw(mesh && !S.opt.meshSkel ? meshed : null); else if (dsMesh) dsShow(false);
  const live = new Set(); let guessed = 0;
  if (!ds) for (const tr of S.tracks) {
    let m = mannequins.get(tr.id); if (!m) { m = new Mannequin(); mannequins.set(tr.id, m); }
    const body = completeBody(tr); m.update(body.J, body.inf); live.add(tr.id);
    if (body.inf.has(5) && body.inf.has(6)) guessed++;
  }
  if (!ds) S.shouldersGuessed = guessed;      // people seen head only: both shoulders guessed (for the read-out and the tests)
  for (const [id, m] of mannequins) if (!live.has(id)) { scene.remove(m.group); mannequins.delete(id); }
}
/* People memory: a grey see-through stick figure for each remembered person whose live track has ended, where the
   memory predicts them, in every People in 3D mode (stick figures, depth skeleton, body mesh): a remembered person has
   no depth samples or crop of their own to draw a skeleton or a mesh from. Live people are drawn as their mode says.
   Display only (S.ptracks is never read by a stop). */
function drawGhosts() {
  const gl = new Set(), tG = now() / 1000;
  if (S.opt.memPeople) for (const e of S.ptracks) {
    if (e.live != null) continue;
    const J = ghostJoints(e, tG); if (!J || !J.some(Boolean)) continue;
    let g = ghosts.get(e.pid); if (!g) { g = new Mannequin(true); ghosts.set(e.pid, g); }
    const body = completeBody({ j: J, sitting: false }); g.update(body.J, body.inf); gl.add(e.pid);
  }
  for (const [id, g] of ghosts) if (!gl.has(id)) { scene.remove(g.group); ghosts.delete(id); }
  S.ghostsN = gl.size;
}
function loop3() {
  if (!running3) return;
  raf = requestAnimationFrame(loop3);
  if (!el.visible()) return;
  const t = now();
  // the arm first: its tick computes the reach ring (the people stop) from S.tracks; nothing drawn below can hold it up
  if (S.arm) S.arm.tick(now() / 1000);
  try { drawPeople(); } catch (e) { peopleFail(e, 'drawing'); }      // display only: an error drops back to stick figures
  try { hdDraw(); } catch (e) { hdFail(e); }                       // display only: the head's facing off on an error
  try { drawGhosts(); } catch (e) { memFail('people', e); }          // display only: people memory off on an error
  if (zoneDirty) buildZone();
  drawObjects();
  wristTick();
  let up = -1;                       // the room map: new points swapped in, both layers placed (display only)
  try { up = mapUploads(); mapPlace(); } catch (e) { mapFail(e); }
  if (!userMovedView && S.calib && S.calib.Rw && S.frameN % 30 === 0) placeView();
  controls.update();
  updateFog();
  const tr = now();
  renderer.render(scene, cam3);
  // T.wRoomUp: the swap plus what this render took over a render with no upload (the GPU upload happens inside it)
  const rMs = now() - tr;
  if (up >= 0) { S.room.upMs = up + Math.max(0, rMs - (S.renderBase || 0)); rec('wRoomUp', S.room.upMs); }
  else S.renderBase = S.renderBase ? 0.9 * S.renderBase + 0.1 * rMs : rMs;
  rec('render', now() - t);
  if (now() - S.lastHud > 250) { S.lastHud = now(); hud(); }
}

/* ---------- readout ---------- */
const med = k => median(S.hist[k] || []);
// stats().memMs is memMean() (below), as the HUD: performance.now() moves in 0.1 ms steps here (the page is not
// cross-origin isolated), so a median of single frames is 0 or 0.1 ms whatever the cost; the mean of 90 frames is not
// the widest 3D label now: [its text's width, its canvas's width] in px (tests: the text is not cut)
const labelWidths = () => { let w = [0, 0]; for (const m of objMeshes.values()) if ((m.label.userData.w || 0) > w[0]) w = [Math.round(m.label.userData.w), m.label.userData.cw]; return w; };
const f1 = v => isFinite(v) ? v.toFixed(1) : '–';
export function stats() {
  const rate = S.depthRuns.length > 1 ? (S.depthRuns.length - 1) * 1000 / (S.depthRuns[S.depthRuns.length - 1] - S.depthRuns[0]) : NaN;
  return { pose: med('pose'), poseInf: med('poseInf'), depth: med('depth'), depthInf: med('depthInf'), depthEvery: S.opt.depthEvery,
           depthRate: rate, depthSize: isDP2(S.depthKind) ? [WORLD_MODELS.dp2.w, WORLD_MODELS.dp2.h] : DEPTH_SIZES[S.opt.depthSize], depthModel: S.depthKind || '-', depthName: depthName(), depthMem: isDP2(S.depthKind) && S.dpModel ? dp2Mem(S.dpModel) : 0, masks: med('masks'), lift: med('lift'), render: med('render'),
           tag: med('tag'), fps: api ? api.fps() : NaN, people: S.people.length, tracks: S.tracks.length, ep: S.ep, depthEp: S.depthEp,
           calib: S.calib && { ...S.calib, samples: S.calib.samples ? S.calib.samples.length : 0, Rw: undefined, o: undefined, corners: undefined, nrm: undefined },
           fit: S.fit, err: S.err, frames: S.frameN,
           objects: S.objs.length, staticN: S.objs.filter(o => o.static).length, objMs: med('objects'),
           graphKB: S.graph ? (JSON.stringify(S.graph).length / 1024).toFixed(1) : '0', zoneAlerts: S.zone.alerts || 0, zoneAlert: S.zone.alert, cloudN: S.cloudN || 0,
           cloudHeldN: S.cloudHeldN || 0, cloudP90: S.cloudP90 || 0, fog: [S.fogNear, S.fogFar], camSteady: camSteady(), camMoves: S.mot ? S.mot.moves : 0, camMotion: S.mot && S.mot.last,
           level: levelStats(),
           camShift: { x: Math.round(S.camShift.x), y: Math.round(S.camShift.y), seg: S.camShift.seg }, vidWH: S.vidWH, thingsDrawn: thingsDrawn(), memHidden: memHidden(),
           limited: S.tracks.reduce((n, t) => n + (t.limited || 0), 0), bars: S.bars || null, uiMask: S.uiMask || null, shouldersGuessed: S.shouldersGuessed || 0, poseRuns: S.poseRuns || 1, tilt: S.tiltInfo || null,
           epochs: { view: S.viewEpoch.n, cam: S.viewEpoch.cam, why: S.viewEpoch.why, calib: S.calibVersion, calibWhy: S.calibWhy, base: S.baseEpoch.n }, test: testHooks(),
           memOn: !!S.opt.memOn, memPeople: !!S.opt.memPeople, mem: S.opt.memOn && S.mem ? S.mem.stats() : null, memMs: memMean(), memMed: med('mem'), memP90: quant(S.hist.mem || [0], 0.9), memBorrowed: S.memBorrowN, poseAgeMs: S.poseT != null ? Math.round(now() - S.poseT) : null, memErr: S.memErr || null, memHeld: S.memHeldN || 0, memFails: S.memFailN || 0, memDead: S.memDead.people, labelCut: S.labelCut || 0, labelW: labelWidths(),
           fitBoxes: S.test.fitBoxes ? { ...S.test.fitBoxes } : null,
           ppl: { ...(S.opt.memPeople && S.pmem ? S.pmem.stats() : { n: 0, coasting: 0, relinked: 0, low: 0 }), lowNow: S.pplLow.length, ghosts: S.opt.memPeople ? S.ghostsN || 0 : 0 },
           peopleMode: peopleMode(), ds: med('ds'), dsTracks: dsTracks.size, dsHands: (S.dsHands || []).length, dsHandsOnWrist: (S.dsHands || []).filter(h => h.id != null).length,
           mannequins: [...mannequins.values()].filter(m => m.group.visible).length, dsBones: dsMesh && dsMesh.bA.visible ? dsMesh.nb : 0,
           headDir: { on: hdOn(), rays: hdMesh && hdMesh.ray.visible ? hdMesh.nr : 0, dots: hdMesh && hdMesh.dot.visible ? hdMesh.nd : 0, ms: med('hd'), err: S.hdErr || '' },
           ...meshStats(), roomMap: roomMapStats(), deskMap: deskMapStats() };
}
/* The depth model in the HUD and stats: its name, and the memory frames it runs with (Depth Pro 2). */
function depthName() { return !S.depthKind ? '-' : !isDP2(S.depthKind) ? 'Depth Anything V2 S' : S.dpModel && S.dpModel.b ? 'Depth Pro 2 B' : 'Depth Pro 2 S'; }
const depthTag = s => !isDP2(s.depthModel) ? '' : ` (${s.depthModel === 'dp2b' ? 'Pro 2 B' : 'Pro 2 S'}, ${s.depthMem} fr)`;
function meshStats() {
  const u = S.meshUpd || [], rate = u.length > 1 ? (u.length - 1) * 1000 / (u[u.length - 1] - u[0]) : 0, shown = S.meshDrawn || 0;
  return { meshState: S.meshState || 'off', meshWeights: meshRun ? meshRun.weights : '', meshNC: !!(meshRun && meshRun.nc), meshMs: med('meshPerson'), meshNet: med('meshNet'), meshBody: med('meshBody'),
           meshJob: med('meshJob'), meshCrop: med('meshCrop'), meshDrawn: peopleMode() === 'mesh' ? shown : 0, meshTracks: meshTracks.size, meshRate: rate, meshRateEach: shown ? rate / shown : 0,
           meshJobs: S.meshJobs || 0, meshErr: S.meshErr || '', meshFails: S.meshFails || 0, meshMsg: S.meshMsg || '',
           meshPaused: !!S.meshPaused && peopleMode() === 'mesh', meshShare: meshShareNow(), peopleErr: S.peopleErr || '', peopleErrs: S.peopleErrs || 0, handLines: S.handLineN || 0 };
}
export function calibText() {
  const c = S.calib, fit = S.fit;
  if (!S.loaded) return 'Loading…';
  if (!c) return `Looking for AprilTag 36h11 #0 (tag side ${(S.opt.tagSide * 100).toFixed(1)} cm)… ${S.tag.obs.length} sightings so far.${S.tag.rejected ? ` ${S.tag.rejected} lock(s) rejected (last: ${S.tag.why}).` : ''}`;
  const sc = !fit ? 'depth scale: waiting for a depth map' : fit.stale ? 'depth scale: held (too few table pixels visible)'
    : c.mode === 'tag' ? `depth scale fitted on ${fit.n} table pixels around the tag (${fit.terms === 2 ? 'scale and offset' : 'scale only'}), median error ${(100 * fit.err).toFixed(1)}%`
    : fit.how === 'tof' ? `depth scale and offset measured by the 8×8 depth sensor on ${fit.n} zones (${fit.terms === 2 ? 'scale and offset' : 'scale only'}), median error ${(100 * fit.err).toFixed(1)}%`
    : fit.how === 'model' ? `metric depth straight from Depth Pro 2 (its scale needs only the focal length: ${/^estimated/.test(c.fSrc) ? 'estimated by its focal network' : c.fSrc === 'assumed' ? 'ASSUMED until its focal network has run' : c.fSrc})`
    : fit.how === 'floor' ? `depth scale and offset fitted on ${fit.n} floor pixels in front of people's feet (camera ${tiltSay()}; its height from the feet at body-size scale), median error ${(100 * fit.err).toFixed(1)}%`
    : fit.how === 'person' ? `depth scale from body size (eyes ${EYE_M * 1000} mm, shoulders ${SHOULDER_M * 100} cm apart: adult averages, assumed)`
    : fit.how === 'objects' ? `depth scale from the typical sizes of ${S.objN || 'the'} thing(s) in view (a cup 10 cm, a book 23 cm, a teddy 30 cm…: assumed)`
    : fit.how === 'plane' ? `depth scale from the assumed height above that plane` : `depth scale from an assumed scene depth of ${ASSUMED_SCENE_Z} m (no plane found, nobody in view yet)`;
  if (c.mode === 'tag') return `Tag 36h11 #${c.id}, side ${(c.side * 100).toFixed(1)} cm, seen in ${c.n} frames: focal ${c.f.toFixed(0)} px (HFOV ${c.hfov.toFixed(1)}°) ${c.fMeasured ? 'from the tag' : `assumed (the tag is too square-on to measure it; tilt ${c.tilt.toFixed(0)}°)`}; camera ${c.camHeight.toFixed(2)} m above the tag plane, ${c.dist.toFixed(2)} m from the tag; corner reprojection ≤ ${c.rpe.toFixed(1)} px. ${sc}.`;
  const fov = c.fSrc === 'assumed' ? `HFOV ${c.hfov}° (assumed: Apple publishes no field of view for its cameras; a tag calibration is remembered for this camera)` : `HFOV ${c.hfov}° (${c.fSrc})`;
  const noDepth = S.flat ? ' No depth map yet: people are drawn flat at the distance their size gives.' : '';
  const ht = c.hFrom === 'typed' ? `camera ${c.hEst.toFixed(2)} m above the floor (ASSUMED: the typed height; people's feet did not give a steady one)` : c.hFrom === 'feet' ? `camera ${c.hEst.toFixed(2)} m above the floor (from people's size and where their feet are)` : c.hFrom === 'plane' ? `camera ${c.hEst.toFixed(2)} m above the plane found in the depth (at that scale)` : `camera ${S.opt.camH.toFixed(2)} m above the floor (assumed; set when nobody's feet are in view)`;
  return `No tag seen: ${fov}; ${ht}; plane ${c.plane}. ${sc}.${noDepth}${levelSay()} A printed tag on the table makes all of this measured.`;
}
function hud() {
  const s = stats(); s.memHidden = memHidden(); const every = s.depthEvery === 1 ? 'every frame' : `every ${s.depthEvery === 2 ? '2nd' : '3rd'} frame`;
  if (!S.hudFull) {                  // one line by default; a click on it shows every stage
    el.hud.textContent = [`${f1(s.fps)} fps · pose ${f1(s.pose)} · depth${depthTag(s)} ${f1(s.depth)} · masks ${f1(s.masks)} ms · ${s.people} ${s.people === 1 ? 'person' : 'people'} · ${s.objects} ${s.objects === 1 ? 'thing' : 'things'}${S.cloudN ? ` · ${(S.cloudN / 1000).toFixed(1)}k scene points` : ''}${s.memHidden ? ` · memory: ${s.memHidden} hidden` : ''}${S.opt.roomMap && s.roomMap.worker ? ` · map ${(s.roomMap.surface / 1000).toFixed(1)}k cells` : ''}  ▸`,
      ...roomHud(false),
      ...(meshLine(s, false) ? [meshLine(s, false)] : []),
      ...(S.arm ? [S.arm.hudLine(KP)] : []), ...(S.tof ? [`tof    ${S.tof.status()}`] : []),
      ...deskHud(), ...(S.opt.zoneShow && S.zone.alert ? [`zone   ALERT: ${S.zone.hits[0]} (display only)`] : [])].join('\n');
  } else el.hud.textContent = [
    `frame loop ${f1(s.fps)} fps`,
    `pose   ${f1(s.pose)} ms (${s.people} ${s.people === 1 ? 'person' : 'people'})`,
    `depth  ${f1(s.depth)} ms (inference ${f1(s.depthInf)}), ${every}, ${f1(s.depthRate)}/s, ${s.depthSize.join('×')}${s.depthModel === '-' ? '' : ` · ${s.depthName}${s.depthMem ? `, depth memory ${s.depthMem} frame${s.depthMem > 1 ? 's' : ''}` : ''}`}`,
    `masks  ${f1(s.masks)} ms (detector${s.depthEvery > 1 ? ', frames without depth' : ''})`,
    `lift   ${f1(s.lift)} ms${s.peopleMode !== 'stick' ? ` + depth skeleton ${f1(s.ds)} ms` : ''} · 3D render ${f1(s.render)} ms (CPU side)`,
    ...(meshLine(s, true) ? [meshLine(s, true)] : []),
    `things ${s.objects} (${s.staticN} static) · ${f1(s.objMs)} ms · graph ${s.graphKB} kB · webcam ${s.camSteady ? 'steady: still/moving judged in the image' : `moving (${S.mot.why}): judged in 3D`}`,
    ...memHud(s),
    `zone   ${!S.opt.zoneShow ? 'not shown' : S.zone.alert ? 'ALERT: ' + S.zone.hits[0] + (S.zone.hits.length > 1 ? ` +${S.zone.hits.length - 1}` : '') : 'clear'} (display only)`,
    ...(S.arm ? [S.arm.hudLine(KP)] : []),
    ...(S.tof ? [`tof    ${S.tof.status()}`] : []),
    `scene  ${S.cloudN || 0} points from the depth map${S.cloudHeldN ? ` + ${S.cloudHeldN} held behind people (faint)` : ''} (${S.opt.cloud ? 'on' : 'off'}) · fog from ${f1(S.fogNear)} m  ▾`,
    ...roomHud(true),
    ...deskHud(),
  ].join('\n');
  el.msg.textContent = (S.err ? 'Error: see the World view card. ' : '') + calibShort();
  if (el.calib) el.calib.textContent = (S.err ? S.err + ' ' : '') + (S.peopleErr ? S.peopleErr + ' ' : '') + (S.meshErr ? S.meshErr + ' ' : '') + calibText();
}
/* The HUD's mesh line: what it costs a person (the network and the body layer, GPU queue waits left out), how many are
   meshed and how often each is updated; or why it is not there. */
function meshLine(s, full) {
  if (S.peopleErr) return `people ${S.peopleErr}`;
  if (s.meshErr && S.opt.people !== 'stick' && peopleMode() !== 'mesh') return `mesh   OFF: ${s.meshErr}`;
  if (peopleMode() !== 'mesh') return '';
  if (s.meshPaused) return `mesh   paused: the arm is armed${full ? ' (mesh runs would slow its people stop)' : ''}; depth skeleton meanwhile`;
  if (s.meshState === 'waiting') return 'mesh   loads when the arm is idle (depth skeleton meanwhile)';
  if (s.meshState === 'loading') return `mesh   loading: ${s.meshMsg || 'InstantHMR'} (the depth skeleton meanwhile)`;
  const w = s.meshWeights === 'medium-commercial' ? 'medium-commercial' : 'medium, non-commercial weights', sh = Math.round(100 * s.meshShare);
  return full ? `mesh   InstantHMR ${w}: ${f1(s.meshMs)} ms a person (network ${f1(s.meshNet)} + body ${f1(s.meshBody)} for all at once), ${s.meshDrawn} meshed, up to ${S.opt.meshN} a frame, each updated ${f1(s.meshRateEach)}/s, GPU share ${sh}%${sh === 30 && S.opt.meshShare === 0.5 ? ' (pose tiles on)' : ''} · crops ${f1(s.meshCrop)} ms`
    : `mesh   ${f1(s.meshMs)} ms a person · ${s.meshDrawn} meshed · ${f1(s.meshRateEach)}/s each${s.meshNC ? ' (NC)' : ''}`;
}
/* The HUD's memory lines (9.2), full HUD: counts, gone in the last 10 min, people, the step's time, and a line when a
   cap is hit. The one-line HUD adds ' · memory: N hidden' (memHidden) when N > 0. */
function memHud(s) {
  const m = S.opt.memOn ? S.mem : null, c = m ? m.stats() : null, pp = s.ppl || { n: 0, coasting: 0 };
  if (!S.opt.memOn && !S.opt.memPeople) return ['memory off (things are forgotten as soon as they are not seen)'];
  const g10 = m ? m.summary(now() / 1000).counts.gone_10min : 0, n = m ? m.live.length : 0;
  const out = [`memory ${S.opt.memOn ? `${n} things (${c ? c.visible : 0} in view, ${c ? c.occluded : 0} behind, ${c ? c.out_of_view : 0} out of view, ${c ? c.missing : 0} missing${c && c.place_unknown ? `, ${c.place_unknown} place unknown` : ''}) · ${g10} gone (10 min)` : 'things off'} · people ${S.opt.memPeople ? `${pp.n} (${pp.coasting} hidden)` : 'off'} · ${memMean().toFixed(2)} ms a frame`];
  if (m && m.full) out.push(`memory FULL (${OM.LIVE_MAX} things): longest-hidden forgotten first`);
  if (S.opt.memPeople && S.pmem && S.pmem.full) out.push(`memory FULL (${PH.MAX} people): the oldest hidden person is forgotten first`);
  return out;
}
function memMean() { const h = S.hist.mem; return h && h.length ? h.reduce((a, b) => a + b, 0) / h.length : 0; }   // the memory steps' mean per frame (most frames have none)
function memHidden() { const c = S.opt.memOn && S.mem ? S.mem.stats() : null; return (c ? c.occluded + c.out_of_view + c.missing : 0) + (S.opt.memPeople && S.pmem ? S.pmem.stats().coasting : 0); }
function calibShort() {
  const c = S.calib, fit = S.fit;
  if (!S.loaded) return 'loading…';
  if (!c) return `looking for the tag (${S.tag.obs.length} sightings)`;
  const fs = !fit ? (S.flat ? 'no depth: people flat at their size distance' : 'depth: waiting') : fit.stale ? 'depth scale held' : c.mode === 'tag' ? `depth fit ${(100 * fit.err).toFixed(1)}% on ${fit.n} px`
    : fit.how === 'tof' ? `depth from the 8×8 sensor ${(100 * fit.err).toFixed(1)}% on ${fit.n} zones` : fit.how === 'model' ? (S.depthKind === 'dp2b' ? 'metric depth (Depth Pro 2 B)' : 'metric depth (Depth Pro 2 S, the smallest size)') : fit.how === 'floor' ? `depth fitted on the floor ${(100 * fit.err).toFixed(1)}%` : fit.how === 'person' ? 'scale from body size ASSUMED' : fit.how === 'objects' ? 'scale from object sizes ASSUMED' : fit.how === 'plane' ? 'depth from the assumed height' : `depth from an assumed ${ASSUMED_SCENE_Z} m`;
  if (c.mode === 'tag') return `tag #${c.id} · focal ${c.f.toFixed(0)} px ${c.fMeasured ? 'measured' : 'ASSUMED'} · camera ${c.camHeight.toFixed(2)} m above the plane · ${fs}`;
  const h = c.hFrom === 'typed' ? `camera ${c.hEst.toFixed(2)} m up ASSUMED` : c.hFrom === 'feet' ? `camera ${c.hEst.toFixed(2)} m up (from feet)` : c.hFrom === 'plane' ? `camera ${c.hEst.toFixed(2)} m up (plane)` : `camera ${S.opt.camH.toFixed(2)} m up ASSUMED`;
  return `no tag · ${h} · HFOV ${c.hfov}° ${c.fSrc === 'assumed' ? 'ASSUMED' : /^estimated/.test(c.fSrc) ? 'estimated' : 'remembered'} · plane ${S.plane.n ? 'from depth' : tiltOn() ? `tilted ${S.tilt.pitch.toFixed(0)}° (upright people)` : 'level, ASSUMED'} · ${fs}`;
}
export function setVisible(v) { if (v) { dirty = true; } }

/* For tests: the depth skeleton's state per track (bones locked, joints re-placed), a per-frame log of both sets of
   joints (round 14's and the depth skeleton's, world frame, mm), and the 3D view drawn now in a given people mode. */
export function dsInfo() {
  return [...dsTracks].map(([id, d]) => ({ id, depth: d.depth, zt: d.zt, frames: d.frames, fixed: d.fixed, fixB: [...d.fixB], miss: d.miss, locked: [...d.lk].map(v => (v > 0 ? +v.toFixed(3) : null)),
    joints: d.w.filter(Boolean).length, faded: d.fade.filter(Boolean).length, fade: d.fade.map(f => +f).join(''), meas: (d.meas || []).map(f => +f).join(''), legsHung: d.up || 0 }));
}
export function meshInfo(full) {
  const tS = now() / 1000;
  return [...meshTracks].map(([id, m]) => ({ id, runs: m.runs, shapeN: m.n, locked: m.n >= MESH_SHAPE_N, age: +(tS - m.t).toFixed(2), ms: +m.ms.toFixed(1), how: m.how, ratio: +m.ratio.toFixed(3), scale: +(m.sc || 1).toFixed(3), vis: +(m.vis || 0).toFixed(2), opacity: +(m.op || 0).toFixed(3),
    trans: m.trans ? [...m.trans].map(v => +v.toFixed(3)) : null, placed: m.Tc ? m.Tc.map(v => +v.toFixed(3)) : null, verts: m.verts ? m.verts.length / 3 : 0, ...(full ? meshDrawnSpan(m) : {}) }));
}
// (tests) of a mesh as drawn now: the share of its vertices inside the webcam's view (the clipping planes) and the
// lowest and highest of those above the floor (m)
function meshDrawnSpan(m) {
  if (!m.vShow || !m.Tc || !S.calib || !S.calib.Rw) return {};
  const V = m.vShow, c = m.sc || 1, p = new THREE.Vector3(); let n = 0, lo = Infinity, hi = -Infinity;
  for (let i = 0; i < V.length; i += 3) {
    const w = toWorld([c * V[i] + m.Tc[0], c * V[i + 1] + m.Tc[1], c * V[i + 2] + m.Tc[2]]); p.copy(W3(w));
    if (meshClip.some(pl => pl.distanceToPoint(p) < 0)) continue;
    n++; lo = Math.min(lo, w[2]); hi = Math.max(hi, w[2]);
  }
  return { inView: +(n / (V.length / 3)).toFixed(3), lowZ: n ? +lo.toFixed(3) : null, highZ: n ? +hi.toFixed(3) : null };
}
// (tests) the network session breaks under the running mesh, as a WebGPU device loss would: the next run throws
export function meshTestBreak() { if (!meshRun || !meshRun.net) return false; const s = meshRun.net; meshRun.net = { run: () => Promise.reject(new Error('test: the session broke')) }; api.lock.run(() => s.release()).catch(() => {}); return true; }
// a track's mesh joints (COCO order) in the floor frame, as drawn now (null without a mesh)
function meshJointsW(id) {
  const m = meshTracks.get(id); if (!m || !m.vShow || !m.Tc || !(m.op > 0) || S.meshPaused || !S.calib || !S.calib.Rw || now() / 1000 - m.t > meshDropS(m)) return null;
  const J = m.jShow, c = m.sc || 1; return COCO2MHR.map(k => toWorld([c * J[3 * k] + m.Tc[0], c * J[3 * k + 1] + m.Tc[1], c * J[3 * k + 2] + m.Tc[2]]));
}
export function dsLog(on) { if (on) { S.dsLogBuf = []; return true; } const b = S.dsLogBuf || []; S.dsLogBuf = null; return b; }
const mm = w => (w ? w.map(v => Math.round(v * 1000)) : null);
function dsLogFrame(ppl) {
  if (S.dsLogBuf.length > 5000) return;
  S.dsLogBuf.push({ n: S.frameN, t: Math.round(now()), fresh: S.dispFrame === S.frameN, ds: med('ds'), people: ppl.filter(p => p.track != null).map(p => {
    const tr = S.tracks.find(t => t.id === p.track), d = dsTracks.get(p.track);
    return { id: p.track, box: p.box.map(v => Math.round(v)), kp: Array.from(p.kp, (v, i) => (i % 3 === 2 ? Math.round(v * 100) / 100 : Math.round(v * 10) / 10)),
      j: tr ? tr.j.map(mm) : null, d: d ? d.w.map(mm) : null, fade: d ? d.fade.slice() : null,
      m: (() => { const J = meshJointsW(p.track); return J && J.map(mm); })(), mv: meshTracks.has(p.track) ? meshTracks.get(p.track).ver : -1,
      mo: meshTracks.has(p.track) ? +(meshTracks.get(p.track).op || 0).toFixed(3) : -1, mh: meshTracks.has(p.track) ? meshTracks.get(p.track).how : '',
      pm: (() => { const J = meshJointsW(p.track); return J && J.map(w => { const x = project(w); return x && x.map(v => Math.round(v)); }); })(),
      pj: tr ? tr.j.map(w => { const x = w && project(w); return x && x.map(v => Math.round(v)); }) : null, pd: d ? d.w.map(w => { const x = w && project(w); return x && x.map(v => Math.round(v)); }) : null };
  }) });
}
export function snap3d(mode) {
  if (!renderer) return null;
  const keep = S.opt.people; S.opt.people = mode;
  try { drawPeople(); controls.update(); renderer.render(scene, cam3); return renderer.domElement.toDataURL('image/png'); }
  finally { S.opt.people = keep; drawPeople(); dirty = true; }
}
