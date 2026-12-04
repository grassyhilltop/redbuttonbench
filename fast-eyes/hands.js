/* Fast Eyes: hands with fingers, MediaPipe HandLandmarker (Google, Apache-2.0) in the page: 21 landmarks per hand in
   the image and in metres (world landmarks, centred on the hand, axes like the camera's: x right, y down, z away).
   WASM fileset from jsDelivr (@mediapipe/tasks-vision 0.10.35, the last release without the usage logger that 1.0 and later
   post to Google every 60 s), model hand_landmarker.task (float16, 7.8 MB) from this site.
   Runs on WebGL (its "GPU" delegate), next to onnxruntime-web on WebGPU. */
const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35';
export const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
// one landmarker per camera: in VIDEO mode MediaPipe tracks hands from the previous frame, so the webcam and the wrist
// camera must not share one (the wrist frame would be searched inside the webcam's hand boxes)
const H = { lm: {}, ready: false, err: '', last: null, ms: NaN, times: [], lastTs: {} };

export async function init(onStatus = () => {}) {
  onStatus('Hands: loading MediaPipe (11.2 MB WASM, 7.8 MB model)…');
  const { FilesetResolver, HandLandmarker } = await import(`${MP}/vision_bundle.mjs`);
  const fs = await FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const make = delegate => HandLandmarker.createFromOptions(fs, { baseOptions: { modelAssetPath: 'models/hand_landmarker.task', delegate }, runningMode: 'VIDEO', numHands: 2,
    minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  for (const delegate of ['GPU', 'CPU']) {
    try { H.lm.main = await make(delegate); H.lm.wrist = await make(delegate); H.delegate = delegate; break; }   // one after the other (the loader uses globals)
    catch (e) { H.err = e.message || String(e); H.lm = {}; }
  }
  if (!H.lm.main || !H.lm.wrist) throw new Error(`MediaPipe did not start: ${H.err}`);
  H.ready = true; H.err = '';
  return { delegate: H.delegate };
}
/* One frame (a video or canvas): hands with image landmarks (pixels of that source), world landmarks (m) and side. */
export function detect(src, W, Hh, which = 'main') {
  if (!H.ready) return null;
  const lm = H.lm[which] || H.lm.main;
  let ts = performance.now(); if (ts <= (H.lastTs[which] || 0)) ts = H.lastTs[which] + 1; H.lastTs[which] = ts;    // timestamps must increase
  const t0 = performance.now();
  const r = lm.detectForVideo(src, ts);
  H.ms = performance.now() - t0; H.times.push(t0); while (H.times.length && t0 - H.times[0] > 2000) H.times.shift();
  const hands = (r.landmarks || []).map((lm, i) => ({
    side: r.handedness && r.handedness[i] && r.handedness[i][0] ? r.handedness[i][0].categoryName : '?',
    score: r.handedness && r.handedness[i] && r.handedness[i][0] ? r.handedness[i][0].score : 0,
    px: lm.map(p => [p.x * W, p.y * Hh]), world: (r.worldLandmarks && r.worldLandmarks[i] || []).map(p => [p.x, p.y, p.z]),
  }));
  if (which === 'main') H.last = hands;
  return hands;
}
export function stats() { return { ready: H.ready, ms: H.ms, rate: H.times.length > 1 ? (H.times.length - 1) * 1000 / (H.times[H.times.length - 1] - H.times[0]) : 0, hands: H.last ? H.last.length : 0, delegate: H.delegate, err: H.err }; }
export function last() { return H.last; }
/* Draw on a 2D canvas (pixels of the source it was detected on). */
export function draw2d(ctx, hands, k = 1, color = '#a7f3d0') {
  if (!hands) return;
  ctx.save(); ctx.lineWidth = 2 * k; ctx.strokeStyle = color; ctx.fillStyle = '#ecfdf5';
  for (const h of hands) {
    ctx.beginPath(); for (const [a, b] of HAND_EDGES) { ctx.moveTo(h.px[a][0], h.px[a][1]); ctx.lineTo(h.px[b][0], h.px[b][1]); } ctx.stroke();
    for (const p of h.px) { ctx.beginPath(); ctx.arc(p[0], p[1], 2.5 * k, 0, 7); ctx.fill(); }
  }
  ctx.restore();
}
