/* PicoSAM3 for Fast Eyes: a box (or a point) in a camera frame -> that object's mask, tight box, centroid and a confidence.

   OPTIONAL and UNTESTED ON THE ROBOT. Nothing in the pick loop (index.html, world.js, arm.js) uses this module yet; it is
   loaded only by picosam.html (the test bench) or by a caller that imports it. See INTEGRATION.md in the picosam
   scratch folder for the planned hook.

   Model: PicoSAM3 SAM3-student (1.37 M parameters) by Pietro Bonazzi, Nicola Farronato, Stefan Zihlmann, Haotong Qin and
   Michele Magno, "PicoSAM3: Real-Time In-Sensor Region-of-Interest Segmentation", IEEE Sensors Journal 2026;
   https://github.com/pbonazzi/picosam3 (code, Apache-2.0) and https://huggingface.co/pietrobonazzi/picosam3 (weights,
   tagged Apache-2.0; file PicoSAM3_SAM3_student_best.pt at revision af49e432, sha256 755019da...266d3). The student is
   distilled from Meta's SAM 3. models/picosam3.onnx is our export of that checkpoint (opset 17, input 'image'
   N x 3 x 96 x 96 float32, output 'logits' N x 1 x 96 x 96; BatchNorm folded, nothing else changed).

   How it works (the same steps as tiny-cua scripts/vlm/picosam3_eval.py, the 2 Dec reference):
     1. ROI: the box padded by 10 % of its width/height on each side, made square (side = the longer padded side,
        same centre), clamped to the image, truncated to whole pixels. A clamped ROI is not square; it is still
        resized to 96 x 96 (stretched), as the reference does. Pad 0.1 is also the best pad on Fast Eyes frames
        (6 Dec quality run: 0.0 cuts objects short, 0.2 and 0.3 leak), so there is no pad option.
     2. The ROI pixels (read 1:1 from the source) are resized to 96 x 96 with a JavaScript copy of Pillow's BILINEAR
        resampler (Pillow 13.0.0, libImaging/Resample.c: the triangle filter widened by the scale when shrinking,
        22-bit fixed point, two passes rounded to 8 bits in between, horizontal pass first unless the ROI is tall and
        narrow; see pilResize), so the crop is bit-exact with PIL; opts.resize = 'canvas' uses the browser's
        drawImage instead (faster for big ROIs, not bit-exact; masks move: IoU vs the exact path min 0.94 on camera-shaped
        frames, 0.79 on a 97 x 601 strip). Keep 'pil'.
     3. /255, ImageNet mean/std, CHW float32; one run per opts.maxBatch prompts.
     4. The 96 x 96 logits are bilinearly upsampled to the ROI size (align_corners = false, as torch) and thresholded
        at 0; area, tight box and centroid come from that mask at source resolution.

   API
     await load({ ort, lock, ep = 'webgpu', url = './models/picosam3.onnx', bytes, timeoutMs = 15000 })
         ort  = the onnxruntime-web global (1.31.1, ort.webgpu.min.js); lock = the page's GPU lock (FEOCR.GpuLock: run(fn)
         resolves to { value, waited }; every create/run/release goes through it). ep 'webgpu' falls back to 'wasm'
         (reported); ep 'wasm' uses only WASM. Returns { ep, fellBack, reasons, ms, url }. Errors are thrown.
         Overlapping load() calls run one after the other; each releases the session it replaces. On WebGPU a create or
         run that has STARTED (holds the lock) and takes longer than timeoutMs throws and lets the lock go; time spent
         waiting for the lock behind other models does not count, and the lock is never reset.
     await segment(source, prompt, opts)           -> one result
     await segmentMany(source, prompts, opts)      -> results, in model runs of opts.maxBatch prompts
         source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement | OffscreenCanvas | ImageBitmap | ImageData | VideoFrame
         prompt: { box: [x1, y1, x2, y2] } in source pixels (best: a detector box), or { point: [x, y], size } = the
                 square box of side `size` (source pixels, default 128) centred on the point. PicoSAM is a box-prompted
                 model: it segments the main object in the (padded) square, so a point only works when `size` is the
                 object's long side. For a click use promptAt(point, detectorBoxes) (the box under the click);
                 a fixed size is a last resort (6 Dec quality run, 54 boxes: mean mask-box IoU 0.86 with the object's
                 box, 0.33 with a fixed 128 px, 0.48 with 256 px, 0.46 at 1.5 x the object's size).
         opts:   { resize: 'pil' | 'canvas', maxBatch, keepMask: true }
                 maxBatch: prompts per model run. Default 1 on WebGPU (each larger batch size makes ORT keep its GPU
                 buffers for the life of the tab: ~50 MB in all at 1, ~170 MB at 4, ~610 MB at 16; batching saves only ~1.7 ms
                 per prompt), at most 16; default and at most 4 on WASM (a run holds the shared lock ~15 ms per prompt).
     Result: { box, from ('box' | 'point'), roi: [x1, y1, x2, y2] (x2, y2 exclusive), clamped, roiW, roiH,
               mask96 (Float32Array 96*96 logits, row-major), mask (Uint8Array roiW*roiH, 1 = object, over the ROI),
               area (mask pixels), bbox ([x1, y1, x2, y2] tight box of the mask, source pixels, x2/y2 exclusive; null if empty),
               centroid ([x, y] mean of the mask pixels' centres; null if empty), meanProb (mean sigmoid of the logits > 0 over
               the 96 x 96 cells, 0..1, a confidence; 0 if empty), ms (this prompt's share of the call: total / prompts),
               timing { wait, pre, run, post, total } for the whole call, ep, srcW, srcH }
     accept(result, detBox, { minProb = 0.70, minIoU = 0.75 })   detBox defaults to the prompt box of a box prompt
         -> { ok, meanProb, boxIoU, why }: the quality check to apply before using a mask (6 Dec quality run, 96 boxes:
         kept 62 of 73 good masks, 4 of 19 partial, 0 of 4 bad). When it fails, use the detector box (its centre).
     promptAt([x, y], boxes, size = 128) -> { box } of the smallest box in `boxes` ([x1, y1, x2, y2] or { box }) that
         contains the point, else { point, size }.
     drawMask(ctx, result, color = '#00c8ff', { alpha = 0.45, box = true, centroid = true, roi = false, lineWidth })
         draws in source-pixel coordinates (set the context's transform if the canvas is scaled).
     info(), release(), and _internals (roiOf, promptBox, crop96, pilResize, coeffs, boxIoU) for the tests.
   Calls are queued (one at a time inside this module) and the model run waits in the shared lock, so it is safe to call
   from several places; pre/post-processing yields to the event loop between prompts. */

const S = 96, PAD = 0.1, PREC = 22, ONE = 1 << PREC, HALF = 1 << (PREC - 1);
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const BATCH = { webgpu: { def: 1, max: 16 }, wasm: { def: 4, max: 4 } };
const now = () => performance.now();

class LocalLock {      // used only when no lock is passed (same contract as FEOCR.GpuLock)
  constructor() { this.tail = Promise.resolve(); }
  async run(fn) { const t0 = now(); let rel; const prev = this.tail; this.tail = new Promise(r => { rel = r; }); await prev; const waited = now() - t0; try { return { value: await fn(), waited }; } finally { rel(); } }
}

let M = null;                       // { ort, lock, sess, ep, url, inName, outName, ms, fellBack, reasons, timeoutMs }
let queue = Promise.resolve();      // segment calls and session releases, one at a time
let loadChain = Promise.resolve();  // load() and release(), one at a time

function fail(msg, cause) { const e = new Error(`PicoSAM: ${msg}`); if (cause) e.cause = cause; return e; }
const why = e => String(e && e.message || e).replace(/^PicoSAM: /, '');
const warn = what => e => console.warn(`PicoSAM: ${what} failed (${why(e)}).`);

/* Every create/run/release goes through the page's lock. On WebGPU the clock starts only once this call holds the lock
   (waiting behind the detector or a 100 MB model compile does not count). A step that then hangs rejects, and the lock
   is released the normal way when it does: other models never run inside the lock at the same time as ours. */
function locked(st, fn, what) {
  if (st.ep !== 'webgpu') return st.lock.run(fn);
  return st.lock.run(() => {
    let to;
    const t = new Promise((_, rej) => { to = setTimeout(() => rej(fail(`${what} started on WebGPU but did not finish within ${st.timeoutMs / 1000} s (a GPU hang?)`)), st.timeoutMs); });
    return Promise.race([Promise.resolve().then(fn), t]).finally(() => clearTimeout(to));
  });
}
/* Release a session after the calls already queued on it. */
function retire(m) {
  const p = queue.then(() => m.lock.run(() => m.sess.release()));
  queue = p.catch(warn(`releasing the old ${m.ep} session`));
  return p;
}

export function load(opts = {}) {
  const p = loadChain.then(() => loadNow(opts));
  loadChain = p.catch(() => {});
  return p;
}
async function loadNow({ ort, lock, ep = 'webgpu', url = './models/picosam3.onnx', bytes, timeoutMs = 15000 } = {}) {
  if (!ort || !ort.InferenceSession) throw fail('onnxruntime-web was not passed to load({ ort }). Load ort.webgpu.min.js (1.31.1) first.');
  if (!(timeoutMs > 0)) throw fail(`timeoutMs must be a number of milliseconds > 0 (got ${timeoutMs}).`);
  const t0 = now();
  if (!bytes) {
    let r;
    try { r = await fetch(url); } catch (e) { throw fail(`could not download the model ${url} (${why(e)}).`, e); }
    if (!r.ok) throw fail(`could not download the model ${url} (HTTP ${r.status}).`);
    bytes = new Uint8Array(await r.arrayBuffer());
  }
  const order = Array.isArray(ep) ? ep : ep === 'webgpu' ? (typeof navigator !== 'undefined' && navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']) : [ep];
  const reasons = [];
  if (ep === 'webgpu' && order[0] !== 'webgpu') reasons.push('webgpu: this browser has no WebGPU (navigator.gpu is missing)');
  for (const e of order) {
    const st = { ort, lock: lock || (M && M.lock) || new LocalLock(), ep: e, url, timeoutMs, sess: null };
    try {
      st.sess = (await locked(st, () => ort.InferenceSession.create(bytes, { executionProviders: [e], graphOptimizationLevel: 'all' }), `creating the PicoSAM session on ${e}`)).value;
      st.inName = st.sess.inputNames[0]; st.outName = st.sess.outputNames[0];
      const x = new Float32Array(3 * S * S);
      for (let i = 0; i < 2; i++) {     // warm-up (compiles the WebGPU kernels)
        const out = (await locked(st, () => st.sess.run({ [st.inName]: new ort.Tensor('float32', x, [1, 3, S, S]) }), `the first PicoSAM run on ${e}`)).value;
        const y = out[st.outName]; if (!y || y.dims.join() !== `1,1,${S},${S}`) throw fail(`unexpected output shape ${y && y.dims}`);
        for (const k in out) if (out[k].dispose) out[k].dispose();
      }
      st.ms = now() - t0; st.fellBack = e !== order[0] || reasons.length > 0; st.reasons = reasons;
      const old = M; M = st;        // swapped in only once it works; calls queued before keep the old session
      if (old && old.sess) retire(old).catch(() => {});   // warned in retire()
      return { ep: e, fellBack: st.fellBack, reasons, ms: Math.round(st.ms), url };
    } catch (err) {
      reasons.push(`${e}: ${why(err)}`);
      if (st.sess) st.lock.run(() => st.sess.release()).catch(warn(`releasing the failed ${e} session`));
    }
  }
  throw fail(`the model could not start (${reasons.join('; ')}).`);
}

export function info() { return M ? { ep: M.ep, url: M.url, ms: Math.round(M.ms), fellBack: M.fellBack, reasons: M.reasons, inputName: M.inName, outputName: M.outName, timeoutMs: M.timeoutMs } : null; }
export function release() {
  const p = loadChain.then(() => { const m = M; M = null; if (m && m.sess) return retire(m).catch(e => { throw fail(`releasing the ${m.ep} session failed (${why(e)}).`, e); }); });
  loadChain = p.catch(() => {});
  return p;
}

/* ---------- geometry ---------- */
function sourceSize(src) {
  if (typeof HTMLVideoElement !== 'undefined' && src instanceof HTMLVideoElement) return [src.videoWidth, src.videoHeight];
  if (typeof HTMLImageElement !== 'undefined' && src instanceof HTMLImageElement) return [src.naturalWidth, src.naturalHeight];
  if (typeof VideoFrame !== 'undefined' && src instanceof VideoFrame) return [src.displayWidth, src.displayHeight];
  if (src && typeof src.width === 'number' && typeof src.height === 'number') return [src.width, src.height];
  return [0, 0];
}
export function promptBox(p) {
  if (!p || typeof p !== 'object') throw fail('a prompt must be { box: [x1, y1, x2, y2] } or { point: [x, y], size }.');
  let b;
  if (p.box) b = p.box.map(Number);
  else if (p.point) { const s = Number(p.size ?? 128), [x, y] = p.point.map(Number); b = [x - s / 2, y - s / 2, x + s / 2, y + s / 2]; }
  else throw fail('a prompt must have a box or a point.');
  if (b.length !== 4 || !b.every(Number.isFinite)) throw fail(`the prompt box [${b.join(', ')}] is not four numbers.`);
  if (!(b[2] > b[0] && b[3] > b[1])) throw fail(`the prompt box ${JSON.stringify(b)} is empty (x2 must be > x1 and y2 > y1).`);
  return b;
}
/* A click -> a prompt: the smallest box that contains the point (the detector's box under the click), else a square. */
export function promptAt(pt, boxes = [], size = 128) {
  const [x, y] = pt.map(Number); let best = null, ba = Infinity;
  for (const o of boxes || []) {
    const b = o && (Array.isArray(o) ? o : o.box); if (!b || b.length < 4) continue;
    if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) { const a = (b[2] - b[0]) * (b[3] - b[1]); if (a > 0 && a < ba) { ba = a; best = b; } }
  }
  return best ? { box: best.slice(0, 4).map(Number) } : { point: [x, y], size };
}
export function boxIoU(a, b) {
  const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), i = iw * ih;
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i;
  return u > 0 ? i / u : 0;
}
/* The quality check from the 6 Dec run (96 Fast Eyes boxes, eye-scored): mean confidence and the mask's tight box against
   the detector box. Weak cases it catches: white things on the white desk, the two gripper jaws merged, large flat or
   half-hidden objects, thin frames, tall boxes whose square crop takes in a neighbour. For a point prompt pass the
   detector box; without one only meanProb is checked (the IoU against the click's square means nothing). */
export function accept(r, detBox, { minProb = 0.70, minIoU = 0.75 } = {}) {
  if (!r || !r.area || !r.bbox) return { ok: false, meanProb: 0, boxIoU: 0, why: 'empty mask' };
  const ref = detBox || (r.from === 'box' ? r.box : null), iou = ref ? boxIoU(r.bbox, ref) : null;
  const bad = [];
  if (!(r.meanProb >= minProb)) bad.push(`confidence ${r.meanProb.toFixed(2)} < ${minProb}`);
  if (iou !== null && !(iou >= minIoU)) bad.push(`mask box IoU ${iou.toFixed(2)} < ${minIoU} with the ${detBox ? 'detector' : 'prompt'} box`);
  return { ok: !bad.length, meanProb: r.meanProb, boxIoU: iou, why: bad.join('; ') };
}
/* picosam3_eval.roi_of with the source's own size. */
export function roiOf(box, W, H, pad = PAD) {
  let [x1, y1, x2, y2] = box; let w = x2 - x1, h = y2 - y1;
  x1 -= w * pad; y1 -= h * pad; w *= 1 + 2 * pad; h *= 1 + 2 * pad;
  const s = Math.max(w, h), cx = x1 + w / 2, cy = y1 + h / 2;
  const u = [cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2];
  const clamped = u[0] < 0 || u[1] < 0 || u[2] > W || u[3] > H;
  const roi = [Math.trunc(Math.max(0, u[0])), Math.trunc(Math.max(0, u[1])), Math.trunc(Math.min(W, u[2])), Math.trunc(Math.min(H, u[3]))];
  return { roi, clamped };
}

/* ---------- pixels ---------- */
let cv = null, cx = null;
function canvas2d(w, h) {
  if (!cv) {
    cv = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h });
    cx = cv.getContext('2d', { willReadFrequently: true });
  }
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return cx;
}
/* RGBA bytes of the ROI, 1:1 from the source (no resampling). */
function readRoi(src, roi) {
  const [x1, y1, x2, y2] = roi, w = x2 - x1, h = y2 - y1;
  if (typeof ImageData !== 'undefined' && src instanceof ImageData) {
    const out = new Uint8ClampedArray(w * h * 4), W = src.width;
    for (let y = 0; y < h; y++) out.set(src.data.subarray(((y1 + y) * W + x1) * 4, ((y1 + y) * W + x2) * 4), y * w * 4);
    return out;
  }
  const c = canvas2d(w, h);
  c.globalCompositeOperation = 'copy'; c.imageSmoothingEnabled = false;
  c.drawImage(src, x1, y1, w, h, 0, 0, w, h);
  return c.getImageData(0, 0, w, h).data;
}
/* Browser resize (opts.resize = 'canvas'): drawImage straight to 96 x 96 with high-quality smoothing. */
function canvasResize(src, roi) {
  const [x1, y1, x2, y2] = roi;
  if (typeof ImageData !== 'undefined' && src instanceof ImageData) {   // ImageData cannot be drawn scaled: go via a canvas
    const t = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(src.width, src.height) : Object.assign(document.createElement('canvas'), { width: src.width, height: src.height });
    t.getContext('2d').putImageData(src, 0, 0); src = t;
  }
  const c = canvas2d(S, S);
  c.globalCompositeOperation = 'copy'; c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
  c.drawImage(src, x1, y1, x2 - x1, y2 - y1, 0, 0, S, S);
  const d = c.getImageData(0, 0, S, S).data, out = new Uint8Array(S * S * 3);
  for (let i = 0, j = 0; i < S * S; i++, j += 4) { out[i * 3] = d[j]; out[i * 3 + 1] = d[j + 1]; out[i * 3 + 2] = d[j + 2]; }
  return out;
}

/* Pillow's resampling (libImaging/Resample.c, BILINEAR = triangle filter, support 1): coefficients per output pixel,
   normalised, then 22-bit fixed point; 8-bit rounding after each pass. */
const coefCache = new Map();
function coeffs(inSize, outSize) {
  const key = inSize * 65536 + outSize; let c = coefCache.get(key); if (c) return c;
  const scale = inSize / outSize, filterscale = Math.max(1, scale), support = filterscale;
  const ksize = Math.ceil(support) * 2 + 1, bounds = new Int32Array(outSize * 2), kk = new Float64Array(outSize * ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale, ss = 1 / filterscale;
    let xmin = Math.trunc(center - support + 0.5); if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5); if (xmax > inSize) xmax = inSize; xmax -= xmin;
    let ww = 0;
    for (let x = 0; x < xmax; x++) { let t = Math.abs((x + xmin - center + 0.5) * ss); const w = t < 1 ? 1 - t : 0; kk[xx * ksize + x] = w; ww += w; }
    for (let x = 0; x < xmax; x++) if (ww !== 0) kk[xx * ksize + x] /= ww;
    bounds[xx * 2] = xmin; bounds[xx * 2 + 1] = xmax;
  }
  const ki = new Float64Array(kk.length);
  for (let i = 0; i < kk.length; i++) ki[i] = kk[i] < 0 ? Math.trunc(-0.5 + kk[i] * ONE) : Math.trunc(0.5 + kk[i] * ONE);
  if (coefCache.size > 512) coefCache.clear();
  c = { ksize, bounds, k: ki }; coefCache.set(key, c); return c;
}
const clip8 = v => { v = Math.floor(v / ONE); return v < 0 ? 0 : v > 255 ? 255 : v; };
/* rgba (w x h, 4 channels) -> 96 x 96 RGB Uint8Array, bit-exact with PIL Image.resize((96, 96), BILINEAR).
   Pass order matters (8-bit rounding in between). Pillow 13 (ImagingResampleInner) resizes vertically first when
   (h - oh) > 0 and (h - oh) > 2 * (w - ow): a tall, narrow ROI, e.g. a box clamped at the left/right edge or a
   narrow image. Older Pillow always went horizontal first; the reference is pinned to 13.0.0 (provenance.json). */
export function pilResize(rgba, w, h, ow = S, oh = S) {
  const needH = w !== ow, needV = h !== oh;
  const ch = coeffs(w, ow), cvv = coeffs(h, oh);
  if (needV && (h - oh) > 2 * (w - ow) && h - oh > 0) {
    // vertical pass over all w columns -> w x oh (RGB), then the horizontal pass
    const tmp = new Uint8Array(w * oh * 3), { ksize, bounds, k } = cvv;
    for (let yy = 0; yy < oh; yy++) {
      const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], kb = yy * ksize;
      for (let xx = 0; xx < w; xx++) {
        let s0 = HALF, s1 = HALF, s2 = HALF;
        for (let y = 0; y < ymax; y++) { const p = ((y + ymin) * w + xx) * 4, kv = k[kb + y]; s0 += rgba[p] * kv; s1 += rgba[p + 1] * kv; s2 += rgba[p + 2] * kv; }
        const o = (yy * w + xx) * 3; tmp[o] = clip8(s0); tmp[o + 1] = clip8(s1); tmp[o + 2] = clip8(s2);
      }
    }
    if (!needH) return tmp;
    const out = new Uint8Array(ow * oh * 3), H = ch;
    for (let yy = 0; yy < oh; yy++) {
      const rowBase = yy * w * 3;
      for (let xx = 0; xx < ow; xx++) {
        const xmin = H.bounds[xx * 2], xmax = H.bounds[xx * 2 + 1], kb = xx * H.ksize;
        let s0 = HALF, s1 = HALF, s2 = HALF;
        for (let x = 0; x < xmax; x++) { const p = rowBase + (x + xmin) * 3, kv = H.k[kb + x]; s0 += tmp[p] * kv; s1 += tmp[p + 1] * kv; s2 += tmp[p + 2] * kv; }
        const o = (yy * ow + xx) * 3; out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2);
      }
    }
    return out;
  }
  let src = rgba, sw = w, stride = 4, rows = h, yoff = 0;
  if (needH) {
    const y0 = cvv.bounds[0], y1 = cvv.bounds[(oh - 1) * 2] + cvv.bounds[(oh - 1) * 2 + 1];
    rows = needV ? y1 - y0 : h; yoff = needV ? y0 : 0;
    const tmp = new Uint8Array(rows * ow * 3), { ksize, bounds, k } = ch;
    for (let yy = 0; yy < rows; yy++) {
      const rowBase = (yy + yoff) * w * 4;
      for (let xx = 0; xx < ow; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], kb = xx * ksize;
        let s0 = HALF, s1 = HALF, s2 = HALF;
        for (let x = 0; x < xmax; x++) { const p = rowBase + (x + xmin) * 4, kv = k[kb + x]; s0 += rgba[p] * kv; s1 += rgba[p + 1] * kv; s2 += rgba[p + 2] * kv; }
        const o = (yy * ow + xx) * 3; tmp[o] = clip8(s0); tmp[o + 1] = clip8(s1); tmp[o + 2] = clip8(s2);
      }
    }
    src = tmp; sw = ow; stride = 3;
  }
  const out = new Uint8Array(ow * oh * 3);
  if (!needV) {
    for (let i = 0; i < ow * oh; i++) { out[i * 3] = src[i * stride]; out[i * 3 + 1] = src[i * stride + 1]; out[i * 3 + 2] = src[i * stride + 2]; }
    return out;
  }
  const { ksize, bounds, k } = cvv;
  for (let yy = 0; yy < oh; yy++) {
    const ymin = bounds[yy * 2] - yoff, ymax = bounds[yy * 2 + 1], kb = yy * ksize;
    for (let xx = 0; xx < sw; xx++) {
      let s0 = HALF, s1 = HALF, s2 = HALF;
      for (let y = 0; y < ymax; y++) { const p = ((y + ymin) * sw + xx) * stride, kv = k[kb + y]; s0 += src[p] * kv; s1 += src[p + 1] * kv; s2 += src[p + 2] * kv; }
      const o = (yy * ow + xx) * 3; out[o] = clip8(s0); out[o + 1] = clip8(s1); out[o + 2] = clip8(s2);
    }
  }
  return out;
}
/* The 96 x 96 RGB crop of the ROI, as the model sees it before normalisation. */
export function crop96(src, roi, mode = 'pil') {
  if (mode === 'canvas') return canvasResize(src, roi);
  const w = roi[2] - roi[0], h = roi[3] - roi[1];
  return pilResize(readRoi(src, roi), w, h);
}
const LUT = MEAN.map((m, c) => { const t = new Float32Array(256); for (let u = 0; u < 256; u++) t[u] = Math.fround(Math.fround(Math.fround(u / 255) - Math.fround(m)) / Math.fround(STD[c])); return t; });
function normaliseInto(rgb, dst, off) {
  const P = S * S;
  for (let i = 0; i < P; i++) { dst[off + i] = LUT[0][rgb[i * 3]]; dst[off + P + i] = LUT[1][rgb[i * 3 + 1]]; dst[off + 2 * P + i] = LUT[2][rgb[i * 3 + 2]]; }
}

/* ---------- post-processing ---------- */
/* torch F.interpolate(bilinear, align_corners=False) index maps, float32 like torch's CPU kernel. */
function axis(out, inp) {
  const scale = Math.fround(inp / out), i0 = new Int32Array(out), i1 = new Int32Array(out), l = new Float32Array(out);
  for (let d = 0; d < out; d++) {
    let s = Math.fround(Math.fround(scale * (d + 0.5)) - 0.5); if (s < 0) s = 0;
    const a = Math.trunc(s); i0[d] = a; i1[d] = a < inp - 1 ? a + 1 : a; l[d] = Math.fround(s - a);
  }
  return { i0, i1, l };
}
function post(logits, roi, keepMask) {
  const [x1, y1, x2, y2] = roi, w = x2 - x1, h = y2 - y1;
  const ax = axis(w, S), ay = axis(h, S), row = new Float32Array(w), row2 = new Float32Array(w);
  const mask = keepMask ? new Uint8Array(w * h) : null;
  let area = 0, sx = 0, sy = 0, bx0 = w, by0 = h, bx1 = -1, by1 = -1;
  const lerpRow = (r, dst) => { const b = r * S; for (let x = 0; x < w; x++) { const lx = ax.l[x]; dst[x] = (1 - lx) * logits[b + ax.i0[x]] + lx * logits[b + ax.i1[x]]; } };
  let cache0 = -1, cache1 = -1;
  for (let y = 0; y < h; y++) {
    const r0 = ay.i0[y], r1 = ay.i1[y], ly = ay.l[y];
    if (r0 !== cache0) { lerpRow(r0, row); cache0 = r0; }
    if (r1 !== cache1) { lerpRow(r1, row2); cache1 = r1; }
    let rowHit = false;
    for (let x = 0; x < w; x++) {
      if ((1 - ly) * row[x] + ly * row2[x] > 0) {
        if (mask) mask[y * w + x] = 1;
        area++; sx += x; sy += y; rowHit = true;
        if (x < bx0) bx0 = x; if (x > bx1) bx1 = x;
      }
    }
    if (rowHit) { if (y < by0) by0 = y; by1 = y; }
  }
  let pn = 0, ps = 0;
  for (let i = 0; i < S * S; i++) if (logits[i] > 0) { pn++; ps += 1 / (1 + Math.exp(-logits[i])); }
  return { mask, area, bbox: area ? [x1 + bx0, y1 + by0, x1 + bx1 + 1, y1 + by1 + 1] : null,
           centroid: area ? [x1 + sx / area + 0.5, y1 + sy / area + 0.5] : null, meanProb: pn ? ps / pn : 0 };
}
const yieldNow = () => new Promise(r => (typeof scheduler !== 'undefined' && scheduler.yield ? scheduler.yield().then(r) : setTimeout(r, 0)));

/* ---------- segmentation ---------- */
export function segment(source, prompt, opts = {}) { return segmentMany(source, [prompt], opts).then(r => r[0]); }
export function segmentMany(source, prompts, opts = {}) {
  const p = queue.then(() => runMany(source, prompts, opts));
  queue = p.catch(() => {});
  return p;
}
async function runMany(source, prompts, { resize = 'pil', maxBatch, keepMask = true } = {}) {
  if (!M || !M.sess) throw fail('the model is not loaded: call load({ ort, lock }) first.');
  if (!Array.isArray(prompts) || !prompts.length) throw fail('segmentMany needs a non-empty array of prompts.');
  if (resize !== 'pil' && resize !== 'canvas') throw fail(`opts.resize must be 'pil' or 'canvas' (got ${JSON.stringify(resize)}).`);
  const lim = BATCH[M.ep] || BATCH.wasm;
  if (maxBatch == null) maxBatch = lim.def;
  else if (!(Number(maxBatch) >= 1)) throw fail(`opts.maxBatch must be a number >= 1 (got ${typeof maxBatch === 'string' ? JSON.stringify(maxBatch) : String(maxBatch)}).`);
  maxBatch = Math.min(lim.max, Math.floor(Number(maxBatch)));
  const t0 = now(), [W, H] = sourceSize(source);
  if (!(W > 0 && H > 0)) throw fail('the source has no pixels yet (a video before its first frame, or an image still loading).');
  const items = prompts.map(p => {
    const box = promptBox(p), { roi, clamped } = roiOf(box, W, H);
    if (roi[2] - roi[0] < 1 || roi[3] - roi[1] < 1) throw fail(`the box ${JSON.stringify(box.map(v => Math.round(v)))} is outside the ${W}x${H} image.`);
    return { box, roi, clamped, from: p.box ? 'box' : 'point' };
  });
  const st = M, { ort, ep } = st, B = S * S * 3, out = new Array(items.length);
  let pre = 0, run = 0, postMs = 0, wait = 0, lastYield = now();
  for (let c0 = 0; c0 < items.length; c0 += maxBatch) {
    const chunk = items.slice(c0, c0 + maxBatch);
    let n = chunk.length; if (ep === 'webgpu') { let q = 1; while (q < n) q <<= 1; n = q; }   // few distinct shapes on WebGPU
    const t1 = now(), x = new Float32Array(n * B);
    for (let i = 0; i < chunk.length; i++) {
      normaliseInto(crop96(source, chunk[i].roi, resize), x, i * B);
      if (now() - lastYield > 12) { await yieldNow(); lastYield = now(); }
    }
    const t2 = now(); pre += t2 - t1;
    let res, logits;
    try {
      res = await locked(st, () => st.sess.run({ [st.inName]: new ort.Tensor('float32', x, [n, 3, S, S]) }), 'a PicoSAM run');
      const y = res.value[st.outName];
      logits = new Float32Array(y.data.buffer.slice(y.data.byteOffset, y.data.byteOffset + chunk.length * S * S * 4));
    } catch (e) {
      throw fail(`the model run failed on ${ep} (${why(e)}).${ep === 'webgpu' ? ' Try load({ ep: \'wasm\' }).' : ''}`, e);
    } finally {
      if (res) for (const k in res.value) if (res.value[k].dispose) res.value[k].dispose();
    }
    const t3 = now(); run += t3 - t2 - res.waited; wait += res.waited;
    for (let i = 0; i < chunk.length; i++) {
      const it = chunk[i], m96 = logits.slice(i * S * S, (i + 1) * S * S);
      out[c0 + i] = { box: it.box, from: it.from, roi: it.roi, clamped: it.clamped, roiW: it.roi[2] - it.roi[0], roiH: it.roi[3] - it.roi[1],
                      mask96: m96, ...post(m96, it.roi, keepMask), ep, srcW: W, srcH: H };
      if (now() - lastYield > 12) { await yieldNow(); lastYield = now(); }
    }
    postMs += now() - t3;
  }
  const total = now() - t0, timing = { wait, pre, run, post: postMs, total };
  for (const r of out) { r.ms = total / out.length; r.timing = timing; }
  return out;
}

/* ---------- drawing ---------- */
const tint = new WeakMap();
export function drawMask(ctx, r, color = '#00c8ff', { alpha = 0.45, box = true, centroid = true, roi = false, lineWidth } = {}) {
  if (!r) return;
  const lw = lineWidth || Math.max(1.5, (r.srcW || 640) / 480);
  if (r.mask && r.area) {
    let t = tint.get(r);
    if (!t || t.color !== color) {
      const c = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(r.roiW, r.roiH) : Object.assign(document.createElement('canvas'), { width: r.roiW, height: r.roiH });
      const g = c.getContext('2d'), id = g.createImageData(r.roiW, r.roiH);
      for (let i = 0; i < r.mask.length; i++) if (r.mask[i]) id.data[i * 4 + 3] = 255;
      g.putImageData(id, 0, 0); g.globalCompositeOperation = 'source-in'; g.fillStyle = color; g.fillRect(0, 0, r.roiW, r.roiH);
      t = { color, c }; tint.set(r, t);
    }
    ctx.save(); ctx.globalAlpha = alpha; ctx.drawImage(t.c, r.roi[0], r.roi[1]); ctx.restore();
  }
  ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw;
  if (roi) { ctx.setLineDash([4 * lw, 3 * lw]); ctx.strokeRect(r.roi[0], r.roi[1], r.roiW, r.roiH); ctx.setLineDash([]); }
  if (box && r.bbox) ctx.strokeRect(r.bbox[0], r.bbox[1], r.bbox[2] - r.bbox[0], r.bbox[3] - r.bbox[1]);
  if (centroid && r.centroid) {
    const [x, y] = r.centroid, s = 6 * lw;
    ctx.strokeStyle = '#000'; ctx.lineWidth = lw * 2.5; ctx.beginPath(); ctx.moveTo(x - s, y); ctx.lineTo(x + s, y); ctx.moveTo(x, y - s); ctx.lineTo(x, y + s); ctx.stroke();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = lw; ctx.stroke();
  }
  ctx.restore();
}

export const _internals = { roiOf, promptBox, crop96, pilResize, coeffs, boxIoU, BATCH };
