'use strict';
/* Fast Eyes OCR (version 2 of the demo). PP-OCRv5 mobile text detection + recognition on onnxruntime-web, the same
   runtime as the detector, called directly as two ONNX sessions so the page controls each stage (the PaddleOCR.js SDK,
   @paddleocr/paddleocr-js 0.4.2, only exposes detection + recognition together and bundles its own onnxruntime and
   OpenCV.js). Preprocessing follows PaddleOCR / PaddleX for PP-OCRv5:
   - recognition: BGR, resize to height H keeping the aspect ratio, (x/255 - 0.5)/0.5, right-padded with zeros to the
     batch width (at least 320 at H 48); greedy CTC over the model's dictionary (0 = blank, n+1 = space);
   - text detection (DB): BGR, ImageNet mean/std in PaddleOCR's channel order, sides rounded to multiples of 32
     (limit_type min, limit_side_len 64), probability map > 0.3, component box score >= 0.6, unclip ratio 1.5.
   Screen text is horizontal, so line boxes are axis-aligned rectangles (no rotated crops, no orientation classifier).
   Nothing here touches the network except the optional native reference on 127.0.0.1. */
(function (G) {
const DESTRUCTIVE = /\b(delete[sd]?|deleting|remove[sd]?|removing|purge[sd]?|erase[sd]?|discard(ed|s)?|destroy(ed|s)?|wipe[sd]?|drop(ped|s)?)\b/i;  // tinycua/guard/perception.py
const norm = t => (t || '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
const isDestructive = t => DESTRUCTIVE.test(t || '');
const now = () => performance.now();

/* One ONNX Runtime call at a time on the shared WebGPU / WASM backend; time spent waiting is reported. */
class GpuLock {
  constructor() { this.tail = Promise.resolve(); }
  async run(fn) {
    const t0 = now(); let release;
    const prev = this.tail; this.tail = new Promise(r => { release = r; });
    await prev; const waited = now() - t0;
    try { return { value: await fn(), waited }; } finally { release(); }
  }
  /* After a GPU call that never returned (a WebGPU hang the page gave up on), later calls must not queue behind it. */
  reset() { this.tail = Promise.resolve(); }
}

function roundHalfEven(v) { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); }
function nextPow2(n) { let p = 1; while (p < n) p <<= 1; return p; }

class Recognizer {
  constructor() {
    this.sess = null; this.dict = []; this.argmaxHead = true;
    this.cv = document.createElement('canvas'); this.ctx = this.cv.getContext('2d', { willReadFrequently: true });
    // crops from a GPU-held full-resolution frame (ImageBitmap) are drawn on a GPU canvas, so only the small strip of
    // crops is read back, never the whole 3456x2234 frame
    this.cvG = document.createElement('canvas'); this.ctxG = this.cvG.getContext('2d');
    this.buf = new Float32Array(0);
  }
  async load(ort, bytes, dictText, ep) {
    this.ort = ort; this.dict = dictText.split('\n'); if (this.dict[this.dict.length - 1] === '') this.dict.pop();
    this.sess = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' });
    this.ep = ep; this.outName = this.sess.outputNames[0];
  }
  /* Sort by target width, cut into batches of <= maxBatch, pad each batch to a width bucket (few distinct shapes on
     WebGPU). minW = PaddleOCR's 320 at height 48, scaled with H. */
  plan(boxes, H, maxBatch, minW, step, maxW) {
    const items = boxes.map((b, i) => {
      const w = Math.max(1, b[2] - b[0]), h = Math.max(1, b[3] - b[1]);
      return { i, b, tw: Math.max(1, Math.min(maxW, Math.ceil(H * w / h))) };
    }).sort((a, b) => a.tw - b.tw);
    const bucket = tw => tw <= minW ? minW : Math.min(maxW, Math.ceil(tw / step) * step);
    const out = []; let cur = null;
    for (const it of items) {                                   // a new batch when full or when the width bucket more than doubles
      const b = bucket(it.tw);
      if (!cur || cur.items.length >= maxBatch || b > 2 * cur.first) { cur = { items: [], first: b, W: b }; out.push(cur); }
      cur.items.push(it); cur.W = b;
    }
    return out;
  }
  /* Draw the crops of one batch into the canvas, one row of height H each, and fill the float tensor. */
  fill(src, bt, H, rows, gpu) {
    const W = bt.W, n = bt.items.length, plane = H * W, need = rows * 3 * plane;
    if (this.buf.length < need) this.buf = new Float32Array(need);
    const x = this.buf.subarray(0, need); x.fill(0);
    const cv = gpu ? this.cvG : this.cv, ctx = gpu ? this.ctxG : this.ctx;
    if (cv.width < W || cv.height < H * n) { cv.width = Math.max(cv.width, W); cv.height = Math.max(cv.height, H * n); }
    for (let j = 0; j < n; j++) { const { b, tw } = bt.items[j]; ctx.drawImage(src, b[0], b[1], b[2] - b[0], b[3] - b[1], 0, j * H, tw, H); }
    const px = ctx.getImageData(0, 0, W, H * n).data;
    for (let j = 0; j < n; j++) {
      const tw = bt.items[j].tw, base = j * 3 * plane;
      for (let y = 0; y < H; y++) {
        let p = ((j * H + y) * W) * 4, q = base + y * W;
        for (let k = 0; k < tw; k++, p += 4, q++) {            // BGR, (x/255 - 0.5)/0.5
          x[q] = px[p + 2] / 127.5 - 1; x[q + plane] = px[p + 1] / 127.5 - 1; x[q + 2 * plane] = px[p] / 127.5 - 1;
        }
      }
    }
    return x;
  }
  ctc(idx, prob, off, T, C) {
    const d = this.dict, nd = d.length; let s = '', last = 0, ps = 0, np = 0;
    for (let k = 0; k < T; k++) {
      let c, p;
      if (C) { let best = -1; c = 0; const o = (off + k) * C; for (let q = 0; q < C; q++) if (prob[o + q] > best) { best = prob[o + q]; c = q; } p = best; }
      else { c = idx[off + k]; p = prob[off + k]; }
      if (c !== last && c !== 0) { s += c <= nd ? d[c - 1] : ' '; ps += p; np++; }
      last = c;
    }
    return { text: s.trim(), conf: np ? ps / np : 0 };
  }
  /* Read boxes ([x0,y0,x1,y1] in src pixels) from src (canvas / bitmap). Returns texts in box order and timings. */
  async read(src, boxes, lock, { H = 48, maxBatch = 32, padPow2 = false, step = 160, maxW = 3200, minW = 0, fixedW = 0, gpuSource = false } = {}) {
    const res = new Array(boxes.length), t = { crop: 0, run: 0, wait: 0, decode: 0, batches: [] };
    if (!boxes.length) return { res, t };
    minW = minW || Math.max(32, Math.round(320 * H / 48 / 32) * 32);
    const plan = fixedW ? this.plan(boxes, H, maxBatch, fixedW, fixedW, fixedW) : this.plan(boxes, H, maxBatch, minW, step, maxW);
    for (const bt of plan) {
      const n = bt.items.length, rows = padPow2 ? nextPow2(n) : n;
      // the crop canvas and input buffer are shared, so they are filled and consumed while holding the lock
      const job = async () => {
        const a = now(), x = this.fill(src, bt, H, rows, gpuSource), tensor = new this.ort.Tensor('float32', x, [rows, 3, H, bt.W]), b = now();
        let o;
        try { o = await this.sess.run({ x: tensor }, this.argmaxHead ? ['idx', 'prob'] : [this.outName]); }
        catch (e) {
          if (!this.argmaxHead) throw e;
          this.argmaxHead = false;                                 // fall back to the softmax output
          o = await this.sess.run({ x: tensor }, [this.outName]);
        }
        return { o, crop: b - a, run: now() - b };
      };
      const r = await lock.run(job);
      const t2 = now(), o = r.value.o;
      if (this.argmaxHead) {
        const T = o.idx.dims[1];
        for (let j = 0; j < n; j++) res[bt.items[j].i] = this.ctc(o.idx.data, o.prob.data, j * T, T, 0);
      } else {
        const out = o[this.outName], T = out.dims[1], C = out.dims[2];
        for (let j = 0; j < n; j++) res[bt.items[j].i] = this.ctc(null, out.data, j * T, T, C);
      }
      const t3 = now();
      t.crop += r.value.crop; t.run += r.value.run; t.wait += r.waited; t.decode += t3 - t2;
      t.batches.push(`${n}${rows !== n ? '(' + rows + ')' : ''}×${H}×${bt.W}`);
    }
    return { res, t };
  }
}

class TextDetector {
  constructor() { this.sess = null; this.cv = document.createElement('canvas'); this.ctx = this.cv.getContext('2d', { willReadFrequently: true }); this.buf = new Float32Array(0); }
  async load(ort, bytes, ep) { this.ort = ort; this.sess = await ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: 'all' }); this.ep = ep; }
  size(sw, sh) {
    let r = 1; const mn = Math.min(sw, sh); if (mn < 64) r = 64 / mn;
    return [Math.max(32, roundHalfEven(sw * r / 32) * 32), Math.max(32, roundHalfEven(sh * r / 32) * 32)];
  }
  async detect(src, sw, sh, lock, { thresh = 0.3, boxThresh = 0.6, unclip = 1.5 } = {}) {
    const t = { pre: 0, run: 0, wait: 0, post: 0 };
    const [W, H] = this.size(sw, sh), A = W * H;
    const r = await lock.run(async () => {                         // shared canvas and buffer: fill and run under the lock
      const a = now();
      if (this.cv.width !== W || this.cv.height !== H) { this.cv.width = W; this.cv.height = H; }
      this.ctx.drawImage(src, 0, 0, sw, sh, 0, 0, W, H);
      const px = this.ctx.getImageData(0, 0, W, H).data;
      if (this.buf.length < 3 * A) this.buf = new Float32Array(3 * A);
      const x = this.buf.subarray(0, 3 * A);
      for (let i = 0, p = 0; i < A; i++, p += 4) {                 // channel order B, G, R with PaddleOCR's mean/std
        x[i] = (px[p + 2] / 255 - 0.485) / 0.229; x[i + A] = (px[p + 1] / 255 - 0.456) / 0.224; x[i + 2 * A] = (px[p] / 255 - 0.406) / 0.225;
      }
      const b = now();
      const o = await this.sess.run({ x: new this.ort.Tensor('float32', x, [1, 3, H, W]) });
      return { o, pre: b - a, run: now() - b };
    });
    const t2 = now();
    const prob = r.value.o[this.sess.outputNames[0]].data;
    const lines = dbBoxes(prob, W, H, thresh, boxThresh, unclip).map(b => {
      const s = [b[0] * sw / W, b[1] * sh / H, b[2] * sw / W, b[3] * sh / H].map(Math.round);
      return { box: [Math.max(0, s[0]), Math.max(0, s[1]), Math.min(sw, s[2]), Math.min(sh, s[3])], score: b[4] };
    }).filter(l => l.box[2] - l.box[0] >= 2 && l.box[3] - l.box[1] >= 2);
    sortLines(lines);
    t.pre = r.value.pre; t.wait = r.waited; t.run = r.value.run; t.post = now() - t2;
    return { lines, t, inW: W, inH: H };
  }
}

let LAB = new Int32Array(0), PAR = new Int32Array(0);
/* DB post-processing on axis-aligned components (8-connected), as PaddleOCR's boxes_from_bitmap for horizontal text. */
function dbBoxes(prob, W, H, thr, boxThr, unclip) {
  const A = W * H;
  if (LAB.length < A) { LAB = new Int32Array(A); PAR = new Int32Array((A >> 1) + 2); }
  const lab = LAB; lab.fill(0, 0, A);
  let parent = PAR, next = 1;
  const find = a => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  const unite = (a, b) => { a = find(a); b = find(b); if (a !== b) { if (a < b) parent[b] = a; else parent[a] = b; } };
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const i = row + x;
      if (prob[i] <= thr) continue;
      let l = 0;
      const left = x > 0 ? lab[i - 1] : 0;
      const ul = y > 0 && x > 0 ? lab[i - W - 1] : 0, up = y > 0 ? lab[i - W] : 0, ur = y > 0 && x < W - 1 ? lab[i - W + 1] : 0;
      for (const n of [left, ul, up, ur]) if (n) { if (!l) l = n; else if (n !== l) unite(l, n); }
      if (!l) { if (next >= parent.length) { const p2 = new Int32Array(parent.length * 2); p2.set(parent); PAR = parent = p2; } parent[next] = next; l = next++; }
      lab[i] = l;
    }
  }
  const bx = new Map();
  for (let y = 0; y < H; y++) for (let x = 0, i = y * W; x < W; x++, i++) {
    const l = lab[i]; if (!l) continue;
    const r = find(l); let b = bx.get(r);
    if (!b) bx.set(r, b = [x, y, x, y]);
    else { if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; }
  }
  const out = [];
  for (const b of bx.values()) {
    if (out.length >= 1000) break;
    const w = b[2] - b[0], h = b[3] - b[1];
    if (Math.min(w, h) < 3) continue;
    let s = 0;
    for (let y = b[1]; y <= b[3]; y++) for (let x = b[0], i = y * W + b[0]; x <= b[2]; x++, i++) s += prob[i];
    const score = s / ((w + 1) * (h + 1));
    if (score < boxThr) continue;
    const d = w * h * unclip / (2 * (w + h));
    if (Math.min(w, h) + 2 * d < 5) continue;
    out.push([b[0] - d, b[1] - d, b[2] + d, b[3] + d, score]);
  }
  return out;
}

function sortLines(lines) {                                     // PaddleOCR's sorted_boxes: top to bottom, then left to right
  lines.sort((a, b) => a.box[1] - b.box[1] || a.box[0] - b.box[0]);
  for (let i = 0; i < lines.length - 1; i++) for (let j = i; j >= 0; j--) {
    if (Math.abs(lines[j + 1].box[1] - lines[j].box[1]) < 10 && lines[j + 1].box[0] < lines[j].box[0]) { const t = lines[j]; lines[j] = lines[j + 1]; lines[j + 1] = t; }
    else break;
  }
  return lines;
}

/* Pixel hash of a rectangle of the frame (RGBA as Uint32), two 32-bit lanes plus the size. */
function hashRect(u32, FW, x0, y0, x1, y1) {
  let h1 = 0x811c9dc5 | 0, h2 = 0x27d4eb2f | 0;
  for (let y = y0; y < y1; y++) {
    for (let i = y * FW + x0, e = y * FW + x1; i < e; i++) {
      const v = u32[i]; h1 = Math.imul(h1 ^ v, 16777619); h2 = Math.imul(h2 + v, 0x85ebca6b); h2 ^= h2 >>> 15;
    }
  }
  return `${(h1 >>> 0).toString(36)}.${(h2 >>> 0).toString(36)}.${x1 - x0}x${y1 - y0}`;
}
/* Box padded by pad px and widened to a g-px grid, so a box that jitters by a pixel keeps the same crop and hash. */
function snapBox(b, pad, g, FW, FH) {
  return [Math.max(0, Math.floor((b[0] - pad) / g) * g), Math.max(0, Math.floor((b[1] - pad) / g) * g),
          Math.min(FW, Math.ceil((b[2] + pad) / g) * g), Math.min(FH, Math.ceil((b[3] + pad) / g) * g)];
}
function padBox(b, pad, FW, FH) {
  return [Math.max(0, Math.floor(b[0] - pad)), Math.max(0, Math.floor(b[1] - pad)), Math.min(FW, Math.ceil(b[2] + pad)), Math.min(FH, Math.ceil(b[3] + pad))];
}

class LabelCache {
  constructor(max = 4096) { this.m = new Map(); this.max = max; this.hits = 0; this.misses = 0; }
  get(k) { const v = this.m.get(k); if (v === undefined) { this.misses++; return undefined; } this.m.delete(k); this.m.set(k, v); this.hits++; return v; }
  put(k, v) { this.m.set(k, v); if (this.m.size > this.max) this.m.delete(this.m.keys().next().value); }
  clear() { this.m.clear(); this.hits = this.misses = 0; }
}

/* Per-tile change test for the background page read: a read is due when a 32 px tile differs from the frame the last
   read used. Exact (screens): a hash of every pixel of the tile. Tolerant (webcam): a 4x4 grid of mean grey levels per
   tile, changed when the mean difference is over 4 levels or any cell is over 24, so camera noise does not count. */
class TileDiff {
  constructor(T = 32) { this.T = T; this.cur = null; this.ref = null; this.FW = 0; this.FH = 0; this.tolerant = false; }
  update(u32, FW, FH, tolerant = false) {
    const T = this.T, nx = Math.ceil(FW / T), ny = Math.ceil(FH / T), per = tolerant ? 16 : 1;
    if (!this.cur || this.FW !== FW || this.FH !== FH || this.tolerant !== tolerant) {
      this.cur = tolerant ? new Float32Array(nx * ny * 16) : new Uint32Array(nx * ny); this.ref = null;
      this.FW = FW; this.FH = FH; this.nx = nx; this.ny = ny; this.tolerant = tolerant;
      this.cnt = tolerant ? new Float32Array(nx * ny * 16) : null;
    }
    const cur = this.cur;
    if (!tolerant) {
      cur.fill(0x811c9dc5);
      for (let y = 0; y < FH; y++) {
        const ty = (y / T) | 0, row = y * FW;
        for (let tx = 0; tx < nx; tx++) {
          let h = cur[ty * nx + tx]; const e = Math.min(FW, (tx + 1) * T);
          for (let i = row + tx * T, end = row + e; i < end; i++) h = Math.imul(h ^ u32[i], 16777619);
          cur[ty * nx + tx] = h;
        }
      }
      return;
    }
    const cnt = this.cnt; cur.fill(0); cnt.fill(0);
    const q = T / 4;
    for (let y = 0; y < FH; y++) {
      const ty = (y / T) | 0, cy = ((y % T) / q) | 0, row = y * FW;
      for (let x = 0; x < FW; x++) {
        const v = u32[row + x], g = ((v & 255) * 77 + ((v >>> 8) & 255) * 150 + ((v >>> 16) & 255) * 29) >> 8;
        const k = ((ty * nx + ((x / T) | 0)) * per) + cy * 4 + (((x % T) / q) | 0);
        cur[k] += g; cnt[k]++;
      }
    }
    for (let k = 0; k < cur.length; k++) cur[k] /= Math.max(1, cnt[k]);
  }
  tileChanged(i) {
    if (!this.tolerant) return this.cur[i] !== this.ref[i];
    let s = 0, m = 0;
    for (let k = i * 16; k < i * 16 + 16; k++) { const d = Math.abs(this.cur[k] - this.ref[k]); s += d; if (d > m) m = d; }
    return s / 16 > 4 || m > 24;
  }
  changed() {
    if (!this.cur) return 0;
    const n = this.nx * this.ny; if (!this.ref) return n;
    let c = 0; for (let i = 0; i < n; i++) if (this.tileChanged(i)) c++;
    return c;
  }
  markRead(snapshot) { if (snapshot && this.cur && snapshot.length === this.cur.length) this.ref = snapshot; }
  snapshot() { return this.cur ? this.cur.slice() : null; }
  total() { return this.cur ? this.nx * this.ny : 0; }
}

/* Optional native reference: Apple Vision behind scripts/ocr_web/vision_helper.py on 127.0.0.1. */
class NativeRef {
  constructor(url = 'http://127.0.0.1:8781') { this.url = url; this.ok = false; this.engine = ''; this.busy = false; }
  async probe() {
    try {
      const ctl = new AbortController(), to = setTimeout(() => ctl.abort(), 2000);
      const r = await fetch(this.url + '/health', { signal: ctl.signal }); clearTimeout(to);
      const j = await r.json(); this.ok = !!j.ok; this.engine = j.engine || '';
    } catch (e) { this.ok = false; this.err = e.message || String(e); }
    return this.ok;
  }
  async read(rgba, w, h, regions, mode = 'each') {
    const hdr = new TextEncoder().encode(JSON.stringify({ w, h, regions, mode, workers: 4 }));
    const body = new Uint8Array(4 + hdr.length + rgba.length);
    new DataView(body.buffer).setUint32(0, hdr.length, true); body.set(hdr, 4); body.set(rgba, 4 + hdr.length);
    const t0 = now();
    const r = await fetch(this.url + '/read', { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body });
    const j = await r.json(); j.wall_ms = now() - t0;
    if (!j.ok) throw new Error(j.error || 'native reference failed');
    return j;
  }
  async save(name, obj) {
    const r = await fetch(`${this.url}/save?name=${encodeURIComponent(name)}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(obj) });
    return r.json();
  }
}

function stats(arr) {
  if (!arr.length) return { med: NaN, p99: NaN, max: NaN };
  const s = Float64Array.from(arr).sort();
  return { med: s[s.length >> 1], p99: s[Math.min(s.length - 1, Math.ceil(0.99 * s.length) - 1)], max: s[s.length - 1] };
}

G.FEOCR = { DESTRUCTIVE, norm, isDestructive, GpuLock, Recognizer, TextDetector, LabelCache, TileDiff, NativeRef,
            hashRect, snapBox, padBox, sortLines, stats, nextPow2 };
})(window);
