/* Fast Eyes world view: InstantHMR body meshes (8 Dec). DISPLAY ONLY: the arm's people stop never reads this.

   InstantHMR (Naturalpad-studio, arXiv 2611.09195, Nov 2026) regresses one person's body from a 288x288 crop round
   their box: Meta's MHR body model's pose and shape parameters, its own camera translation and 70 2D keypoints. The
   "-fit1" graph also moves the pose onto those keypoints (one Levenberg-Marquardt step, in the graph). A second small
   graph, the MHR body layer, turns pose and shape into 70 joints and the 18,439-vertex mesh (pelvis-local, metres,
   camera axes: x right, y down, z forward). Both are the authors' official ONNX graphs, run on WebGPU through the
   page's ONNX Runtime and its one GPU queue (the lock), one person per call, so the pose and depth models' runs slot in
   between. Weights: SAM License; medium is also non-commercial (its training images), medium-commercial is not.

   This module only loads the graphs, cuts the crops and runs them; world.js picks the people, filters, places the
   meshes in the floor frame and draws them. */

export const HMR_FILES = {
  medium: { name: 'InstantHMR medium (fit1)', bytes: 83175072, nc: true,
            files: ['aa', 'ab', 'ac', 'ad'].map(p => `models/instanthmr-medium-fit1.onnx.part${p}`) },
  'medium-commercial': { name: 'InstantHMR medium-commercial (fit1)', bytes: 83175072, nc: false,
            files: ['aa', 'ab', 'ac', 'ad'].map(p => `models/instanthmr-medium-commercial-fit1.onnx.part${p}`) },
  body: { name: 'MHR body layer', bytes: 12676712, files: ['models/instanthmr-mhr-body.onnx'] },
  faces: { bytes: 221244, file: 'models/instanthmr-mhr-faces-u16.bin' },
};
export const HMR_CREDIT = 'Body mesh: InstantHMR (Naturalpad-studio; arXiv 2611.09195), SAM License; MHR body model Apache-2.0; uses SAM Materials.';
const S = 288;                       // crop side (the graphs' input)
const DET_TO_GT = 1 / 0.866;         // a detector's box enlarged to the benchmarks' person box (the authors' factor)
const CROP_SCALE = 0.9;              // the fit1 graph's crop scale (its crop_scales metadata)
export const NV = 18439, NJ = 70;
// COCO keypoint -> MHR-70 keypoint (the authors' mapping: wrists are 62 and 41, hips 9 and 10, knees 11, 12, ankles 13, 14)
export const COCO2MHR = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14];
const now = () => performance.now();

export class MeshRunner {
  constructor(api) {
    this.api = api; this.net = null; this.body = null; this.faces = null; this.weights = '';
    this.cv = document.createElement('canvas'); this.cv.width = this.cv.height = S;
    this.ctx = this.cv.getContext('2d', { willReadFrequently: true });
    this.dead = false;
  }
  /* Downloads and compiles both graphs on WebGPU (no CPU fallback: at about 30 ms a person on the CPU it would starve
     the frame loop); throws with a readable reason. */
  async load(weights, say) {
    const api = this.api, m = HMR_FILES[weights] || HMR_FILES.medium, b = HMR_FILES.body;
    if (!navigator.gpu) throw new Error('this browser has no WebGPU');
    if (!api.epOrder().includes('webgpu')) throw new Error('WebGPU is off on this page (backend set to WASM, or it failed earlier)');
    say(`downloading ${m.name} (${(m.bytes / 1e6).toFixed(0)} MB) and the ${b.name} (${(b.bytes / 1e6).toFixed(1)} MB)…`);
    await api.ensureRuntime();
    const [nb, bb, fr] = await Promise.all([api.fetchInto(m.files, m.bytes, m.name), api.fetchInto(b.files, b.bytes, b.name), fetch(HMR_FILES.faces.file)]);
    if (!fr.ok) throw new Error(`${HMR_FILES.faces.file.split('/').pop()}: HTTP ${fr.status}`);
    const fb = await fr.arrayBuffer();
    if (fb.byteLength !== HMR_FILES.faces.bytes) throw new Error('the mesh faces file has the wrong size');
    this.faces = new Uint16Array(fb);
    const ep = 'webgpu', opts = { executionProviders: [ep], graphOptimizationLevel: 'all' };
    say(`compiling ${m.name} for WebGPU (the first run compiles its shaders, about 1.5 s)…`);
    const mk = async (buf, what) => (await api.gpuGuard(ep, api.lock.run(() => api.ort.InferenceSession.create(buf, opts)), `creating the ${what} session`)).value;
    try {
      this.net = await mk(nb, m.name); this.body = await mk(bb, b.name);
      const feed = this.feeds(new Uint8Array(S * S * 3), [0, 0, 0.3], [0, 0, S, S], [1000, 640, 360]);
      for (let i = 0; i < 2; i++) {
        const o = (await api.gpuGuard(ep, api.lock.run(() => this.net.run(feed)), `first run of ${m.name}`)).value;
        await api.gpuGuard(ep, api.lock.run(() => this.body.run({ mhr_params: o.mhr_params, shape_params: o.shape_params })), `first run of the ${b.name}`);
      }
    } catch (e) { this.release(); throw e; }
    this.weights = weights; this.nc = m.nc; this.name = m.name;
  }
  feeds(img, cliff, box, cam) {
    const T = this.api.ort.Tensor;
    return { image: new T('uint8', img, [1, S, S, 3]), cliff_cond: new T('float32', Float32Array.from(cliff), [1, 3]),
             crop_box: new T('float32', Float32Array.from(box), [1, 4]), cam: new T('float32', Float32Array.from(cam), [1, 3]) };
  }
  /* The crop for a person box [x1, y1, x2, y2] in a W x H frame with focal length f (px), cut now (the frame's canvas is
     reused by the next frame): the box enlarged to the benchmarks' box, a square of 1.2 x (its longer side x 0.9) round
     its centre, resampled to 288 x 288 (black outside the frame), RGB bytes; plus the CLIFF vector (where the box is,
     as angles, and its size over f) and the square in frame pixels. As the authors' inference.py _crop. */
  crop(src, W, H, box, f) {
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2, size = Math.max(box[2] - box[0], box[3] - box[1]) * DET_TO_GT * CROP_SCALE;
    const side = 1.2 * size, ix1 = Math.floor(cx - side / 2), iy1 = Math.floor(cy - side / 2);
    const ix2 = Math.ceil(cx - side / 2 + side), iy2 = Math.ceil(cy - side / 2 + side);
    const c = this.ctx; c.fillStyle = '#000'; c.fillRect(0, 0, S, S);
    c.drawImage(src, ix1, iy1, ix2 - ix1, iy2 - iy1, 0, 0, S, S);   // a source square past the frame's edge is clipped, the rest stays black
    const px = c.getImageData(0, 0, S, S).data, img = new Uint8Array(S * S * 3);
    for (let i = 0, j = 0; i < S * S; i++, j += 4) { img[3 * i] = px[j]; img[3 * i + 1] = px[j + 1]; img[3 * i + 2] = px[j + 2]; }
    return { img, cliff: [Math.atan((cx - W / 2) / f), Math.atan((cy - H / 2) / f), size / f], box: [ix1, iy1, ix2 - ix1, iy2 - iy1], cam: [f, W / 2, H / 2] };
  }
  /* One person through the network (one lock turn): pose and shape parameters, translation (m, camera frame). */
  async runNet(c) {
    const t = now(), r = await this.api.gpuGuard('webgpu', this.api.lock.run(() => this.net.run(this.feeds(c.img, c.cliff, c.box, c.cam))), 'InstantHMR run');
    const o = r.value;
    return { params: Float32Array.from(o.mhr_params.data), shape: Float32Array.from(o.shape_params.data), trans: Float32Array.from(o.cam_trans.data),
             j2d: Float32Array.from(o.joints_2d.data), ms: now() - t - r.waited };
  }
  /* The body layer for B people in one call (one lock turn; it has a dynamic batch, and a call costs about the same for
     one person or three: it waits on the GPU a few times for its shape ops): per person 70 joints and the vertices,
     pelvis-local (m, camera axes). params: B x 204, shape: B x 45, packed. */
  async runBody(params, shape, B) {
    const T = this.api.ort.Tensor, t = now();
    const r = await this.api.gpuGuard('webgpu', this.api.lock.run(() => this.body.run({ mhr_params: new T('float32', params, [B, 204]), shape_params: new T('float32', shape, [B, 45]) })), 'MHR body run');
    const J = r.value.joints_3d.data, V = r.value.vertices.data, out = [];
    for (let i = 0; i < B; i++) out.push({ joints: J.slice(i * NJ * 3, (i + 1) * NJ * 3), verts: V.slice(i * NV * 3, (i + 1) * NV * 3) });
    return { out, ms: now() - t - r.waited };
  }
  release() {
    for (const s of [this.net, this.body]) if (s) this.api.lock.run(() => s.release()).catch(() => {});
    this.net = this.body = null; this.dead = true;
  }
}
