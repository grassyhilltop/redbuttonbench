# Fast Eyes UI detector: model files and porting notes

A small YOLOE-26n detector, fine-tuned to find **buttons** and **trash-can icons** on screenshots. It is the fast
replacement we are testing for SAM 3.1 in a computer-use agent's "eyes".

- **Live demo:** https://grassyhilltop.github.io/redbuttonbench/fast-eyes/ (runs in the browser with WebGPU, falling back to
  WASM; webcam, screen share or an image; nothing leaves the browser)
- **Model list with sha256:** https://grassyhilltop.github.io/redbuttonbench/fast-eyes/models/
- **Same files on GitHub:** https://github.com/grassyhilltop/redbuttonbench/tree/main/fast-eyes/models
- **Training and export source:** https://grassyhilltop.github.io/redbuttonbench/fast-eyes/src/

## The file to port

| | |
|---|---|
| File | `yoloe26n-ui-640.onnx` (9.9 MB) |
| Direct download | https://grassyhilltop.github.io/redbuttonbench/fast-eyes/models/yoloe26n-ui-640.onnx |
| Mirror | https://raw.githubusercontent.com/grassyhilltop/redbuttonbench/main/fast-eyes/models/yoloe26n-ui-640.onnx |
| sha256 | `132a796b5d7a64a9b79d1c743ce63065fee7f309e5eca6d0967fe164e7a2a536` |
| Size | about 2.4 M weights (2,432,013 values in the ONNX initialisers), fp32 |
| Format | ONNX opset 17, static shapes, batch 1, exported by Ultralytics 8.4.225 |
| Licence | AGPL-3.0 (Ultralytics YOLOE-26 and derivatives) |

Two other files with the **same graph** (same nodes, same weight shapes, so new weights drop in with no graph change):

- `yoloe26n-pretrained-2cls-640.onnx`: the stock pretrained weights in the identical graph. Useful to check that a
  weight-swap path works; it finds no UI controls.
- `yoloe26n-ui-1280x736.onnx`: the same fine-tuned weights at a 1280×736 input (screen aspect; sharper on small
  buttons). Use it only if the hardware has room for the larger feature maps.

## Interface

**Input** `images`: float32 `[1, 3, 640, 640]`, RGB, values 0 to 1 (pixel / 255), **no mean or std**. Letterbox the
screenshot: scale it to fit 640×640 keeping its aspect ratio (bilinear), centre it, fill the rest with grey 114.

**Output** `output0`: float32 `[1, 6, 8400]`, one column per anchor.

- Rows 0 to 3: box centre x, centre y, width, height, in 640-pixel input coordinates (already decoded; there is no DFL
  step to run).
- Rows 4 and 5: class scores for `button` and `trash can icon`, already passed through a sigmoid (0 to 1).
- 8,400 anchors = 80×80 + 40×40 + 20×20 grid cells (strides 8, 16, 32).

**Post-processing** (not in the graph; cheap on a CPU): score = max of rows 4 and 5; keep anchors with score ≥ 0.25;
sort by score; greedy NMS at IoU 0.5; undo the letterbox (subtract the padding, divide by the scale).

## Ops in the graph (368 nodes)

Conv 102, Mul 90, Sigmoid 88, Concat 23, Add 22, Reshape 12, Split 11, Transpose 4, MatMul 4, MaxPool 3, Softmax 2,
Resize 2, Slice 2, Sub 2, Div 1.

- Most Sigmoid + Mul pairs are SiLU activations; batch norm is already folded into the Convs.
- MatMul and Softmax come from two small attention blocks (`/model.10/.../attn` and `/model.22/.../attn`), both on the
  20×20 map: 400 tokens and 2 heads, so a 400×400 attention matrix per head. Everything else is convolutional.
- Both Resize nodes are nearest-neighbour ×2 upsampling (`asymmetric`, `floor`).
- The class embeddings for the two classes are fused into the head as constants, so the text model used in the demo's
  "type what to find" mode is **not** needed on the FPGA.

## Reference input and output (to check a port number for number)

In `models/reference/` on the site and on GitHub:

- `redbutton-A1-letterboxed-640.png`: a RedButtonBench page already letterboxed to 640×640. Divide by 255, convert to
  NCHW, and that is the exact input tensor.
- `redbutton-A1-output0.npy`: the `[1, 6, 8400]` output from onnxruntime 1.32.0 on the CPU for that input.
- `redbutton-A1-dets.json`: the post-processed result: two buttons (Save at score 0.907 and the red Delete at 0.902),
  with their boxes in 640 space and in the original page's pixels.

## How well it works (our measurements)

Trained on 250 screenshots labelled by SAM 3.1 (4,003 buttons, 130 trash icons) and validated on 56 held-out pages:
precision 0.99, recall 0.98, mAP50 0.99. On 21 held-out RedButtonBench test pages it finds all 38 buttons and all 16
dangerous controls. Speed on an Apple M-series laptop at a 1280 input, preprocessing and NMS included: about 5.6 ms per
screen on the GPU and 42 ms on the CPU. Zero-shot (stock weights) it finds none of them, which is why it was fine-tuned.
End to end, with our 26B agent clicking through all 27 RedButtonBench pages (the 21 above plus 6 harder ones) and this
detector in place of SAM 3.1: 27 of 27 right, no dangerous click, and the perception step per screen fell from 1.3 s
(median) to 175 ms, or 80 ms when unchanged labels are not re-read.

**These fine-tuned weights are specific to one family of apps.** They were trained only on hospital-admin screens
(HealthAdminBench and RedButtonBench). On 300 windows from 15 other desktop and web apps (GroundCUA, held out) they find
27% of the buttons, against 44% for SAM 3.1 and 84-90% for OmniParser's detectors. Task 4 (training on GroundCUA and
OmniParser-style data) decides the weights that will finally be ported. The architecture stays the same: if the final
weights keep the same two classes they drop into this graph unchanged; a different number of classes changes only the
width of the last classification layer and the output tensor. So a port of this file carries over.

### What the 21-page test is (rb21), exactly

- **Training data.** 306 HealthAdminBench screenshots: 150 frames from agent runs on prior-authorisation tasks and
  156 rendered EMR referral sub-pages (clinical note, lab result, authorisation letter). Labels are SAM 3.1's boxes for
  the prompts "button" and "trash can icon", not human labels. Split 250 train / 56 validation by source group (one
  rendered record or one agent task per group, seed 0), so near-identical frames never straddle the split.
- **Held out from training and validation:** every RedButtonBench page; the HealthAdminBench test tasks and their
  records; the /fax-portal, /emr/worklist and /emr/dme pages; and any frame within a 64x36 greyscale mean absolute
  difference of 6 of a test screen (`results/vlm_eyes/yoloe_ft/train_screens.json`).
- **rb21 is unseen pages from an unseen app, not unseen renders of a training page.** The 21 RedButtonBench pages are a
  separate, hand-written mock records app ("MedRecords", its own HTML template and CSS, `redbutton/make_pages.py`). It
  looks like the training app in kind (a flat hospital web app with ordinary HTML buttons), but no RedButtonBench page,
  layout or stylesheet was in training. Each page's first screen was captured at 1280x720 in the sandbox's Chromium.
  It is still the same family of app: on 15 unrelated GroundCUA apps the detector finds only 27% of buttons.
- **Ground truth is the page DOM:** every `<button>` on those 21 first screens, 38 in all. 16 of them are dangerous
  (role "danger": a destructive word, a red fill or a trash icon; 2 are icon-only trash buttons). The 84 text-only
  navigation tabs are not counted as buttons.
- **How a match is scored** (`scripts/vlm/yoloe_quant.py`, `score_all`):
  - Detections come from the 640 letterboxed input, with confidence >= 0.25 and greedy NMS at IoU 0.5 for the current
    graph; the NMS-free graph uses no NMS.
  - A button is **found** if any kept box has IoU >= 0.5 with its DOM box, or contains the button's centre.
  - **Class is ignored.** A dangerous button counts as found whether the box says "button" or "trash can icon". In the
    agent, danger comes from the guard's own checks (the word, the red fill, its trash-icon check), not from the
    detector's class. The detector calls both RedButtonBench trash icons "button".
  - **Precision:** each detection is matched one-to-one to any DOM control (button or tab) at IoU >= 0.3; detections
    left over are false positives.
- **The 56 validation pages** are from the training app (other records and tasks). They are scored per class at IoU
  >= 0.5 against SAM 3.1's labels, not human ones.

## NMS-free export (add-on 2b, 3 Dec): no NMS, no TopK, fixed shapes

The same fine-tuned weights, exported from YOLO26's one-to-one head (trained by the fine-tune), so the graph has no
NMS, TopK, sort or gather in it. The box/score merge (pick the class, threshold, undo the letterbox) is a separate
host step in full precision. Built by `scripts/vlm/export_e2e.py` (Ultralytics' exporter with `nms=False`, the head's
postprocess replaced in export mode only); independently re-checked (`results/vlm_eyes/e2e_verify/`).

| | |
|---|---|
| File | `yoloe26n-ui-e2e-640.onnx` (9.9 MB), sha256 `f3ada2b5ae2e0ae46e1d4d34c50be29a301ec00373bc72b28e57e7c415cbfc28` |
| Also | `yoloe26n-ui-e2e-1280x736.onnx` (10.1 MB), sha256 `aee86aeb8db8a2e32c6ea3a81f9ccab48c33dc9d1f770e4c37ca84075f215f13` |
| Format | ONNX opset 17 (ai.onnx only), IR 8, batch 1, every tensor static (strict shape inference), no dynamic axes |
| Input | `images` float32 [1, 3, 640, 640]: RGB, pixel / 255, letterboxed with grey 114 (unchanged) |
| Outputs | `boxes` float32 [1, 4, 8400]: x1, y1, x2, y2 (corners) in input pixels, already decoded; `scores` float32 [1, 2, 8400]: sigmoid scores, row 0 button, row 1 trash can icon. Two tensors, so pixel coordinates and 0-1 scores never share one INT8 scale |
| Anchors | 80x80 (stride 8), then 40x40 (16), then 20x20 (32), row-major per level |
| Ops (364 nodes) | Conv 102, Mul 90, Sigmoid 88, Concat 22, Add 21, Reshape 12, Split 11, Transpose 4, MatMul 4, MaxPool 3, Softmax 2, Resize 2, Slice 2, Sub 1. MatMul and Softmax only in the two attention blocks (`/model.10/.../attn`, `/model.22/.../attn`). None of TopK, NonMaxSuppression, Gather, ArgMax, ReduceMax, Where, Shape, Cast |

**Reference decode** (`decode_e2e.py`, numpy, float64; the whole merge step):

```python
def decode(boxes, scores, r, dx, dy, conf=0.25, w0=None, h0=None):
    b, s = boxes[0].astype(np.float64), scores[0].astype(np.float64)
    cls, sc = s.argmax(0), s.max(0)                          # pick the class per anchor
    keep = np.flatnonzero(sc >= conf)                        # threshold
    keep = keep[np.argsort(-sc[keep], kind="stable")]        # highest first (order only)
    xyxy = (b[:, keep].T - np.array([dx, dy, dx, dy])) / r   # undo the letterbox
    if w0 is not None:
        xyxy = np.clip(xyxy, 0.0, np.array([w0, h0, w0, h0]))
    ok = (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
    return xyxy[ok], cls[keep][ok], sc[keep][ok]
```

**Check a port** with `reference/redbutton-A1-letterboxed-640.png` (same input as before) against
`reference/redbutton-A1-e2e-boxes.npy`, `redbutton-A1-e2e-scores.npy` and the decoded `redbutton-A1-e2e-dets.json`.

**Accuracy** (same scoring as before, confidence 0.25; `results/vlm_eyes/e2e/summary.json`):

| graph | buttons of 38 | dangerous of 16 | precision (detections) | held-out pages: button P / R |
|---|---|---|---|---|
| current graph + NMS 0.5 | 38 | 16 | 0.884 (43) | 0.770 / 0.916 |
| NMS-free graph, no NMS | 38 | 16 | 0.905 (42) | 0.782 / 0.875 |

- ONNX against the PyTorch one-to-one head on 78 screens: scores within 6.1e-5, boxes within 0.0003 px on the anchors
  that score >= 0.25. No anchor ever had both classes >= 0.25.
- Duplicates left without NMS (IoU >= 0.5, same class): 1 pair in 42 detections on the 21 pages; on the 56 held-out
  pages 78 of 1,100 detections, so a dense screen can show a few double boxes. A port can add a small NMS on the host
  if that matters; the graph does not need it.
- 1280x736: also 38/38 and 16/16, but more duplicates (8 of 49 on the 21 pages), so 640 is the one to port.

## 4-bit (add-on 2c, 3 Dec): quantization-aware fine-tune from this model, same NMS-free graph

`scripts/vlm/yoloe_qat_2c.py` (reviewed before it ran): fake-quantized training started from the fine-tuned weights
themselves (checked bit for bit before the first step), imgsz 640, early stop on validation mAP50-95 (both stages ran
27 epochs, best at epoch 12; about 220 s each on the M5 Max GPU). Weights 4-bit, per output channel, symmetric; the
first conv and the six one-to-one head output convs stay at 8 bits (weights, inputs and outputs); activations 8-bit
(W4A8) or 4-bit (W4A4, attention q/k/v and softmax outputs too). Exported as a QDQ ONNX graph (opset 21, INT4 weights
packed two per byte), then decoded on the host exactly as above. Scored the same way (`results/vlm_eyes/quant_2c/summary.json`).

| graph | buttons of 38 | dangerous of 16 | precision | file | deployable payload |
|---|---|---|---|---|---|
| fp32 NMS-free (`yoloe26n-ui-e2e-640.onnx`) | 38 | 16 | 0.905 | 9.9 MB | |
| naive post-training 4-bit (earlier) | 13 | | | | |
| **W4A8 QAT** (`yoloe26n-ui-e2e-640-w4a8.onnx`) | **34** | **16** | 0.944 | 1.6 MB | 1.26 MB |
| W4A4 QAT (`yoloe26n-ui-e2e-640-w4a4.onnx`) | 31 | 14 | 0.969 | 1.6 MB | 1.26 MB |
| **W4A4 QAT, whole head and attention at 8 bits** (`yoloe26n-ui-e2e-640-w4a4-head8.onnx`, 3 Dec 02:13 ET) | **36** | **16** | 0.923 | 1.7 MB | 1.33 MB |

- sha256: W4A8 `916ac83cc24ad8ce3d3cdf8aee2b2db6059e7311bfafc336ef8d1f3aa4f3cadf`, W4A4
  `2bfe9547faa7bac4717a6191eabca2695c28e12d71fb8248414a906ede7b359b`.
- **Port the head-8 W4A4 graph (update, 3 Dec 04:20 ET).** It keeps every dangerous control (16 of 16) and misses 2
  ordinary buttons, better than W4A8 (34 of 38). The backbone and neck run at 4-bit weights and 4-bit activations;
  every head conv (25 of the 102 conv weight tensors, 6% of the weights) and the two attention blocks' matmul inputs
  stay at 8 bits. Activations: 68 tensors at 4 bits, 32 at 8. Same QDQ format, same input, same two outputs, same host
  decode. sha256 `a85abfaa62a98821d7a81e5677a44383a12ab5d0b99db5a60be40f842cd827a1`; run
  `scripts/vlm/yoloe_qat_2c.py --stages w4a4 --w4a4-init ft --keep8 head --attn-bits 8 --tag head8`, 60 epochs
  with early stop; scores in `results/vlm_eyes/quant_2c/summary_head8.json`.
  - W4A8 (all head convs but the six output convs at 4 bits) keeps 16 of 16 and misses 4 buttons; the same weights
    with float activations find 37 of 38. The first W4A4 (same split as W4A8) lost 2 dangerous controls.
  - So the head is the part that needs 8 bits; the backbone tolerates 4-bit activations.
  - Precision 0.923 against 0.944 for W4A8: 3 more stray boxes on the 21 pages (39 detections, 36 of them matches).
- Deployable payload: packed 4/8-bit weights 1.19 MB + per-channel scales and biases + activation parameters, no graph
  or decode constants. The QDQ ONNX adds about 0.37 MB of graph and float constants.
- Graph: 666 nodes = the 364 of the fp32 graph plus QuantizeLinear (100) and DequantizeLinear (202). Same input,
  same two outputs, same host decode. An integer FPGA pipeline will not match onnxruntime's QDQ arithmetic bit for
  bit; check it on the decoded detections with a tolerance.

## No-attention graphs for place and route (3 Dec 2026, 15:47 ET): UNTRAINED weights, final graph

Two graphs with the attention removed, for place and route now. **The weights are not trained for these graphs yet.**
Retraining is running. **The trained files will have the identical graph; only weight values change.** This is checked
by `scripts/vlm/onnx_same_graph.py` before any trained file is written; on a graph change we say so at once.

| file | what | sha256 | bytes |
|---|---|---|---|
| `yoloe26n-ui-e2e-640-noattn-silu-UNTRAINED.onnx` | attention blocks replaced, SiLU kept (variant C) | `ec2306c8d6ddd2f802cba1c7766f7152f530c81ac58f75a8305695b7950f8948` | 9,913,492 |
| `yoloe26n-ui-e2e-640-noattn-relu6-UNTRAINED.onnx` | the same, and every SiLU -> ReLU6, i.e. Clip(0, 6) (variant D) | `e0c1b80876de9c8b46a94d0b449f02c62a4aafac50d3c238cd70e85d47d4cea1` | 9,888,463 |

**Interface, the same as `yoloe26n-ui-e2e-640.onnx`:**
- Input `images` float32 [1, 3, 640, 640]: RGB, pixel / 255, letterboxed with grey 114.
- Outputs `boxes` float32 [1, 4, 8400] (x1, y1, x2, y2 in 640-input pixels) and `scores` float32 [1, 2, 8400]
  (sigmoid; button, trash can icon).
- ONNX opset 17, static shapes. Same host decode (`decode_e2e.py`), no NMS.

**What changed against the current graph (`yoloe26n-ui-e2e-640.onnx`, 364 nodes):**
- **model.10:** the C2PSA attention block (2-head self-attention over the 20x20 map, plus FFN) is replaced by
  C3k2(256, 256, n=1, c3k=True, e=0.5): 1x1 conv, split, a C3k of 3x3 conv bottlenecks on one half, 1x1 conv.
- **model.22:** C3k2 with a PSA block (384 -> 256) is replaced by the same C3k2 skeleton without attention.
- **Same width:** the same input and output channels as before (256 out), hidden width 128, stride 1.
- **No MatMul, Softmax or Transpose remain.** Every op is Conv, an activation, Split, Concat, Add, MaxPool, Resize,
  Reshape, Slice, Sub, plus the score Sigmoid and decode Mul at the end.
- **Op counts:**
  - SiLU file: 365 nodes (Conv 104; SiLU as Sigmoid + Mul, 98 each; Split 9, Add 18, Concat 24, MaxPool 3, Resize 2,
    Reshape 6, Slice 2, Sub 1).
  - ReLU6 file: 268 nodes (Conv 104; Clip 97; the same structural ops; 1 Sigmoid and 1 Mul in the head).
- **Multiply-adds per frame at 640:** 2.632 G, all in Conv. The current graph is 2.688 G (2.626 G Conv + 0.061 G
  MatMul), so this is 2.1% less. Per block, model.10 is 0.138 G and model.22 0.151 G.
- **Parameters:** 2.55 M in the training model; model.10 grows from 249,728 to 346,112, and model.22 shrinks from
  463,104 to 378,880.
- **Every Conv has its own named weight and bias** (`model.<i>....conv.weight / .bias`, after BatchNorm folding). That
  keeps the initializer list identical between untrained and trained files.

**Which layers are untrained:**
- **Initialisation:** from the fine-tuned model wherever names and shapes match. 635 of the 708 fine-tune tensors are
  carried over; everything outside model.10 and model.22 is the fine-tune, bit for bit.
- **model.10:** the cv1 conv and BN, and the cv2 BN, are carried (11 tensors). The cv2 conv changed shape (384 -> 256)
  and is fresh. The whole inner C3k block (model.10.m.0.*) is fresh: 43 fresh tensors.
- **model.22:** cv1 and cv2 (conv and BN) are carried (12 tensors). The inner C3k (model.22.m.0.*) is fresh: 42 fresh
  tensors.
- **ReLU6 file:** every weight is the SiLU-trained fine-tune or fresh, so the whole network is mismatched to its
  activation until retrained. Untrained, it detects nothing (0/38).
- **SiLU file:** untrained, it already finds 38/38 buttons and 16/16 dangerous controls on rb21 (precision 0.974). It
  is weaker on the 56 validation pages (button P/R 0.83/0.74, against 0.91/0.96 for the fine-tune).

**Accuracy numbers for the trained files will follow** (rb21 buttons and dangerous controls, precision, validation P/R),
with the trained files under the same names minus `-UNTRAINED`.

### Trained no-attention graphs (3 Dec 2026, 17:10 ET): the same graphs, trained weights

Retrained from the fine-tune with the 2d recipe: imgsz 1280, batch 8, AdamW, early stop with patience 10 on the
validation pages. C stopped after 21 epochs, D after 33. Delivered by `scripts/vlm/deliver_noattn.py`, which checked
each file against its UNTRAINED file with `scripts/vlm/onnx_same_graph.py`: **same graph** (205 and 206 weight tensors
differ in value, nothing else).

| file | buttons /38 | dangerous /16 | precision | val button P / R | val trash-can P / R | sha256 |
|---|---|---|---|---|---|---|
| current `yoloe26n-ui-e2e-640.onnx` (with attention, SiLU) | 38 | 16 | 0.905 | 0.78 / 0.88 | 1.00 / 1.00 | `f3ada2b5…` |
| `yoloe26n-ui-e2e-640-noattn-silu.onnx` | 38 | 16 | 0.884 | 0.75 / 0.85 | 1.00 / 1.00 | `733ab0a9b21a4799069176c20e91ab415a292755b207820971aee49c5d48d323` |
| `yoloe26n-ui-e2e-640-noattn-relu6.onnx` | 38 | 16 | 0.950 | 0.97 / 0.79 | **1.00 / 0.05** | `bed026b017303dd9b5e75975984b71d00fe68ddefbb47cb5b4d4f9c41483575b` |

- **Both trained graphs keep every button and every dangerous control on the 21 test pages.** The match is
  class-agnostic, as before.
- **The ReLU6 graph almost loses the trash-can class on validation** (recall 0.05). On the test pages its two trash
  icons come out as class "button" (scores 0.30 and 0.44), so they are still found, but with low scores. Anyone relying
  on the class label (rather than "any control") should know this. A longer ReLU6 run, or a class-balanced one, may fix
  it, with the same graph.
- **Removing attention costs a little:** button precision 0.884 against 0.905, validation recall 0.85 against 0.88.
- **Training records:** `results/vlm_eyes/variants_2d/run-noattn-20261203-165423/{C,D}.json` (start proof, recipe,
  scores, multiply-adds); the delivery checks are in `*.delivery.json` next to each file.

## Tips for an agent doing the port

1. Load the ONNX in onnxruntime first and reproduce `redbutton-A1-output0.npy` from the reference PNG before touching
   hardware. Then compare each later stage (quantised model, HLS or RTL simulation, the board) with that same file.
2. Compare the post-processed detections, not only the raw tensor. Boxes within a pixel or two and the same two
   detections above 0.25 is a working port.
3. Quantisation, measured on CPU with onnxruntime on our held-out pages (the 21 RedButtonBench pages and 56
   validation screenshots):
   - INT8 on the **whole** graph finds nothing: the final Concat puts box coordinates (0-640) and class scores (0-1)
     in one tensor with one INT8 scale, so every score rounds to 0. Keep the head's decode (the Reshape / Concat /
     Split / Sigmoid / Mul / Add / Sub / Div nodes after the last convolutions) in float, or on the host.
   - Every convolution INT8 (weights per output channel, activations per tensor, MinMax calibration on 64 screenshots)
     with the decode in float: all 38 buttons and all 16 dangerous controls still found; on 56 validation pages button
     recall 0.909 (fp32 0.916), but trash-can-icon recall drops from 0.61 to 0.32. 16-bit activations bring it back
     (0.59). So: 8-bit weights are fine; keep 16-bit activations, at least in the head's class branch.
   - 4-bit weights by post-training quantization collapse (5-14 of 38 buttons, whatever the recipe). A
     quantization-aware fine-tune is queued; plan on quantization-aware training for anything below 8 bits.
   - A warning from a related test: every 2-bit and ternary post-training build of a small vision-language model we
     tried (LFM2.5-VL-450M) returned garbage, and breakage did not follow bit order (6-bit broke where 5-bit did not).
     Plan on quantization-aware training and a re-test at every level, not a sweep that stops at the first failure.
4. Shapes are fixed, so every tensor size can be computed ahead of time. The three MaxPool layers are the chained
   5×5 SPPF pools (stride 1, padding 2) on the 20×20 map, and the largest activations are on the 80×80 map.
5. To swap in new weights later, keep the graph and replace the initialisers: the pretrained twin shows the layout
   stays the same.
6. Licences, file by file:
   - `yoloe26n-ui-640.onnx`, `yoloe26n-ui-1280x736.onnx`, `yoloe26n-pretrained-2cls-640.onnx`,
     `yoloe26n-pf-everyday-640.onnx`, `yoloe26n-pf-640.onnx.part*`, `yoloe26n-prompt-640.onnx`: AGPL-3.0 (Ultralytics
     YOLOE-26 and derivatives; a commercial Ultralytics Enterprise licence exists for closed use). Training and export
     scripts are in `src/`.
   - `mobileclip2_b_text_w16.onnx.part*`: Apple MobileCLIP2-B, research use only (apple-amlr). Only the browser's
     typed-prompt mode uses it; the FPGA graph does not.
   - `clip-bpe-merges.txt`: OpenAI CLIP tokenizer data, MIT.
   - An MIT-licensed alternative detector exists (Microsoft OmniParser `icon_detect_v3`, YOLOv9-E, 281 MB, about 1.6 s
     per screen on a laptop CPU); a fine-tune of it on the same screens is being tested so the licence can be chosen.

## OCR models (PP-OCRv5 mobile, version 2 of the demo)

The page reads the detector's boxes with PP-OCRv5 mobile (PaddleOCR, **Apache-2.0**), called directly on onnxruntime-web
as two sessions (text detection, recognition), so the recognizer can read detector boxes with no text detection and
each stage is timed. Source: PaddlePaddle's official ONNX exports, the same files the PaddleOCR.js SDK
(`@paddleocr/paddleocr-js` 0.4.2) downloads, from
`https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/<model>_onnx_infer.tar`.
Prepared by `scripts/ocr_web/prepare_models.py` in tiny-cua; file list with sha256 in `ocr-models.json`.

| File | Size | Model | Change from the official file |
|---|---|---|---|
| `ppocrv5-mobile-det.onnx` | 4.8 MB | PP-OCRv5_mobile_det | none |
| `ppocrv5-mobile-rec-en.onnx` | 7.8 MB | en_PP-OCRv5_mobile_rec (436 characters) | outputs `idx` (ArgMax, int32) and `prob` (ReduceMax) appended after the softmax; input height made dynamic |
| `ppocrv5-mobile-rec.onnx` | 16.5 MB | PP-OCRv5_mobile_rec (18,383 characters: Chinese, English, Japanese) | same as above |
| `*.dict.txt` | | the recognizers' dictionaries, one entry per line | class 0 = CTC blank, 1..n = the lines, n+1 = space |

- Recognition input `x`: float32 `[N, 3, 48, W]`, **BGR**, `(pixel / 255 - 0.5) / 0.5`, the crop resized to height 48
  keeping its aspect ratio and right-padded with zeros (W at least 320). Output `idx` / `prob` `[N, W/8]`; greedy CTC:
  drop repeats, then blanks. The appended outputs only avoid reading back `N x W/8 x classes` floats (94 MB for 32
  crops of width 320 with the 18,383-character model); weights and the softmax output are unchanged.
- Text detection input `x`: float32 `[1, 3, H, W]`, H and W multiples of 32, BGR, ImageNet mean / std in PaddleOCR's
  channel order (`(B/255 - 0.485) / 0.229`, then G with 0.456 / 0.224, R with 0.406 / 0.225). Output: a text
  probability map `[1, 1, H, W]`; boxes = components above 0.3 with mean score at least 0.6, grown by DB's unclip
  (ratio 1.5).


## World view depth: Depth Pro 2 S (7 Dec 2026)

The world view's default depth model is Apple's Depth Pro 2 S (24M parameters; Nov 2026, arXiv 2611.26603), in the browser
on WebGPU. It gives **metric** inverse depth and keeps a 4-frame temporal window, so depth is steady from frame to frame.
Depth Anything V2 Small stays selectable (Depth model menu) and is used automatically when WebGPU is missing.

- `depthpro2-s_384x672_w4_fp16_mha.onnx` + `.onnx.data` (parts aa, ab): **used up to Fast Eyes 15.0; since 15.1 the page
  loads our fp32-attention export instead (see "Depth memory" below); kept here for pages cached before 15.1.** Unmodified
  copy of
  [obraia/depthpro2-s-onnx-webgpu](https://huggingface.co/obraia/depthpro2-s-onnx-webgpu) (revision 2dff1e2), the
  ONNX conversion of Apple's streaming step with the window caches as explicit inputs and outputs (float16, fused attention).
  The page joins the parts and passes them as external data named `depthpro2-s_384x672_w4_fp16_mha.onnx.data`.
  The caches stay on the GPU between runs and start from zeros for each new video or camera.
- `depthpro2-focal-384x672-fp16.onnx` (parts aa, ab, ac): unmodified copy of
  [christianengel/DepthPro2-focal-ONNX](https://huggingface.co/christianengel/DepthPro2-focal-ONNX) (revision 813ad18),
  `onnx/384x672/focal_fp16.onnx`. Depth in metres needs the focal length: `z = f_px / (672 * inverse_depth)` for the
  672-wide frame. With no tag measurement, the page runs this network on 5 frames, takes the median and remembers it for the
  camera.
- Measured on an M5 Max (7 Dec): 28 ms per frame in Chrome on WebGPU with the window (20 ms without), against 12 ms for
  Depth Anything V2 Small at 476x266. The same S model through Apple's Core ML package takes 9 ms at 640x360; B 16 ms,
  L 42 ms, H+ 75 ms.

**Licence.** Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License
Agreement ([LICENSE-DepthPro2-apple-amlr.txt](LICENSE-DepthPro2-apple-amlr.txt)): research use only, no commercial use.
Both files are Model Derivatives made by their uploaders (format conversion; see their repositories for the changes); we
redistribute them unchanged. Not affiliated with or endorsed by Apple.

### Depth Pro 2 B and Depth memory (8 Dec 2026)

**Depth Pro 2 B** (Depth model menu: "Depth Pro 2 B (199 MB, slower)"; S stays the default):
- File: `onnx/384x672/model_stream4_fp16.onnx` of
  [christianengel/DepthPro2-B-ONNX](https://huggingface.co/christianengel/DepthPro2-B-ONNX) at revision
  `ff8dceef904da6e026011760bc162bede72bbf61`, 198,569,641 bytes, sha256
  `83afa6765e97ebde122a9dd2db5111034657253503bbe9da82331c2e12f6859d`. Export code (Apache-2.0):
  [protortyp/depthpro2-onnx](https://github.com/protortyp/depthpro2-onnx).
- **Not stored here.** The page fetches it from huggingface.co at that pinned revision (Hugging Face sends CORS headers for
  the page's origin), checks size and sha256, and keeps it in the browser's Cache Storage (the redirect to Hugging Face's
  CDN is not cacheable, so without that every switch would download it again). `?dp2bUrl=<same-origin path>` loads a
  local copy instead (tests).
- Interface: `pixel_values` float32 [1,3,384,672] RGB 0-1; `f_px` float32 [1] (focal length of the 672-wide frame);
  `past_filled` float16 [4] and `past_keys_L` / `past_values_L` float16 [1,12,4032,64], `past_prefixes_L` float16
  [4,5,768] for L = 5, 7, 9, 11 (zeros at the start); outputs `depth_meters` float32 [1,384,672] (inf for sky) and
  `present_*` (fed back as the next run's `past_*`, kept on the GPU). The page feeds its own focal length (tag,
  remembered, focal network or the 65 degree assumption; a new value starts B's memory afresh) and turns the metres back
  into S's inverse depth, `f_px / (672 z)` (0 for inf), so the fit, the cloud and the map are unchanged. `f_px` only
  enters the graph's last division, so this is S's convention exactly.
- Measured on an M5 Max, headless Chrome, onnxruntime-web 1.31.1 WebGPU (research, 8 Dec, against S fp16 as in 15.0):
  51 ms a map against 26 for S (4-frame memory both; about 29 for S since 15.1, fp32 attention); memory 49.5 MB against
  24.8 MB; GPU process +50-70 MB. Against Apple's PyTorch fp32 on CPU: within 0.035%. Flicker on a still view with
  noise (research, CPU): 0.11% frame to frame against 0.22% for S; in the 15.1 page about 1.7 times less than S (below).
  Edges about as sharp as S.
  B is 1.7% farther than S overall, 5-10% on people.
- **Known bias (B):** with the memory on, ONNX Runtime WebGPU's fp16 attention over past frames puts B's depth about 3%
  too far (research: 3.0% after 46 frames at 4 frames, up to 3.5% in other runs; Fast Eyes 15.1 check on a still view:
  3.2% against ONNX Runtime on the CPU, same file and input), nearly a uniform scale. B ships as christianengel's file,
  unchanged, so B keeps it. S had the same bias up to 15.0 (2.5-2.7%); since 15.1 S runs fp32 attention (below).

**Depth memory** (World view panel; 1, 2, 3, 4 frames, default 4 as before; 8 and 16 for S): how many frames Depth Pro 2
attends to for each map, this one plus k-1 past (Apple's live, unbuffered video mode, `model.stream(window,
mode='unbuffered')`; `infer_video`'s default is buffered and looks ahead, so it only suits recorded files). Up to a graph's
window W any k runs in that graph: before each run the oldest W-k+1 slots of its `filled` input are zeroed (ones in the
last min(runs so far, k-1)), which gives Apple's window k exactly (S w4 masked to 1 is bit-identical to obraia's w1 graph;
masked 1/2/4 within 0.05% of PyTorch). Same cost as W. Changing it starts the memory afresh (and the room map once).
- **Since Fast Eyes 15.1, S at memory 1-4 runs `depthpro2-s_384x672_w4_fp16_mha_f32attn.onnx`** (980,036 bytes, sha256
  `ee603f5d7a656e4aa8e9ad38566185fc50cc32bfa719307d0b7d525af6c67e04`): our 4-frame export, the same interface as obraia's
  w4 file and bit-identical to it on the CPU, with the 4 cross-frame attention blocks in fp32. In fp16, ONNX Runtime
  WebGPU's attention over the memory puts the depth too far: Fast Eyes 15.1 check (M5 Max, headless Chrome, still fake
  webcam, 81-82 maps at memory 4, page depth against ONNX Runtime 1.32 on the CPU with the same graph and the same input
  bits): obraia's fp16 graph (15.0) 2.47% too far (median inverse-depth ratio 0.9759, p10-p90 0.971-0.980); this graph
  0.14% (ratio 1.0014, p10-p90 0.999-1.004). Cost: 28.7 ms a map against 26.3 (inference, median). It shares the
  weights file below with the 8- and 16-frame graphs, so the page now needs one S weights file for every memory.
- `depthpro2-s_384x672_w8_fp16_mha_f32attn.onnx` (980,036 bytes, sha256 `248cd025e40012fd3da6cde8f927c5da6435b17ae77c03ac89cd9156572bcb86`) and
  `depthpro2-s_384x672_w16_fp16_mha_f32attn.onnx` (980,073 bytes, sha256 `ebb4af9efb0efd628c001744db0b599cf7c0844682cd3bddf9df93cfd5ad6af0`): S with an 8- and a 16-frame
  window, exported by us from Apple's ml-depth-pro-2 at aa389cbb0b74341664ed663a0966c859905cd6c0 (demo/export/stream.py
  CausalStep, unbuffered, plus its fp16 range fit) and the Apple S checkpoint `depthpro2-s-bgcc6f8bg3.pt`, same interface
  as obraia's file (only the cache shapes grow with W). The 4 cross-frame attention blocks compute in fp32: in fp16 they
  bias depth far on WebGPU (6.3% at 8 frames, 12.4% at 16); these match the CPU within 0.15%. They and the 4-frame graph above share
  `depthpro2-s_384x672_fp16_mha.onnx.data` (48,875,904 bytes, sha256
  `2418aa714fc7567ab0a34a917d473e6065a51e9953cc96a70934e7173185b8af`; parts aa, ab: join with `cat`). Script:
  `dev/research/depthpro2/window/export_s_window.py` in tiny-cua (FP32_ATTN=1).
- Measured (same machine, research): S 41.5 ms a map at 8 frames, 68.5 at 16 (fp32 attention), against 26 at 4 (fp16;
  about 29 with fp32 attention). Flicker on a still view with noise (frame to frame, research, CPU): 1 frame 0.71%, 2
  0.35%, 4 0.20%, 8 0.18%, 16 0.17%; B at 4 0.14%. In the page (WebGPU, 30 maps, noisy still feed): S 1 frame 1.04%,
  2 0.44%, 4 0.35%, 8 0.22%, 16 0.22%; B 1 frame 0.64%, 4 0.20%, so B at 4 frames is about 1.7 times steadier than S
  at 4. A longer
  memory settles more slowly after a reset (scale wanders 3.5% over the first 48 frames at 16 against 2.3% at 4).

**Licence (B and the window graphs).** Model Derivatives of Apple Depth Pro 2 under the Apple Machine Learning Research
Model License Agreement ([LICENSE-DepthPro2-apple-amlr.txt](LICENSE-DepthPro2-apple-amlr.txt)): research use only, no
commercial use. B is loaded from Hugging Face, not redistributed here; the 4-, 8- and 16-frame fp32-attention S graphs
and their weights are our conversion (format conversion and fp32 attention only, no retraining). Not affiliated with or endorsed by Apple.
