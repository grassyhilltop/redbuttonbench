# Fast Eyes: model provenance and source

The detectors are Ultralytics YOLOE-26n (AGPL-3.0); the typed-prompt mode adds Apple's MobileCLIP2-B text encoder (research-only). Their exact files and how they were made:

| File | sha256 | Made from |
|---|---|---|
| models/yoloe26n-ui-640.onnx | 0863961ec37f90f064dbc953e56223d9fb92956bf3bc00c1c5005d0b654e6d49 | Fine-tune of yoloe-26n-seg.pt (Ultralytics v8.4.0 asset) with the scripts in this folder: training screens (yoloe_train_screens.py), SAM 3.1 pseudo-labels (yoloe_label.py), training (yoloe_finetune.py: YOLOEPETrainer, imgsz 1280, 2 classes); exported with ultralytics 8.4.225, model.export(format="onnx", imgsz=640, opset=17, simplify=True). PyTorch weights sha256 50641fafca45125391fac69cd4d42fb9d72d399d3f9a5f0e4c1970de37e1d01f |
| models/yoloe26n-ui-1280x736.onnx | 78da886c2a7c964ddbb0e02c8fda351dffe2ba53268fe63b22edd81522861475 | The same fine-tuned weights exported at imgsz=(736, 1280) (the page's default for screen share) |
| models/yoloe26n-pretrained-2cls-640.onnx | c2ab5d47cba7a91c7dfd36551ae365085b342f96991976e1300fd7269a65f494 | yoloe-26n-seg.pt loaded into the detection build (yoloe-26n.yaml) with set_classes(["button", "trash can icon"]), exported like the fine-tune: the identical graph (same nodes, same weight shapes) with the stock weights, so weights can be swapped with no graph change. Zero-shot it finds no UI controls. |
| models/yoloe26n-pf-everyday-640.onnx | ba769b41f8311941538ee260ea77d16784d26c606575501b23538b0f83181ffa | yoloe-26n-seg-pf.pt with its vocabulary rows sliced to 153 everyday classes (no new embeddings), same export and appended nodes (ArgMax cast to int32), plus a cls_scores output [1,153,8400] so the page can filter by class |
| models/yoloe26n-pf-640.onnx (served as .partaa + .partab, joined in the page) | efcdebf6bb62e4c3021b2e45b09ed72ae7b3008ab0a3cbd0bf96032c29089dfe | yoloe-26n-seg-pf.pt (Ultralytics v8.4.0 asset, prompt-free, 4,585 classes), same export, plus five ONNX nodes appended after the head (Slice, ReduceMax, ArgMax) so the page gets boxes, best score and best class per anchor instead of all 4,585 scores |
| models/yoloe26n-prompt-640.onnx | cd050a4559e2367714f69e6ec1421dd0cdd4520eadf65d137652688eaa79cfbb | yoloe-26n-seg.pt exported by export_prompt_models.py with the prompt embeddings as a second input (tpe [1,8,512], raw MobileCLIP2-B text embeddings) instead of fused into the head; output0 [1,44,8400] = 4 box + 8 prompt scores + 32 mask coefficients, output1 [1,32,160,160] mask prototypes |
| models/mobileclip2_b_text_w16.onnx (served as .partaa + .partab + .partac) | cceb214631da25d5cedd56db872307da0ae34eccffe88f944a01690e588bec16 | The MobileCLIP2-B text encoder from Ultralytics' mobileclip2_b.ts, rebuilt as a plain module by export_prompt_models.py (matches the TorchScript to ~1e-7), weights stored fp16 with Cast nodes (cosine to fp32 >= 0.9999998). Input int32 tokens [n,77] (CLIP BPE, models/clip-bpe-merges.txt), output [n,512] L2-normalised. **Licence: Apple research-only (apple-amlr), not AGPL** |

Licence: AGPL-3.0 for the YOLOE-26n models (the text encoder above is Apple research-only; the BPE merges are from OpenAI CLIP, MIT) (LICENSE-AGPL-3.0.txt). Ultralytics source: https://github.com/ultralytics/ultralytics.
The page itself (index.html) is plain HTML and JavaScript and runs onnxruntime-web 1.31.1 (MIT) from cdn.jsdelivr.net.

The demo video (media/) is rendered by make_demo_video.py with the 1280x736 model.
