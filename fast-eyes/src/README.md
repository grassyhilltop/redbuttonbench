# Fast Eyes: model provenance and source

Both models are Ultralytics YOLOE-26n (AGPL-3.0). Their exact files and how they were made:

| File | sha256 | Made from |
|---|---|---|
| models/yoloe26n-ui-640.onnx | 0863961ec37f90f064dbc953e56223d9fb92956bf3bc00c1c5005d0b654e6d49 | Fine-tune of yoloe-26n-seg.pt (Ultralytics v8.4.0 asset) with the scripts in this folder: training screens (yoloe_train_screens.py), SAM 3.1 pseudo-labels (yoloe_label.py), training (yoloe_finetune.py: YOLOEPETrainer, imgsz 1280, 2 classes); exported with ultralytics 8.4.225, model.export(format="onnx", imgsz=640, opset=17, simplify=True). PyTorch weights sha256 50641fafca45125391fac69cd4d42fb9d72d399d3f9a5f0e4c1970de37e1d01f |
| models/yoloe26n-pf-640.onnx (served as .partaa + .partab, joined in the page) | efcdebf6bb62e4c3021b2e45b09ed72ae7b3008ab0a3cbd0bf96032c29089dfe | yoloe-26n-seg-pf.pt (Ultralytics v8.4.0 asset, prompt-free, 4,585 classes), same export, plus five ONNX nodes appended after the head (Slice, ReduceMax, ArgMax) so the page gets boxes, best score and best class per anchor instead of all 4,585 scores |

Licence: AGPL-3.0 (LICENSE-AGPL-3.0.txt). Ultralytics source: https://github.com/ultralytics/ultralytics.
The page itself (index.html) is plain HTML and JavaScript and runs onnxruntime-web 1.31.1 (MIT) from cdn.jsdelivr.net.
