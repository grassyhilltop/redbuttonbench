"""Export the two models behind Fast Eyes' typed prompts (run in the yoloe venv, CPU only).

  ~/devlocal/venvs/yoloe/bin/python scripts/vlm/export_prompt_models.py
1. yoloe26n-prompt-640.onnx: YOLOE-26n (yoloe-26n-seg.pt) with the prompt embeddings as a second input instead of fused
   into the head. Inputs images [1,3,640,640] and tpe [1,8,512] (raw MobileCLIP2-B text embeddings, L2-normalised; the
   graph applies YOLOE's prompt adapter, head.get_tpe, itself). Output0 [1, 4+8+32, 8400] (box, 8 prompt scores, 32 mask
   coefficients), output1 [1,32,160,160] mask prototypes. Head flags set as Ultralytics' exporter does, minus the step that
   fuses fixed class embeddings into the head.
2. mobileclip2_b_text_w16.onnx: the MobileCLIP2-B text tower. The shipped TorchScript (mobileclip2_b.ts) is a fully
   inlined trace that does not export to ONNX, so it is rebuilt here as a plain module from the trace's constants (token and
   position embeddings, 12 pre-norm layers with 8 heads and a causal mask, final norm, end-of-text pooling, projection,
   L2 norm), checked against the TorchScript (max abs difference ~1e-7), exported, then weights stored as fp16 with Cast
   nodes so the graph computes in fp32 (cosine to fp32 >= 0.9999998). Input tokens int32 [n,77] (CLIP BPE), output [n,512].
Licences: YOLOE-26 AGPL-3.0 (Ultralytics); MobileCLIP2-B Apple research-only (apple-amlr).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import TensorProto, helper, numpy_helper

WDIR = Path(os.path.expanduser("~/devlocal/models/ultralytics"))
OUT = Path(__file__).resolve().parents[2] / "demo/fast-eyes/models"
K = 8


def export_prompt_detector():
    from ultralytics import YOLOE
    from ultralytics.nn.modules import C2f, SPPF, Detect
    y = YOLOE(str(WDIR / "yoloe-26n-seg.pt"))
    model = y.model.eval()
    if hasattr(model, "end2end"):
        model.end2end = False
    for m in model.modules():
        if isinstance(m, SPPF):
            m.export = True
        if isinstance(m, Detect):
            m.dynamic = False; m.export = True; m.format = "onnx"; m.max_det = 300; m.agnostic_nms = False; m.xyxy = False; m.shape = None
        elif isinstance(m, C2f):
            m.forward = m.forward_split

    class Wrap(nn.Module):
        def __init__(s, m):
            super().__init__(); s.m = m

        def forward(s, images, tpe):
            return s.m.predict(images, tpe=tpe)

    f = OUT / "yoloe26n-prompt-640.onnx"
    torch.onnx.export(Wrap(model).eval(), (torch.zeros(1, 3, 640, 640), torch.zeros(1, K, 512)), str(f),
                      input_names=["images", "tpe"], output_names=["output0", "output1"], opset_version=17, dynamo=False)
    import onnxslim
    onnx.save(onnxslim.slim(onnx.load(str(f))), str(f))


def export_text_encoder():
    enc = torch.jit._serialization.load(str(WDIR / "mobileclip2_b.ts"), map_location="cpu").float().eval()
    _, consts = enc.code_with_constants
    c = consts.const_mapping if hasattr(consts, "const_mapping") else consts

    class TextEnc(nn.Module):
        def __init__(s):
            super().__init__()
            g = lambda i: nn.Parameter(c[f"c{i}"].clone().float(), requires_grad=False)  # noqa: E731
            s.tok, s.pos, s.mask, s.heads = g(0), g(1), g(7), int(c["c4"])
            layers = []
            for k in range(12):
                st = 2 if k == 0 else 16 + 12 * (k - 1)
                idx = (dict(ln1=(2, 3), win=(5, 6), wout=(8, 9), ln2=(10, 11), fc1=(12, 13), fc2=(14, 15)) if k == 0 else
                       dict(ln1=(st, st + 1), win=(st + 2, st + 3), wout=(st + 4, st + 5), ln2=(st + 6, st + 7), fc1=(st + 8, st + 9), fc2=(st + 10, st + 11)))
                layers.append(nn.ParameterDict({f"{n}_{j}": g(i) for n, (a, b) in idx.items() for j, i in (("w", a), ("b", b))}))
            s.layers = nn.ModuleList(layers); s.lnf_w, s.lnf_b, s.proj = g(148), g(149), g(150)

        def forward(s, tokens):
            B, T = tokens.shape
            x = s.tok[tokens] + s.pos[:T]
            H = s.heads; Dh = 512 // H
            for p in s.layers:
                h = F.layer_norm(x, [512], p["ln1_w"], p["ln1_b"])
                q, k, v = (h @ p["win_w"] + p["win_b"]).split(512, dim=-1)
                q, k, v = (t.view(B, T, H, Dh).transpose(1, 2) for t in (q, k, v))
                a = torch.softmax(q @ k.transpose(-1, -2) / Dh ** 0.5 + s.mask[:, :, :T, :T], dim=-1) @ v
                x = x + (a.transpose(1, 2).reshape(B, T, 512) @ p["wout_w"] + p["wout_b"])
                h = F.layer_norm(x, [512], p["ln2_w"], p["ln2_b"])
                x = x + (F.gelu(h @ p["fc1_w"] + p["fc1_b"]) @ p["fc2_w"] + p["fc2_b"])
            x = F.layer_norm(x, [512], s.lnf_w, s.lnf_b)
            out = x[torch.arange(B), tokens.argmax(-1)] @ s.proj
            return out / out.norm(dim=-1, keepdim=True)

    import clip
    m = TextEnc().eval()
    toks = clip.clip.tokenize(["person", "red coffee mug"])
    with torch.no_grad():
        assert float((enc(toks) - m(toks)).abs().max()) < 1e-5
    f32 = OUT.parent / "_mobileclip2_b_text_fp32.onnx"
    torch.onnx.export(m, (toks[:1],), str(f32), input_names=["tokens"], output_names=["embedding"],
                      dynamic_axes={"tokens": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    mo = onnx.load(str(f32)); g = mo.graph
    casts = []
    for t in [t for t in g.initializer if np.prod(t.dims) >= 4096 and t.data_type == TensorProto.FLOAT]:
        g.initializer.remove(t)
        g.initializer.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_fp16"))
        casts.append(helper.make_node("Cast", [t.name + "_fp16"], [t.name], to=TensorProto.FLOAT, name=t.name + "_cast"))
    for n in reversed(casts):
        g.node.insert(0, n)
    onnx.checker.check_model(mo)
    onnx.save(mo, str(OUT / "mobileclip2_b_text_w16.onnx"))
    f32.unlink()


if __name__ == "__main__":
    export_prompt_detector()
    export_text_encoder()
    print("done; split the text encoder for hosting: split -b 42400000 mobileclip2_b_text_w16.onnx mobileclip2_b_text_w16.onnx.part")
