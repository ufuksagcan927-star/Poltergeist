#!/usr/bin/env python3
"""Poltergeist v2 model.pt -> ONNX (+ .json): tarayici / onnxruntime icin. Ensemble ise butun uyeler tek grafikte
birlesir (ortalama ve toplam log varyans). Cikti PyTorch ile karsilastirilir.

    python export_onnx.py runs/v2/model.pt [runs/v2/poltergeist_v2.onnx]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build  # noqa: E402


class Ensemble(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        ms, vs = zip(*[n(x) for n in self.nets])
        m = torch.stack(ms)
        v = torch.stack(vs).exp()
        mean = m.mean(0)
        var = v.mean(0) + ((m - mean) ** 2).mean(0)
        return mean, torch.log(var)


def export(pt, onnx_path=None):
    pt = Path(pt)
    onnx_path = Path(onnx_path or pt.with_name("poltergeist_v2.onnx"))
    s = torch.load(pt, map_location="cpu", weights_only=False)
    nets = []
    for st in s.get("states") or [s["state"]]:
        n = build(s)
        n.load_state_dict(st)
        nets.append(n.eval())
    model = Ensemble(nets).eval()
    x = torch.randn(4, 2, 343)
    torch.onnx.export(model, x, str(onnx_path), input_names=["x"], output_names=["mean", "logvar"],
                      dynamic_axes={"x": {0: "n"}, "mean": {0: "n"}, "logvar": {0: "n"}}, opset_version=17,
                      dynamo=False)
    meta = dict(targets=s["targets"], mu=s["mu"], sd=s["sd"], xmu=s["xmu"], xsd=s["xsd"],
                surum=s.get("surum", "v1"), uye=len(nets), dalgaboyu_nm=list(range(336, 1021, 2)),
                girdi="x (n,2,343): kanal 0 = log(clip(F/mean(F), 1e-3)), kanal 1 = clip(E/|F|, 0, 5); "
                      "sonra kanal basina (x - xmu)/xsd. GaiaXPy 336-1020 nm, 2 nm",
                cikti="deger = mean*sd + mu; sigma = exp(0.5*logvar)*sd")
    json.dump(meta, open(onnx_path.with_suffix(".json"), "w"), indent=0)
    import onnxruntime as ort
    o = ort.InferenceSession(str(onnx_path)).run(None, {"x": x.numpy()})
    with torch.no_grad():
        m, lv = model(x)
    print(f"ONNX yazildi: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB), "
          f"PyTorch farki {np.abs(o[0] - m.numpy()).max():.1e} / {np.abs(o[1] - lv.numpy()).max():.1e}")
    return onnx_path


if __name__ == "__main__":
    export(*sys.argv[1:3])
