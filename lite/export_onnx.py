"""lite.pt -> poltergeist_lite.onnx + .json (tarayici icin), ONNX ile PyTorch'u karsilastirir.

    python lite/export_onnx.py runs/lite
"""
import json, os, sys
import numpy as np, onnxruntime as ort, torch
from torch import nn

D = sys.argv[1]


class Lite(nn.Module):   # lite/distill.py ile ayni ag
    def __init__(self, n_in, n_out):
        super().__init__()
        def blk(i, o, k): return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU())
        self.conv = nn.Sequential(blk(2, 32, 5), blk(32, 32, 5), nn.MaxPool1d(2), blk(32, 64, 3), blk(64, 64, 3), nn.AdaptiveAvgPool1d(10))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 10 + n_in, 512), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 2 * n_out))
        self.n = n_out
    def forward(self, x):
        o = self.head(torch.cat([self.conv(x).flatten(1), x[:, 0]], 1))
        return o[:, :self.n], o[:, self.n:].clamp(-7, 5)


s = torch.load(os.path.join(D, "lite.pt"), weights_only=False)
net = Lite(41, len(s["targets"])); net.load_state_dict(s["state"]); net.eval()
class W(torch.nn.Module):
    def __init__(s_, n): super().__init__(); s_.n = n
    def forward(s_, x): m, lv = s_.n(x); return m, lv
x = torch.randn(1, 2, 41)
torch.onnx.export(W(net), x, os.path.join(D, "poltergeist_lite.onnx"), input_names=["x"], output_names=["mean", "logvar"],
                  dynamic_axes={"x": {0: "n"}, "mean": {0: "n"}, "logvar": {0: "n"}}, opset_version=17, dynamo=False)
meta = dict(targets=s["targets"], mu=s["mu"], sd=s["sd"], xmu=s["xmu"], xsd=s["xsd"],
            dalgaboyu_nm=list(range(400, 801, 10)),
            girdi="x (n,2,41): kanal 0 = log(clip(F/mean(F), 1e-3)), kanal 1 = clip(E/|F|, 0, 5); sonra kanal basina (x - xmu)/xsd. GAVO gdr3spec: 400-800 nm, 10 nm adim",
            cikti="deger = mean*sd + mu; sigma = exp(0.5*logvar)*sd")
json.dump(meta, open(os.path.join(D, "poltergeist_lite.json"), "w"), indent=0)
d = np.load(os.path.join(D, "test_set.npz"))
f, e = d["f41"], d["e41"]
fn = f / f.mean(1, keepdims=True)
X = np.stack([np.log(np.clip(fn, 1e-3, None)), np.clip(e / np.abs(f).clip(1e-30), 0, 5)], 1).astype(np.float32)
X = (X - np.array(s["xmu"], np.float32)[None, :, None]) / np.array(s["xsd"], np.float32)[None, :, None]
o = ort.InferenceSession(os.path.join(D, "poltergeist_lite.onnx")).run(None, {"x": X})
net.eval()   # torch.onnx.export agi egitim kipinde birakabiliyor

with torch.no_grad(): m, lv = net(torch.tensor(X))
print("onnx vs torch", np.abs(o[0] - m.numpy()).max(), np.abs(o[1] - lv.numpy()).max())
