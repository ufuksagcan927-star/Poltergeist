"""Poltergeist lite: GAVO gdr3spec bicimindeki (400-800 nm, 10 nm, 41 nokta) XP tayfindan Poltergeist v1'in
tahminini ve belirsizligini ogrenir (damitma). LichSpec sitesinde tarayicida calisan surum budur.

    python lite/distill.py --v1 poltergeist_v1.pt --spektrum <veri>/spektrum --out runs/lite

Neden: ESA Gaia arsivi tarayici isteklerine (CORS) kapali. GAVO Data Center'in gdr3spec.spectra tablosu XP tayfi
olan butun yildizlari tarayiciya veriyor, ama 400-800 nm, 10 nm adimla. Bu noktalar GaiaXPy'nin 336-1020 nm / 2 nm
izgarasinin alt kumesi (indeks 32, 37, ..., 232): GAVO'nun Monte Carlo ortalamasi GaiaXPy akisiyla %0,3 icinde ayni.
Hedef: v1'in ortalamasi; kayip, hedefi N(v1, v1_sigma^2) sayan beklenen Gauss NLL: ogrenilen varyans = lite'in v1'den
sapmasi^2 + v1_sigma^2. Etiket (GALAH) gerekmez; spektrum dosyalari yeter. Bir gok bolgesi (dosya) test, biri dogrulama.
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--v1", required=True)
ap.add_argument("--spektrum", required=True, help="data/poltergeist_xp_bulk.py ciktisinin spektrum/ klasoru")
ap.add_argument("--out", default="runs/lite")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
from model import Net
import predict as P

torch.manual_seed(0); np.random.seed(0)
net1, s = P.load(a.v1)
files = sorted(glob.glob(os.path.join(a.spektrum, "*.parquet")))
F, E, grp = [], [], []
for k, p in enumerate(files):
    d = pd.read_parquet(p)
    f, e = np.stack(d.flux.values), np.stack(d.flux_error.values)
    ok = np.isfinite(f).all(1) & np.isfinite(e).all(1) & (f.mean(1) > 0)
    F.append(f[ok]); E.append(e[ok]); grp += [k] * int(ok.sum())
F, E, grp = np.concatenate(F).astype(np.float32), np.concatenate(E).astype(np.float32), np.array(grp)
m1, u1 = P.predict(net1, s, F, E)
idx = np.arange(32, 233, 5)                     # 400..800 nm
f41, e41 = F[:, idx], E[:, idx]
# bolge bazli ayirma: bir dosya test, bir dosya dogrulama (sky region)
te_g, va_g = 2, 4
te, va = grp == te_g, grp == va_g
tr = ~(te | va)
print("yildiz", len(F), "train", tr.sum(), "val", va.sum(), "test", te.sum(), flush=True)

def feats(f, e):
    fn = f / f.mean(1, keepdims=True)
    return np.stack([np.log(np.clip(fn, 1e-3, None)), np.clip(e / np.abs(f).clip(1e-30), 0, 5)], 1).astype(np.float32)
X = feats(f41, e41)
xmu, xsd = X[tr].mean((0, 2)), X[tr].std((0, 2)) + 1e-6
mu, sd = np.asarray(s["mu"], np.float32), np.asarray(s["sd"], np.float32)
Ym, Yu = (m1 - mu) / sd, u1 / sd                 # v1 hedefleri (olcekli)

class Lite(nn.Module):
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

T = lambda a: torch.tensor(a, dtype=torch.float32)
Xt, Ymt, Yut = T((X - xmu[None, :, None]) / xsd[None, :, None]), T(Ym), T(Yu)
# GAVO Monte Carlo ortalamasi: her noktada ~sigma/sqrt(N) gurultu; egitimde goreli hata olceginde gurultu eklenir
rel = T(np.clip(e41 / np.abs(f41).clip(1e-30), 0, 5))
nT = len(s["targets"])
net = Lite(41, nT)
EP = 200
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
itr = np.where(tr)[0]; iva = np.where(va)[0]
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EP * int(np.ceil(len(itr) / 256)))
def loss_fn(m, lv, y, u):   # hedef ~ N(y, u^2): beklenen NLL -> varyans = hata^2 + u^2
    return (0.5 * (lv + ((y - m) ** 2 + u ** 2) / lv.exp())).mean()
def aug(b):
    x = Xt[b].clone()
    # tayf gurultusu: log akida ~ 0.3 * goreli hata (MC ortalamasi), olcekli
    x[:, 0] += 0.3 * rel[b] * torch.randn_like(rel[b]) / float(xsd[0])
    return x + 0.01 * torch.randn_like(x)
best, bs, wait, t0 = 1e9, None, 0, time.time()
for ep in range(EP):
    net.train(); np.random.shuffle(itr)
    for i in range(0, len(itr), 256):
        b = itr[i:i + 256]
        m, lv = net(aug(b)); l = loss_fn(m, lv, Ymt[b], Yut[b])
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        m, lv = net(Xt[iva]); vl = loss_fn(m, lv, Ymt[iva], Yut[iva]).item()
    if vl < best: best, wait, bs = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
    else: wait += 1
    if ep % 10 == 0: print(ep, round(l.item(), 3), round(vl, 3), int(time.time() - t0), flush=True)
    if wait >= 30: print("erken durdurma", ep); break
net.load_state_dict(bs); net.eval()
with torch.no_grad():
    m, lv = net(Xt[np.where(te)[0]])
pm = m.numpy() * sd + mu; pu = np.exp(0.5 * lv.numpy()) * sd
rows = []
for j, c in enumerate(s["targets"]):
    r = pm[:, j] - m1[te, j]
    rows.append(dict(cikti=c, v1_fark_sacilma=1.4826 * np.median(np.abs(r - np.median(r))), v1_fark_medyan=np.median(r),
                     lite_sigma_medyan=np.median(pu[:, j]), v1_sigma_medyan=np.median(u1[te, j])))
res = pd.DataFrame(rows); res.to_csv(os.path.join(a.out, "lite_test.csv"), index=False)
pd.set_option("display.width", 200); print(res.round(4).to_string(index=False))
torch.save(dict(state=net.state_dict(), targets=s["targets"], mu=mu.tolist(), sd=sd.tolist(), xmu=xmu.tolist(), xsd=xsd.tolist()), os.path.join(a.out, "lite.pt"))
np.savez(os.path.join(a.out, "test_set.npz"), f41=f41[te], e41=e41[te], m1=m1[te], u1=u1[te], F=F[te], E=E[te])
