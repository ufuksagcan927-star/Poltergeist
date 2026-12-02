#!/usr/bin/env python3
"""
Poltergeist v1: Gaia XP spektrumu (343 nokta) -> Teff, logg, [Fe/H] ve element bolluklari [X/Fe].

Veri: data/poltergeist_xp_bulk.py ciktisi (GALAH DR4 etiketleri, gokyuzu bolgesine gore train/val/test).
- Girdi: aki, kendi ortalamasina bolunerek normalize edilir (uzaklik/parlaklik etkisi silinir, sadece SEKIL kalir),
  log alinir. Hata (flux_error/flux) ikinci kanal olarak verilir.
- Etiket: yalnizca GALAH kalite bayragi 0 olan olcumler kullanilir; olmayanlar kayipta maskelenir.
- Model: 1B evrisimli ag + tam bagli katmanlar, her cikti icin ortalama ve belirsizlik (Gauss NLL).
Cikis: --out klasoru (model.pt, test_sonuclari.csv, test_grafikleri.png)

    python train.py --data <poltergeist veri klasoru> --out runs/v1
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from model import Net

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="etiketler.parquet ve spektrum/ klasorunun oldugu yer")
ap.add_argument("--out", default="runs/v1")
args = ap.parse_args()
DATA = Path(args.data)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- veri ----------
lab = pd.read_parquet(DATA / "etiketler.parquet")
lab = lab[lab.xp_var].copy()
sp = pd.concat([pd.read_parquet(p) for p in glob.glob(str(DATA / "spektrum" / "*.parquet"))], ignore_index=True)
df = lab.merge(sp, on="gaia_id", how="inner")
F = np.stack(df.flux.values).astype(np.float32)
E = np.stack(df.flux_error.values).astype(np.float32)
ok = np.isfinite(F).all(1) & (F.mean(1) > 0)
df, F, E = df[ok].reset_index(drop=True), F[ok], E[ok]
norm = F.mean(1, keepdims=True)
Fn = F / norm
X = np.stack([np.log(np.clip(Fn, 1e-3, None)), np.clip(E / np.abs(F).clip(1e-30), 0, 5)], 1).astype(np.float32)

params = [c for c in ("teff", "logg", "fe_h") if c in df]
elements = [c for c in df.columns if c.endswith("_fe") and not c.startswith(("e_", "flag_", "nn_")) and c != "fe_h"]
targets = params + elements
Y = np.full((len(df), len(targets)), np.nan, np.float32)
for j, c in enumerate(targets):
    v = df[c].values.astype(np.float32)
    flag = df.get(f"flag_{c}")
    good = np.isfinite(v)
    if flag is not None:
        good &= (flag.values == 0)
    if c in params and "flag_sp" in df:
        good &= df.flag_sp.values == 0
    Y[good, j] = v[good]
M = np.isfinite(Y)
part = df.bolum.values
tr, va, te = part == "train", part == "val", part == "test"
mu = np.nanmean(Y[tr], 0)
sd = np.nanstd(Y[tr], 0) + 1e-6
Ys = np.nan_to_num((Y - mu) / sd)
xmu, xsd = X[tr].mean((0, 2), keepdims=True), X[tr].std((0, 2), keepdims=True) + 1e-6
Xs = (X - xmu) / xsd
print(f"yildiz: train {tr.sum()} val {va.sum()} test {te.sum()}, cikti: {len(targets)}", flush=True)


# ---------- model (model.py) ----------
def to_t(a):
    return torch.tensor(a, device=dev)


Xt, Yt, Mt = to_t(Xs), to_t(Ys), to_t(M.astype(np.float32))
net = Net(len(targets)).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
EP = 120
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EP * int(np.ceil(tr.sum() / 256)))
itr, iva = np.where(tr)[0], np.where(va)[0]


def loss_fn(mean, logv, y, m):
    nll = 0.5 * (logv + (y - mean) ** 2 / logv.exp())
    return (nll * m).sum() / m.sum().clamp(min=1)


def predict(idx):
    net.eval()
    outs, outv = [], []
    with torch.no_grad():
        for s in range(0, len(idx), 2048):
            mm, lv = net(Xt[idx[s:s + 2048]])
            outs.append(mm.cpu().numpy())
            outv.append(lv.cpu().numpy())
    return np.concatenate(outs) * sd + mu, np.exp(0.5 * np.concatenate(outv)) * sd


best, best_state, wait = 1e9, None, 0
t0 = time.time()
for ep in range(EP):
    net.train()
    np.random.shuffle(itr)
    for s in range(0, len(itr), 256):
        b = itr[s:s + 256]
        x = Xt[b] + 0.01 * torch.randn_like(Xt[b])  # hafif gurultu arttirma
        mean, logv = net(x)
        loss = loss_fn(mean, logv, Yt[b], Mt[b])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        mv, lv = net(Xt[iva])
        vl = loss_fn(mv, lv, Yt[iva], Mt[iva]).item()
    if vl < best:
        best, wait = vl, 0
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    else:
        wait += 1
    if ep % 10 == 0 or ep == EP - 1:
        print(f"epoch {ep:3d}  egitim {loss.item():.3f}  dogrulama {vl:.3f}  ({time.time() - t0:.0f} s)", flush=True)
    if wait >= 25:
        print("erken durdurma", ep, flush=True)
        break
net.load_state_dict(best_state)

# ---------- test ----------
ite = np.where(te)[0]
P, U = predict(ite)
rows = []
for j, c in enumerate(targets):
    m = M[ite, j]
    if m.sum() < 20:
        continue
    y, p = Y[ite, j][m], P[m, j]
    r = p - y
    base = y - np.nanmean(Y[tr, j])
    ecol = f"e_{c}"
    gerr = np.nanmedian(df[ecol].values[ite][m]) if ecol in df else np.nan
    tol = 100.0 if c == "teff" else 0.1  # Teff icin 100 K, digerleri icin 0.1 dex
    rows.append(dict(cikti=c, test_yildiz=int(m.sum()), sapma=float(np.median(r)),
                     sacilma=float(1.4826 * np.median(np.abs(r - np.median(r)))),
                     rmse=float(np.sqrt(np.mean(r ** 2))),
                     taban_sacilma=float(1.4826 * np.median(np.abs(base - np.median(base)))),
                     galah_hata=float(gerr),
                     tolerans=tol, tolerans_ici_yuzde=float(100 * np.mean(np.abs(r) < tol)),
                     tolerans2_ici_yuzde=float(100 * np.mean(np.abs(r) < 2 * tol)),
                     korelasyon=float(np.corrcoef(y, p)[0, 1])))
res = pd.DataFrame(rows)
res.to_csv(OUT / "test_sonuclari.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
torch.save(dict(state=net.state_dict(), targets=targets, mu=mu.tolist(), sd=sd.tolist(),
                xmu=xmu.squeeze().tolist(), xsd=xsd.squeeze().tolist()), OUT / "model.pt")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
show = [c for c in ["teff", "logg", "fe_h", "mg_fe", "si_fe", "ca_fe", "ni_fe", "ba_fe", "o_fe"] if c in targets]
fig, axs = plt.subplots(3, 3, figsize=(13, 12))
for ax, c in zip(axs.flat, show):
    j = targets.index(c)
    m = M[ite, j]
    ax.hexbin(Y[ite, j][m], P[m, j], gridsize=60, bins="log", cmap="viridis", mincnt=1)
    lo, hi = np.percentile(Y[ite, j][m], [0.5, 99.5])
    ax.plot([lo, hi], [lo, hi], "r-", lw=1)
    ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
    s = res[res.cikti == c].iloc[0]
    ax.set_title(f"{c}: sacilma {s.sacilma:.3g}, n={s.test_yildiz}")
    ax.set_xlabel("GALAH (dogru)"), ax.set_ylabel("Poltergeist (tahmin)")
fig.suptitle("Poltergeist v1 - TEST yildizlari (egitimde hic gorulmemis gokyuzu bolgeleri)")
fig.tight_layout()
fig.savefig(OUT / "test_grafikleri.png", dpi=90)
print("kaydedildi:", OUT)
