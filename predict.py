#!/usr/bin/env python3
"""Egitilmis Poltergeist modeliyle (v1 veya v2) Gaia XP spektrumlarindan Teff, logg, [Fe/H] ve [X/Fe] tahmini.

    python predict.py --model model.pt --spectra spektrum.parquet --out tahmin.csv

Girdi: gaia_id, flux[343], flux_error[343] sutunlari olan parquet (GaiaXPy ile 336-1020 nm, 2 nm adim;
data/poltergeist_xp_bulk.py ayni bicimi yazar). Cikti: her yildiz icin her degerin tahmini ve 1-sigma belirsizligi
(<ad>, <ad>_hata). Belirsizlik, modelin kendi tahmin ettigi varyanstan gelir.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from model import build


def load(path, device="cpu"):
    """v1 (tek ag) ve v2 (bir veya daha fazla ag, 'states') dosyalarini okur."""
    s = torch.load(path, map_location=device, weights_only=False)
    nets = []
    for st in s.get("states") or [s["state"]]:
        net = build(s).to(device)
        net.load_state_dict(st)
        net.eval()
        nets.append(net)
    return (nets[0] if len(nets) == 1 else nets), s


def features(flux, err, s):
    """Egitimdekiyle ayni girdi: akiyi kendi ortalamasina bol (sadece sekil kalsin), log al; goreli hata 2. kanal."""
    F, E = np.asarray(flux, np.float32), np.asarray(err, np.float32)
    Fn = F / F.mean(1, keepdims=True)
    X = np.stack([np.log(np.clip(Fn, 1e-3, None)), np.clip(E / np.abs(F).clip(1e-30), 0, 5)], 1).astype(np.float32)
    xmu = np.asarray(s["xmu"], np.float32)[None, :, None]
    xsd = np.asarray(s["xsd"], np.float32)[None, :, None]
    return (X - xmu) / xsd


@torch.no_grad()
def predict(net, s, flux, err, device="cpu"):
    X = torch.tensor(features(flux, err, s), device=device)
    mu, sd = np.asarray(s["mu"], np.float32), np.asarray(s["sd"], np.float32)
    nets = net if isinstance(net, list) else [net]
    means, sigmas = [], []
    for i in range(0, len(X), 2048):
        ms, vs = [], []
        for n in nets:  # ensemble: ortalamalarin ortalamasi; varyans = ortalama varyans + ortalamalarin dagilimi
            m, lv = n(X[i:i + 2048])
            ms.append(m.float().cpu().numpy()), vs.append(np.exp(lv.float().cpu().numpy()))
        ms, vs = np.stack(ms), np.stack(vs)
        means.append(ms.mean(0) * sd + mu)
        sigmas.append(np.sqrt(vs.mean(0) + ms.var(0)) * sd)
    return np.concatenate(means), np.concatenate(sigmas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--spectra", required=True)
    ap.add_argument("--out", default="tahmin.csv")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, s = load(a.model, dev)
    d = pd.read_parquet(a.spectra)
    F, E = np.stack(d.flux.values), np.stack(d.flux_error.values)
    ok = np.isfinite(F).all(1) & (F.mean(1) > 0)
    m, u = predict(net, s, F[ok], E[ok], dev)
    out = pd.DataFrame({"gaia_id": d.gaia_id.values[ok]})
    for j, c in enumerate(s["targets"]):
        out[c] = m[:, j]
        out[f"{c}_hata"] = u[:, j]
    out.to_csv(a.out, index=False, float_format="%.4g")
    print(f"{ok.sum()} yildiz -> {a.out} ({(~ok).sum()} gecersiz spektrum atlandi)")


if __name__ == "__main__":
    main()
