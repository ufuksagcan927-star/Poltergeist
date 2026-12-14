#!/usr/bin/env python3
"""Egitim kodunu denemek icin SAHTE veri seti (gercek veri gelmeden once; bilimsel degeri yok).
Kara cisim + metalik ve elemente bagli sogurma cizgileri; GALAH ve APOGEE gibi iki kaynak, APOGEE biraz kaymali.
Bicim, data/poltergeist_xp_bulk.py ciktisiyla ayni.

    python data/sahte_veri.py /tmp/sahte 6000
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
rng = np.random.default_rng(0)
(out / "spektrum").mkdir(parents=True, exist_ok=True)
wl = np.arange(336, 1021, 2.0)
el = ["c", "na", "mg", "si", "ca", "ti", "ni", "ba", "eu"]
teff = rng.uniform(4000, 7000, n)
logg = rng.uniform(1.5, 4.8, n)
feh = rng.normal(-0.2, 0.35, n)
xfe = {e: rng.normal(0.05, 0.1, n) for e in el}
gid = rng.choice(2 ** 59, n, replace=False).astype(np.int64)
F = 1 / (wl ** 5 * (np.exp(1.4388e7 / (wl[None] * teff[:, None])) - 1))
centres = dict(zip(el, [430, 589, 517, 390, 393, 500, 380, 455, 412]))
for e, c in centres.items():
    depth = 0.25 * (1 + np.tanh(feh + xfe[e])) * (5000 / teff) ** 2
    F *= 1 - depth[:, None] * np.exp(-0.5 * ((wl[None] - c) / 8) ** 2)
F *= (1 + 0.03 * (logg[:, None] - 3) * np.exp(-0.5 * ((wl[None] - 370) / 15) ** 2))
F *= 10 ** rng.uniform(-17, -15, n)[:, None]
E = F * rng.uniform(0.005, 0.03, (n, 1))
F = F + E * rng.standard_normal(F.shape)
for k in range(4):
    s = slice(k * n // 4, (k + 1) * n // 4)
    pd.DataFrame(dict(gaia_id=gid[s], flux=list(F[s].astype(np.float32)),
                      flux_error=list(E[s].astype(np.float32)))).to_parquet(out / "spektrum" / f"parca{k}.parquet")
lab = pd.DataFrame(dict(gaia_id=gid, teff=teff + rng.normal(0, 50, n), logg=logg + rng.normal(0, 0.08, n),
                        fe_h=feh + rng.normal(0, 0.04, n), e_teff=50.0, e_logg=0.08, e_fe_h=0.04, flag_sp=0))
for e in el:
    v = xfe[e] + rng.normal(0, 0.04, n)
    v[rng.random(n) < (0.9 if e == "eu" else 0.15)] = np.nan
    lab[f"{e}_fe"], lab[f"e_{e}_fe"], lab[f"flag_{e}_fe"] = v, 0.04, 0
lab["kaynak"] = np.where(rng.random(n) < 0.3, "apogee", "galah")
lab.loc[lab.kaynak == "apogee", "teff"] += 40  # kaynaklar arasi olcek farki
lab["xp_var"] = True
lab.to_parquet(out / "etiketler.parquet")
print("sahte veri:", out, n, "yildiz (bolum yok: egitim kodu gok bolgesine gore ayirir)")
