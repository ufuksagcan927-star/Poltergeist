"""GALAH kalite yildizlarini Gaia toplu XP dosyalarina esler, hangi dosyalarin indirilecegini planlar."""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.table import Table

out = Path(sys.argv[1])
target = int(sys.argv[2]) if len(sys.argv) > 2 else 50000
LIST = "https://gaia.eu-1.cdn77-storage.com/?prefix=Gaia/gdr3/Spectroscopy/xp_continuous_mean_spectrum/&delimiter=/"
files, marker = [], None
while True:
    url = LIST + (f"&marker={marker}" if marker else "")
    x = subprocess.run(["curl", "-s", "-m", "120", url], capture_output=True, text=True).stdout
    keys = re.findall(r"<Key>([^<]+\.csv\.gz)</Key>", x)
    sizes = [int(s) for s in re.findall(r"<Size>(\d+)</Size>", x)]
    files += list(zip(keys, sizes[-len(keys):] if keys else []))
    if "<IsTruncated>true" not in x or not keys:
        break
    marker = keys[-1]
f = pd.DataFrame(files, columns=["key", "size"])
rng = f.key.str.extract(r"_(\d+)-(\d+)\.csv\.gz").astype(int)
f["h0"], f["h1"] = rng[0], rng[1]
print("dosya:", len(f), "toplam GB:", round(f["size"].sum() / 1e9, 1))

t = Table.read(out / "galah_dr4_allstar_240705.fits", memmap=True)
cols = [c for c in t.colnames if t[c].ndim == 1]
g = t[cols].to_pandas()
m = (g.flag_sp == 0) & (g.flag_sp_fit == 0) & (g.snr_px_ccd3 > 30) & (g.gaiadr3_source_id > 0)
if "phot_g_mean_mag" in g:
    m &= g.phot_g_mean_mag < 17.6
g = g[m]
f = f.sort_values("h0").reset_index(drop=True)
hp = (g.gaiadr3_source_id.values.astype(np.int64) >> 35) >> 8  # HEALPix seviye 12 -> seviye 8
idx = np.searchsorted(f.h1.values, hp)  # h1 kapsayici ust sinir
f["galah"] = np.bincount(idx, minlength=len(f))[:len(f)]
f["yogunluk"] = f.galah / (f["size"] / 1e9)
f = f.sort_values("yogunluk", ascending=False)
f["kum_yildiz"] = f.galah.cumsum()
f["kum_GB"] = f["size"].cumsum() / 1e9
pick = f[f.kum_yildiz.shift(fill_value=0) < target]
print(pick[["key", "galah", "kum_yildiz", "kum_GB"]].tail(3).to_string())
print("secilen dosya:", len(pick), "yildiz:", int(pick.galah.sum()), "GB:", round(pick["size"].sum() / 1e9, 1))
pick.to_csv(out / "xp_dosya_plani.csv", index=False)
