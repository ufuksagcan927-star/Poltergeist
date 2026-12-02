#!/usr/bin/env python3
"""
LichSpec / Poltergeist v1 veri seti (toplu dosya yolu).

Gaia arsivinin tek tek sorgu siniri (anonim: 50 yildiz/istek, ~3 s/yildiz) 50.000 yildiz icin cok yavas.
Bunun yerine ESA'nin resmi toplu XP dosyalari (XpContinuousMeanSpectrum_*.csv.gz) akista okunur;
GALAH kalite yildizlarinin en yogun oldugu 16 gokyuzu bolgesinin dosyasi secilir (xp_plan.py).
Dosya diske yazilmaz: indirilirken acilir, yalnizca GALAH yildizlarinin satirlari tutulur.
Sonra GaiaXPy ile resmi kalibrasyonla 336-1020 nm, 2 nm adimli (343 nokta) spektruma cevrilir.

Bolum (train/val/test) gokyuzu bolgesine (dosyaya) gore: ayni bolgedeki yildizlar ayni bolumde.

Cikis (<out>/):
  xp_ham/<dosya>.parquet     GALAH yildizlarinin XP katsayilari (resmi ham urun)
  spektrum/<dosya>.parquet   gaia_id, flux[343], flux_error[343]  (W m^-2 nm^-1)
  etiketler.parquet          GALAH DR4 parametre + element bolluklari + bayraklar + bolum
  xp_dalgaboyu_nm.npy        343 dalga boyu
"""
import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.table import Table

CDN = "https://cdn.gea.esac.esa.int/"
WL = np.arange(336, 1021, 2.0)


def galah_quality(cat):
    t = Table.read(cat, memmap=True)
    cols = [c for c in t.colnames if t[c].ndim == 1]
    g = t[cols].to_pandas()
    m = (g.flag_sp == 0) & (g.flag_sp_fit == 0) & (g.snr_px_ccd3 > 30) & (g.gaiadr3_source_id > 0)
    if "phot_g_mean_mag" in g:
        m &= g.phot_g_mean_mag < 17.6
    g = g[m].rename(columns={"gaiadr3_source_id": "gaia_id"})
    return g.drop_duplicates("gaia_id")


def stream_file(key, want, dst, tries=5):
    for i in range(tries):
        try:
            t0 = time.time()
            with requests.get(CDN + key, stream=True, timeout=600) as r:
                r.raise_for_status()
                gz = gzip.GzipFile(fileobj=r.raw)
                keep = []
                for ch in pd.read_csv(gz, comment="#", chunksize=50000, dtype=str):
                    sid = ch.source_id.astype(np.int64)
                    keep.append(ch[sid.isin(want).values])
            df = pd.concat(keep, ignore_index=True)
            df.to_parquet(dst, index=False)
            print(f"  {len(df)} yildiz, {time.time() - t0:.0f} s", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  hata ({str(e)[:100]}), tekrar {i + 1}", flush=True)
            time.sleep(60 * (i + 1))
    raise RuntimeError(key)


def to_sampled(raw_p, dst):
    from gaiaxpy import calibrate
    df = pd.read_parquet(raw_p)
    if not len(df):
        pd.DataFrame(columns=["gaia_id", "flux", "flux_error"]).to_parquet(dst, index=False)
        return 0
    num = [c for c in df.columns if c.endswith(("_degrees_of_freedom", "_n_parameters", "_n_measurements",
                                                "_n_rejected_measurements", "_n_relevant_bases",
                                                "_basis_function_id"))]
    flt = [c for c in df.columns if c.endswith(("_standard_deviation", "_chi_squared", "_relative_shrinking"))]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in flt:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["source_id"] = df.source_id.astype(np.int64)
    arr = [c for c in df.columns if c.endswith(("_coefficients", "_coefficient_errors", "_coefficient_correlations"))]
    for c in arr:
        df[c] = df[c].map(lambda s: np.array(str(s).strip("[]").split(","), dtype=float)
                          if isinstance(s, str) and s.strip("[]") else np.array([]))
    sp, _ = calibrate(df, sampling=WL, truncation=False, save_file=False)
    out = pd.DataFrame(dict(gaia_id=sp.source_id.astype(np.int64).values,
                            flux=[np.asarray(v, np.float32).tolist() for v in sp.flux],
                            flux_error=[np.asarray(v, np.float32).tolist() for v in sp.flux_error]))
    out.to_parquet(dst, index=False)
    return len(out)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "../poltergeist")
    plan = pd.read_csv(out / "xp_dosya_plani.csv")
    (out / "xp_ham").mkdir(exist_ok=True)
    (out / "spektrum").mkdir(exist_ok=True)
    g = galah_quality(out / "galah_dr4_allstar_240705.fits")
    # bolum: gokyuzu bolgesine (dosya) gore; 16 dosyadan 2 test, 2 val
    plan = plan.reset_index(drop=True)
    parts = {k: ("test" if i % 8 == 3 else "val" if i % 8 == 6 else "train") for i, k in enumerate(plan.key)}
    hp = (g.gaia_id.values.astype(np.int64) >> 35) >> 8
    g["dosya"] = ""
    for k, h0, h1 in zip(plan.key, plan.h0, plan.h1):
        g.loc[(hp >= h0) & (hp <= h1), "dosya"] = k
    g = g[g.dosya != ""].copy()
    g["bolum"] = g.dosya.map(parts)
    want = set(g.gaia_id.astype(np.int64))
    print("hedef yildiz:", len(g), flush=True)
    total = 0
    for j, k in enumerate(plan.key):
        nm = Path(k).name.replace(".csv.gz", "")
        raw = out / "xp_ham" / f"{nm}.parquet"
        spf = out / "spektrum" / f"{nm}.parquet"
        print(f"[{j + 1}/{len(plan)}] {nm} ({parts[k]})", flush=True)
        if not raw.exists():
            stream_file(k, want, raw)
        if not spf.exists():
            n = to_sampled(raw, spf)
            print(f"  spektruma cevrildi: {n}", flush=True)
        total += len(pd.read_parquet(spf, columns=["gaia_id"]))
    have = set()
    for p in (out / "spektrum").glob("*.parquet"):
        have |= set(pd.read_parquet(p, columns=["gaia_id"]).gaia_id.astype(np.int64))
    g["xp_var"] = g.gaia_id.astype(np.int64).isin(have)
    g.drop(columns="dosya").to_parquet(out / "etiketler.parquet", index=False)
    np.save(out / "xp_dalgaboyu_nm.npy", WL)
    s = g[g.xp_var].bolum.value_counts().to_dict()
    print("Bitti:", total, "spektrum;", s)


if __name__ == "__main__":
    main()
