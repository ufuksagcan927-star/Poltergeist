#!/usr/bin/env python3
"""
LichSpec / Poltergeist v2 veri seti: GALAH DR4 + APOGEE DR17 etiketleri, Gaia DR3 XP spektrumlari.

v1 (poltergeist_xp_bulk.py) yalnizca GALAH'in en yogun 16 gokyuzu bolgesini kullaniyordu (45 bin yildiz).
v2 iki etiket kaynagini birlestirir ve Gaia'nin resmi toplu XP dosyalarindan, etiketli yildiz yogunlugu en yuksek
dosyalari hedef sayiya ulasana kadar secer. Her dosya gecici olarak indirilir, yalnizca etiketli yildizlarin
satirlari tutulur ve dosya silinir; sonra GaiaXPy ile 336-1020 nm / 2 nm (343 nokta) spektruma cevrilir.

Adimlar (her biri tekrar calistirilabilir, biten isi atlar):
  python poltergeist_v2_veri.py etiket <out> --galah galah_dr4_allstar_240705.fits --apogee allStarLite-dr17-synspec_rev1.fits
  python poltergeist_v2_veri.py plan   <out> --hedef 250000 [--v1-plan xp_dosya_plani.csv]
  python poltergeist_v2_veri.py indir  <out> [--paralel 4]
  python poltergeist_v2_veri.py bitir  <out>

Cikis (<out>/), v1 ile ayni bicim + kaynak sutunu:
  spektrum/<dosya>.parquet   gaia_id (int64), flux[343], flux_error[343]  (W m^-2 nm^-1)
  xp_ham/<dosya>.parquet     ayni yildizlarin XP katsayilari (resmi ham urun)
  etiketler.parquet          kaynak ('galah'/'apogee'), gaia_id, bolum, xp_var, teff, logg, fe_h, <x>_fe,
                             e_<ad>, flag_<ad> (0 = iyi), flag_sp. Kotu/eksik deger NaN; doldurulmaz.
                             Ayni yildiz iki kaynakta varsa iki satir olur.
  xp_dalgaboyu_nm.npy        343 dalga boyu

Bolum gokyuzu bolgesine (XP dosyasina) gore: ayni dosyadaki yildizlar (her iki kaynak) ayni bolumde.
v1'in 16 dosyasi v1'deki bolumunu korur, boylece v1 test yildizlari v2'de de test'te kalir.
"""
import argparse
import gzip
import subprocess
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from astropy.table import Table

CDN = "https://cdn.gea.esac.esa.int/"
LISTE = CDN + "Gaia/gdr3/Spectroscopy/xp_continuous_mean_spectrum/"
WL = np.arange(336, 1021, 2.0)
G_LIMIT = 17.6  # Gaia XP surekli spektrumlari G < 17.65 icin yayimlandi

# v1'in 30 elementi + APOGEE'nin iyi olctugu S
ELEMS = ["c", "n", "o", "na", "mg", "al", "si", "s", "k", "ca", "sc", "ti", "v", "cr", "mn", "co", "ni", "cu", "zn",
         "rb", "sr", "y", "zr", "mo", "ru", "ba", "la", "ce", "nd", "sm", "eu"]
PARAMS = ["teff", "logg", "fe_h"] + [f"{e}_fe" for e in ELEMS]


def healpix8(sid):
    return (np.asarray(sid, dtype=np.int64) >> 35) >> 8


def flat_table(path, hdu=1):
    t = Table.read(path, hdu=hdu, memmap=True)
    return t[[c for c in t.colnames if t[c].ndim == 1]].to_pandas()


# ---------------------------------------------------------------- etiketler
def galah_labels(path):
    g = flat_table(path)
    m = (g.flag_sp == 0) & (g.flag_sp_fit == 0) & (g.snr_px_ccd3 > 30) & (g.gaiadr3_source_id > 0)
    if "phot_g_mean_mag" in g:
        m &= g.phot_g_mean_mag < G_LIMIT
    g = g[m].rename(columns={"gaiadr3_source_id": "gaia_id"}).drop_duplicates("gaia_id")
    out = {"gaia_id": g.gaia_id.astype(np.int64).values, "kaynak": "galah", "flag_sp": 0}
    for p in PARAMS:
        v = g[p].astype(float).values if p in g else np.full(len(g), np.nan)
        e = g[f"e_{p}"].astype(float).values if f"e_{p}" in g else np.full(len(g), np.nan)
        if p in ("teff", "logg"):
            f = np.zeros(len(g), int)  # flag_sp == 0 zaten
        else:
            fc = f"flag_{p}"
            f = g[fc].fillna(1).astype(int).values if fc in g else np.ones(len(g), int)
            v = np.where(f == 0, v, np.nan)
            e = np.where(f == 0, e, np.nan)
        out[p], out[f"e_{p}"], out[f"flag_{p}"] = v, e, f
    out["snr"] = g.snr_px_ccd3.astype(float).values
    return pd.DataFrame(out)


def apogee_labels(path):
    a = flat_table(path)
    star_bad = 1 << 23
    dup = 1 << 4
    m = ((a.ASPCAPFLAG.astype(np.int64) & star_bad) == 0) & ((a.EXTRATARG.astype(np.int64) & dup) == 0)
    m &= (a.SNR > 70) & (a.GAIAEDR3_SOURCE_ID > 0) & np.isfinite(a.TEFF) & np.isfinite(a.LOGG)
    m &= a.GAIAEDR3_PHOT_G_MEAN_MAG < G_LIMIT
    a = a[m].sort_values("SNR", ascending=False).drop_duplicates("GAIAEDR3_SOURCE_ID")
    out = {"gaia_id": a.GAIAEDR3_SOURCE_ID.astype(np.int64).values, "kaynak": "apogee", "flag_sp": 0}
    for p in PARAMS:
        up = p.upper()
        if p == "teff" or p == "logg":
            v, e, f = a[up].values, a[f"{up}_ERR"].values, np.zeros(len(a), int)
        elif up in a:
            f = a[f"{up}_FLAG"].astype(np.int64).values
            ok = (f == 0) & np.isfinite(a[up].values)
            v = np.where(ok, a[up].values, np.nan)
            e = np.where(ok, a[f"{up}_ERR"].values, np.nan)
            f = np.where(ok, 0, 1)
        else:  # APOGEE bu elementi olcmuyor
            v = e = np.full(len(a), np.nan)
            f = np.ones(len(a), int)
        out[p], out[f"e_{p}"], out[f"flag_{p}"] = v.astype(float), e.astype(float), f
    out["snr"] = a.SNR.astype(float).values
    return pd.DataFrame(out)


def cmd_etiket(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    if a.galah:
        g = galah_labels(a.galah)
        print("GALAH kalite yildiz:", len(g), flush=True)
        parts.append(g)
    if a.apogee:
        p = apogee_labels(a.apogee)
        print("APOGEE kalite yildiz:", len(p), flush=True)
        parts.append(p)
    lab = pd.concat(parts, ignore_index=True)
    lab.to_parquet(out / "etiketler_ham.parquet", index=False)
    both = lab.gaia_id.duplicated(keep=False).sum() // 2
    print("toplam satir:", len(lab), "tekil yildiz:", lab.gaia_id.nunique(), "iki kaynakta ortak:", both)


# ---------------------------------------------------------------- plan
def file_list(out):
    p = out / "xp_dosyalari.csv"
    if p.exists():
        return pd.read_csv(p)
    md5 = requests.get(LISTE + "_MD5SUM.txt", timeout=120).text.split()
    keys = ["Gaia/gdr3/Spectroscopy/xp_continuous_mean_spectrum/" + k for k in md5 if k.endswith(".csv.gz")]
    sizes = []
    with requests.Session() as s:
        for i, k in enumerate(keys):
            for _ in range(5):
                try:
                    sizes.append(int(s.head(CDN + k, timeout=60).headers["Content-Length"]))
                    break
                except Exception:  # noqa: BLE001
                    time.sleep(5)
            else:
                sizes.append(-1)
    f = pd.DataFrame({"key": keys, "size": sizes})
    f.to_csv(p, index=False)
    return f


def cmd_plan(a):
    out = Path(a.out)
    f = file_list(out)
    rng = f.key.str.extract(r"_(\d+)-(\d+)\.csv\.gz").astype(int)
    f["h0"], f["h1"] = rng[0], rng[1]
    f = f.sort_values("h0").reset_index(drop=True)
    lab = pd.read_parquet(out / "etiketler_ham.parquet", columns=["gaia_id", "kaynak"])
    uniq = lab.drop_duplicates("gaia_id")
    idx = np.searchsorted(f.h1.values, healpix8(uniq.gaia_id.values))
    f["yildiz"] = np.bincount(idx, minlength=len(f))[:len(f)]
    for k in ("galah", "apogee"):
        s = lab[lab.kaynak == k]
        f[k] = np.bincount(np.searchsorted(f.h1.values, healpix8(s.gaia_id.values)), minlength=len(f))[:len(f)]
    f["yogunluk"] = f.yildiz / (f["size"] / 1e9)
    v1 = {}
    if a.v1_plan:
        p = pd.read_csv(a.v1_plan).reset_index(drop=True)
        v1 = {Path(k).name: ("test" if i % 8 == 3 else "val" if i % 8 == 6 else "train") for i, k in enumerate(p.key)}
    f["name"] = f.key.map(lambda k: Path(k).name)
    f["v1"] = f.name.isin(v1)
    f = f.sort_values(["v1", "yogunluk"], ascending=[False, False]).reset_index(drop=True)
    f["kum_yildiz"] = f.yildiz.cumsum()
    f["kum_GB"] = f["size"].cumsum() / 1e9
    pick = f[f.kum_yildiz.shift(fill_value=0) < a.hedef].copy()

    def part(name):
        if name in v1:
            return v1[name]
        r = int(hashlib.md5(name.encode()).hexdigest(), 16) % 10  # sabit, tekrar uretilebilir
        return "test" if r < 2 else "val" if r == 2 else "train"  # ~%20 test, ~%10 val (dosya sayisi olarak)

    pick["bolum"] = pick.name.map(lambda n: part(n))
    pick = pick.drop(columns="name")
    pick.to_csv(out / "xp_dosya_plani_v2.csv", index=False)
    print(pick.groupby("bolum")[["yildiz", "galah", "apogee"]].sum().to_string())
    print("secilen dosya:", len(pick), "yildiz:", int(pick.yildiz.sum()), "GB:", round(pick["size"].sum() / 1e9, 1))


# ---------------------------------------------------------------- indir
def stream_file(key, want_path, dst, tries=6):
    """Dosyayi gecici olarak indirir, yalnizca istenen yildizlarin satirlarini tutar, gecici dosyayi siler."""
    want = set(np.load(want_path))
    gzp = dst.with_suffix(".csv.gz")
    for i in range(tries):
        try:
            t0 = time.time()
            subprocess.run(["curl", "-fsS", "--retry", "5", "-C", "-", "-o", str(gzp), CDN + key], check=True)
            n_yorum = 0
            with gzip.open(gzp, "rt") as txt:
                while txt.readline().startswith("#"):  # ECSV baslik yorumlari
                    n_yorum += 1
            keep = [ch[ch.source_id.astype(np.int64).isin(want).values]
                    for ch in pd.read_csv(gzp, skiprows=n_yorum, chunksize=5000, dtype=str)]
            df = pd.concat(keep, ignore_index=True)
            tmp = dst.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.rename(dst)
            gzp.unlink()
            return f"{key}: {len(df)} yildiz, {time.time() - t0:.0f} s"
        except Exception as e:  # noqa: BLE001
            print(f"  {key} hata ({str(e)[:100]}), tekrar {i + 1}", flush=True)
            gzp.unlink(missing_ok=True)
            time.sleep(30 * (i + 1))
    raise RuntimeError(key)


def to_sampled(raw_p, dst):
    from gaiaxpy import calibrate
    df = pd.read_parquet(raw_p)
    if not len(df):
        pd.DataFrame(columns=["gaia_id", "flux", "flux_error"]).to_parquet(dst, index=False)
        return 0
    for c in df.columns:
        if c.endswith(("_degrees_of_freedom", "_n_parameters", "_n_measurements", "_n_rejected_measurements",
                       "_n_relevant_bases", "_basis_function_id", "_standard_deviation", "_chi_squared",
                       "_relative_shrinking")):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["source_id"] = df.source_id.astype(np.int64)
    for c in [c for c in df.columns if c.endswith(("_coefficients", "_coefficient_errors",
                                                   "_coefficient_correlations"))]:
        df[c] = df[c].map(lambda s: np.array(str(s).strip("[]").split(","), dtype=float)
                          if isinstance(s, str) and s.strip("[]") else np.array([]))
    sp, _ = calibrate(df, sampling=WL, truncation=False, save_file=False)
    out = pd.DataFrame(dict(gaia_id=sp.source_id.astype(np.int64).values,
                            flux=[np.asarray(v, np.float32).tolist() for v in sp.flux],
                            flux_error=[np.asarray(v, np.float32).tolist() for v in sp.flux_error]))
    out.to_parquet(dst, index=False)
    return len(out)


def cmd_indir(a):
    out = Path(a.out)
    plan = pd.read_csv(out / "xp_dosya_plani_v2.csv")
    (out / "xp_ham").mkdir(exist_ok=True)
    (out / "spektrum").mkdir(exist_ok=True)
    lab = pd.read_parquet(out / "etiketler_ham.parquet", columns=["gaia_id"])
    want_path = out / "_istenen_id.npy"
    np.save(want_path, np.unique(lab.gaia_id.values.astype(np.int64)))
    todo = [k for k in plan.key if not (out / "xp_ham" / Path(k).name.replace(".csv.gz", ".parquet")).exists()]
    print(f"indirilecek {len(todo)}/{len(plan)} dosya", flush=True)
    with ProcessPoolExecutor(a.paralel) as ex:
        futs = {ex.submit(stream_file, k, want_path,
                          out / "xp_ham" / Path(k).name.replace(".csv.gz", ".parquet")): k for k in todo}
        for n, fu in enumerate(as_completed(futs), 1):
            print(f"[{n}/{len(todo)}] {fu.result()}", flush=True)
    for k in plan.key:
        nm = Path(k).name.replace(".csv.gz", "")
        spf = out / "spektrum" / f"{nm}.parquet"
        if not spf.exists():
            print(f"spektrum {nm}: {to_sampled(out / 'xp_ham' / f'{nm}.parquet', spf)}", flush=True)


# ---------------------------------------------------------------- bitir
def cmd_bitir(a):
    out = Path(a.out)
    plan = pd.read_csv(out / "xp_dosya_plani_v2.csv").sort_values("h0").reset_index(drop=True)
    lab = pd.read_parquet(out / "etiketler_ham.parquet")
    hp = healpix8(lab.gaia_id.values)
    idx = np.searchsorted(plan.h1.values, hp)
    inside = (idx < len(plan))
    inside[inside] &= hp[inside] >= plan.h0.values[idx[inside]]
    lab = lab[inside].copy()
    lab["bolum"] = plan.bolum.values[idx[inside]]
    have = set()
    for p in (out / "spektrum").glob("*.parquet"):
        have |= set(pd.read_parquet(p, columns=["gaia_id"]).gaia_id.astype(np.int64))
    lab["xp_var"] = lab.gaia_id.isin(have)
    cols = ["gaia_id", "kaynak", "bolum", "xp_var", "flag_sp", "snr"]
    for p in PARAMS:
        cols += [p, f"e_{p}", f"flag_{p}"]
    lab = lab[cols]
    lab.to_parquet(out / "etiketler.parquet", index=False)
    np.save(out / "xp_dalgaboyu_nm.npy", WL)
    ok = lab[lab.xp_var]
    print("spektrumlu satir:", len(ok), "tekil yildiz:", ok.gaia_id.nunique())
    print(ok.groupby(["kaynak", "bolum"]).size().unstack().to_string())
    cnt = ok.groupby("kaynak")[PARAMS].count().T
    cnt.to_csv(out / "etiket_sayilari.csv")
    print(cnt.to_string())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("etiket")
    e.add_argument("out")
    e.add_argument("--galah")
    e.add_argument("--apogee")
    p = sub.add_parser("plan")
    p.add_argument("out")
    p.add_argument("--hedef", type=int, default=250000)
    p.add_argument("--v1-plan")
    d = sub.add_parser("indir")
    d.add_argument("out")
    d.add_argument("--paralel", type=int, default=4)
    b = sub.add_parser("bitir")
    b.add_argument("out")
    a = ap.parse_args()
    {"etiket": cmd_etiket, "plan": cmd_plan, "indir": cmd_indir, "bitir": cmd_bitir}[a.cmd](a)


if __name__ == "__main__":
    main()
