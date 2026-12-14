#!/usr/bin/env python3
"""
Poltergeist v2 egitimi: Gaia XP spektrumu (343 nokta) -> Teff, logg, [Fe/H] ve element bolluklari [X/Fe],
her biri icin kendi belirsizligiyle.

v1'e gore farklar
- Ag: artik bloklu, kanal dikkatli daha derin 1B CNN (model.NetV2, genislik 64 ile ~5,8 M parametre; v1 ~1,5 M).
- Birden fazla etiket kaynagi (GALAH, APOGEE ...): etiketler.parquet'te `kaynak` sutunu varsa her kaynak icin
  ogrenilen bir kayma (ofset) ve belirsizlik payi egitimde eklenir. Tahmin her zaman referans kaynagin
  (--referans, varsayilan galah) olceginde verilir.
- Etiket hatasi kayipta hesaba katilir: toplam varyans = agin varyansi + e_<ad>^2. Ag, etiketin kendi
  gurultusunu degil spektrumdan gelen belirsizligi ogrenir.
- Gurultu arttirma gercek flux_error ile: her adimda aki = F + k * E * N(0,1).
- Coklu tohum (ensemble): --tohum 0 1 2 -> uc ag; tahmin ortalamasi ve dagilimi birlestirilir.
- Colab/Kaggle kopmasina karsi her epoch sonunda kayit; ayni komut tekrar calistirilinca kaldigi yerden surer.
- bf16 karisik hassasiyet (L4, A100, H100); desteklemeyen kartta fp32.

Veri bicimi (v1 ile ayni, data/poltergeist_xp_bulk.py yazar):
  <data>/spektrum/*.parquet   gaia_id, flux[343], flux_error[343]
  <data>/etiketler.parquet    gaia_id, bolum (train/val/test), xp_var, teff, logg, fe_h, <x>_fe,
                              e_<ad>, flag_<ad> (0 = iyi), flag_sp; istege bagli: kaynak

Cikis (--out):
  uye_<tohum>.pt, son_<tohum>.pt (kaldigi yerden surdurme), model.pt (butun uyeler, predict.py ile kullanilir),
  test_sonuclari.csv, test_grafikleri.png, egitim_kaydi.txt, ozet.json

    python train_v2.py --data <veri klasoru> --out runs/v2
    python train_v2.py --data <veri> --out runs/v2 --tohum 0 1 2 --genislik 96   # daha buyuk, 3'lu ensemble
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NetV2  # noqa: E402

PARAMS = ("teff", "logg", "fe_h")
warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")


def arguments(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, nargs="+", help="veri klasor(ler)i; birden fazlasi birlestirilir")
    ap.add_argument("--out", default="runs/v2")
    ap.add_argument("--tohum", type=int, nargs="+", default=[0], help="her tohum bir ag (ensemble)")
    ap.add_argument("--epoch", type=int, default=200)
    ap.add_argument("--sabir", type=int, default=30, help="dogrulama iyilesmezse kac epoch sonra dur")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--genislik", type=int, default=64)
    ap.add_argument("--blok", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--gurultu", type=float, default=1.0, help="arttirma: aki += k * flux_error * N(0,1)")
    ap.add_argument("--beta", type=float, default=0.5, help="beta-NLL (0 = saf Gauss NLL)")
    ap.add_argument("--etiket-hatasi", type=int, default=1, help="1: e_<ad> kayiptaki varyansa eklenir")
    ap.add_argument("--min-etiket", type=int, default=150, help="egitimde bundan az etiketi olan cikti atlanir")
    ap.add_argument("--referans", default="galah", help="tahminlerin olcegi bu kaynaga gore")
    ap.add_argument("--hedefler", nargs="*", help="yalnizca bu ciktilar (ornek: teff logg fe_h mg_fe)")
    ap.add_argument("--max-yildiz", type=int, default=0, help="hizli deneme icin yildiz siniri (0 = hepsi)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--onnx", type=int, default=1, help="1: sonunda poltergeist_v2.onnx da yazilir")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- veri
def load_data(dirs, out, max_n=0):
    """Spektrum ve etiketleri birlestirir; bir kez okunduktan sonra out/onbellek.npz'den hizli yuklenir."""
    cache = out / "onbellek.npz"
    labs, sps = [], []
    for d in dirs:
        d = Path(d)
        parts = [d / "etiketler.parquet"] if (d / "etiketler.parquet").exists() else \
            sorted(d.glob("etiketler_*.parquet"))  # parcali kopya (etiketler_0.parquet, _1, ...)
        if not parts:
            raise SystemExit(f"etiketler.parquet yok: {d}")
        lab = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if "xp_var" in lab:
            lab = lab[lab.xp_var.astype(bool)]
        if "kaynak" not in lab:
            lab["kaynak"] = "galah"
        labs.append(lab)
        files = sorted(glob.glob(str(d / "spektrum" / "*.parquet")))
        if not files:
            raise SystemExit(f"spektrum dosyasi yok: {d / 'spektrum'}")
        sps += files
    lab = pd.concat(labs, ignore_index=True)
    lab["gaia_id"] = lab.gaia_id.astype(np.int64)
    lab["kaynak"] = lab.kaynak.astype(str).str.lower()

    key = f"{sorted(sps)}|{[os.path.getsize(p) for p in sorted(sps)]}"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key:
            ids, F, E = z["ids"], z["F"], z["E"]
            print(f"onbellekten okundu: {len(ids)} spektrum", flush=True)
        else:
            cache.unlink()
    if not cache.exists():
        ids, F, E = [], [], []
        for p in sps:
            s = pd.read_parquet(p)
            ids.append(s.gaia_id.values.astype(np.int64))
            F.append(np.stack(s.flux.values).astype(np.float32))
            E.append(np.stack(s.flux_error.values).astype(np.float32))
            print(f"  {Path(p).name}: {len(s)}", flush=True)
        ids, F, E = np.concatenate(ids), np.concatenate(F), np.concatenate(E)
        _, first = np.unique(ids, return_index=True)  # ayni yildiz iki dosyada varsa birini tut
        ids, F, E = ids[first], F[first], E[first]
        np.savez(cache, ids=ids, F=F, E=E, key=np.array(key))

    ok = np.isfinite(F).all(1) & np.isfinite(E).all(1) & (F.mean(1) > 0)
    ids, F, E = ids[ok], F[ok], E[ok]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    lab = lab[lab.gaia_id.isin(pos.index)].reset_index(drop=True)
    if "bolum" not in lab:
        lab["bolum"] = sky_split(lab.gaia_id.values)
        print("etiketlerde 'bolum' yok: gok bolgesine (HEALPix 5) gore ayrildi", flush=True)
    if max_n and len(lab) > max_n:
        lab = lab.sample(max_n, random_state=0).reset_index(drop=True)
    row = pos.loc[lab.gaia_id.values].values  # her etiket satirinin spektrum satiri
    return lab, F, E, row


def sky_split(gid):
    """HEALPix seviye 5 bolgesine gore ~%80/10/10; ayni bolgedeki yildizlar ayni bolumde."""
    hp = (np.asarray(gid, np.int64) >> 35) >> 14
    h = (hp * 2654435761) % 100
    return np.where(h < 10, "test", np.where(h < 20, "val", "train"))


def build_targets(lab, args):
    cols = [c for c in PARAMS if c in lab]
    cols += sorted(c for c in lab.columns if c.endswith("_fe") and c != "fe_h"
                   and not c.startswith(("e_", "flag_", "nn_")))
    if args.hedefler:
        cols = [c for c in cols if c in args.hedefler]
    Y = np.full((len(lab), len(cols)), np.nan, np.float32)
    Ev = np.zeros_like(Y)
    for j, c in enumerate(cols):
        v = pd.to_numeric(lab[c], errors="coerce").values.astype(np.float32)
        good = np.isfinite(v)
        f = lab.get(f"flag_{c}")
        if f is not None:
            good &= (pd.to_numeric(f, errors="coerce").fillna(1).values == 0)
        if c in PARAMS and "flag_sp" in lab:
            good &= pd.to_numeric(lab.flag_sp, errors="coerce").fillna(1).values == 0
        Y[good, j] = v[good]
        e = lab.get(f"e_{c}")
        if e is not None:
            Ev[:, j] = np.nan_to_num(pd.to_numeric(e, errors="coerce").values.astype(np.float32), nan=0.0)
    tr = lab.bolum.values == "train"
    n_tr = np.isfinite(Y[tr]).sum(0)
    keep = n_tr >= args.min_etiket
    dropped = [f"{c} ({n})" for c, n, k in zip(cols, n_tr, keep) if not k]
    if dropped:
        print("az etiket, atlandi:", ", ".join(dropped), flush=True)
    cols = [c for c, k in zip(cols, keep) if k]
    return cols, Y[:, keep], np.clip(Ev[:, keep], 0, None)


def features(F, E, noise=0.0):
    """v1 ile ayni girdi: kanal 0 = log(aki / ortalama aki), kanal 1 = goreli hata. (torch, GPU'da)"""
    if noise > 0:
        F = F + noise * E * torch.randn_like(F)
    m = F.mean(1, keepdim=True).clamp(min=1e-30)
    x0 = torch.log((F / m).clamp(min=1e-3))
    x1 = (E / F.abs().clamp(min=1e-30)).clamp(0, 5)
    return torch.stack([x0, x1], 1)


# ---------------------------------------------------------------- egitim
class Wrapped(nn.Module):
    """Ag + kaynak basina kayma ve belirsizlik payi (referans kaynak icin sifir)."""
    def __init__(self, net, n_src, n_out, ref_has=None):
        super().__init__()
        self.net = net
        # referans kaynakta hic etiketi olmayan cikti (ornek: yalniz APOGEE'de olan s_fe) icin kayma tanimsiz: kapali
        self.register_buffer("acik", torch.ones(n_out) if ref_has is None else torch.as_tensor(ref_has).float())
        self.off = nn.Parameter(torch.zeros(n_src, n_out))
        self.lvo = nn.Parameter(torch.zeros(n_src, n_out))

    def forward(self, x, src):
        m, lv = self.net(x)
        mask = (src > 0).float().unsqueeze(1)  # 0 = referans
        mask = mask * self.acik
        return m + self.off[src] * mask, lv + self.lvo[src] * mask


def nll(mean, logv, y, msk, ev2, beta):
    var = logv.exp() + ev2
    r2 = (y - mean) ** 2
    loss = 0.5 * (torch.log(var) + r2 / var)
    if beta > 0:
        loss = loss * var.detach() ** beta
    return (loss * msk).sum() / msk.sum().clamp(min=1)


def robust_sd(r):
    return float(1.4826 * np.median(np.abs(r - np.median(r))))


def train_one(seed, D, args, out, log):
    dev, amp = D["dev"], D["amp"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = NetV2(D["n_out"], genislik=args.genislik, blok=args.blok, drop=args.dropout)
    model = Wrapped(net, D["n_src"], D["n_out"], D["ref_has"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    itr, iva = D["itr"], D["iva"]
    steps = args.epoch * math.ceil(len(itr) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    ck = out / f"son_{seed}.pt"
    best, wait, ep0, best_state = 1e9, 0, 0, None
    if ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"]), sched.load_state_dict(s["sched"])
        best, wait, ep0, best_state = s["best"], s["wait"], s["epoch"] + 1, s["best_state"]
        torch.set_rng_state(s["rng"])
        log(f"[tohum {seed}] kaldigi yerden: epoch {ep0}, en iyi dogrulama {best:.4f}")
        if s.get("bitti"):
            model.load_state_dict(best_state)
            return model
    if ep0 == 0:
        log(f"[tohum {seed}] parametre: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    t0 = time.time()
    g = np.random.default_rng(seed + 1000 * ep0)
    for ep in range(ep0, args.epoch):
        model.train()
        perm = g.permutation(itr)
        tot, nb = 0.0, 0
        for s in range(0, len(perm), args.batch):
            b = torch.as_tensor(perm[s:s + args.batch], device=dev)
            if len(b) < 2:
                continue
            r = D["row"][b]
            x = (features(D["F"][r], D["E"][r], args.gurultu) - D["xmu"]) / D["xsd"]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                m, lv = model(x, D["src"][b])
            loss = nll(m.float(), lv.float(), D["Y"][b], D["M"][b], D["E2"][b], args.beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            tot, nb = tot + loss.item(), nb + 1
        vl = evaluate_loss(model, D, iva, amp)
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        stop = wait >= args.sabir or ep == args.epoch - 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), best=best,
                        wait=wait, epoch=ep, best_state=best_state, rng=torch.get_rng_state(), bitti=stop), ck)
        if ep % 5 == 0 or stop:
            log(f"[tohum {seed}] epoch {ep:3d}  egitim {tot / max(nb, 1):.4f}  dogrulama {vl:.4f}  "
                f"en iyi {best:.4f}  ({time.time() - t0:.0f} s)")
        if wait >= args.sabir:
            log(f"[tohum {seed}] erken durdurma: epoch {ep}")
            break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def run(model, D, idx, amp, ref=False):
    """idx satirlari icin olcekli ortalama ve log varyans; ref=True ise kaynak kaymasi uygulanmaz."""
    model.eval()
    ms, ls = [], []
    for s in range(0, len(idx), 4096):
        b = torch.as_tensor(idx[s:s + 4096], device=D["dev"])
        x = (features(D["F"][D["row"][b]], D["E"][D["row"][b]]) - D["xmu"]) / D["xsd"]
        src = torch.zeros_like(D["src"][b]) if ref else D["src"][b]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            m, lv = model(x, src)
        ms.append(m.float()), ls.append(lv.float())
    return torch.cat(ms), torch.cat(ls)


def evaluate_loss(model, D, idx, amp):
    m, lv = run(model, D, idx, amp)
    b = torch.as_tensor(idx, device=D["dev"])
    return nll(m, lv, D["Y"][b], D["M"][b], D["E2"][b], 0.0).item()


def main(argv=None):
    args = arguments(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "egitim_kaydi.txt", "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    amp = dev == "cuda" and torch.cuda.is_bf16_supported()
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    log(f"=== {time.strftime('%Y-%m-%d %H:%M')}  cihaz {dev}"
        f"{' (' + torch.cuda.get_device_name() + ')' if dev == 'cuda' else ''}  bf16 {amp}")
    log("ayarlar: " + json.dumps({k: v for k, v in vars(args).items()}))

    lab, F, E, row = load_data(args.data, out, args.max_yildiz)
    targets, Y, Ev = build_targets(lab, args)
    part = lab.bolum.values
    tr, va, te = part == "train", part == "val", part == "test"
    srcs = sorted(lab.kaynak.unique(), key=lambda s: (s != args.referans, s))
    src = lab.kaynak.map({s: i for i, s in enumerate(srcs)}).values.astype(np.int64)
    log(f"etiket satiri: train {tr.sum()}  val {va.sum()}  test {te.sum()}  | cikti {len(targets)} | "
        f"kaynak {dict(lab.kaynak.value_counts())}  (referans: {srcs[0]})")
    if srcs[0] != args.referans:
        log(f"UYARI: referans kaynak '{args.referans}' veride yok, '{srcs[0]}' referans alindi")

    ref_tr = tr & (src == 0)
    mu = np.nanmean(np.where(ref_tr[:, None], Y, np.nan), 0)
    sd = np.nanstd(np.where(ref_tr[:, None], Y, np.nan), 0) + 1e-6
    mu, sd = np.where(np.isfinite(mu), mu, np.nanmean(Y[tr], 0)), np.where(np.isfinite(sd), sd, np.nanstd(Y[tr], 0) + 1e-6)
    Ys = np.nan_to_num((Y - mu) / sd)
    M = np.isfinite(Y)
    E2 = (Ev / sd) ** 2 if args.etiket_hatasi else np.zeros_like(Ev)

    t = lambda a: torch.as_tensor(a, device=dev)  # noqa: E731
    D = dict(dev=dev, amp=amp, F=t(F), E=t(E), row=t(row), src=t(src), Y=t(Ys.astype(np.float32)),
             M=t(M.astype(np.float32)), E2=t(E2.astype(np.float32)), n_out=len(targets), n_src=len(srcs),
             itr=np.where(tr)[0], iva=np.where(va)[0], ref_has=M[ref_tr].any(0))
    if not D["ref_has"].all():
        log(f"referans kaynakta etiketi olmayan cikti (diger kaynagin olceginde): "
            f"{', '.join(c for c, h in zip(targets, D['ref_has']) if not h)}")
    used = np.unique(row[tr])
    X0 = features(D["F"][t(used)], D["E"][t(used)])
    D["xmu"], D["xsd"] = X0.mean((0, 2), keepdim=True), X0.std((0, 2), keepdim=True) + 1e-6
    del X0

    mimari = dict(genislik=args.genislik, blok=args.blok, drop=args.dropout)
    members, offsets = [], []
    for seed in args.tohum:
        model = train_one(seed, D, args, out, log)
        members.append({k[4:]: v.cpu() for k, v in model.state_dict().items() if k.startswith("net.")})
        acik = model.acik.cpu().numpy()
        offsets.append(dict(ofset=(model.off.detach().cpu().numpy() * acik * sd).tolist(),
                            logvar_payi=model.lvo.detach().cpu().numpy().tolist()))
        torch.save(dict(state=members[-1], targets=targets, mu=mu.tolist(), sd=sd.tolist(),
                        xmu=D["xmu"].squeeze().tolist(), xsd=D["xsd"].squeeze().tolist(), mimari=mimari),
                   out / f"uye_{seed}.pt")

    # ---------------- ensemble ve test
    ozet = dict(targets=targets, mu=mu.tolist(), sd=sd.tolist(), xmu=D["xmu"].squeeze().tolist(),
                xsd=D["xsd"].squeeze().tolist(), mimari=mimari, kaynaklar=srcs, kaynak_ofset=offsets,
                surum="v2", tohumlar=args.tohum)
    torch.save(dict(ozet, states=members, state=members[0]), out / "model.pt")

    ite = np.where(te)[0]
    means, vars_ = [], []
    for st in members:
        net = NetV2(len(targets), **mimari).to(dev)
        net.load_state_dict(st)
        w = Wrapped(net, len(srcs), len(targets)).to(dev)
        m, lv = run(w, D, ite, amp, ref=True)
        means.append(m.cpu().numpy()), vars_.append(lv.exp().cpu().numpy())
    means, vars_ = np.stack(means), np.stack(vars_)
    P = means.mean(0) * sd + mu
    U = np.sqrt(vars_.mean(0) + means.var(0)) * sd
    # kaynak kaymasi: test etiketi referans olmayan kaynaktansa, karsilastirma icin o kaynagin olcegine cevir
    off_mean = np.mean([np.asarray(o["ofset"]) for o in offsets], 0)
    P_cmp = P + off_mean[src[ite]] * (src[ite] > 0)[:, None]

    def table(sel):
        rows = []
        for j, c in enumerate(targets):
            m = M[ite, j] & sel
            if m.sum() < 20:
                continue
            y, p, u = Y[ite, j][m], P_cmp[m, j], U[m, j]
            r = p - y
            tol = 100.0 if c == "teff" else 0.1
            e = Ev[ite, j][m]
            z = r / np.sqrt(u ** 2 + e ** 2)
            rows.append(dict(cikti=c, test_yildiz=int(m.sum()), sapma=float(np.median(r)), sacilma=robust_sd(r),
                             rmse=float(np.sqrt(np.mean(r ** 2))),
                             taban_sacilma=robust_sd(y - np.nanmean(Y[tr, j])),
                             etiket_hata=float(np.median(e)) if e.any() else np.nan,
                             tahmin_sigma=float(np.median(u)),
                             z_sacilma=robust_sd(z),  # ~1 ise belirsizlikler dogru
                             tolerans=tol, tolerans_ici_yuzde=float(100 * np.mean(np.abs(r) < tol)),
                             tolerans2_ici_yuzde=float(100 * np.mean(np.abs(r) < 2 * tol)),
                             korelasyon=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else np.nan))
        return pd.DataFrame(rows)

    rows = table(np.ones(len(ite), bool))
    if len(srcs) > 1:  # kaynak bazli tablo
        per = [table(src[ite] == k).assign(kaynak=s_) for k, s_ in enumerate(srcs)]
        pd.concat(per, ignore_index=True).to_csv(out / "test_sonuclari_kaynak.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(out / "test_sonuclari.csv", index=False)
    pd.set_option("display.width", 220)
    log("\nTEST (egitimde gorulmemis gok bolgeleri):\n" + res.round(3).to_string(index=False))
    if len(srcs) > 1:
        for k, s_ in enumerate(srcs):
            log(f"kaynak ofseti {s_}: " + ", ".join(f"{c} {o:+.3f}" for c, o in zip(targets, off_mean[k]) if o))
    good = res[res.tolerans2_ici_yuzde >= 97].cikti.tolist()
    log(f"\n%97 hedefini (±2 tolerans) gecen: {len(good)}/{len(res)}: {', '.join(good)}")
    json.dump(dict(ozet_metin=f"{len(good)}/{len(res)} cikti %97 hedefinde", hedefte=good,
                   test=res.to_dict("records")), open(out / "ozet.json", "w"), indent=1, default=float)

    plot(res, targets, Y[ite], P_cmp, M[ite], out)
    if args.onnx:
        try:
            from export_onnx import export
            export(out / "model.pt", out / "poltergeist_v2.onnx")
        except Exception as ex:  # noqa: BLE001
            log(f"ONNX yazilamadi ({ex}); sonra: python export_onnx.py {out / 'model.pt'}")
    log(f"kaydedildi: {out}")


def plot(res, targets, Y, P, M, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [c for c in ["teff", "logg", "fe_h", "mg_fe", "si_fe", "ca_fe", "ni_fe", "ba_fe", "o_fe"]
            if c in targets and c in set(res.cikti)]
    if not show:
        return
    n = math.ceil(len(show) / 3)
    fig, axs = plt.subplots(n, 3, figsize=(13, 4.2 * n), squeeze=False)
    for ax in axs.flat[len(show):]:
        ax.axis("off")
    for ax, c in zip(axs.flat, show):
        j = targets.index(c)
        m = M[:, j]
        ax.hexbin(Y[m, j], P[m, j], gridsize=60, bins="log", cmap="viridis", mincnt=1)
        lo, hi = np.percentile(Y[m, j], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "r-", lw=1)
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi)
        s = res[res.cikti == c].iloc[0]
        ax.set_title(f"{c}: sacilma {s.sacilma:.3g}, ±2tol %{s.tolerans2_ici_yuzde:.1f}, n={s.test_yildiz}")
        ax.set_xlabel("etiket (dogru)"), ax.set_ylabel("Poltergeist v2 (tahmin)")
    fig.suptitle("Poltergeist v2 - TEST yildizlari (egitimde hic gorulmemis gokyuzu bolgeleri)")
    fig.tight_layout()
    fig.savefig(out / "test_grafikleri.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
