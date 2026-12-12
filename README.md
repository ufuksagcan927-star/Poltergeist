<h1 align="center">Poltergeist</h1>

<p align="center">
  Reads a star's chemistry from its Gaia spectrum: temperature, surface gravity, metallicity and 30 element abundances, each with its own uncertainty.<br>
  One of the three models of <b><a href="https://github.com/ufuksagcan927-star/LichSpec">LichSpec</a></b>.
</p>

<p align="center">
  <a href="https://ufuksagcan927-star.github.io/LichSpec/">LichSpec sky explorer</a> ·
  <a href="LICENSE">MIT licence</a>
</p>

---

LichSpec takes its names from the pulsar **Lich (PSR B1257+12)**, the first star found to host planets.
**Poltergeist** is its middle planet, PSR B1257+12 b (0.36 AU, 66 days). Its siblings are
[Phobetor](https://github.com/ufuksagcan927-star/Phobetor) (finds and classifies objects in images) and
[Draugr](https://github.com/ufuksagcan927-star/Draugr) (explains the results in plain language).

**Input:** a Gaia DR3 XP spectrum, 336–1020 nm in 2 nm steps (343 points), with its errors. Gaia measured one for
about 220 million stars, so Poltergeist can be applied to all of them.

**Output:** T<sub>eff</sub>, log g, [Fe/H] and [X/Fe] for C, N, O, Na, Mg, Al, Si, K, Ca, Sc, Ti, V, Cr, Mn, Co, Ni, Cu,
Zn, Rb, Sr, Y, Zr, Mo, Ru, Ba, La, Ce, Nd, Sm, Eu, each with a 1σ uncertainty that the network predicts for that star.

**Labels:** GALAH DR4 (Buder et al. 2025), high-resolution ground-based spectroscopy. Only GALAH's best measurements
are used (`flag_sp == 0`, `flag_sp_fit == 0`, S/N > 30, and for each element `flag_<X> == 0`); everything else is
masked out of the loss, never filled in.

## Results

45,239 stars (32,139 train / 4,266 validation / 8,834 test). The split is by **sky region**: test stars come from parts
of the sky the network never saw. Scatter is the robust standard deviation (1.4826 × MAD) of prediction − GALAH.

<p align="center"><img src="docs/test_grafikleri.png" alt="Predicted versus GALAH values for Teff, log g, [Fe/H], [Mg/Fe], [Si/Fe], [Ca/Fe], [Ni/Fe], [Ba/Fe], [O/Fe] on the test stars" width="820"></p>

| | Test stars | Scatter | Within ±2 tol.\* | Correlation |
|---|---|---|---|---|
| T<sub>eff</sub> | 8,834 | **65 K** | 97.9 % | 0.989 |
| log g | 8,834 | **0.10** | 90.7 % | 0.984 |
| [Fe/H] | 7,847 | **0.066** | 97.1 % | 0.964 |

\* ±200 K for T<sub>eff</sub>, ±0.2 dex for the others.

Element abundances [X/Fe], test scatter (dex) and share within ±0.2 dex:

| Reliable (≥ 97 % within ±0.2) | Usable (82–95 %) | Weak (< 82 %) |
|---|---|---|
| Ni 0.028, Cr 0.029, Ti 0.041, Si 0.043, Mn 0.046, Ca 0.052, V 0.053, Co 0.053, Sc 0.054, Mg 0.056, Na 0.057, C 0.059, Cu 0.065 | K 0.085, Y 0.086, N 0.089, Zn 0.097, Al 0.099, Ba 0.103, Zr 0.125, La 0.123, O 0.131, Nd 0.127, Sm 0.126 | Rb 0.24, Ru 0.18, Eu 0.19, Ce 0.15, Sr 0.15, Mo 0.15 |

The weak ones have few GALAH labels (Mo 287, Ru 464, Sr 768 test stars) and lines too narrow for the low-resolution
XP spectrum, so for them the network mostly learns how they follow temperature and metallicity. Read them with their
predicted uncertainty. Full table: [`results/test_sonuclari.csv`](results/test_sonuclari.csv).

The predicted uncertainties match the real errors: on 1,825 stars of one sky region, the median predicted σ for
T<sub>eff</sub> is 71 K against a measured scatter of 62 K; for [Fe/H] 0.073 against 0.062.

## How it works

- The flux is divided by its own mean and its log is taken: distance and brightness drop out, only the **shape** of the
  spectrum is left. The relative error is a second input channel.
- A 1-D convolutional network (three stages, 32 → 64 → 128 channels) plus the raw normalised spectrum feed two dense
  layers. For every output it predicts a mean and a log variance and is trained with a Gaussian negative log-likelihood,
  so it learns how sure it is star by star.
- AdamW, one-cycle schedule, light noise augmentation, early stopping on the validation split.

## Use

```
pip install torch --index-url https://download.pytorch.org/whl/cu128   # PyTorch for your GPU
pip install -r requirements.txt

python predict.py --model model.pt --spectra spectra.parquet --out predictions.csv
```

`spectra.parquet` holds `gaia_id`, `flux[343]`, `flux_error[343]` (W m⁻² nm⁻¹, GaiaXPy sampling 336–1020 nm, step 2 nm).
The output has one column per value and a `_hata` (uncertainty) column next to it.

Rebuild the dataset and train:

```
python data/xp_plan.py <out>                 # match GALAH stars to Gaia's bulk XP files, pick the sky regions
python data/poltergeist_xp_bulk.py <out>     # stream the files, keep GALAH stars, calibrate with GaiaXPy
python train.py --data <out> --out runs/v1   # about 2 minutes on a laptop GPU (early stop ~70 epochs)
```

The bulk files are streamed, not stored: only the rows of GALAH stars are kept.

### v2 dataset (GALAH DR4 + APOGEE DR17)

`data/poltergeist_v2_veri.py` adds APOGEE DR17 labels and widens the sky coverage: 221,397 stars (240,064 label rows,
17,645 stars measured by both surveys) from 77 Gaia XP files, chosen by labelled-star density. The split is still by
sky region, and v1's 16 regions keep their v1 split, so v1's test stars stay in the test set.

```
python data/poltergeist_v2_veri.py etiket <out> --galah galah_dr4_allstar_240705.fits --apogee allStarLite-dr17-synspec_rev1.fits
python data/poltergeist_v2_veri.py plan   <out> --hedef 250000 --v1-plan xp_dosya_plani.csv
python data/poltergeist_v2_veri.py indir  <out> --paralel 4     # ~110 GB downloaded, ~35 min at 60 MB/s; ~5.6 GB kept
python data/poltergeist_v2_veri.py bitir  <out>
```

Output has the v1 layout plus a `kaynak` column (`galah` / `apogee`); elements a survey does not measure are NaN.
APOGEE adds [S/Fe]. On the shared stars APOGEE − GALAH is −24 K in T<sub>eff</sub> (scatter 64 K) and +0.006 in [Fe/H]
(scatter 0.05), so the training code learns a per-survey offset.

## On the LichSpec site

The star card shows a preview: [M/H] turned into hydrogen / helium / metal mass fractions and the absorption lines
expected for the spectral class. Running the trained model in the browser (ONNX, as Phobetor does) is next.

## Trained model

Release [`v1`](https://github.com/ufuksagcan927-star/Poltergeist/releases/tag/v1): `poltergeist_v1.pt` (PyTorch, 6 MB),
`poltergeist_v1.onnx` + `.json` (browser / onnxruntime; matches PyTorch to 4e-6) and the test table.

## Repository

```
model.py      network
train.py      training and test report
predict.py    predictions for new spectra
data/         dataset builders (Gaia DR3 XP bulk files + GALAH DR4)
results/      test table and training log
docs/         figures
```

## Data and credits

APOGEE DR17: Abdurro'uf et al. 2022, SDSS-IV. Gaia DR3 XP spectra: ESA/Gaia/DPAC (CC BY-SA 3.0 IGO; De Angeli et al. 2023, Montegriffo et al. 2023), sampled with GaiaXPy. GALAH DR4: Buder et al. 2025, the GALAH
collaboration (AAO/AAT).

---

### Türkçe özet

Poltergeist, bir yıldızın Gaia XP spektrumundan sıcaklığını (±65 K), yüzey çekimini (±0,10), metalliğini (±0,07 dex) ve
30 elementin bolluğunu, her biri için kendi belirsizliğiyle tahmin eder. Etiketler GALAH DR4'ten; test yıldızları
eğitimde hiç görülmemiş gökyüzü bölgelerinden. Ni, Cr, Ti, Si, Mn, Ca, V, Co, Sc, Mg, Na, C, Cu güvenilir; Rb, Ru, Eu, Ce,
Sr, Mo az etiket ve düşük çözünürlük yüzünden zayıf.
