<h1 align="center">Poltergeist</h1>

<p align="center">
  Reads a star's spectrum and tells what it is made of: temperature, surface gravity, metallicity and element abundances.<br>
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
[Draugr](https://github.com/ufuksagcan927-star/Dragur) (explains the results in plain language).

## What it does

Poltergeist takes a star's **Gaia XP spectrum** (low resolution, 336–1020 nm, 343 points; the same instrument and
ESA's official calibration for every star) and predicts what professional high-resolution spectroscopy measures:
effective temperature, surface gravity (log g), [Fe/H] and the abundances of individual elements.

With Gaia, every star brighter than about G 17.6 has an XP spectrum: some 220 million stars, most of which no
high-resolution spectrograph will ever observe.

## Data

- **Input:** Gaia DR3 XP spectra, read from ESA's bulk spectrum files for the 16 sky regions where GALAH stars are
  densest.
- **Labels:** **GALAH DR4** (high-resolution spectroscopy from the AAT): temperature, log g, [Fe/H] and 32 elements
  (C, N, O, Na, Mg, Al, Si, Ca, Ti, Ni, Ba, Eu ...), each with its error and quality flag. Every label is GALAH's
  own value; none is generated or filled in.
- **45,239 stars:** 32,139 train / 4,266 validation / 8,834 test, split by sky region so the test stars come from
  parts of the sky the model never saw. How many stars carry a label depends on the element: Mg, Si, Ca, Ni and Ba
  ~44–45 thousand, C ~9.4 thousand, N ~5.7 thousand.

## Results (8,834 test stars)

| | Typical error |
|---|---|
| Temperature | ±65 K |
| Surface gravity, log g | ±0.10 dex |
| [Fe/H] | ±0.07 dex |
| 12 elements | within ±0.2 dex for over 90% of stars |

The neutron-capture elements (Ba, Eu and the like) are still weak; their lines are hard to see at this resolution.

## On the LichSpec site

The star card shows a preview: [M/H] turned into hydrogen / helium / metal mass fractions and the absorption lines
expected for the spectral class. Running the trained model in the browser (ONNX, as Phobetor does) is next.

## Code and model

The training code and the trained model are being moved here from the training machine. Each model version will be
published as a release with its test results.

## Data and credits

- **Gaia DR3** XP spectra (ESA / Gaia / DPAC; De Angeli et al. 2023, Montegriffo et al. 2023).
- **GALAH DR4** (Buder et al. 2025).
