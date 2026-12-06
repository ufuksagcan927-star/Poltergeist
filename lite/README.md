# Poltergeist lite (tarayıcı sürümü)

LichSpec sitesindeki yıldız kartında çalışan küçük Poltergeist. ESA Gaia arşivi tarayıcı isteklerine kapalı;
GAVO Data Center'ın `gdr3spec.spectra` tablosu XP tayfı olan bütün yıldızları tarayıcıya veriyor ama yalnızca
400–800 nm arasında 10 nm adımla (41 nokta). v1 ise 336–1020 nm, 2 nm adım (343 nokta) bekliyor.

Lite, v1'in tahminlerini ve belirsizliklerini bu 41 noktadan yeniden üretmeyi öğrenir (damıtma). GALAH etiketi
gerekmez, yalnızca `data/poltergeist_xp_bulk.py`'nin yazdığı spektrum dosyaları yeter. Kayıp, hedefi
N(v1, σ_v1²) sayan beklenen Gauss NLL'dir: öğrenilen varyans = (lite − v1)² + σ_v1², yani lite'ın verdiği
belirsizlik hem v1'in kendi belirsizliğini hem de lite'ın v1'den sapmasını içerir.

```
python lite/distill.py --v1 poltergeist_v1.pt --spektrum <veri>/spektrum --out runs/lite   # CPU'da ~2 dk
python lite/export_onnx.py runs/lite     # poltergeist_lite.onnx (2 MB) + .json, ONNX = PyTorch (3e-6)
```

## Sonuç (v1 sürümü, 12.130 GALAH yıldızı, 7 gök bölgesi)

Test: eğitimde görülmemiş bir gök bölgesi (539 yıldız). Lite'ın v1'den sapması (sağlam saçılma):

| | Lite − v1 | v1 − GALAH (v1 testi) |
|---|---|---|
| T<sub>eff</sub> | 45 K | 65 K |
| log g | 0.08 | 0.10 |
| [Fe/H] | 0.088 | 0.066 |
| [Ni/Fe], [Cr/Fe] | 0.012, 0.007 | 0.028, 0.029 |
| [Mg/Fe], [Si/Fe], [Ca/Fe] | 0.033, 0.023, 0.025 | 0.056, 0.043, 0.052 |

İkisi birlikte GALAH'a göre kabaca T<sub>eff</sub> ≈ ±80 K, [Fe/H] ≈ ±0,1 dex eder. Tam tablo:
[`results/lite_test.csv`](../results/lite_test.csv).

**GAVO tayfı eğitim tayfıyla aynı mı?** Test bölgesinden 8 yıldızın GAVO tayfı GaiaXPy tayfıyla karşılaştırıldı:
akı oranı 1,000 ± 0,003, GAVO'nun hatası GaiaXPy'ninkinin ~0,9 katı. Lite'ın GAVO tayfından verdiği T<sub>eff</sub>
v1'den en çok 60 K, [Fe/H] en çok 0,09 dex ayrılıyor.

**Sınırlar.** Eğitim yıldızları GALAH'ın FGK yıldızları (3.800–7.200 K, tozla az kızarmış). Site, tayfının rengi
bu yıldızlarınkinin %0,5–%99,5 aralığı dışında kalan (`poltergeist_lite.json` içindeki `renk`) ya da sıcaklığı bu
aralığın dışında çıkan yıldızların değerlerini soluk gösterir ve Draugr'a vermez. Bu sürüm, veri setinin 16 gök
bölgesinden 7'siyle eğitildi; hepsiyle yeniden eğitmek sapmayı biraz daha düşürür.
