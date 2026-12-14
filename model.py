"""Poltergeist agi: Gaia XP spektrumu (2 kanal: log normalize aki, goreli hata; 343 nokta) ->
her cikti icin ortalama ve log varyans (Gauss NLL ile egitilir, belirsizligi de tahmin eder)."""
import torch
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, n_out):
        super().__init__()
        def blk(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU())
        self.conv = nn.Sequential(blk(2, 32, 7), blk(32, 32, 7), nn.MaxPool1d(2),
                                  blk(32, 64, 5), blk(64, 64, 5), nn.MaxPool1d(2),
                                  blk(64, 128, 3), blk(128, 128, 3), nn.AdaptiveAvgPool1d(16))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128 * 16 + 343, 512), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 2 * n_out))
        self.n = n_out

    def forward(self, x):
        h = torch.cat([self.conv(x).flatten(1), x[:, 0]], 1)
        o = self.head(h)
        return o[:, :self.n], o[:, self.n:].clamp(-7, 5)


# ---------------------------------------------------------------------------------------------------------------
# v2: daha derin artik (residual) 1B evrisimli ag. Girdi ve cikti bicimi v1 ile ayni: (n, 2, 343) -> (ortalama,
# log varyans). Kaynak (GALAH / APOGEE ...) basina ogrenilen kayma yalnizca egitimde kullanilir (train_v2.py).
class SE(nn.Module):
    """Kanal dikkati (squeeze-excitation): hangi kanalin o yildiz icin onemli oldugunu agirliklandirir."""
    def __init__(self, c, r=8):
        super().__init__()
        self.f = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(c, c // r), nn.GELU(),
                               nn.Linear(c // r, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.f(x).unsqueeze(-1)


class ResBlock(nn.Module):
    def __init__(self, i, o, k, stride=1, drop=0.0):
        super().__init__()
        self.a = nn.Sequential(nn.Conv1d(i, o, k, stride, k // 2, bias=False), nn.BatchNorm1d(o), nn.GELU(),
                               nn.Dropout(drop), nn.Conv1d(o, o, k, 1, k // 2, bias=False), nn.BatchNorm1d(o), SE(o))
        self.s = nn.Identity() if (i == o and stride == 1) else nn.Sequential(
            nn.Conv1d(i, o, 1, stride, bias=False), nn.BatchNorm1d(o))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.a(x) + self.s(x))


class NetV2(nn.Module):
    """genislik=64 ile ~5,8 M, 96 ile ~10 M, 128 ile ~16 M parametre. kanallar: g, 2g, 3g, 4g; her asamada uzunluk yariya iner (343 -> 22)."""
    def __init__(self, n_out, n_in=343, genislik=64, blok=2, drop=0.1, n_kanal=2):
        super().__init__()
        g = genislik
        ch = [g, 2 * g, 3 * g, 4 * g]
        layers = [nn.Conv1d(n_kanal, g, 7, 1, 3, bias=False), nn.BatchNorm1d(g), nn.GELU()]
        c = g
        for j, o in enumerate(ch):
            for b in range(blok):
                layers.append(ResBlock(c, o, 7 if j < 2 else 5, stride=2 if (b == 0 and j > 0) else 1, drop=drop))
                c = o
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            L = self.conv.eval()(torch.zeros(1, n_kanal, n_in)).shape[-1]
        self.conv.train()
        P = torch.zeros(L, 8)  # uzunlugu 8 esit parcaya ortalayan sabit matris (ONNX'te sorunsuz)
        for j in range(8):
            a, b = (j * L) // 8, max(((j + 1) * L) // 8, (j * L) // 8 + 1)
            P[a:b, j] = 1.0 / (b - a)
        self.register_buffer("havuz", P, persistent=False)
        self.head = nn.Sequential(nn.Linear(c * 8 + c + n_in, 1024), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 2 * n_out))
        self.n = n_out

    def forward(self, x):
        h = self.conv(x)
        z = torch.cat([(h @ self.havuz).flatten(1), h.mean(-1), x[:, 0]], 1)
        o = self.head(z)
        return o[:, :self.n], o[:, self.n:].clamp(-9, 5)


def build(ozet):
    """Kayitli ayarlardan (checkpoint'teki 'mimari') agi kurar. v1 dosyalarinda 'mimari' yoktur."""
    m = ozet.get("mimari")
    if not m:
        return Net(len(ozet["targets"]))
    return NetV2(len(ozet["targets"]), **m)
