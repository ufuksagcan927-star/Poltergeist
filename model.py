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
