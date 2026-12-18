"""Pencere (örnek) üretimi ve zenginleştirilmiş özellikler.

Kural: pencere t-W+1 anında başlar, t (origin) anında biter; hedef t+h.
Grup hedef saatine göre seçilir; değerlendirme döneminin ilk saati B ise t >= B-1.
Gecikmeler satır üzerinden değil, düzenli saat indeksi üzerinden üretilir.
Eksik girişler yalnız geçmişten ileri doldurulur; hedefi eksik saat puanlanmaz.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import split_of, ts

H = pd.Timedelta(hours=1)


@dataclass
class Windows:
    name: str
    W: int
    h: int
    X: np.ndarray            # (n, W) ham cnt penceresi, sütunlar t-W+1 ... t
    y: np.ndarray            # (n,) hedef y(t+h)
    meta: pd.DataFrame       # split, window_start, origin, target, h, n_eksik_girdi
    extra: dict = field(default_factory=dict)

    def part(self, split: str):
        m = (self.meta["split"] == split).values
        return self.X[m], self.y[m], self.meta[m].reset_index(drop=True)


def build_windows(cfg: dict, name: str, y_obs: pd.Series, y_ffill: pd.Series,
                  strict: bool = True) -> Windows:
    W, h = cfg["senaryolar"][name]["W"], cfg["senaryolar"][name]["h"]
    start = ts(cfg["veri"]["baslangic"])
    left = {"train": start, "val": ts(cfg["veri"]["dogrulama_baslangic"]),
            "test": ts(cfg["veri"]["test_baslangic"])}
    idx = y_obs.index
    pos = {t: i for i, t in enumerate(idx)}
    vals = y_ffill.to_numpy()
    miss = y_obs.isna().to_numpy()
    targets = idx[~y_obs.isna().to_numpy()]          # yalnız gözlenmiş hedefler
    groups = split_of(cfg, targets)
    rows, X, Y = [], [], []
    for T, g in zip(targets, groups):
        origin = T - h * H
        first = origin - (W - 1) * H
        if first < start or origin < left[g] - H:
            continue
        i0, i1 = pos[first], pos[origin]
        assert i1 - i0 == W - 1 and T - origin == h * H
        X.append(vals[i0:i1 + 1])
        Y.append(y_obs.iloc[pos[T]])
        rows.append((g, first, origin, T, h, int(miss[i0:i1 + 1].sum())))
    meta = pd.DataFrame(rows, columns=["split", "window_start", "origin", "target", "h", "n_eksik_girdi"])
    w = Windows(name, W, h, np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64), meta)
    counts = [int((meta["split"] == s).sum()) for s in ["train", "val", "test"]]
    w.extra["counts"] = counts
    if strict:
        assert counts == cfg["senaryolar"][name]["beklenen"], (name, counts)
    # Sızıntı denetimi: her pencerenin son gözlemi hedeften önce, sınır kuralı geçerli.
    assert (meta["origin"] < meta["target"]).all()
    for s in ["val", "test"]:
        m = meta["split"] == s
        assert (meta.loc[m, "origin"] >= left[s] - H).all()
        assert (meta.loc[m, "target"] >= left[s]).all()
    return w


def lag_names(W: int) -> list[str]:
    return [f"y(t-{W - 1 - j})" if W - 1 - j > 0 else "y(t)" for j in range(W)]


def time_features(targets) -> np.ndarray:
    """Hedef saatin ve hafta gününün sinüs-kosinüs kodlaması (takvim önceden bilinir)."""
    t = pd.DatetimeIndex(targets)
    hr, dow = t.hour.to_numpy(), t.dayofweek.to_numpy()
    return np.column_stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
                            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)])


ROLL_NAMES = [f"{s}_{k}" for k in (24, 168) for s in ("ort", "medyan", "sapma", "min", "maks")]
CAL_NAMES = ["hedef_saat_sin", "hedef_saat_cos", "hedef_gun_sin", "hedef_gun_cos"]


def rolling_features(X: np.ndarray) -> np.ndarray:
    """Son 24 ve 168 saatin özetleri; yalnız pencere içindeki geçmişten (t'de biter)."""
    out = []
    for k in (24, 168):
        Z = X[:, -k:]
        out += [Z.mean(1), np.median(Z, 1), Z.std(1), Z.min(1), Z.max(1)]
    return np.column_stack(out)


def enrich(X: np.ndarray, targets, groups=("ham", "hareketli", "takvim")) -> tuple[np.ndarray, list[str]]:
    """Ham 168 gecikme + hareketli özetler + takvim. Ham gecikmeler kopyalanmaz.
    y(t), y(t-1), y(t-23), y(t-167) zaten ham girdide vardır; yalnız işaretlenir."""
    parts, names = [], []
    if "ham" in groups:
        parts.append(X); names += lag_names(X.shape[1])
    if "hareketli" in groups:
        parts.append(rolling_features(X)); names += ROLL_NAMES
    if "takvim" in groups:
        parts.append(time_features(targets)); names += CAL_NAMES
    return np.column_stack(parts), names


KEY_LAGS = ["y(t)", "y(t-1)", "y(t-23)", "y(t-167)"]
