"""Değerlendirme ölçütleri (orijinal kiralama sayısı biriminde, yuvarlama yok)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, p): return float(np.mean(np.abs(y - p)))


def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    ss = np.sum((y - np.mean(y)) ** 2)
    return float("nan") if ss == 0 else float(1 - np.sum((y - p) ** 2) / ss)


def smape(y, p):
    num, den = np.abs(y - p), np.abs(y) + np.abs(p)
    term = np.where(den == 0, 0.0, num / np.where(den == 0, 1, den))
    return float(200 * np.mean(term))


def all_metrics(y, p, mae_seasonal: float | None = None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = dict(n=len(y), MAE=mae(y, p), RMSE=rmse(y, p), R2=r2(y, p), sMAPE=smape(y, p),
             negatif_tahmin=int((p < 0).sum()))
    if mae_seasonal is not None:
        d["kazanc_yuzde"] = (100 * (mae_seasonal - d["MAE"]) / mae_seasonal) if mae_seasonal != 0 \
            else float(mae_seasonal - d["MAE"])
    return d


def seed_summary(values) -> dict:
    """Tohum bazlı özet: ortalama ± örnek std (ddof=1), medyan, IQR, min-maks."""
    v = np.asarray(values, float)
    q1, q3 = np.percentile(v, [25, 75]) if len(v) > 1 else (v[0], v[0])
    return dict(k=len(v), ortalama=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                medyan=float(np.median(v)), IQR=float(q3 - q1), min=float(v.min()), maks=float(v.max()))
