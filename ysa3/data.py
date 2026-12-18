"""Veri yükleme, saatlik zaman indeksi, eksik saat kaydı ve zaman bölünmesi.

Kendi kodumuz (Claude ile birlikte yazıldı). Yardımcı defterin B bölümündeki
kurallarla aynı mantığı izler: hedef saate göre grup seçimi, t >= B-1 kuralı.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s)


def load_hour(cfg: dict, strict: bool = True) -> pd.DataFrame:
    """hour.csv'yi okur, zaman damgası üretir, sızıntı yaratan sütunları çıkarır."""
    path = ROOT / cfg["veri"]["dosya"]
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)
    n_dup = int(df["timestamp"].duplicated().sum())
    if strict:
        assert len(df) == cfg["veri"]["beklenen_gozlem"], len(df)
        assert n_dup == 0
    # cnt = casual + registered -> bileşenler ve instant sızıntı yaratır; çıkarılır.
    assert (df["casual"] + df["registered"] == df["cnt"]).all()
    df = df.drop(columns=cfg["veri"]["cikarilan_sutunlar"])
    df.attrs["n_duplicate"] = n_dup
    return df


def regular_index(cfg: dict, df: pd.DataFrame, strict: bool = True):
    """17.544 saatlik düzenli indeks. Eksik saatler NaN kalır (talep sıfır değildir)."""
    start, stop = ts(cfg["veri"]["baslangic"]), ts(cfg["veri"]["bitis"])
    idx = pd.date_range(start, stop - pd.Timedelta(hours=1), freq="h")
    y_obs = df.set_index("timestamp")["cnt"].astype(float).reindex(idx)
    missing = y_obs.isna()
    if strict:
        assert len(idx) == 17544 and int(missing.sum()) == cfg["veri"]["beklenen_eksik_saat"]
    # Girdi için yalnız geçmişten ileri doldurma (ffill). Geriye doldurma yok.
    y_ffill = y_obs.ffill()
    assert not np.isnan(y_ffill.iloc[0]), "ilk saat eksik olamaz"
    table = pd.DataFrame({"timestamp": idx, "cnt": y_obs.values, "eksik": missing.values,
                          "cnt_ileri_doldurulmus": y_ffill.values})
    table["grup"] = split_of(cfg, table["timestamp"])
    return y_obs, y_ffill, table


def split_of(cfg: dict, times) -> np.ndarray:
    val, test = ts(cfg["veri"]["dogrulama_baslangic"]), ts(cfg["veri"]["test_baslangic"])
    t = pd.DatetimeIndex(times)
    return np.where(t < val, "train", np.where(t < test, "val", "test"))


def split_counts(cfg: dict, df: pd.DataFrame) -> dict:
    g = split_of(cfg, df["timestamp"])
    return {s: int((g == s).sum()) for s in ["train", "val", "test"]}


def train_hour_median(cfg: dict, y_obs: pd.Series) -> pd.Series:
    """Eğitim dönemindeki gözlenmiş cnt değerlerinin saat (0-23) bazlı medyanı."""
    val = ts(cfg["veri"]["dogrulama_baslangic"])
    tr = y_obs[y_obs.index < val].dropna()
    return tr.groupby(tr.index.hour).median()


def train_scaler(cfg: dict, y_obs: pd.Series) -> tuple[float, float]:
    """Z-skor parametreleri: yalnız eğitim dönemindeki gözlenmiş cnt."""
    val = ts(cfg["veri"]["dogrulama_baslangic"])
    tr = y_obs[y_obs.index < val].dropna()
    return float(tr.mean()), float(tr.std(ddof=0))
