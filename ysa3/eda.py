"""Keşifsel veri analizi. Model kararlarını etkileyen tüm analizler yalnız eğitim döneminde.

Kendi kodumuz (Claude ile birlikte yazıldı).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from .data import ts

plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": .3})
GUN = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]


def run_eda(r, res_dir, fig_dir) -> dict:
    cfg = r.cfg
    val0 = ts(cfg["veri"]["dogrulama_baslangic"])
    tr = r.df[r.df["timestamp"] < val0].copy()
    y = tr["cnt"]
    q1, q3 = y.quantile([.25, .75])
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr
    out = dict(n_egitim=len(tr), medyan=float(y.median()), ortalama=float(y.mean()), std=float(y.std()),
               Q1=float(q1), Q3=float(q3), IQR=float(iqr), min=int(y.min()), maks=int(y.max()),
               ust_sinir_Q3_1p5IQR=float(hi), uc_deger_sayisi=int((y > hi).sum()),
               uc_deger_orani=float((y > hi).mean()), carpiklik=float(y.skew()))
    # uç değerlerin saat dağılımı: çoğu yoğun saatlerde
    out["uc_deger_en_sik_saatler"] = tr.loc[y > hi, "hr"].value_counts().head(5).to_dict()

    # tüm arşiv genel sayıları (izinli): grup büyüklükleri ve eksik saatler
    miss = r.table[r.table["eksik"]]
    out["eksik_saat_toplam"] = int(len(miss))
    out["eksik_saat_grup"] = miss["grup"].value_counts().to_dict()
    out["eksik_en_uzun_ardisik"] = int(_longest_run(r.table["eksik"].values))

    # ---- dağılım
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].hist(y, bins=60, color="#4C72B0")
    ax[0].set(title=f"Eğitim cnt dağılımı (n={len(y)})", xlabel="saatlik kiralama", ylabel="saat sayısı")
    ax[1].boxplot([tr.loc[tr.hr == h, "cnt"] for h in range(24)], showfliers=False)
    ax[1].set(title="Saate göre kutu grafiği (uç değerler gizli)", xlabel="saat", ylabel="kiralama")
    ax[1].set_xticks(range(1, 25, 2), range(0, 24, 2))
    fig.savefig(fig_dir / "eda_dagilim.png"); plt.close(fig)

    # ---- profiller: saat, hafta içi/sonu, tatil, ay
    prof = {}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    p = tr.groupby(["workingday", "hr"])["cnt"].mean().unstack(0)
    p.columns = ["tatil/hafta sonu", "iş günü"]
    p.plot(ax=ax[0, 0]); ax[0, 0].set(title="Saatlik ortalama talep", xlabel="saat", ylabel="kiralama")
    prof["saat_isgunu"] = p.round(1).to_dict()
    p = tr.groupby(["holiday", "hr"])["cnt"].mean().unstack(0)
    p.columns = ["tatil değil", "resmî tatil"][:p.shape[1]]
    p.plot(ax=ax[0, 1]); ax[0, 1].set(title="Resmî tatil etkisi", xlabel="saat", ylabel="kiralama")
    p = tr.groupby(tr.timestamp.dt.dayofweek)["cnt"].mean()
    ax[1, 0].bar(GUN, p.values); ax[1, 0].set(title="Hafta gününe göre ortalama", ylabel="kiralama")
    prof["hafta_gunu"] = dict(zip(GUN, p.round(1)))
    p = tr.groupby([tr.timestamp.dt.year, tr.timestamp.dt.month])["cnt"].median()
    ax[1, 1].plot([f"{a}-{b:02d}" for a, b in p.index], p.values, marker="o")
    ax[1, 1].set(title="Aya göre medyan talep (eğitim)", ylabel="kiralama"); ax[1, 1].tick_params(axis="x", rotation=70)
    prof["ay_medyan"] = {f"{a}-{b:02d}": float(v) for (a, b), v in p.items()}
    fig.tight_layout(); fig.savefig(fig_dir / "eda_profiller.png"); plt.close(fig)
    out["profiller"] = prof
    hour_mean = tr.groupby("hr")["cnt"].mean()
    out["saat_ortalamalari"] = hour_mean.round(1).to_dict()

    # ---- korelasyon haritası (eğitim)
    cols = ["cnt", "hr", "temp", "atemp", "hum", "windspeed", "weathersit", "season", "mnth",
            "weekday", "workingday", "holiday"]
    C = tr[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=70); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{C.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im); ax.set_title("Spearman korelasyonu (eğitim)")
    fig.savefig(fig_dir / "eda_korelasyon.png"); plt.close(fig)
    C.round(3).to_csv(res_dir / "eda_korelasyon.csv")
    out["cnt_korelasyon"] = C["cnt"].drop("cnt").round(3).to_dict()

    # ---- günlük + haftalık mevsimsellik (168 saatlik profil)
    how = tr.timestamp.dt.dayofweek * 24 + tr.hr
    p = tr.groupby(how)["cnt"].agg(["mean", "median"])
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(p.index, p["mean"], label="ortalama"); ax.plot(p.index, p["median"], label="medyan")
    ax.set_xticks(range(0, 168, 24), GUN); ax.legend()
    ax.set(title="Haftanın saati profili (eğitim): günlük ve haftalık mevsimsellik", ylabel="kiralama")
    fig.savefig(fig_dir / "eda_haftalik_profil.png"); plt.close(fig)

    # ---- doldurulmuş eğitim serisi: ayrıştırma, ACF/PACF, ADF
    s = r.y_ffill[r.y_ffill.index < val0]
    dec = seasonal_decompose(s, period=24, model="additive")
    fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
    sl = slice(-24 * 28, None)   # okunabilirlik için son 4 hafta
    for a, (name, comp) in zip(ax, [("gözlem", dec.observed), ("trend", dec.trend),
                                     ("mevsimsel (24 s)", dec.seasonal), ("artık", dec.resid)]):
        a.plot(comp.iloc[sl]); a.set_ylabel(name)
    ax[0].set_title("24 saatlik toplamsal ayrıştırma (eğitimin son 4 haftası)")
    fig.savefig(fig_dir / "eda_ayristirma.png"); plt.close(fig)
    resid = dec.resid.dropna()
    out["ayristirma"] = dict(mevsimsel_genlik=float(dec.seasonal.max() - dec.seasonal.min()),
                             artik_std=float(resid.std()),
                             mevsimsel_varyans_payi=float(dec.seasonal.var() / s.var()))
    fig, ax = plt.subplots(2, 1, figsize=(11, 6))
    plot_acf(s, lags=168, ax=ax[0], markersize=2); ax[0].set_title("ACF (168 gecikme, eğitim)")
    plot_pacf(s, lags=168, ax=ax[1], markersize=2, method="ywm"); ax[1].set_title("PACF (168 gecikme, eğitim)")
    fig.tight_layout(); fig.savefig(fig_dir / "eda_acf_pacf.png"); plt.close(fig)
    from statsmodels.tsa.stattools import acf
    a = acf(s, nlags=168)
    out["acf_secili"] = {f"lag{k}": float(a[k]) for k in (1, 2, 12, 23, 24, 48, 167, 168)}
    adf = adfuller(s, autolag="AIC")
    out["ADF"] = dict(H0="Seride birim kök vardır (seri durağan değildir).",
                      istatistik=float(adf[0]), p_degeri=float(adf[1]), gecikme=int(adf[2]),
                      n=int(adf[3]), kritik=adf[4])
    # günlük ortalamada da ADF: trend/seviye değişimi kontrolü
    d = s.resample("D").mean()
    adf_d = adfuller(d, autolag="AIC")
    out["ADF_gunluk_ortalama"] = dict(istatistik=float(adf_d[0]), p_degeri=float(adf_d[1]))
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(d.index, d.values, lw=.8, label="günlük ortalama")
    ax.plot(d.rolling(30).mean().index, d.rolling(30).mean().values, label="30 günlük geriye dönük ortalama")
    ax.set(title="Eğitim döneminde seviye: 2011'den 2012'ye büyüme", ylabel="saatlik ortalama kiralama"); ax.legend()
    fig.savefig(fig_dir / "eda_seviye.png"); plt.close(fig)

    (res_dir / "eda_ozet.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _longest_run(b):
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best
