"""Dayanıklılık (eksik geçmiş, gürültü), zamansal kararlılık ve hata analizi.

Kendi kodumuz (Claude ile birlikte yazıldı).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from .data import ts

GUN = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]


# ------------------------------------------------------------------ bozulmalar
def mask_windows(r, X, meta, p, rng):
    """Her pencerede round(p*W) gözlemi siler; yalnız geçmişten (pencere içinde ileri)
    doldurur. Pencere başında gözlem kalmazsa eğitimdeki ilgili saat medyanı kullanılır."""
    n, W = X.shape
    k = int(round(p * W))
    Xc = X.copy()
    for i in range(n):
        pos = np.sort(rng.choice(W, size=k, replace=False))
        row = Xc[i]
        row[pos] = np.nan
        s = pd.Series(row).ffill().to_numpy(copy=True)
        if np.isnan(s).any():
            lead = np.where(np.isnan(s))[0]
            hours = (pd.Timestamp(meta["window_start"].iloc[i]) + pd.to_timedelta(lead, unit="h")).hour
            s[lead] = r.hour_med.loc[hours].values
        Xc[i] = s
    return Xc, k


def noise_windows(X, p, sd, rng):
    """Eğitim std'sinin p katı sıfır ortalamalı Gauss gürültüsü; negatifler sıfıra kırpılır."""
    return np.clip(X + rng.normal(0, p * sd, size=X.shape), 0, None)


def robustness(r, runs: dict, cfg, scen="3B"):
    X, y, meta = r.win[scen].part("test")
    c = cfg["dayaniklilik"]
    rows, params = [], []
    clean = {k: r.predict(v, X, meta["target"]) for k, v in runs.items()}
    for kind, rates in (("eksik_gecmis", c["eksik_oran"]), ("gurultu", c["gurultu_oran"])):
        for p in rates:
            rng = np.random.default_rng(c["tohum"])
            if kind == "eksik_gecmis":
                Xc, k = mask_windows(r, X, meta, p, rng)
                params.append(dict(bozulma=kind, oran=p, pencere_basina_silinen=k, tohum=c["tohum"],
                                   doldurma="pencere içinde ileri doldurma; baştaki boşluk: eğitim saat medyanı"))
            else:
                Xc = noise_windows(X, p, r.sd, rng)
                params.append(dict(bozulma=kind, oran=p, gurultu_std=p * r.sd, tohum=c["tohum"],
                                   kirpma="negatif girdiler 0"))
            for name, run in runs.items():   # aynı bozulmuş pencere tüm yöntemlere
                pc = r.predict(run, Xc, meta["target"])
                m0, m1 = np.mean(np.abs(clean[name] - y)), np.mean(np.abs(pc - y))
                rows.append(dict(model=name, bozulma=kind, oran=p, MAE_temiz=m0, MAE_bozuk=m1,
                                 fark_bozuk_eksi_temiz=m1 - m0, fark_yuzde=100 * (m1 - m0) / m0))
    return pd.DataFrame(rows), pd.DataFrame(params)


# ------------------------------------------------------------------ dönemler
def peak_hours(r, cfg) -> list[int]:
    """Yoğun saat tanımı yalnız eğitimden: saat ortalaması 24 saat ortalamalarının
    üst çeyreğinde (>= %75 yüzdelik) olan saatler."""
    val0 = ts(cfg["veri"]["dogrulama_baslangic"])
    tr = r.df[r.df.timestamp < val0]
    m = tr.groupby("hr")["cnt"].mean()
    return sorted(m[m >= m.quantile(.75)].index.tolist())


def period_table(pred: pd.DataFrame, peaks: list[int], holidays: set) -> pd.DataFrame:
    d = pred.copy()
    t = pd.DatetimeIndex(d.hedef_zamani)
    d["ay"] = t.month
    d["gun_tipi"] = np.where(t.dayofweek >= 5, "hafta sonu", "hafta içi")
    d["saat_tipi"] = np.where(t.hour.isin(peaks), "yoğun", "diğer")
    d["ae"] = np.abs(d.gercek - d.tahmin)
    rows = []
    for col in ("ay", "gun_tipi", "saat_tipi"):
        for (model, val), g in d.groupby(["model", col]):
            rows.append(dict(model=model, kirilim=col, deger=str(val), n=len(g), MAE=g.ae.mean(),
                             gercek_medyan=g.gercek.median(),
                             gercek_IQR=g.gercek.quantile(.75) - g.gercek.quantile(.25)))
    return pd.DataFrame(rows)


def distribution_shift(r) -> pd.DataFrame:
    d = r.df.copy()
    d["donem"] = d.timestamp.dt.strftime("%Y-%m")
    keep = ["2011-07", "2011-08", "2011-09", "2011-10", "2011-11", "2011-12",
            "2012-07", "2012-08", "2012-09", "2012-10", "2012-11", "2012-12"]
    rows = []
    for k in keep:
        g = d.loc[d.donem == k, "cnt"]
        grp = "eğitim" if k < "2012-07" else ("doğrulama" if k < "2012-10" else "test")
        rows.append(dict(donem=k, grup=grp, n=len(g), medyan=g.median(), Q1=g.quantile(.25), Q3=g.quantile(.75),
                         IQR=g.quantile(.75) - g.quantile(.25), ortalama=g.mean()))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ hata analizi
def error_analysis(r, pred: pd.DataFrame, model: str, fig_dir, week_start="2012-11-12"):
    """pred: 3B test tahminleri (temsilciler + referanslar)."""
    m = pred[pred.model == model].set_index("hedef_zamani").sort_index()
    sn = pred[pred.model == "SeasonalNaive"].set_index("hedef_zamani").sort_index()
    res = m.gercek - m.tahmin
    # bir haftalık gerçek-tahmin
    ws = pd.Timestamp(week_start)
    we = ws + pd.Timedelta(days=7)
    fig, ax = plt.subplots(figsize=(12, 3.5))
    sl = m.loc[ws:we - pd.Timedelta(hours=1)]
    ax.plot(sl.index, sl.gercek, "k-", lw=1.4, label="gerçek")
    for name, g in pred[pred.hedef_zamani.between(ws, we - pd.Timedelta(hours=1))].groupby("model"):
        g = g.sort_values("hedef_zamani")
        ax.plot(g.hedef_zamani, g.tahmin, lw=.9, label=name, alpha=.85)
    ax.set(title=f"3B test: {ws:%d.%m.%Y} haftası, gerçek ve tahmin (n={len(sl)} saat)", ylabel="saatlik kiralama")
    ax.legend(ncol=4, fontsize=8)
    fig.savefig(fig_dir / "hata_hafta.png"); plt.close(fig)
    # saat x gün hata ısı haritası
    t = pd.DatetimeIndex(m.index)
    H = pd.DataFrame(dict(saat=t.hour, gun=t.dayofweek, ae=np.abs(res.values))).pivot_table(
        index="saat", columns="gun", values="ae", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 7))
    im = ax.imshow(H.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(7), GUN); ax.set_yticks(range(24), range(24))
    ax.set(title=f"{model}: saat × gün MAE (3B test)", xlabel="hedef günü", ylabel="hedef saati")
    fig.colorbar(im, label="MAE (kiralama)")
    fig.savefig(fig_dir / "hata_isi_haritasi.png"); plt.close(fig)
    # artıkların ACF'i (düzenli saat ızgarasında; eksik hedefler boşluk)
    full = res.reindex(pd.date_range(res.index.min(), res.index.max(), freq="h"))
    a = acf(full.values, nlags=168, missing="conservative")
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.bar(range(len(a)), a, width=.8)
    ax.axhline(1.96 / np.sqrt(res.notna().sum()), color="r", ls="--", lw=.8)
    ax.axhline(-1.96 / np.sqrt(res.notna().sum()), color="r", ls="--", lw=.8)
    ax.set(title=f"{model} artıklarının ACF'i (3B test, 168 gecikme)", xlabel="gecikme (saat)")
    fig.savefig(fig_dir / "hata_artik_acf.png"); plt.close(fig)
    # en büyük beş hata ve bağlam (yalnız yorum için; modele girdi değil)
    top = res.abs().sort_values(ascending=False).head(5).index
    ctx = r.df.set_index("timestamp")
    rows = []
    for tt in top:
        c = ctx.loc[tt]
        day = ctx.loc[str(tt.date()), "cnt"]
        rows.append(dict(hedef_zamani=tt, gercek=m.loc[tt, "gercek"], tahmin=m.loc[tt, "tahmin"],
                         hata=m.loc[tt, "gercek"] - m.loc[tt, "tahmin"],
                         mevsimsel_naive=sn.loc[tt, "tahmin"] if tt in sn.index else np.nan,
                         hava_durumu=int(c.weathersit), nem=float(c.hum), sicaklik_norm=float(c.temp),
                         tatil=int(c.holiday), is_gunu=int(c.workingday),
                         gunun_toplam_kiralamasi=int(day.sum()), gunun_saat_sayisi=int(len(day))))
    top5 = pd.DataFrame(rows)
    # karmaşık model mevsimsel referansı nerede geçemiyor?
    both = pd.DataFrame(dict(ae_m=np.abs(res), ae_s=(sn.gercek - sn.tahmin).abs().reindex(m.index)))
    tt = pd.DatetimeIndex(both.index)
    both["saat"], both["gun_tipi"] = tt.hour, np.where(tt.dayofweek >= 5, "hafta sonu", "hafta içi")
    both["ay"] = tt.month
    lose = []
    for col in ("saat", "gun_tipi", "ay"):
        for v, g in both.groupby(col):
            lose.append(dict(kirilim=col, deger=str(v), n=len(g), MAE_model=g.ae_m.mean(), MAE_mevsimsel=g.ae_s.mean(),
                             model_kotu=bool(g.ae_m.mean() > g.ae_s.mean())))
    lose = pd.DataFrame(lose)
    share = float((both.ae_m > both.ae_s).mean())
    acf_tab = {f"lag{k}": float(a[k]) for k in (1, 2, 24, 168)}
    return top5, lose, share, acf_tab
