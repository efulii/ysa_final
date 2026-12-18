"""Açıklanabilirlik: blok kapatma + rastgele kontrol, gruplu permütasyon,
Integrated Gradients ve TreeSHAP. Tümü ilk test tahminleri kaydedildikten sonra çalışır.

Kendi kodumuz (Claude ile birlikte yazıldı). SHAP için `shap` paketi
(Lundberg ve Lee, MIT lisansı) kullanılır; IG kendi uygulamamızdır
(Sundararajan vd., 2017 tanımı).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .windows import lag_names


def select_targets(r, cfg) -> pd.DataFrame:
    """Her ay (Ekim, Kasım, Aralık) 08:00-19:59 arasından 8 ve kalan saatlerden 8 hedef.
    Havuz: üç senaryonun ortak test hedefleri. Tohum 2026."""
    c = cfg["xai"]
    common = None
    for s in ("3A", "3B", "3C"):
        m = r.win[s].meta
        t = set(m.loc[m.split == "test", "target"])
        common = t if common is None else common & t
    pool = pd.Series(sorted(common))
    rng = np.random.default_rng(c["hedef_secim_tohumu"])
    rows = []
    for month in (10, 11, 12):
        pm = pool[pool.dt.month == month]
        peak = pm[(pm.dt.hour >= 8) & (pm.dt.hour <= 19)]
        other = pm[(pm.dt.hour < 8) | (pm.dt.hour > 19)]
        for kind, p, k in (("yogun_08_19", peak, c["ay_basina_yogun"]), ("diger", other, c["ay_basina_diger"])):
            for t in sorted(rng.choice(p.values, size=k, replace=False)):
                rows.append(dict(ay=month, tur=kind, hedef_zamani=pd.Timestamp(t)))
    return pd.DataFrame(rows)


def _subset(r, scen, targets):
    Xte, yte, mte = r.win[scen].part("test")
    pos = mte.reset_index().set_index("target").loc[pd.DatetimeIndex(targets), "index"].values
    return Xte[pos], yte[pos], mte.iloc[pos].reset_index(drop=True)


def _median_fill(r, meta, X, cols):
    """Seçilen pencere konumlarını eğitimdeki saat bazlı medyanla doldurur.
    cols: tüm örnekler için aynı konum dizisi ya da örnek başına dizi listesi."""
    Xo = X.copy()
    for i, start in enumerate(meta["window_start"]):
        c = np.asarray(cols[i] if isinstance(cols, list) else cols)
        hours = (pd.Timestamp(start) + pd.to_timedelta(c, unit="h")).hour
        Xo[i, c] = r.hour_med.loc[hours].values
    return Xo


def occlusion(r, runs: dict, targets: pd.Series, cfg, scen="3B") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Altı saatlik blokları eğitim saat medyanıyla değiştirir; tahmindeki mutlak değişim
    ve MAE farkı. Rastgele kontrol: aynı uzunlukta rastgele ardışık blok."""
    X, y, meta = _subset(r, scen, targets)
    W = X.shape[1]
    blocks = {k: (W - 1 + a, W - 1 + b) for k, (a, b) in cfg["xai"]["bloklar"].items()}  # t-k -> W-1-k
    rows, ctrl_rows = [], []
    rng = np.random.default_rng(cfg["xai"]["hedef_secim_tohumu"])
    R = cfg["xai"]["rastgele_kontrol_tekrar"]
    starts = rng.integers(0, W - 6 + 1, size=(R, len(X)))
    for name, run in runs.items():
        p0 = r.predict(run, X, meta["target"])
        mae0 = np.mean(np.abs(p0 - y))
        for b, (lo, hi) in blocks.items():
            cols = np.arange(lo, hi + 1)
            Xo = _median_fill(r, meta, X, cols)
            p = r.predict(run, Xo, meta["target"])
            rows.append(dict(model=name, blok=b, konum=f"t-{W - 1 - lo}…t-{W - 1 - hi}" if hi < W - 1 else f"t-{W - 1 - lo}…t",
                             ort_mutlak_degisim=float(np.mean(np.abs(p - p0))),
                             MAE_temiz=float(mae0), MAE_kapali=float(np.mean(np.abs(p - y))),
                             MAE_artisi=float(np.mean(np.abs(p - y)) - mae0)))
        inc, dchg = [], []
        for k in range(R):
            cols = [np.arange(s, s + 6) for s in starts[k]]
            Xo = _median_fill(r, meta, X, cols)
            p = r.predict(run, Xo, meta["target"])
            inc.append(np.mean(np.abs(p - y)) - mae0)
            dchg.append(np.mean(np.abs(p - p0)))
        best = max((x for x in rows if x["model"] == name), key=lambda x: x["MAE_artisi"])
        ctrl_rows.append(dict(model=name, rastgele_tekrar=R, rastgele_MAE_artisi_ort=float(np.mean(inc)),
                              rastgele_MAE_artisi_std=float(np.std(inc, ddof=1)),
                              rastgele_mutlak_degisim_ort=float(np.mean(dchg)),
                              en_etkili_blok=best["blok"], en_etkili_MAE_artisi=best["MAE_artisi"],
                              fark_en_etkili_eksi_rastgele=best["MAE_artisi"] - float(np.mean(inc)),
                              rastgele_ustu_tekrar_orani=float(np.mean(np.array(inc) >= best["MAE_artisi"]))))
    return pd.DataFrame(rows), pd.DataFrame(ctrl_rows)


def lag_groups(W: int, size: int) -> dict:
    """Bitişik gecikmeler güçlü ilişkili olduğundan t'ye hizalı 6 saatlik bloklar."""
    g = {}
    for k in range(0, W, size):
        lags = list(range(k, min(k + size, W)))          # t-k ... t-(k+size-1)
        cols = [W - 1 - l for l in lags]
        g[f"t-{lags[-1]}…t-{lags[0]}" if lags[0] else f"t-{lags[-1]}…t"] = cols
    return g


def permutation(r, run, cfg, scen="3B") -> pd.DataFrame:
    """Grup sütunları örnekler arasında birlikte karıştırılır; 10 tekrar, MAE artışı."""
    X, y, meta = r.win[scen].part("test")
    p0 = r.predict(run, X, meta["target"])
    mae0 = np.mean(np.abs(p0 - y))
    rng = np.random.default_rng(cfg["xai"]["hedef_secim_tohumu"])
    rows = []
    for name, cols in lag_groups(X.shape[1], cfg["xai"]["permutasyon_grup_boyu"]).items():
        inc = []
        for _ in range(cfg["xai"]["permutasyon_tekrar"]):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            Xp[:, cols] = X[perm][:, cols]
            inc.append(np.mean(np.abs(r.predict(run, Xp, meta["target"]) - y)) - mae0)
        rows.append(dict(grup=name, MAE_artisi_ort=float(np.mean(inc)), MAE_artisi_std=float(np.std(inc, ddof=1)),
                         MAE_temiz=float(mae0)))
    return pd.DataFrame(rows).sort_values("MAE_artisi_ort", ascending=False)


def integrated_gradients(r, run, targets, cfg, scen="3B"):
    """Referans: pencere saatlerine karşılık gelen eğitim saat medyanları. Trapez kuralı."""
    X, y, meta = _subset(r, scen, targets)
    W = X.shape[1]
    base = np.stack([r.hour_med.loc[(pd.Timestamp(s) + pd.to_timedelta(np.arange(W), unit="h")).hour].values
                     for s in meta["window_start"]])
    Z = torch.as_tensor(r.inputs(run, X, meta["target"]), dtype=torch.float32)
    Z0 = torch.as_tensor(r.inputs(run, base, meta["target"]), dtype=torch.float32)
    m = run.obj
    m.eval()
    steps = cfg["xai"]["ig_adim"]
    alphas = torch.linspace(0, 1, steps + 1)
    grads = []
    with torch.backends.cudnn.flags(enabled=False):
        for a in alphas:
            z = (Z0 + a * (Z - Z0)).requires_grad_(True)
            m(z).sum().backward()
            grads.append(z.grad.detach().clone())
    G = torch.stack(grads)                       # (steps+1, n, W)
    avg = ((G[:-1] + G[1:]) / 2).mean(0)
    attr = (avg * (Z - Z0)).numpy() * r.sd     # orijinal birim
    with torch.no_grad():
        fx, f0 = m(Z).numpy() * r.sd, m(Z0).numpy() * r.sd
    delta = fx - f0
    err = attr.sum(1) - delta
    check = pd.DataFrame(dict(hedef_zamani=meta["target"], tahmin=fx + r.mu, referans_tahmin=f0 + r.mu,
                              fark=delta, katki_toplami=attr.sum(1), tamlik_hatasi=err))
    names = lag_names(W)
    per_lag = pd.DataFrame(dict(girdi=names, ort_mutlak_katki=np.abs(attr).mean(0), ort_katki=attr.mean(0)))
    return attr, per_lag, check


def tree_shap(r, run, targets, cfg, scen="3B"):
    import shap
    Xtr, _, mtr = r.win[scen].part("train")
    rng = np.random.default_rng(cfg["xai"]["hedef_secim_tohumu"])
    bg_idx = rng.choice(len(Xtr), size=cfg["xai"]["shap_arka_plan"], replace=False)
    bg = r.inputs(run, Xtr[bg_idx], mtr["target"].iloc[bg_idx])
    X, y, meta = _subset(r, scen, targets)
    Z = r.inputs(run, X, meta["target"])
    ex = shap.TreeExplainer(run.obj, data=bg, feature_perturbation="interventional")
    sv = ex.shap_values(Z, check_additivity=False) * r.sd       # orijinal birim
    base = ex.expected_value * r.sd + r.mu
    pred = r.predict(run, X, meta["target"])
    names = run.tf.get("names") or lag_names(X.shape[1])
    imp = pd.DataFrame(dict(girdi=names, ort_mutlak_shap=np.abs(sv).mean(0), ort_shap=sv.mean(0))) \
        .sort_values("ort_mutlak_shap", ascending=False)
    add_err = float(np.max(np.abs(base + sv.sum(1) - pred)))
    return sv, imp, add_err
