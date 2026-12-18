"""Hazır modelleri (TabPFN v2, TabICL v2, Chronos-2) Colab'da çalıştırır.

Kullanım (Colab, tercihen GPU çalışma zamanı):
    !git clone https://github.com/efulii/ysa_final
    %cd ysa_final
    !pip install -q tabpfn==10.5.0 tabicl==2.2.1 chronos-forecasting==3.0.0
    !python colab_hazir_modeller.py

Protokol ana defterle aynıdır: aynı pencereler, aynı bölünme, bağlamda yalnız eğitim
örnekleri (en son ≤ 10.000). Önce 3A doğrulama MAE'si hesaplanır; test bundan sonra
hesaplanır ve seçimde kullanılmaz. Doğrulamada en iyi hazır model 3B ve 3C'de de çalıştırılır.
Çıktılar: results/hazir_modeller_metrikler.csv, results/hazir_modeller_tahminler.csv.gz
ve sonda tek satırlık bir özet (ÖZET_JSON).
"""
import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "hour.csv"
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"

if not DATA.exists():
    DATA.parent.mkdir(exist_ok=True)
    raw = urllib.request.urlopen(URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        DATA.write_bytes(z.read("hour.csv"))
digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
assert digest == SHA, f"hour.csv özeti farklı: {digest}"

import torch  # noqa: E402
from ysa3 import data as D  # noqa: E402
from ysa3.experiments import Runner  # noqa: E402
from ysa3.metrics import all_metrics  # noqa: E402

cfg = D.load_config(ROOT / "config.json")
r = Runner(cfg, cache_dir=ROOT / "models" / "cache_colab")
print("cihaz:", "cuda" if torch.cuda.is_available() else "cpu")


def evaluate(run, split):
    w = r.win[run.scen]
    X, y, m = w.part(split)
    t0 = time.perf_counter()
    p = r.predict(run, X, m["target"])
    dt = time.perf_counter() - t0
    sn = r.predict(type(run)(run.scen, "SeasonalNaive"), X, m["target"])
    met = all_metrics(y, p, float(np.mean(np.abs(sn - y))))
    rows = pd.DataFrame(dict(senaryo=run.scen, model=run.model, split=split, tahmin_ani=m["origin"].values,
                             hedef_zamani=m["target"].values, gercek=y, tahmin=p))
    return met, rows, dt


metrics, preds = [], []
for scen in ("3A",):
    for model in ("TabPFN", "TabICL", "Chronos2"):
        run = r.fit(scen, model)
        if run is None:
            metrics.append(dict(senaryo=scen, model=model, split="val", hata=r.unavailable.get(f"{scen}_{model}")))
            continue
        for split in ("val", "test"):
            met, rows, dt = evaluate(run, split)
            metrics.append(dict(senaryo=scen, model=model, split=split, n=len(rows), tahmin_suresi_s=dt,
                                egitim_suresi_s=run.info.get("egitim_suresi_s"), baglam=run.info.get("baglam_satir"), **met))
            preds.append(rows)

mdf = pd.DataFrame(metrics)
val = mdf[(mdf.split == "val") & mdf.get("MAE", pd.Series(dtype=float)).notna()] if "MAE" in mdf else mdf.iloc[0:0]
best = val.sort_values("MAE").iloc[0]["model"] if len(val) else None
print("3A doğrulamada en iyi hazır model:", best)
if best:
    for scen in ("3B", "3C"):
        run = r.fit(scen, best)
        if run is None:
            continue
        for split in ("val", "test"):
            met, rows, dt = evaluate(run, split)
            metrics.append(dict(senaryo=scen, model=best, split=split, n=len(rows), tahmin_suresi_s=dt,
                                egitim_suresi_s=run.info.get("egitim_suresi_s"), baglam=run.info.get("baglam_satir"), **met))
            preds.append(rows)

mdf = pd.DataFrame(metrics)
(ROOT / "results").mkdir(exist_ok=True)
mdf.to_csv(ROOT / "results" / "hazir_modeller_metrikler.csv", index=False)
if preds:
    pd.concat(preds).to_csv(ROOT / "results" / "hazir_modeller_tahminler.csv.gz", index=False)

from importlib import metadata  # noqa: E402
surumler = {}
for k in ("tabpfn", "tabicl", "chronos-forecasting", "torch"):
    try:
        surumler[k] = metadata.version(k)
    except metadata.PackageNotFoundError:
        pass
ozet = {"cihaz": "cuda" if torch.cuda.is_available() else "cpu",
        "surumler": surumler,
        "satirlar": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                      if k in ("senaryo", "model", "split", "n", "MAE", "RMSE", "R2", "sMAPE", "kazanc_yuzde",
                               "negatif_tahmin", "egitim_suresi_s", "tahmin_suresi_s", "baglam", "hata")}
                     for row in metrics]}
print("ÖZET_JSON " + json.dumps(ozet, ensure_ascii=False, default=str))
