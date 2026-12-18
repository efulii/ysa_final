"""Deney yürütücü: eğitim/doğrulama aşaması, test planını sabitleme, test tahminleri.

Kendi kodumuz (Claude ile birlikte yazıldı).
Kural: test tahminleri yalnız `freeze()` çağrısından sonra alınabilir.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import torch

from . import data as D
from . import models as M
from .metrics import all_metrics
from .windows import build_windows, enrich

ROOT = D.ROOT
STOCHASTIC = {"RandomForest", "MLP", "CNN1D", "LSTM", "GRU", "KAN"}
TORCH = set(M.TORCH_MODELS)
SKLEARN = {"LinearRegression", "SVR", "RandomForest"}
REFS = {"SeasonalNaive", "LastValue"}
FOUNDATION = {"TabPFN", "TabICL", "Chronos2"}


def group_of(cfg, model):
    if model in REFS:
        return "referans"
    for g, ms in cfg["gruplar"].items():
        if model in ms:
            return g
    raise KeyError(model)


class PeakRSS:
    """Eğitim sırasında süreç belleğinin (RSS) tepe artışını örnekler."""

    def __enter__(self):
        self.p = psutil.Process()
        self.base = self.peak = self.p.memory_info().rss
        self.stop = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self.stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.05)

    def __exit__(self, *a):
        self.stop = True
        self.t.join()
        self.mb = (self.peak - self.base) / 2 ** 20


@dataclass
class Run:
    scen: str
    model: str
    girdi: str = "ham"                       # ham | zengin | zengin-takvim | zengin-hareketli
    seed: int | None = None
    context: int | None = None               # son N eğitim satırı (bağlam sınırı)
    obj: object = None
    tf: dict = field(default_factory=dict)  # girdi dönüşümü parametreleri
    info: dict = field(default_factory=dict)
    hist: list = field(default_factory=list)

    @property
    def key(self):
        c = f"_son{self.context}" if self.context else ""
        s = f"_s{self.seed}" if self.seed is not None else ""
        return f"{self.scen}_{self.model}_{self.girdi}{c}{s}"


class Runner:
    def __init__(self, cfg: dict, cache_dir: Path | None = None):
        self.cfg = cfg
        self.df = D.load_hour(cfg)
        self.y_obs, self.y_ffill, self.table = D.regular_index(cfg, self.df)
        self.mu, self.sd = D.train_scaler(cfg, self.y_obs)
        self.hour_med = D.train_hour_median(cfg, self.y_obs)
        self.win = {s: build_windows(cfg, s, self.y_obs, self.y_ffill) for s in cfg["senaryolar"]}
        self.runs: dict[str, Run] = {}
        self.val_rows, self.test_rows = [], []
        self.frozen = False
        self.cache = cache_dir or ROOT / "models" / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.unavailable: dict[str, str] = {}
        self._fm = {}

    # ------------------------------------------------------------ girdi dönüşümü
    def inputs(self, run: Run, X: np.ndarray, targets) -> np.ndarray:
        """Ham pencereyi modelin girdisine çevirir. Bozulma/kapatma deneylerinde de
        aynı fonksiyon kullanılır; böylece hareketli özetler yeniden hesaplanır."""
        if run.model in REFS or run.model in FOUNDATION:
            return X
        if run.girdi == "ham":
            return (X - self.mu) / self.sd
        groups = {"zengin": ("ham", "hareketli", "takvim"),
                  "zengin-takvim": ("ham", "hareketli"),
                  "zengin-hareketli": ("ham", "takvim")}[run.girdi]
        F, names = enrich(X, targets, groups)
        if "mean" not in run.tf:   # yalnız eğitimde öğrenilir
            raise RuntimeError("dönüşüm eğitimde öğrenilmeli")
        return (F - run.tf["mean"]) / run.tf["std"]

    def _fit_transform(self, run: Run, Xtr, ttr):
        if run.girdi != "ham" and run.model not in REFS | FOUNDATION:
            groups = {"zengin": ("ham", "hareketli", "takvim"), "zengin-takvim": ("ham", "hareketli"),
                      "zengin-hareketli": ("ham", "takvim")}[run.girdi]
            F, names = enrich(Xtr, ttr, groups)
            sd = F.std(0)
            const = [n for n, s in zip(names, sd) if s == 0]
            run.tf = dict(mean=F.mean(0), std=np.where(sd == 0, 1.0, sd), names=names, sabit_sutunlar=const)

    # ------------------------------------------------------------ tahmin
    def predict(self, run: Run, X: np.ndarray, targets) -> np.ndarray:
        h = self.win[run.scen].h
        if run.model == "SeasonalNaive":
            return M.naive_seasonal(X, h)
        if run.model == "LastValue":
            return M.naive_last(X, h)
        if run.model == "Chronos2":
            return M.chronos2_predict(run.obj, X, h)
        Z = self.inputs(run, X, targets)
        if run.model in ("TabPFN", "TabICL"):
            return np.asarray(run.obj.predict(Z), float)
        if run.model in TORCH:
            return M.predict_torch(run.obj, Z) * self.sd + self.mu
        return run.obj.predict(Z) * self.sd + self.mu

    # ------------------------------------------------------------ eğitim + doğrulama
    def fit(self, scen, model, girdi="ham", seed=None, context=None) -> Run | None:
        run = Run(scen, model, girdi, seed, context)
        if run.key in self.runs:
            return self.runs[run.key]
        w = self.win[scen]
        Xtr, ytr, mtr = w.part("train")
        Xva, yva, mva = w.part("val")
        if context:
            Xtr, ytr, mtr = Xtr[-context:], ytr[-context:], mtr.iloc[-context:]
        run.info.update(egitim_ornek=len(Xtr), baglam_satir=len(Xtr) if (context or model in FOUNDATION) else None)
        cpath = self.cache / f"{run.key}.joblib"
        if model in REFS:
            run.info.update(egitim_suresi_s=0.0, parametre=0)
        elif model in FOUNDATION:
            try:
                self._fit_foundation(run, Xtr, ytr, mtr)
            except M.FoundationUnavailable as e:
                self.unavailable[f"{scen}_{model}"] = str(e)
                print(f"[atlandı] {scen} {model}: {e}")
                return None
        elif cpath.exists():
            saved = joblib.load(cpath)
            run.obj, run.tf, run.info, run.hist = saved["obj"], saved["tf"], saved["info"], saved["hist"]
        else:
            self._fit_transform(run, Xtr, mtr["target"])
            Ztr = self.inputs(run, Xtr, mtr["target"])
            Zva = self.inputs(run, Xva, mva["target"])
            ytr_z = (ytr - self.mu) / self.sd
            with PeakRSS() as mem:
                if model in TORCH:
                    run.obj, inf, run.hist = M.train_torch(model, Ztr, ytr_z, Zva, yva, (self.mu, self.sd),
                                                          seed, self.cfg, Ztr.shape[1])
                    run.info.update(inf)
                    tot, trn = M.n_params(run.obj)
                    run.info.update(parametre=tot, egitilebilir_parametre=trn)
                else:
                    if seed is not None:
                        M.set_seed(seed)
                    est = M.make_sklearn(model, seed, self.cfg)
                    t0 = time.perf_counter()
                    est.fit(Ztr, ytr_z)
                    run.info["egitim_suresi_s"] = time.perf_counter() - t0
                    run.obj = est
            run.info["tepe_bellek_artisi_mb"] = mem.mb
            run.info["model_boyutu_mb"] = self._size_mb(run.obj)
            if model == "RandomForest":
                run.info["parametre"] = int(sum(t.tree_.node_count for t in run.obj.estimators_))
            if model == "LinearRegression":
                run.info["parametre"] = int(run.obj.coef_.size + 1)
            if model == "SVR":
                run.info["parametre"] = int(run.obj.support_vectors_.size + run.obj.dual_coef_.size + 1)
            joblib.dump(dict(obj=run.obj, tf=run.tf, info=run.info, hist=run.hist), cpath, compress=3)
        pva = self.predict(run, Xva, mva["target"])
        self._store(self.val_rows, run, mva, yva, pva)
        run.info["dogrulama_mae"] = float(np.mean(np.abs(pva - yva)))
        self.runs[run.key] = run
        print(f"{run.key:45s} val MAE={run.info['dogrulama_mae']:.2f}  süre={run.info.get('egitim_suresi_s', 0):.1f}s")
        return run

    def _fit_foundation(self, run, Xtr, ytr, mtr):
        cap = self.cfg["modeller"]["guncel"].get(run.model, {}).get("baglam_ust_sinir")
        t0 = time.perf_counter()
        if run.model == "Chronos2":
            if "Chronos2" not in self._fm:
                self._fm["Chronos2"] = M.chronos2_pipeline(self.cfg)
            run.obj = self._fm["Chronos2"]
            run.info.update(baglam_satir=self.win[run.scen].W, egitim_ornek=0,
                            not_="sıfır atış; bağlam yalnız pencere")
        else:
            n = min(len(Xtr), cap) if cap else len(Xtr)
            run.context = run.context or (n if n < len(Xtr) else None)
            est = M.tabpfn_regressor(self.cfg) if run.model == "TabPFN" else M.tabicl_regressor(self.cfg)
            try:
                est.fit(Xtr[-n:], ytr[-n:])   # bağlama yalnız eğitim örnekleri ve etiketleri
            except Exception as e:
                raise M.FoundationUnavailable(f"{run.model} kurulamadı/ağırlık indirilemedi: {e}")
            run.obj = est
            run.info.update(baglam_satir=n, egitim_ornek=n)
        run.info["egitim_suresi_s"] = time.perf_counter() - t0

    @staticmethod
    def _size_mb(obj):
        buf = io.BytesIO()
        if isinstance(obj, torch.nn.Module):
            torch.save(obj.state_dict(), buf)
        else:
            pickle.dump(obj, buf)
        return buf.tell() / 2 ** 20

    def _store(self, rows, run, meta, y, p):
        rows.append(pd.DataFrame(dict(
            senaryo=run.scen, model=run.model, grup=group_of(self.cfg, run.model), girdi=run.girdi,
            tohum=-1 if run.seed is None else run.seed, baglam=run.context or 0, split=meta["split"].values,
            tahmin_ani=meta["origin"].values, hedef_zamani=meta["target"].values, ufuk=meta["h"].values,
            gercek=y, tahmin=p)))

    # ------------------------------------------------------------ plan ve test
    def freeze(self, plan: dict, path: Path) -> dict:
        """Testten önce: seçilen ayarlar, ağırlık özetleri (SHA-256) ve değerlendirme planı."""
        hashes = {}
        for k in self.runs:
            f = self.cache / f"{k}.joblib"
            if f.exists():
                hashes[k] = hashlib.sha256(f.read_bytes()).hexdigest()
        plan = dict(plan, olusturma_zamani=pd.Timestamp.now(tz="UTC").isoformat(),
                    kosular=sorted(self.runs), agirlik_sha256=hashes)
        path.write_text(json.dumps(plan, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self.frozen = True
        return plan

    def predict_test(self, key: str):
        assert self.frozen, "Test planı sabitlenmeden test tahmini alınamaz."
        run = self.runs[key]
        w = self.win[run.scen]
        Xte, yte, mte = w.part("test")
        p = self.predict(run, Xte, mte["target"])
        self._store(self.test_rows, run, mte, yte, p)
        return p

    def frames(self):
        v = pd.concat(self.val_rows, ignore_index=True) if self.val_rows else pd.DataFrame()
        t = pd.concat(self.test_rows, ignore_index=True) if self.test_rows else pd.DataFrame()
        return v, t

    def latency(self, run: Run, batch: int = 64, warm: int = 10, rep: int = 100):
        """Isınma sonrası aynı batch boyutunda medyan ve 95. yüzdelik gecikme (ms).
        Doğrulama girdileri kullanılır (test açılmadan da ölçülebilir)."""
        Xva, _, mva = self.win[run.scen].part("val")
        X, t = Xva[:batch], mva["target"].iloc[:batch]
        torch.set_num_threads(torch.get_num_threads())
        for _ in range(warm):
            self.predict(run, X, t)
        ts = []
        for _ in range(rep):
            t0 = time.perf_counter()
            self.predict(run, X, t)
            ts.append((time.perf_counter() - t0) * 1000)
        return float(np.median(ts)), float(np.percentile(ts, 95))


def metrics_table(df: pd.DataFrame, by=("senaryo", "model", "grup", "girdi", "tohum", "baglam", "split"),
                  seasonal_key=None) -> pd.DataFrame:
    """Koşu bazlı metrikler; kazanç aynı hedef saatlerindeki mevsimsel naïve MAE'ye göre."""
    out = []
    for k, g in df.groupby(list(by), sort=False):
        d = dict(zip(by, k))
        sn = df[(df.senaryo == d["senaryo"]) & (df.model == "SeasonalNaive") & (df.split == d["split"])]
        sn = sn[sn.hedef_zamani.isin(g.hedef_zamani)]
        mae_s = float(np.mean(np.abs(sn.gercek - sn.tahmin))) if len(sn) == len(g) else None
        d.update(all_metrics(g.gercek.values, g.tahmin.values, mae_s))
        out.append(d)
    return pd.DataFrame(out)
