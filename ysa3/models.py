"""Modeller: referanslar, klasik modeller, sinir ağları, KAN ve hazır (foundation) modeller.

Kendi kodumuz (Claude ile birlikte yazıldı). KAN katmanı, efficient-kan
(Blealtan, MIT lisansı, https://github.com/Blealtan/efficient-kan) tasarımından
uyarlanmış sade bir B-spline uygulamasıdır; dışarıdan alınan fikir olarak
raporda belirtilmiştir.
"""
from __future__ import annotations

import copy
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ---------------------------------------------------------------- referanslar
def naive_last(X: np.ndarray, h: int) -> np.ndarray:
    """Son gözlem: y(t)."""
    return X[:, -1].copy()


def naive_seasonal(X: np.ndarray, h: int) -> np.ndarray:
    """Mevsimsel naïve: y(t+h-24). t-k gecikmesi pencerede W-1-k konumundadır."""
    k = 24 - h
    return X[:, X.shape[1] - 1 - k].copy()


# ---------------------------------------------------------------- sinir ağları
class MLP(nn.Module):
    def __init__(self, W: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(W, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):            # x: (B, W)
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    """İki evrişim bloğu (32 -> 64, kernel 3), her blokta ReLU ve 2'lik max-pool.
    Düzleştirme konum bilgisini (ör. t-23) korur."""

    def __init__(self, W: int):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2))
        self.head = nn.Linear(64 * (W // 4), 1)

    def forward(self, x):            # (B, W) -> (B, 1, W)
        z = self.f(x.unsqueeze(1))
        return self.head(z.flatten(1)).squeeze(-1)


class RNN(nn.Module):
    def __init__(self, W: int, cell: str = "LSTM", hidden: int = 64):
        super().__init__()
        cls = nn.LSTM if cell == "LSTM" else nn.GRU
        self.rnn = cls(1, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):            # (B, W) -> (B, W, 1)
        out, _ = self.rnn(x.unsqueeze(-1))
        return self.head(out[:, -1]).squeeze(-1)


class KANLinear(nn.Module):
    """B-spline tabanlı KAN katmanı: her giriş-çıkış kenarında öğrenilen tek değişkenli
    fonksiyon = taban (SiLU) * w_b + spline(x) * w_s."""

    def __init__(self, n_in, n_out, grid_size=5, spline_order=3, grid_range=(-3.0, 3.0)):
        super().__init__()
        self.n_in, self.n_out, self.k = n_in, n_out, spline_order
        hstep = (grid_range[1] - grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1) * hstep + grid_range[0]
        self.register_buffer("grid", grid.expand(n_in, -1).contiguous())
        self.base_weight = nn.Parameter(torch.empty(n_out, n_in))
        self.spline_weight = nn.Parameter(torch.empty(n_out, n_in, grid_size + spline_order))
        nn.init.kaiming_uniform_(self.base_weight, a=5 ** 0.5)
        nn.init.normal_(self.spline_weight, std=0.1 / (n_in ** 0.5))

    def b_splines(self, x):          # x: (B, n_in) -> (B, n_in, G+k)
        g = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for p in range(1, self.k + 1):
            bases = ((x - g[:, :-(p + 1)]) / (g[:, p:-1] - g[:, :-(p + 1)]) * bases[:, :, :-1]
                     + (g[:, p + 1:] - x) / (g[:, p + 1:] - g[:, 1:-p]) * bases[:, :, 1:])
        return bases

    def forward(self, x):
        base = nn.functional.linear(nn.functional.silu(x), self.base_weight)
        spl = torch.einsum("bik,oik->bo", self.b_splines(x), self.spline_weight)
        return base + spl


class KAN(nn.Module):
    def __init__(self, W: int, hidden: int = 16, grid: int = 5, order: int = 3):
        super().__init__()
        self.l1 = KANLinear(W, hidden, grid, order)
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)  # ara çıktıyı ızgara aralığında tutar
        self.l2 = KANLinear(hidden, 1, grid, order)

    def forward(self, x):
        return self.l2(self.norm(self.l1(x))).squeeze(-1)


TORCH_MODELS = {
    "MLP": lambda W: MLP(W),
    "CNN1D": lambda W: CNN1D(W),
    "LSTM": lambda W: RNN(W, "LSTM"),
    "GRU": lambda W: RNN(W, "GRU"),
    "KAN": lambda W: KAN(W),
}


def n_params(model: nn.Module) -> tuple[int, int]:
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tot, tr


def predict_torch(model, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.as_tensor(X[i:i + batch], dtype=torch.float32)).numpy())
    return np.concatenate(out).astype(np.float64)


def train_torch(name: str, Xtr, ytr, Xva, yva_orig, scaler_y, seed: int, cfg: dict, n_features: int):
    """Adam(lr=1e-3), batch 64, MSE, en çok 30 epoch; doğrulama MAE (orijinal birim)
    5 epoch iyileşmezse durur ve en iyi kayda döner."""
    set_seed(seed)
    tc = cfg["egitim"]
    model = TORCH_MODELS[name](n_features)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    lossf = nn.MSELoss()
    g = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(ytr, dtype=torch.float32)
    mu, sd = scaler_y
    best, best_state, best_ep, wait, hist = np.inf, None, -1, 0, []
    t0 = time.perf_counter()
    for ep in range(tc["max_epoch"]):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), tc["batch"]):
            b = perm[i:i + tc["batch"]]
            opt.zero_grad()
            loss = lossf(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        pred_tr = predict_torch(model, Xtr) * sd + mu
        pred_va = predict_torch(model, Xva) * sd + mu
        va_mae = float(np.mean(np.abs(pred_va - yva_orig)))
        va_mse_z = float(np.mean(((pred_va - yva_orig) / sd) ** 2))
        tr_mae = float(np.mean(np.abs(pred_tr - (ytr * sd + mu))))
        hist.append(dict(epoch=ep + 1, egitim_mse_z=tot / len(Xt), egitim_mae=tr_mae,
                         dogrulama_mse_z=va_mse_z, dogrulama_mae=va_mae))
        if va_mae < best - 1e-9:
            best, best_state, best_ep, wait = va_mae, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            wait += 1
            if wait >= tc["sabir"]:
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, dict(en_iyi_epoch=best_ep, en_iyi_dogrulama_mae=best, calisan_epoch=len(hist),
                       egitim_suresi_s=train_time), hist


# ---------------------------------------------------------------- klasik modeller
def make_sklearn(name: str, seed: int | None, cfg: dict):
    c = cfg["modeller"]["klasik"][name] if name in cfg["modeller"]["klasik"] else {}
    if name == "LinearRegression":
        return LinearRegression()
    if name == "SVR":
        return SVR(kernel=c["kernel"], C=c["C"], epsilon=c["epsilon"], gamma=c["gamma"], cache_size=2000)
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=c["n_estimators"], random_state=seed, n_jobs=-1)
    raise KeyError(name)


# ---------------------------------------------------------------- hazır modeller
class FoundationUnavailable(RuntimeError):
    pass


def tabpfn_regressor(cfg: dict):
    try:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
    except Exception as e:  # paket yok
        raise FoundationUnavailable(f"tabpfn içe aktarılamadı: {e}")
    c = cfg["modeller"]["guncel"]["TabPFN"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, n_estimators=c["n_estimators"], random_state=c["random_state"], device=dev,
        ignore_pretraining_limits=True)


def tabicl_regressor(cfg: dict):
    try:
        from tabicl import TabICLRegressor
    except Exception as e:
        raise FoundationUnavailable(f"tabicl içe aktarılamadı: {e}")
    c = cfg["modeller"]["guncel"]["TabICL"]
    return TabICLRegressor(random_state=c["random_state"])


def chronos2_pipeline(cfg: dict):
    try:
        from chronos import Chronos2Pipeline
    except Exception as e:
        raise FoundationUnavailable(f"chronos içe aktarılamadı: {e}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return Chronos2Pipeline.from_pretrained(cfg["modeller"]["guncel"]["Chronos2"]["checkpoint"], device_map=dev)
    except Exception as e:
        raise FoundationUnavailable(f"Chronos-2 ağırlıkları yüklenemedi: {e}")


def chronos2_predict(pipe, X: np.ndarray, h: int, batch: int = 256) -> np.ndarray:
    """Her pencere ayrı bir bağlamdır ve t anında biter. h adımlık tahmin üretilir;
    yalnız h. adımın medyanı (0,5 niceliği) alınır. Aradaki gerçek değerler verilmez."""
    out = []
    for i in range(0, len(X), batch):
        ctx = [torch.as_tensor(x, dtype=torch.float32) for x in X[i:i + batch]]
        q, _ = pipe.predict_quantiles(ctx, prediction_length=h, quantile_levels=[0.5])
        out.append(np.array([qq[0, h - 1, 0].item() for qq in q]))
    return np.concatenate(out)
