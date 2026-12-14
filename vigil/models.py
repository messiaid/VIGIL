"""Model ladder: A1-Neural, A1-LGBM, A2-Semantic, A3-Concat, A3-Neural-GMU, A3-Hybrid-GMU."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

from . import config as C


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ LightGBM
def train_lgbm(X_tr, y_tr, X_va, y_va, seed, params=None):
    import lightgbm as lgb
    p = dict(C.LGBM_PARAMS if params is None else params)
    pos = max(y_tr.sum(), 1)
    m = lgb.LGBMClassifier(**p, random_state=seed, scale_pos_weight=(len(y_tr) - pos) / pos)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def oof_lgbm_features(X_tr, y_tr, X_va, X_te, seed, k_top=32, n_folds=5):
    """OOF log-odds margin + top-k gain features (Eq. 2 input).

    Train rows get the margin from the fold model that did NOT see them;
    val/test rows get the mean margin of the 5 fold models.
    """
    import lightgbm as lgb
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(X_tr), dtype=np.float32)
    va_m = np.zeros(len(X_va), dtype=np.float32)
    te_m = np.zeros(len(X_te), dtype=np.float32)
    gains = np.zeros(X_tr.shape[1])
    for tr_idx, ho_idx in skf.split(X_tr, y_tr):
        pos = max(y_tr[tr_idx].sum(), 1)
        m = lgb.LGBMClassifier(**C.LGBM_PARAMS, random_state=seed,
                               scale_pos_weight=(len(tr_idx) - pos) / pos, importance_type="gain")
        m.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof[ho_idx] = m.predict(X_tr[ho_idx], raw_score=True)
        va_m += m.predict(X_va, raw_score=True) / n_folds
        te_m += m.predict(X_te, raw_score=True) / n_folds
        gains += m.feature_importances_
    top = np.argsort(-gains)[:min(k_top, X_tr.shape[1])]
    f = lambda margin, X: np.hstack([margin[:, None], X[:, top]]).astype(np.float32)
    return f(oof, X_tr), f(va_m, X_va), f(te_m, X_te), top


# ------------------------------------------------------------------ neural parts
class StatMLP(nn.Module):           # Eq. (1): d_stat -> 256 -> 128 -> d_h
    def __init__(self, d_in, d_h=C.D_H, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(p),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(p),
            nn.Linear(128, d_h))

    def forward(self, x):
        return self.net(x)


class OOFProj(nn.Module):           # Eq. (2)
    def __init__(self, d_in, d_h=C.D_H):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.LayerNorm(d_h), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class SemProj(nn.Module):           # Eq. (4): sigma_sem(W_sem x + b)
    def __init__(self, d_in=C.SBERT_DIM, d_h=C.D_H):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class GMU(nn.Module):               # Eqs. (5)-(8)
    def __init__(self, d_h=C.D_H, m_dim=len(C.MASK_GROUPS), use_mask=True):
        super().__init__()
        self.use_mask = use_mask
        self.h_sem = nn.Linear(d_h, d_h)
        self.h_stat = nn.Linear(d_h, d_h)
        self.gate = nn.Linear(2 * d_h + (m_dim if use_mask else 0), d_h)

    def forward(self, h_sem, h_stat, m):
        hs, ht = torch.tanh(self.h_sem(h_sem)), torch.tanh(self.h_stat(h_stat))
        g_in = [h_sem, h_stat] + ([m] if self.use_mask else [])
        z = torch.sigmoid(self.gate(torch.cat(g_in, dim=1)))
        return z * hs + (1 - z) * ht, z


class Detector(nn.Module):
    """mode: 'stat' (A1-Neural), 'sem' (A2), 'gmu' (A3-Neural-GMU / A3-Hybrid-GMU)."""

    def __init__(self, mode, d_stat=None, stat_encoder="mlp", use_mask=True):
        super().__init__()
        self.mode = mode
        if mode in ("stat", "gmu"):
            self.stat = StatMLP(d_stat) if stat_encoder == "mlp" else OOFProj(d_stat)
        if mode in ("sem", "gmu"):
            self.sem = SemProj()
        if mode == "gmu":
            self.gmu = GMU(use_mask=use_mask)
        self.head = nn.Linear(C.D_H, 1)

    def forward(self, xs, xe, m):
        z = None
        if self.mode == "stat":
            h = self.stat(xs)
        elif self.mode == "sem":
            h = self.sem(xe)
        else:
            h, z = self.gmu(self.sem(xe), self.stat(xs), m)
        return self.head(h).squeeze(-1), h, z


def _batches(n, bs, shuffle, rng):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def train_detector(model, tr, va, seed, cfg=None):
    """tr/va: dicts with xs, xe, m, y (numpy). Early stopping on val loss."""
    cfg = cfg or C.TRAIN_CFG
    set_seed(seed)
    model.to(DEVICE)
    rng = np.random.default_rng(seed)
    pos = max(tr["y"].sum(), 1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr["y"]) - pos) / pos, device=DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best, best_state, bad = np.inf, None, 0
    T = lambda a, i: torch.as_tensor(a[i], device=DEVICE).float() if a is not None else None
    for ep in range(cfg.max_epochs):
        model.train()
        for b in _batches(len(tr["y"]), cfg.batch, True, rng):
            logit, _, _ = model(T(tr["xs"], b), T(tr["xe"], b), T(tr["m"], b))
            loss = lossf(logit, T(tr["y"].astype(np.float32), b))
            opt.zero_grad()
            loss.backward()
            opt.step()
        vl = _eval_loss(model, va, lossf, cfg.batch)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def _eval_loss(model, d, lossf, bs):
    model.eval()
    tot, n = 0.0, 0
    T = lambda a, i: torch.as_tensor(a[i], device=DEVICE).float() if a is not None else None
    for b in _batches(len(d["y"]), bs, False, None):
        logit, _, _ = model(T(d["xs"], b), T(d["xe"], b), T(d["m"], b))
        tot += lossf(logit, T(d["y"].astype(np.float32), b)).item() * len(b)
        n += len(b)
    return tot / n


@torch.no_grad()
def predict_detector(model, d, bs=4096):
    """Returns p_hat, h (fused / branch representation), mean gate z_bar (or None)."""
    model.eval()
    ps, hs, zs = [], [], []
    T = lambda a, i: torch.as_tensor(a[i], device=DEVICE).float() if a is not None else None
    for b in _batches(len(d["m"]), bs, False, None):
        logit, h, z = model(T(d["xs"], b), T(d["xe"], b), T(d["m"], b))
        ps.append(torch.sigmoid(logit).cpu().numpy())
        hs.append(h.cpu().numpy())
        if z is not None:
            zs.append(z.mean(dim=1).cpu().numpy())
    return np.concatenate(ps), np.concatenate(hs), (np.concatenate(zs) if zs else None)
