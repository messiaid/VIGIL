"""Layer 4: Isolation Forest + Autoencoder fitted on BENIGN TRAIN fused vectors only."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from . import config as C


class _AE:
    def __init__(self, d_in, seed):
        import torch
        import torch.nn as nn
        torch.manual_seed(seed)
        dims = [d_in] + list(C.AE_LAYERS[1:-1]) + [d_in]   # 128->64->32->64->128
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*layers[:-1])                # linear output
        self.torch = torch

    def fit(self, X, epochs=30, bs=512, lr=1e-3):
        t = self.torch
        opt = t.optim.Adam(self.net.parameters(), lr=lr)
        X = t.as_tensor(X, dtype=t.float32)
        for _ in range(epochs):
            perm = t.randperm(len(X))
            for i in range(0, len(X), bs):
                xb = X[perm[i:i + bs]]
                loss = ((self.net(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def score(self, X):
        t = self.torch
        with t.no_grad():
            X = t.as_tensor(X, dtype=t.float32)
            return ((self.net(X) - X) ** 2).mean(dim=1).numpy()


class Layer4:
    """variant in {'none', 'if', 'ae', 'if+ae'} (4-way ablation, spec 2B)."""

    def __init__(self, variant="if+ae", seed=0, alpha=C.LAYER4_ALPHA):
        self.variant, self.seed, self.alpha = variant, seed, alpha

    def fit(self, h_train_benign, h_val):
        if self.variant == "none":
            return self
        if "if" in self.variant:
            self.iforest = IsolationForest(**C.IF_PARAMS, random_state=self.seed).fit(h_train_benign)
        if "ae" in self.variant:
            self.ae = _AE(h_train_benign.shape[1], self.seed).fit(h_train_benign)
        raw_val = self._raw(h_val)
        self.lo = {k: v.min() for k, v in raw_val.items()}      # bounds from VALIDATION
        self.hi = {k: v.max() for k, v in raw_val.items()}
        return self

    def set_threshold(self, h_val_benign, q=99):
        A, _, _ = self.transform(h_val_benign)
        self.tau = np.percentile(A, q) if self.variant != "none" else np.inf
        return self

    def _raw(self, h):
        out = {}
        if "if" in self.variant:
            out["if"] = -self.iforest.score_samples(h)         # higher = more anomalous
        if "ae" in self.variant:
            out["ae"] = self.ae.score(h)
        return out

    def transform(self, h):
        """Returns A (n,), b_anom (n,), s_tilde_anom (n,2) with zeros for disabled detectors."""
        n = len(h)
        s = np.zeros((n, 2), dtype=np.float32)
        if self.variant == "none":
            return np.zeros(n, np.float32), np.zeros(n, np.float32), s
        raw = self._raw(h)
        norm = {k: np.clip((v - self.lo[k]) / (self.hi[k] - self.lo[k] + 1e-8), 0, 1) for k, v in raw.items()}
        if "if" in norm:
            s[:, 0] = norm["if"]
        if "ae" in norm:
            s[:, 1] = norm["ae"]
        if self.variant == "if+ae":
            A = self.alpha[0] * s[:, 0] + self.alpha[1] * s[:, 1]
        else:
            A = s[:, 0] if self.variant == "if" else s[:, 1]
        b = (A > getattr(self, "tau", np.inf)).astype(np.float32)
        return A.astype(np.float32), b, s
