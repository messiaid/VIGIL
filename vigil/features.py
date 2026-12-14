"""Train-only preprocessing and cached sentence embeddings (guardrail 3)."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config as C


class TabularPreprocessor:
    """Median imputation + z-score, both fitted on the training split only."""

    def fit(self, X: pd.DataFrame):
        X = X.replace([np.inf, -np.inf], np.nan)
        self.cols = list(X.columns)
        self.median = X.median()
        Xf = X.fillna(self.median)
        self.mean = Xf.mean()
        self.std = Xf.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.cols].replace([np.inf, -np.inf], np.nan).fillna(self.median)
        return ((X - self.mean) / self.std).values.astype(np.float32)


class SentenceEmbedder:
    """all-MiniLM-L12-v2 with an on-disk, string-keyed cache.

    Many RRER strings repeat (e.g. identical DNS queries), so each unique
    string is encoded once. `hit_rate` is reported in the runtime table.
    """

    def __init__(self, cache_dir="cache/emb", model_name=C.SBERT_MODEL, device=None,
                 batch_size=256, fp16=False):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        if fp16:
            self.model.half()
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def encode(self, texts: pd.Series, tag: str) -> np.ndarray:
        key = hashlib.sha1(("\n".join(texts.tolist())).encode()).hexdigest()[:16]
        path = os.path.join(self.cache_dir, f"{tag}_{key}.npy")
        if os.path.exists(path):
            return np.load(path, mmap_mode="r")
        uniq, inv = np.unique(texts.values.astype(str), return_inverse=True)
        self.last_hit_rate = 1.0 - len(uniq) / max(len(texts), 1)
        emb = self.model.encode(list(uniq), batch_size=self.batch_size, show_progress_bar=True,
                                convert_to_numpy=True, normalize_embeddings=False)
        # float16 halves RAM (2.8M x 384 CICIDS2017 rows: 2.1 GB instead of 4.3 GB);
        # batches are cast back to float32 before entering the network.
        out = emb.astype(np.float16)[inv]
        np.save(path, out)
        return np.load(path, mmap_mode="r")


def fit_pca(x_sem_train: np.ndarray, n=C.PCA_SEM_DIM, seed=0, max_rows=200_000) -> PCA:
    """Fitted on (a random subsample of) TRAIN rows only."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_sem_train), size=min(max_rows, len(x_sem_train)), replace=False)
    return PCA(n_components=n, random_state=seed).fit(np.asarray(x_sem_train[np.sort(idx)], dtype=np.float32))


def pca_transform(pca: PCA, x: np.ndarray, chunk=100_000) -> np.ndarray:
    return np.vstack([pca.transform(np.asarray(x[i:i + chunk], dtype=np.float32))
                      for i in range(0, len(x), chunk)]).astype(np.float32)
