"""Per-stage inference latency / throughput / memory (spec 4B, answers Q6).

Run on the machine described in the paper. Timings exclude warm-up and report
the median over `reps` repetitions, at batch sizes 1 and 256.
"""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import pandas as pd

from . import config as C


def _time(fn, reps=50, warmup=5):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def _rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except ImportError:
        return np.nan


def profile_all(args, n_events=4096, reps=50):
    import torch
    from sentence_transformers import SentenceTransformer

    from . import data as D
    from .layer4 import Layer4
    from .models import DEVICE, Detector, OOFProj
    from .policy import PPOAgent

    rows = []
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    hw = f"{platform.processor() or platform.machine()} | GPU: {gpu}"
    ds = D.load_ton_iot(args.data, ablate_ports=True, sample_frac=args.sample_frac,
                        min_per_class=args.min_per_class) if args.dataset == "ton_iot" else None
    raw = pd.read_csv(args.data, nrows=n_events) if args.dataset == "ton_iot" else None
    texts = ds.rrer.iloc[:n_events].tolist()

    def add(stage, bs, sec_per_batch, mem=np.nan):
        rows.append(dict(stage=stage, batch=bs, ms_per_event=1e3 * sec_per_batch / bs,
                         events_per_s=bs / sec_per_batch, mem_mb=mem, hardware=hw))

    for bs in (1, 256):
        sub = raw.iloc[:bs]
        add("RRER construction", bs, _time(lambda: sub.apply(lambda r: D.build_rrer_ton(r, True), axis=1), reps))

        for prec in ("fp32", "fp16"):
            if prec == "fp16" and not torch.cuda.is_available():
                continue
            m = SentenceTransformer(C.SBERT_MODEL, device=str(DEVICE))
            if prec == "fp16":
                m.half()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            add(f"MiniLM {prec}", bs, _time(lambda: m.encode(texts[:bs], batch_size=bs), max(5, reps // 5)),
                torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else _rss_mb())
        # cache: fraction of events whose RRER string was already seen earlier in the stream
        seen, hits = set(), 0
        for t in texts:
            hits += t in seen
            seen.add(t)
        rows.append(dict(stage="MiniLM cache hit rate", batch=bs, ms_per_event=np.nan,
                         events_per_s=np.nan, mem_mb=np.nan, hardware=hw, value=hits / len(texts)))

        import lightgbm as lgb
        Xs = np.random.randn(5000, ds.x_stat_df.shape[1]).astype(np.float32)
        ys = (np.random.rand(5000) < 0.3).astype(int)
        folds = [lgb.LGBMClassifier(**C.LGBM_PARAMS).fit(Xs, ys) for _ in range(5)]
        add("Statistical branch (5x LightGBM)", bs,
            _time(lambda: [f.predict(Xs[:bs], raw_score=True) for f in folds], reps))
        x = torch.randn(bs, 33, device=DEVICE)
        proj = OOFProj(33).to(DEVICE).eval()
        with torch.no_grad():
            add("Statistical branch (OOF proj.)", bs, _time(lambda: proj(x), reps))
        det = Detector("gmu", d_stat=33, stat_encoder="oof").to(DEVICE).eval()
        xe = torch.randn(bs, C.SBERT_DIM, device=DEVICE)
        mm = torch.ones(bs, len(C.MASK_GROUPS), device=DEVICE)
        with torch.no_grad():
            add("GMU + head", bs, _time(lambda: det(x, xe, mm), reps))
        h = np.random.randn(max(bs, 512), C.D_H).astype(np.float32)
        l4 = Layer4("if+ae").fit(h, h)
        add("Layer 4 (IF+AE)", bs, _time(lambda: l4.transform(h[:bs]), reps))
        sd = C.D_H * (1 + C.SocEnvConfig().window_L) + 1 + 1 + 3 + len(C.MASK_GROUPS) + 3
        ag = PPOAgent(sd, C.PPOConfig())
        s = np.random.randn(bs, sd).astype(np.float32)
        with torch.no_grad():
            add("PPO actor", bs, _time(lambda: ag.actor(torch.as_tensor(s)), reps))
    df = pd.DataFrame(rows)
    # end-to-end = sum of per-event stage times (sequential pipeline, FP32 encoder, no cache)
    for bs in (1, 256):
        stages = ["RRER construction", "MiniLM fp32", "Statistical branch (5x LightGBM)",
                  "Statistical branch (OOF proj.)", "GMU + head",
                  "Layer 4 (IF+AE)", "PPO actor"]
        ms = df[(df.batch == bs) & df.stage.isin(stages)].ms_per_event.sum()
        rows.append(dict(stage="End-to-end (no cache)", batch=bs, ms_per_event=ms, events_per_s=1e3 / ms,
                         mem_mb=_rss_mb(), hardware=hw))
    return pd.DataFrame(rows)
