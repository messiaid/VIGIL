#!/usr/bin/env python3
"""VIGIL major-revision experiment runner.

Stages (run in this order; each appends to results/*.csv):
  detectors  model ladder A1..A3 (+ GMU-without-mask on TON_IoT)       -> results/detectors.csv
  mask       availability-mask stress test (TON_IoT)                    -> results/mask_stress.csv
  policy     Layer-4 ablation + decision layers + cost sweep            -> results/policy.csv
  loao       leave-one-attack-family-out (CICIDS2017)                   -> results/loao.csv
  latency    per-stage runtime profile                                  -> results/latency.csv
  stats      mean±SD tables and Holm-corrected paired tests             -> results/table_*.csv
  ablation   hybrid with/without semantic branch, shuffled-semantic control -> results/ablation.csv
  dupinflate TON_IoT with vs. without duplicate removal (LightGBM)       -> results/dup_inflation.csv
  diversity  normalized RRER diversity and train-test overlap           -> results/text_diversity.csv

Every number in the paper must come from these files. Nothing here hardcodes a metric.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score

from vigil import config as C
from vigil import data as D
from vigil.features import SentenceEmbedder, TabularPreprocessor, fit_pca, pca_transform
from vigil.stats import binary_metrics, mean_sd_table, per_class_recall_f1, significance_table

RES = "results"
ART = "artifacts"
os.makedirs(RES, exist_ok=True)
os.makedirs(ART, exist_ok=True)


def done(name: str, **keys) -> bool:
    """True if results/<name> already has a row matching all keys (used to resume after a disconnect)."""
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    m = np.ones(len(df), bool)
    for k, v in keys.items():
        if k not in df:
            return False
        col = df[k]
        m &= (col.astype(str).str.lower() == str(v).lower()).values
    return bool(m.any())


def append(df: pd.DataFrame, name: str):
    path = os.path.join(RES, name)
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ------------------------------------------------------------------ dataset loading
def load(args, ablate_ports) -> D.Dataset:
    if args.dataset == "ton_iot":
        ds = D.load_ton_iot(args.data, ablate_ports, split_mode=args.split,
                            sample_frac=args.sample_frac, min_per_class=args.min_per_class,
                            dedup=not getattr(args, "no_dedup", False))
    elif args.dataset == "cicids2017":
        ds = D.load_cicids2017(args.data, ablate_ports, sample_frac=args.sample_frac,
                               min_per_class=args.min_per_class)
    elif args.dataset == "ctu13":
        files = {os.path.basename(os.path.dirname(f)) if os.path.basename(f) == "capture.binetflow"
                 else os.path.splitext(os.path.basename(f))[0]: f
                 for f in glob.glob(os.path.join(args.data, "**", "*.binetflow"), recursive=True)}
        ds = D.load_ctu13(files, ablate_ports, train=tuple(args.ctu_train), val=tuple(args.ctu_val),
                          test=tuple(args.ctu_test), sample_frac=args.sample_frac,
                          min_per_class=args.min_per_class)
    else:
        raise ValueError(args.dataset)
    tag = f"{args.dataset}_ports{int(not ablate_ports)}"
    D.split_report(ds).to_csv(os.path.join(RES, f"splits_{tag}.csv"))
    ds.field_inventory.to_csv(os.path.join(RES, f"field_inventory_{tag}.csv"), index=False)
    D.export_rrer_examples(ds, os.path.join(RES, f"rrer_examples_{tag}.csv"))
    return ds


def prepare(ds: D.Dataset, emb: SentenceEmbedder, tag: str):
    sp = {s: ds.split == s for s in ("train", "val", "test")}
    pre = TabularPreprocessor().fit(ds.x_stat_df[sp["train"]])           # train-only
    xs = pre.transform(ds.x_stat_df)
    xe = emb.encode(ds.rrer, tag)
    return sp, xs, xe


def pick_threshold(y_val, p_val):
    """F1-optimal threshold chosen on validation only."""
    qs = np.unique(np.quantile(p_val, np.linspace(0, 1, 401)))
    f = [f1_score(y_val, (p_val >= q).astype(int), zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f))])


def record(rows, perclass, args, ablate, seed, cfg, y_te, p_te, tau, ycls_te, extra=None):
    yhat = (p_te >= tau).astype(int)
    m = binary_metrics(y_te, yhat, p_te)
    m.update(dataset=args.dataset, config=cfg, seed=seed, ablate_ports=ablate, threshold=tau, **(extra or {}))
    rows.append(m)
    pc = per_class_recall_f1(ycls_te, yhat)
    pc["dataset"], pc["config"], pc["seed"], pc["ablate_ports"] = args.dataset, cfg, seed, ablate
    perclass.append(pc)


# ------------------------------------------------------------------ stage: detectors
def stage_detectors(args):
    from vigil import models as M
    emb = SentenceEmbedder(cache_dir=os.path.join(ART, "emb"))
    for ablate in args.ablate_ports:
        ds = load(args, ablate)
        tag = f"{args.dataset}_ports{int(not ablate)}"
        sp, xs, xe = prepare(ds, emb, tag)
        y, m = ds.y, ds.m_avail
        tr, va, te = sp["train"], sp["val"], sp["test"]
        has_text = args.dataset in ("ton_iot", "ctu13")
        for seed in args.seeds:
            if done("detectors.csv", dataset=args.dataset, seed=seed, ablate_ports=ablate, config="A3-Hybrid-GMU"):
                print(f"[detectors] {tag} seed={seed} already done, skipping")
                continue
            M.set_seed(seed)
            rows, perclass = [], []
            dd = lambda mask, xs_=xs: dict(xs=xs_[mask], xe=xe[mask], m=m[mask], y=y[mask])

            # A1-LGBM
            lg = M.train_lgbm(xs[tr], y[tr], xs[va], y[va], seed)
            pv, pt = lg.predict_proba(xs[va])[:, 1], lg.predict_proba(xs[te])[:, 1]
            tau_lg = pick_threshold(y[va], pv)
            record(rows, perclass, args, ablate, seed, "A1-LGBM", y[te], pt, tau_lg, ds.y_class[te])
            np.savez_compressed(os.path.join(ART, f"{tag}_A1-LGBM_test_preds_s{seed}.npz"),
                                y=y[te], yhat=(pt >= tau_lg).astype(int))

            # A1-Neural
            net = M.train_detector(M.Detector("stat", d_stat=xs.shape[1]), dd(tr), dd(va), seed)
            pv, _, _ = M.predict_detector(net, dd(va)); pt, _, _ = M.predict_detector(net, dd(te))
            record(rows, perclass, args, ablate, seed, "A1-Neural", y[te], pt, pick_threshold(y[va], pv), ds.y_class[te])

            # A2-Semantic
            if has_text:
                net = M.train_detector(M.Detector("sem"), dd(tr), dd(va), seed)
                pv, _, _ = M.predict_detector(net, dd(va)); pt, _, _ = M.predict_detector(net, dd(te))
                record(rows, perclass, args, ablate, seed, "A2-Semantic", y[te], pt, pick_threshold(y[va], pv), ds.y_class[te])

            # A3-Concat: LGBM on [x_stat || PCA32(x_sem) || m]
            pca = fit_pca(xe[tr], seed=seed)
            xc = np.hstack([xs, pca_transform(pca, xe), m]).astype(np.float32)
            lc = M.train_lgbm(xc[tr], y[tr], xc[va], y[va], seed)
            pv, pt = lc.predict_proba(xc[va])[:, 1], lc.predict_proba(xc[te])[:, 1]
            record(rows, perclass, args, ablate, seed, "A3-Concat", y[te], pt, pick_threshold(y[va], pv), ds.y_class[te])

            # A3-Neural-GMU
            net = M.train_detector(M.Detector("gmu", d_stat=xs.shape[1], stat_encoder="mlp"), dd(tr), dd(va), seed)
            pv, _, _ = M.predict_detector(net, dd(va)); pt, _, _ = M.predict_detector(net, dd(te))
            record(rows, perclass, args, ablate, seed, "A3-Neural-GMU", y[te], pt, pick_threshold(y[va], pv), ds.y_class[te])

            # A3-Hybrid-GMU (primary), with and without mask input
            o_tr, o_va, o_te, _ = M.oof_lgbm_features(xs[tr], y[tr], xs[va], xs[te], seed)
            xo = np.zeros((len(y), o_tr.shape[1]), np.float32)
            xo[tr], xo[va], xo[te] = o_tr, o_va, o_te
            variants = [("A3-Hybrid-GMU", True)] + ([("A3-Hybrid-GMU-nomask", False)] if args.dataset == "ton_iot" else [])
            for name, use_mask in variants:
                net = M.train_detector(M.Detector("gmu", d_stat=xo.shape[1], stat_encoder="oof", use_mask=use_mask),
                                       dd(tr, xo), dd(va, xo), seed)
                outs = {s: M.predict_detector(net, dd(sp[s], xo)) for s in ("train", "val", "test")}
                tau = pick_threshold(y[va], outs["val"][0])
                record(rows, perclass, args, ablate, seed, name, y[te], outs["test"][0], tau, ds.y_class[te],
                       extra={"gate_mean_test": float(np.mean(outs["test"][2]))})
                import torch
                torch.save(net.state_dict(), os.path.join(ART, f"{tag}_{name}_s{seed}.pt"))
                if name == "A3-Hybrid-GMU":
                    np.savez_compressed(os.path.join(ART, f"{tag}_hybrid_s{seed}.npz"),
                                        **{f"{k}_{s}": v for s in outs for k, v in zip(("p", "h", "z"), outs[s]) if v is not None},
                                        **{f"{k}_{s}": a[sp[s]] for s in sp for k, a in
                                           (("y", y), ("m", m), ("host", ds.host_key), ("order", ds.order))},
                                        ycls_test=ds.y_class[te].values.astype(str), tau=tau)
            # mask stress-test inputs (needs A3-Concat model + oof features)
            if args.dataset == "ton_iot":
                np.savez_compressed(os.path.join(ART, f"{tag}_maskinputs_s{seed}.npz"),
                                    xo_te=xo[te], xs_te=xs[te], y_te=y[te], m_te=m[te])
                import pickle
                pickle.dump({"lgbm_concat": lc, "pca": pca}, open(os.path.join(ART, f"{tag}_concat_s{seed}.pkl"), "wb"))

            append(pd.DataFrame(rows), "detectors.csv")
            append(pd.concat(perclass), "per_class.csv")
            print(f"[detectors] {tag} seed={seed} done")


# ------------------------------------------------------------------ stage: mask stress
def stage_mask(args):
    import pickle
    import torch
    from vigil import models as M
    assert args.dataset == "ton_iot", "mask stress test is defined on TON_IoT"
    emb = SentenceEmbedder(cache_dir=os.path.join(ART, "emb"))
    for ablate in args.ablate_ports:
        ds = load(args, ablate)
        tag = f"{args.dataset}_ports{int(not ablate)}"
        te = ds.split == "test"
        rr_full = ds.rrer[te].reset_index(drop=True)
        rr_core = rr_full.str.split(r" \| ").map(
            lambda parts: " | ".join(p for p in parts if p.startswith("[CORE]") or p.startswith("[PORT]")) or "[EMPTY]")
        xe_full = emb.encode(rr_full, f"{tag}_test_full")
        xe_core = emb.encode(rr_core, f"{tag}_test_core")
        for seed in args.seeds:
            if done("mask_stress.csv", seed=seed, ablate_ports=ablate):
                print(f"[mask] seed={seed} already done, skipping")
                continue
            inp = np.load(os.path.join(ART, f"{tag}_maskinputs_s{seed}.npz"))
            cc = pickle.load(open(os.path.join(ART, f"{tag}_concat_s{seed}.pkl"), "rb"))
            nets = {}
            for name, use_mask in (("A3-Hybrid-GMU", True), ("A3-Hybrid-GMU-nomask", False)):
                net = M.Detector("gmu", d_stat=inp["xo_te"].shape[1], stat_encoder="oof", use_mask=use_mask)
                net.load_state_dict(torch.load(os.path.join(ART, f"{tag}_{name}_s{seed}.pt"), map_location="cpu"))
                nets[name] = net.to(M.DEVICE)
            det = pd.read_csv(os.path.join(RES, "detectors.csv"))
            det = det[(det.dataset == args.dataset) & (det.seed == seed) & (det.ablate_ports == ablate)]
            tau = dict(zip(det.config, det.threshold))
            rows = []
            for p_mask in C.MASK_P_GRID:
                rng = np.random.default_rng(1000 + seed)
                hit = rng.random(len(rr_full)) < p_mask
                xe = np.where(hit[:, None], xe_core, xe_full).astype(np.float32)
                mm = inp["m_te"].copy()
                mm[hit] = 0.0
                y = inp["y_te"]
                xc = np.hstack([inp["xs_te"], pca_transform(cc["pca"], xe), mm]).astype(np.float32)
                pc = cc["lgbm_concat"].predict_proba(xc)[:, 1]
                r = binary_metrics(y, (pc >= tau["A3-Concat"]).astype(int), pc)
                rows.append(dict(model="A3-Concat", p_mask=p_mask, seed=seed, ablate_ports=ablate, gate_mean=np.nan, **r))
                for name, net in nets.items():
                    p, _, z = M.predict_detector(net, dict(xs=inp["xo_te"], xe=xe, m=mm, y=y))
                    r = binary_metrics(y, (p >= tau[name]).astype(int), p)
                    rows.append(dict(model=name, p_mask=p_mask, seed=seed, ablate_ports=ablate,
                                     gate_mean=float(z.mean()), gate_mean_masked=float(z[hit].mean()) if hit.any() else np.nan, **r))
            append(pd.DataFrame(rows), "mask_stress.csv")
            print(f"[mask] {tag} seed={seed} done")


# ------------------------------------------------------------------ stage: policy
def _evidence(npz, s, l4, P):
    from vigil.policy import Evidence
    A, b, sa = l4.transform(npz[f"h_{s}"])
    sv = np.column_stack([P(npz[f"p_{s}"]), sa]).astype(np.float32)
    return Evidence(h=npz[f"h_{s}"], A=A, b=b, s=sv, m=npz[f"m_{s}"], y=npz[f"y_{s}"],
                    host=npz[f"host_{s}"], order=npz[f"order_{s}"])


def stage_policy(args):
    from vigil import policy as PL
    from vigil.layer4 import Layer4
    from vigil.models import set_seed
    tag = f"{args.dataset}_ports{int(not args.ablate_ports[-1])}"
    ppo_cfg = C.PPOConfig(total_steps=args.ppo_steps) if args.ppo_steps else C.PPOConfig()
    ddqn_cfg = C.DDQNConfig(total_steps=args.ddqn_steps) if args.ddqn_steps else C.DDQNConfig()
    ec = C.SocEnvConfig(k_block=args.k_block, q_max=args.q_max)
    print(f"[policy] PPO steps={ppo_cfg.total_steps}  DDQN steps={ddqn_cfg.total_steps}  "
          f"k_block={ec.k_block} q_max={ec.q_max} light={args.policy_light}  (report these in Table 5)")
    for seed in args.seeds:
        if done(args.policy_out, dataset=args.dataset, seed=seed):
            print(f"[policy] {tag} seed={seed} already done, skipping")
            continue
        set_seed(seed)
        npz = dict(np.load(os.path.join(ART, f"{tag}_hybrid_s{seed}.npz"), allow_pickle=True))
        iso = IsotonicRegression(out_of_bounds="clip").fit(npz["p_val"], npz["y_val"])     # val-only calibration
        P = iso.predict
        rows, acts_rows = [], []
        ratios = args.cost_ratios if seed in args.sweep_seeds else [C.RewardConfig().lam_fn / C.RewardConfig().lam_fp]
        variants = args.layer4_variants
        for l4v in variants:
            hb = npz["h_train"][npz["y_train"] == 0]
            l4 = Layer4(l4v, seed).fit(hb, npz["h_val"]).set_threshold(npz["h_val"][npz["y_val"] == 0])
            ev = {s: _evidence(npz, s, l4, P) for s in ("train", "val", "test")}
            for ratio in (ratios if l4v == "if+ae" else [C.RewardConfig().lam_fn / C.RewardConfig().lam_fp]):
                rc = C.RewardConfig(lam_fn=C.RewardConfig().lam_fp * ratio)
                env_te = PL.SocEnv(ev["test"], rc, ec, sequential=True)
                is_main = l4v == "if+ae" and np.isclose(ratio, 5.0) and not args.policy_light
                policies = {}
                if is_main or l4v == "if+ae":
                    p_te = P(npz["p_test"])
                    policies["A4-Thr"] = lambda s, i, p=npz["p_test"], t=float(npz["tau"]): PL.A_ALERT if p[i] >= t else PL.A_ALLOW
                    bayes = PL.bayes_rule(p_te, rc)
                    policies["A4C"] = lambda s, i, a=bayes: a[i]
                env_tr = PL.SocEnv(ev["train"], rc, ec, sequential=True, rng=np.random.default_rng(seed))
                ppo = PL.PPOAgent(env_tr.state_dim, ppo_cfg, seed).train(env_tr)
                policies["A4-PPO"] = lambda s, i, ag=ppo: ag.act(s, greedy=True)
                if is_main:
                    envb = PL.SocEnv(ev["train"], rc, ec, sequential=False, rng=np.random.default_rng(seed))
                    band = PL.PPOAgent(envb.state_dim, ppo_cfg, seed, gamma=0.0).train(envb)
                    env_te_b = PL.SocEnv(ev["test"], rc, ec, sequential=False)
                    ddqn = PL.DDQNAgent(env_tr.state_dim, ddqn_cfg, seed).train(env_tr)
                    policies["A4-DDQN"] = lambda s, i, ag=ddqn: ag.act(s, greedy=True)
                extra = [("A4-Bandit", None), ("A4-Bandit-seq", None)] if is_main else []
                for name, fn in list(policies.items()) + extra:
                    if name == "A4-Bandit":            # trained and evaluated without dynamics
                        idx, acts, cost = PL.evaluate(env_te_b, lambda s, i: band.act(s, greedy=True))
                    elif name == "A4-Bandit-seq":      # same bandit policy, scored in the sequential env
                        k = env_te_b.state_dim         # non-sequential state = prefix of the sequential state
                        idx, acts, cost = PL.evaluate(env_te, lambda s, i: band.act(s[:k], greedy=True))
                    else:
                        idx, acts, cost = PL.evaluate(env_te, fn)
                    comp = dict(PL.evaluate.last_components)
                    y = ev["test"].y[idx]
                    yhat = np.isin(acts, [PL.A_ALERT, PL.A_BLOCK]).astype(int)
                    r = binary_metrics(y, yhat)
                    r.update(dataset=args.dataset, config=name, seed=seed, layer4=l4v, cost_ratio=ratio,
                             op_cost=cost, ablate_ports=args.ablate_ports[-1],
                             cost_static=comp["static"], cost_overflow=comp["overflow"],
                             cost_avoided=comp["avoided"], cost_collateral=comp["collateral"],
                             ppo_steps=ppo_cfg.total_steps, k_block=ec.k_block, q_max=ec.q_max)
                    rows.append(r)
                    for gt in (0, 1):
                        sel = y == gt
                        dist = np.bincount(acts[sel], minlength=4) / max(sel.sum(), 1)
                        acts_rows.append(dict(dataset=args.dataset, config=name, seed=seed, layer4=l4v, cost_ratio=ratio,
                                              ground_truth="malicious" if gt else "benign",
                                              **{a: float(d) for a, d in zip(C.ACTIONS, dist)}))
                    if name == "A4-PPO" and is_main:
                        np.savez_compressed(os.path.join(ART, f"{tag}_{name}_test_preds_s{seed}.npz"), y=y, yhat=yhat)
        append(pd.DataFrame(rows), args.policy_out)
        append(pd.DataFrame(acts_rows), args.policy_out.replace("policy", "action_distribution"))
        print(f"[policy] {tag} seed={seed} done")


# ------------------------------------------------------------------ stage: LOAO (CICIDS2017)
def stage_loao(args):
    from vigil import models as M
    assert args.dataset == "cicids2017"
    emb = SentenceEmbedder(cache_dir=os.path.join(ART, "emb"))
    ablate = args.ablate_ports[-1]
    ds = load(args, ablate)
    tag = f"{args.dataset}_ports{int(not ablate)}"
    _, xs_all, xe_all = prepare(ds, emb, tag)
    for fam in C.CIC_LOAO_FAMILIES:
        held = (ds.y_class == fam).values
        for seed in args.seeds:
            if done("loao.csv", family=fam, seed=seed):
                print(f"[loao] {fam} seed={seed} already done, skipping")
                continue
            rows = []
            M.set_seed(seed)
            tr = (ds.split == "train") & ~held
            va = (ds.split == "val") & ~held
            te = (ds.split == "test") & ((ds.y == 0) | held)        # held-out family + benign test
            pre = TabularPreprocessor().fit(ds.x_stat_df[tr])
            xs = pre.transform(ds.x_stat_df)
            y = ds.y
            lg = M.train_lgbm(xs[tr], y[tr], xs[va], y[va], seed)
            tau = pick_threshold(y[va], lg.predict_proba(xs[va])[:, 1])
            p = lg.predict_proba(xs[te])[:, 1]
            r = binary_metrics(y[te], (p >= tau).astype(int), p)
            rows.append(dict(family=fam, config="A1-LGBM", seed=seed, recall=1 - r["fnr"], auc_pr=r.get("auc_pr")))
            o_tr, o_va, o_te, _ = M.oof_lgbm_features(xs[tr], y[tr], xs[va], xs[te], seed)
            d = lambda X, mk: dict(xs=X, xe=xe_all[mk], m=ds.m_avail[mk], y=y[mk])
            net = M.train_detector(M.Detector("gmu", d_stat=o_tr.shape[1], stat_encoder="oof"), d(o_tr, tr), d(o_va, va), seed)
            pv, _, _ = M.predict_detector(net, d(o_va, va))
            pt, _, _ = M.predict_detector(net, d(o_te, te))
            r = binary_metrics(y[te], (pt >= pick_threshold(y[va], pv)).astype(int), pt)
            rows.append(dict(family=fam, config="A3-Hybrid-GMU", seed=seed, recall=1 - r["fnr"], auc_pr=r.get("auc_pr")))
            append(pd.DataFrame(rows), "loao.csv")
            print(f"[loao] {fam} seed={seed} done")



# ------------------------------------------------------------------ stage: maskdrop (reviewer 4.2)
def _core_only(rr: pd.Series) -> pd.Series:
    return rr.str.split(r" \| ").map(
        lambda parts: " | ".join(p for p in parts if p.startswith("[CORE]") or p.startswith("[PORT]")) or "[EMPTY]")


def stage_maskdrop(args):
    """A3-Concat trained with modality dropout (text removed for a random half of training records),
    evaluated on the same masked test sets as the mask stage. Writes model 'A3-Concat-ModDrop'."""
    from vigil import models as M
    assert args.dataset == "ton_iot"
    emb = SentenceEmbedder(cache_dir=os.path.join(ART, "emb"))
    ablate = args.ablate_ports[-1]
    ds = load(args, ablate)
    tag = f"{args.dataset}_ports{int(not ablate)}"
    sp, xs, xe_full = prepare(ds, emb, tag)
    xe_core = emb.encode(_core_only(ds.rrer), f"{tag}_all_core")
    y, m = ds.y, ds.m_avail
    tr, va, te = sp["train"], sp["val"], sp["test"]
    for seed in args.seeds:
        if done("mask_stress.csv", seed=seed, ablate_ports=ablate, model="A3-Concat-ModDrop"):
            print(f"[maskdrop] seed={seed} already done, skipping"); continue
        M.set_seed(seed)
        rng = np.random.default_rng(seed)
        pca = fit_pca(xe_full[tr], seed=seed)

        def block(mask, drop_p):
            idx = np.where(mask)[0]
            hit = rng.random(len(idx)) < drop_p
            e = np.where(hit[:, None], xe_core[idx], xe_full[idx])
            mm = m[idx].copy(); mm[hit] = 0.0
            return np.hstack([xs[idx], pca_transform(pca, e), mm]).astype(np.float32), y[idx]

        Xtr, ytr = block(tr, 0.5)                    # modality dropout during training
        Xva, yva = block(va, 0.5)
        lg = M.train_lgbm(Xtr, ytr, Xva, yva, seed)
        tau = pick_threshold(yva, lg.predict_proba(Xva)[:, 1])
        rows = []
        for p_mask in C.MASK_P_GRID:
            r_ = np.random.default_rng(1000 + seed)  # same masking draw as the mask stage
            idx = np.where(te)[0]
            hit = r_.random(len(idx)) < p_mask
            e = np.where(hit[:, None], xe_core[idx], xe_full[idx])
            mm = m[idx].copy(); mm[hit] = 0.0
            X = np.hstack([xs[idx], pca_transform(pca, e), mm]).astype(np.float32)
            p = lg.predict_proba(X)[:, 1]
            r = binary_metrics(y[idx], (p >= tau).astype(int), p)
            rows.append(dict(model="A3-Concat-ModDrop", p_mask=p_mask, seed=seed, ablate_ports=ablate,
                             gate_mean=np.nan, **r))
        append(pd.DataFrame(rows), "mask_stress.csv")
        print(f"[maskdrop] seed={seed} done")


# ------------------------------------------------------------------ stage: fixedfpr (reviewer 4.4)
def stage_fixedfpr(args, targets=(0.001, 0.01)):
    """Recall at a fixed false-positive rate: threshold set on VALIDATION benign scores to reach each
    target FPR, then test recall/FPR reported. Removes operating-point effects from the comparison."""
    from vigil import models as M
    emb = SentenceEmbedder(cache_dir=os.path.join(ART, "emb"))
    ablate = args.ablate_ports[-1]
    ds = load(args, ablate)
    tag = f"{args.dataset}_ports{int(not ablate)}"
    sp, xs, xe = prepare(ds, emb, tag)
    y, m = ds.y, ds.m_avail
    tr, va, te = sp["train"], sp["val"], sp["test"]
    dd = lambda mask, X: dict(xs=X[mask], xe=xe[mask], m=m[mask], y=y[mask])
    for seed in args.seeds:
        if done("fixed_fpr.csv", dataset=args.dataset, seed=seed):
            print(f"[fixedfpr] seed={seed} already done, skipping"); continue
        M.set_seed(seed)
        scores = {}
        lg = M.train_lgbm(xs[tr], y[tr], xs[va], y[va], seed)
        scores["A1-LGBM"] = (lg.predict_proba(xs[va])[:, 1], lg.predict_proba(xs[te])[:, 1])
        o_tr, o_va, o_te, _ = M.oof_lgbm_features(xs[tr], y[tr], xs[va], xs[te], seed)
        xo = np.zeros((len(y), o_tr.shape[1]), np.float32); xo[tr], xo[va], xo[te] = o_tr, o_va, o_te
        net = M.train_detector(M.Detector("gmu", d_stat=xo.shape[1], stat_encoder="oof"), dd(tr, xo), dd(va, xo), seed)
        scores["A3-Hybrid-GMU"] = (M.predict_detector(net, dd(va, xo))[0], M.predict_detector(net, dd(te, xo))[0])
        rows = []
        for name, (pv, pt) in scores.items():
            for t in targets:
                thr = np.quantile(pv[y[va] == 0], 1 - t)          # validation-benign quantile
                yhat = (pt > thr).astype(int)
                r = binary_metrics(y[te], yhat)
                rows.append(dict(dataset=args.dataset, config=name, seed=seed, target_fpr=t,
                                 test_recall=1 - r["fnr"], test_fpr=r["fpr"], macro_f1=r["macro_f1"]))
        append(pd.DataFrame(rows), "fixed_fpr.csv")
        print(f"[fixedfpr] {args.dataset} seed={seed} done")


# ------------------------------------------------------------------ stage: cachehit (reviewer 4.6)
def stage_cachehit(args):
    """Measured (not derived) cached-encoder throughput and cache hit rate on the TEST event stream,
    in event order, starting from an EMPTY cache."""
    import time as _t
    from sentence_transformers import SentenceTransformer
    ablate = args.ablate_ports[-1]
    ds = load(args, ablate)
    te = ds.split == "test"
    order = np.argsort(ds.order[te], kind="stable")
    stream = ds.rrer[te].values[order][: args.cache_events]
    model = SentenceTransformer(C.SBERT_MODEL, device="cpu")
    model.encode(["warm up"] * 8)
    cache, hits = {}, 0
    t0 = _t.perf_counter()
    for i in range(0, len(stream), 256):
        batch = stream[i:i + 256]
        miss = [s for s in dict.fromkeys(batch) if s not in cache]
        hits += sum(1 for s in batch if s in cache)
        if miss:
            for s_, e_ in zip(miss, model.encode(miss, batch_size=256)):
                cache[s_] = e_
        _ = [cache[s] for s in batch]
    sec = _t.perf_counter() - t0
    row = dict(dataset=args.dataset, events=len(stream), unique_strings=len(cache),
               hit_rate=hits / max(len(stream), 1), encoder_ms_per_event_with_cache=1e3 * sec / len(stream),
               events_per_s_encoder_with_cache=len(stream) / sec)
    append(pd.DataFrame([row]), "cache_measured.csv")
    print(row)

# ------------------------------------------------------------------ stage: latency
def stage_latency(args):
    from vigil.latency import profile_all
    df = profile_all(args)
    append(df, "latency.csv")
    print(df)


# ------------------------------------------------------------------ stage: stats
def stage_stats(args):
    det = pd.read_csv(os.path.join(RES, "detectors.csv"))
    mets = ["macro_f1", "fpr", "fnr", "auc_roc", "auc_pr", "fp", "fn", "total_errors"]
    mean_sd_table(det, [m for m in mets if m in det]).to_csv(os.path.join(RES, "table_detectors_mean_sd.csv"), index=False)
    pc = pd.read_csv(os.path.join(RES, "per_class.csv"))
    pc.groupby(["dataset", "config", "ablate_ports", "class"])[["recall", "f1"]].mean().reset_index() \
      .to_csv(os.path.join(RES, "table_per_class.csv"), index=False)
    pairs, final = [], det[det.ablate_ports == True]
    for ds in final.dataset.unique():
        pairs.append((ds, "A1-LGBM", "A3-Hybrid-GMU"))
        if ds == "ton_iot":
            pairs.append((ds, "A3-Concat", "A3-Hybrid-GMU"))
    sig = significance_table(final, pairs, "macro_f1")
    pol_path = os.path.join(RES, "policy.csv")
    if os.path.exists(pol_path):
        pol = pd.read_csv(pol_path)
        main = pol[(pol.layer4 == "if+ae") & np.isclose(pol.cost_ratio, 5.0)]
        mean_sd_table(main, ["macro_f1", "fpr", "fnr", "op_cost"], by=("dataset", "config")) \
            .to_csv(os.path.join(RES, "table_policy_mean_sd.csv"), index=False)
        l4 = pol[(pol.config == "A4-PPO") & np.isclose(pol.cost_ratio, 5.0)]
        mean_sd_table(l4, ["macro_f1", "fpr", "op_cost"], by=("dataset", "layer4")) \
            .to_csv(os.path.join(RES, "table_layer4_mean_sd.csv"), index=False)
        # cost comparisons are on raw op_cost (lower is better); report b - a
        pp = [(ds, "A4C", "A4-PPO") for ds in main.dataset.unique()] + \
             [(ds, "A4-DDQN", "A4-PPO") for ds in main.dataset.unique()]
        # scale=0.01 so that the '*100' inside the report leaves raw cost units in mean_diff_pp
        sig_cost = significance_table(main, pp, "op_cost", scale=0.01)
        sig = pd.concat([sig, sig_cost], ignore_index=True)
        from vigil.stats import holm
        sig["p_holm"] = holm(sig["p_ttest"].values)            # ONE family across all planned comparisons
        sig["reject_0.05"] = sig["p_holm"] < 0.05
    sig.to_csv(os.path.join(RES, "table_significance.csv"), index=False)
    print(sig[["dataset", "pair", "metric", "mean_diff_pp", "ci95_low_pp", "ci95_high_pp", "p_holm"]])


# ------------------------------------------------------------------ stage: ablation (round 3)
def stage_ablation(args):
    """Isolates the semantic branch: the hybrid GMU vs. the SAME OOF statistical encoder and head without
    the semantic branch (A3-Hybrid-Stat), and vs. the GMU fed with semantic vectors shuffled across
    records (A3-Hybrid-GMU-shufsem, same distribution, no per-record information). A1-LGBM is rerun in
    the same process so that all pairs share hardware and software. Also saves the hybrid evidence file
    needed by the policy stage if it does not exist yet (e.g. for CICIDS2017)."""
    from vigil import models as M
    emb = SentenceEmbedder(cache_dir=os.path.join(ART, "emb"))
    ablate = args.ablate_ports[-1]
    ds = load(args, ablate)
    tag = f"{args.dataset}_ports{int(not ablate)}"
    sp, xs, xe = prepare(ds, emb, tag)
    y, m = ds.y, ds.m_avail
    tr, va, te = sp["train"], sp["val"], sp["test"]
    for seed in args.seeds:
        if done("ablation.csv", dataset=args.dataset, seed=seed, config="A3-Hybrid-Stat"):
            print(f"[ablation] {tag} seed={seed} already done, skipping")
            continue
        M.set_seed(seed)
        rows, perclass = [], []
        lg = M.train_lgbm(xs[tr], y[tr], xs[va], y[va], seed)
        pv, pt = lg.predict_proba(xs[va])[:, 1], lg.predict_proba(xs[te])[:, 1]
        record(rows, perclass, args, ablate, seed, "A1-LGBM", y[te], pt, pick_threshold(y[va], pv), ds.y_class[te])
        # A1-LGBM-tuned: per-dataset grid search, selected on VALIDATION Macro-F1 only
        best = (-1, None, None)
        for nl in (31, 63, 127):
            for lr in (0.03, 0.1):
                for mcs in (20, 100):
                    prm = dict(C.LGBM_PARAMS, num_leaves=nl, learning_rate=lr, min_child_samples=mcs, n_estimators=1000)
                    g = M.train_lgbm(xs[tr], y[tr], xs[va], y[va], seed, params=prm)
                    gv = g.predict_proba(xs[va])[:, 1]; t = pick_threshold(y[va], gv)
                    f = f1_score(y[va], (gv >= t).astype(int), average="macro")
                    if f > best[0]:
                        best = (f, g, t, prm)
        g, t, prm = best[1], best[2], best[3]
        record(rows, perclass, args, ablate, seed, "A1-LGBM-tuned", y[te], g.predict_proba(xs[te])[:, 1], t, ds.y_class[te],
               extra={"tuned_num_leaves": prm["num_leaves"], "tuned_lr": prm["learning_rate"],
                      "tuned_min_child": prm["min_child_samples"], "val_macro_f1": best[0]})
        o_tr, o_va, o_te, _ = M.oof_lgbm_features(xs[tr], y[tr], xs[va], xs[te], seed)
        xo = np.zeros((len(y), o_tr.shape[1]), np.float32)
        xo[tr], xo[va], xo[te] = o_tr, o_va, o_te
        perm = np.random.default_rng(seed).permutation(len(y))
        xe_shuf = xe[perm]
        dd = lambda mask, XE: dict(xs=xo[mask], xe=XE[mask], m=m[mask], y=y[mask])
        for name, mode, XE in (("A3-Hybrid-GMU", "gmu", xe), ("A3-Hybrid-Stat", "stat", xe),
                               ("A3-Hybrid-GMU-shufsem", "gmu", xe_shuf)):
            net = M.train_detector(M.Detector(mode, d_stat=xo.shape[1], stat_encoder="oof"),
                                   dd(tr, XE), dd(va, XE), seed)
            outs = {s: M.predict_detector(net, dd(sp[s], XE)) for s in ("train", "val", "test")}
            tau = pick_threshold(y[va], outs["val"][0])
            gate = float(np.mean(outs["test"][2])) if outs["test"][2] is not None else np.nan
            record(rows, perclass, args, ablate, seed, name, y[te], outs["test"][0], tau, ds.y_class[te],
                   extra={"gate_mean_test": gate})
            npz_path = os.path.join(ART, f"{tag}_hybrid_s{seed}.npz")
            if name == "A3-Hybrid-GMU" and not os.path.exists(npz_path):
                np.savez_compressed(npz_path,
                                    **{f"{k}_{s}": v for s in outs for k, v in zip(("p", "h", "z"), outs[s]) if v is not None},
                                    **{f"{k}_{s}": a[sp[s]] for s in sp for k, a in
                                       (("y", y), ("m", m), ("host", ds.host_key), ("order", ds.order))},
                                    ycls_test=ds.y_class[te].values.astype(str), tau=tau)
        append(pd.DataFrame(rows), "ablation.csv")
        append(pd.concat(perclass), "ablation_per_class.csv")
        print(f"[ablation] {tag} seed={seed} done")


# ------------------------------------------------------------------ stage: duplicate inflation (round 3)
def stage_dupinflate(args):
    """TON_IoT: LightGBM Macro-F1 with the same split procedure, with and without duplicate removal,
    plus the share of test records that have an identical (content) twin in the training split."""
    from vigil import models as M
    assert args.dataset == "ton_iot"
    ablate = args.ablate_ports[-1]
    for dedup in (True, False):
        args.no_dedup = not dedup
        ds = load(args, ablate)
        tr, va, te = (ds.split == s for s in ("train", "val", "test"))
        pre = TabularPreprocessor().fit(ds.x_stat_df[tr])
        xs = pre.transform(ds.x_stat_df)
        key = pd.util.hash_pandas_object(ds.x_stat_df.astype(str).assign(r=ds.rrer.values), index=False).values
        overlap = float(np.isin(key[te], key[tr]).mean())
        for seed in args.seeds:
            if done("dup_inflation.csv", seed=seed, dedup=dedup):
                continue
            lg = M.train_lgbm(xs[tr], ds.y[tr], xs[va], ds.y[va], seed)
            pv, pt = lg.predict_proba(xs[va])[:, 1], lg.predict_proba(xs[te])[:, 1]
            r = binary_metrics(ds.y[te], (pt >= pick_threshold(ds.y[va], pv)).astype(int), pt)
            r.update(dataset="ton_iot", config="A1-LGBM", seed=seed, dedup=dedup, n_total=int(len(ds.y)),
                     n_test=int(te.sum()), test_train_overlap=overlap)
            append(pd.DataFrame([r]), "dup_inflation.csv")
        print(f"[dupinflate] dedup={dedup}: test records with an identical training twin = {overlap:.1%}")
    args.no_dedup = False


# ------------------------------------------------------------------ stage: text diversity (round 3)
def stage_diversity(args):
    """Size-normalized diversity of the RRER strings in the test stream (event order) and the share of
    test records whose statistical features AND RRER string also occur in training (train-test overlap)."""
    ablate = args.ablate_ports[-1]
    ds = load(args, ablate)
    tr, te = ds.split == "train", ds.split == "test"
    order = np.argsort(ds.order[te.values if hasattr(te, "values") else te], kind="stable")
    stream = ds.rrer[te].reset_index(drop=True).iloc[order].values
    rows = []
    for n in sorted({min(k, len(stream)) for k in (500, 1000, 2000, len(stream))}):
        sub = pd.Series(stream[:n])
        p = sub.value_counts(normalize=True).values
        rows.append(dict(dataset=args.dataset, n_events=n, distinct=int(sub.nunique()),
                         distinct_per_1000=1000 * sub.nunique() / n, entropy_bits=float(-(p * np.log2(p)).sum())))
    key = pd.util.hash_pandas_object(ds.x_stat_df.astype(str).assign(r=ds.rrer.values), index=False).values
    tr_m, te_m = np.asarray(tr), np.asarray(te)
    dup_within = float(pd.Series(key).duplicated().mean())
    for r in rows:
        r.update(test_train_overlap=float(np.isin(key[te_m], key[tr_m]).mean()), duplicate_share_after_id_removal=dup_within)
    append(pd.DataFrame(rows), "text_diversity.csv")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["detectors", "mask", "policy", "loao", "latency", "stats",
                                      "maskdrop", "fixedfpr", "cachehit", "ablation", "dupinflate", "diversity"])
    ap.add_argument("--dataset", choices=["ton_iot", "cicids2017", "ctu13"])
    ap.add_argument("--data", help="TON_IoT csv path | CICIDS2017 csv dir | CTU-13 dir")
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--ablate-ports", type=lambda v: v.lower() == "true", nargs="+", default=C.ABLATE_PORTS_GRID,
                    help="True/False values; policy/loao use the last one")
    ap.add_argument("--split", default="chrono", choices=["chrono", "stratified", "host"],
                    help="TON_IoT: chrono falls back to stratified automatically when the file has no 'ts'")
    ap.add_argument("--ctu-train", nargs="+", default=["9", "10"])
    ap.add_argument("--ctu-val", nargs="*", default=[],
                    help="empty (default): last 15%% of each train scenario; or scenario ids, e.g. 10")
    ap.add_argument("--ctu-test", nargs="+", default=["11"])
    ap.add_argument("--layer4-variants", nargs="+", default=["none", "if", "ae", "if+ae"])
    ap.add_argument("--cost-ratios", type=float, nargs="+", default=C.COST_RATIO_SWEEP)
    ap.add_argument("--sweep-seeds", type=int, nargs="+", default=C.SEEDS)
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="stratified per-class fraction of rows to keep (e.g. 0.2); same subset for all seeds")
    ap.add_argument("--min-per-class", type=int, default=1000,
                    help="with --sample-frac: never keep fewer than this many rows of a class (rare classes kept whole)")
    ap.add_argument("--nn-batch", type=int, default=None, help="neural detector batch size (default 256)")
    ap.add_argument("--nn-lr", type=float, default=None, help="neural detector learning rate (default 1e-4)")
    ap.add_argument("--max-epochs", type=int, default=None, help="neural detector max epochs (default 50)")
    ap.add_argument("--cache-events", type=int, default=20000, help="events in the cachehit stream")
    ap.add_argument("--policy-out", default="policy.csv", help="output file of the policy stage (e.g. policy_v2.csv)")
    ap.add_argument("--ppo-steps", type=int, default=None, help="override PPOConfig.total_steps")
    ap.add_argument("--ddqn-steps", type=int, default=None, help="override DDQNConfig.total_steps")
    ap.add_argument("--results-dir", default=None, help="e.g. a Google Drive folder")
    ap.add_argument("--k-block", type=int, default=C.SocEnvConfig().k_block, help="events suppressed after BLOCK")
    ap.add_argument("--q-max", type=int, default=C.SocEnvConfig().q_max, help="SOC queue capacity")
    ap.add_argument("--policy-light", action="store_true", help="policy stage: skip DDQN and bandit (sensitivity runs)")
    args = ap.parse_args()
    tc = C.TrainConfig()
    C.TRAIN_CFG = C.TrainConfig(batch=args.nn_batch or tc.batch, lr=args.nn_lr or tc.lr,
                                max_epochs=args.max_epochs or tc.max_epochs,
                                weight_decay=tc.weight_decay, patience=tc.patience)
    print(f"[train] batch={C.TRAIN_CFG.batch} lr={C.TRAIN_CFG.lr} max_epochs={C.TRAIN_CFG.max_epochs} "
          "(report these in Table 5)")
    if args.results_dir:
        global RES, ART
        RES, ART = os.path.join(args.results_dir, "results"), os.path.join(args.results_dir, "artifacts")
        os.makedirs(RES, exist_ok=True)
        os.makedirs(ART, exist_ok=True)
    json.dump(vars(args), open(os.path.join(RES, f"args_{args.stage}_{int(time.time())}.json"), "w"), default=str)
    globals()[f"stage_{args.stage}"](args)


if __name__ == "__main__":
    main()
