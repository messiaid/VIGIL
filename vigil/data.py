"""Dataset loading, leakage removal, leakage-safe splitting, RRER construction.

Every loader returns a `Dataset` whose `x_stat_df` and `rrer` columns have been
audited by `assert_no_leakage` -- the run aborts if an identifier survives.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

MISSING = {"-", "", "nan", "NaN", "none", "None", "(empty)"}


@dataclass
class Dataset:
    name: str
    x_stat_df: pd.DataFrame          # numeric / categorical statistical features
    rrer: pd.Series                  # sanitized RRER strings
    m_avail: np.ndarray              # (n, M) availability mask
    y: np.ndarray                    # binary label
    y_class: pd.Series               # attack family / class name
    split: np.ndarray                # "train" | "val" | "test"
    field_inventory: pd.DataFrame    # included / excluded field table (Q1)
    # Environment-only bookkeeping (never used as features, never in RRER):
    host_key: np.ndarray = None      # hashed source host, for c_host / BLOCK suppression
    order: np.ndarray = None         # event time, for chronological episodes


# ------------------------------------------------------------------ helpers
def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in MISSING


def _chrono_split(order_key: pd.Series, groups: pd.Series, ratios=C.SPLIT) -> np.ndarray:
    """Chronological 70/15/15 split applied *within* each group.

    Grouping by class (or day x class) keeps every class represented in every
    split while preserving temporal order, so flows from one attack burst
    cannot straddle the train/test boundary except at a single cut point.
    """
    out = np.empty(len(order_key), dtype=object)
    for _, idx in groups.groupby(groups).groups.items():
        idx = np.asarray(list(idx))
        pos = np.argsort(order_key.loc[idx].values, kind="stable")
        idx = idx[pos]
        n = len(idx)
        n_tr, n_va = int(ratios[0] * n), int(ratios[1] * n)
        out_idx = order_key.index.get_indexer(idx)
        out[out_idx[:n_tr]] = "train"
        out[out_idx[n_tr:n_tr + n_va]] = "val"
        out[out_idx[n_tr + n_va:]] = "test"
    return out


def _host_disjoint_split(hosts: pd.Series, y: np.ndarray, seed=0, ratios=C.SPLIT):
    rng = np.random.default_rng(seed)
    uniq = hosts.unique()
    rng.shuffle(uniq)
    n = len(uniq)
    tr = set(uniq[: int(ratios[0] * n)])
    va = set(uniq[int(ratios[0] * n): int((ratios[0] + ratios[1]) * n)])
    split = np.where(hosts.isin(tr), "train", np.where(hosts.isin(va), "val", "test"))
    for s in ("train", "val", "test"):
        if len(np.unique(y[split == s])) < 2:
            raise RuntimeError(f"host-disjoint split: '{s}' lacks a class; change seed "
                               "or use the chronological split")
    return split


def assert_no_leakage(ds_name: str, x_stat_df: pd.DataFrame, rrer: pd.Series, ablate_ports: bool):
    banned = list(C.LEAKAGE_COLS[ds_name]) + (C.PORT_COLS[ds_name] if ablate_ports else [])
    bad_cols = [c for c in x_stat_df.columns if c in banned]
    assert not bad_cols, f"[LEAKAGE] identifier columns in x_stat: {bad_cols}"
    ip_re = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
    sample = rrer.sample(min(len(rrer), 20000), random_state=0)
    for col in banned:
        # match RRER *keys* only ("] key=" or "; key="), not substrings inside values like "?id=1"
        assert not sample.str.contains(rf"(?:^|\] |; ){re.escape(col)}=", regex=True).any(), \
            f"[LEAKAGE] field '{col}' found in RRER"
    # IPs may legitimately appear inside URIs/hosts only if they are destinations of
    # HTTP requests; we strip them anyway to make the audit unambiguous.
    assert not sample.str.contains(ip_re).any(), "[LEAKAGE] IPv4 literal found in RRER"


def _host_hash(series: pd.Series) -> np.ndarray:
    return pd.util.hash_pandas_object(series.astype(str), index=False).values


def _strip_ips(s: str) -> str:
    return re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", s)


def _inventory(all_cols, used_stat, used_text, dropped_leak, dropped_ports, label_cols):
    rows = []
    for c in all_cols:
        if c in dropped_leak:
            role = "EXCLUDED (identifier / leakage)"
        elif c in dropped_ports:
            role = "EXCLUDED (port ablation)"
        elif c in label_cols:
            role = "LABEL"
        elif c in used_stat and c in used_text:
            role = "x_stat + RRER"
        elif c in used_stat:
            role = "x_stat"
        elif c in used_text:
            role = "RRER"
        else:
            role = "unused"
        rows.append({"field": c, "role": role})
    return pd.DataFrame(rows)



SAMPLE_SEED = 2026      # fixed: every model and every experiment seed sees the SAME subset


def _subsample(df: pd.DataFrame, classes: pd.Series, frac, min_per_class, name):
    """Stratified per-class random subsample (keeps class proportions; rare classes kept whole).

    For each class with n rows: keep max(min(n, min_per_class), round(frac * n)) rows.
    Applied BEFORE splitting, with a fixed seed, so it does not interact with the 10 experiment seeds.
    """
    if frac is None or frac >= 1.0:
        return df.reset_index(drop=True), classes.reset_index(drop=True)
    rng = np.random.default_rng(SAMPLE_SEED)
    keep = []
    for c, idx in classes.groupby(classes).groups.items():
        idx = np.asarray(list(idx))
        k = max(min(len(idx), min_per_class), int(round(frac * len(idx))))
        keep.append(rng.choice(idx, size=k, replace=False))
    keep = np.sort(np.concatenate(keep))
    print(f"[{name}] stratified subsample frac={frac}, min_per_class={min_per_class}: "
          f"{len(df)} -> {len(keep)} rows")
    return df.loc[keep].reset_index(drop=True), classes.loc[keep].reset_index(drop=True)

# ------------------------------------------------------------------ TON_IoT
def load_ton_iot(path: str, ablate_ports: bool, split_mode="chrono", seed=0,
                 stat_include_categorical=True, sample_frac=None, min_per_class=1000, dedup=True) -> Dataset:
    """Official UNSW TON_IoT `Train_Test_Network.csv` (Zeek-derived)."""
    df = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")     # file starts with a BOM
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()
    all_cols = list(df.columns)

    # Train_Test_Network.csv has NO 'ts' column -> no chronological order exists.
    # Remove exact duplicates (ignoring identifiers and ports) BEFORE splitting, so that
    # identical records cannot appear in both train and test.
    if "ts" not in df.columns:
        if split_mode == "chrono":
            split_mode = "stratified"
        content = [c for c in df.columns if c not in ("ts", "src_ip", "dst_ip", "src_port", "dst_port")]
        n0 = len(df)
        n_literal = int(df.duplicated().sum())          # identical in EVERY column, incl. addresses and ports
        n_content = int(df.duplicated(subset=content).sum())
        print(f"[ton_iot] duplicates: literal (all columns) = {n_literal} ({n_literal/n0:.1%}); "
              f"ignoring addresses/ports = {n_content} ({n_content/n0:.1%}) of {n0}")
        if dedup:
            df = df.drop_duplicates(subset=content).reset_index(drop=True)
            print(f"[ton_iot] no 'ts' column: removed {n0 - len(df)} duplicate records; split = stratified per class")
        else:
            print("[ton_iot] dedup DISABLED (duplicate-inflation experiment only)")
    df, _ = _subsample(df, df["type"].astype(str).str.strip().str.lower(), sample_frac, min_per_class, "ton_iot")
    y = df["label"].astype(int).values
    y_class = df["type"].astype(str).str.strip().str.lower()

    # split BEFORE dropping identifiers (they are needed to order / group)
    rng_order = np.random.default_rng(SAMPLE_SEED).permutation(len(df)).astype(float)
    if split_mode == "chrono":
        split = _chrono_split(df["ts"].astype(float), y_class)
    elif split_mode == "stratified":
        # fixed random order inside each class (same for every experiment seed)
        split = _chrono_split(pd.Series(rng_order), y_class)
    elif split_mode == "host":
        split = _host_disjoint_split(df["src_ip"].astype(str), y, seed)
    else:
        raise ValueError(split_mode)

    # event stream for the SOC environment: time order if available, else a fixed random interleaving
    order = df["ts"].astype(float).values if "ts" in df.columns else rng_order
    host_key = _host_hash(df["src_ip"])
    leak = [c for c in C.LEAKAGE_COLS["ton_iot"] if c in df.columns]
    ports = [c for c in C.PORT_COLS["ton_iot"] if c in df.columns] if ablate_ports else []
    df = df.drop(columns=leak + ports)

    text_cols = [c for g in C.TON_RRER_GROUPS.values() for c in g if c in df.columns]
    num_cols = [c for c in df.columns if c not in text_cols + ["label", "type"]
                and pd.api.types.is_numeric_dtype(df[c])]
    if not ablate_ports:
        num_cols += [c for c in C.PORT_COLS["ton_iot"] if c in df.columns and c not in num_cols]
    x_stat = df[num_cols].apply(pd.to_numeric, errors="coerce")
    if stat_include_categorical:            # fair, strong tabular baseline
        for c in C.TON_RRER_GROUPS["core"]:
            if c in df.columns:
                x_stat[f"cat_{c}"] = df[c].astype("category").cat.codes
    rrer = df.apply(lambda r: build_rrer_ton(r, ablate_ports), axis=1).map(_strip_ips)

    m_avail = np.stack([
        df[[c for c in C.GROUP_KEY_FIELDS[g] if c in df.columns]]
        .apply(lambda col: ~col.map(_is_missing)).any(axis=1).values.astype(np.float32)
        for g in C.MASK_GROUPS], axis=1)

    inv = _inventory(all_cols, set(num_cols) |
                     {c for c in C.TON_RRER_GROUPS["core"] if stat_include_categorical},
                     set(text_cols), set(leak), set(ports), {"label", "type"})
    assert_no_leakage("ton_iot", x_stat, rrer, ablate_ports)
    return Dataset("ton_iot", x_stat, rrer, m_avail, y, y_class, split, inv, host_key, order)


def _group_present(r: pd.Series, g: str) -> bool:
    return any(c in r.index and not _is_missing(r[c]) for c in C.GROUP_KEY_FIELDS[g])


def build_rrer_ton(r: pd.Series, ablate_ports: bool) -> str:
    parts = []
    for g, cols in C.TON_RRER_GROUPS.items():
        if g != "core" and not _group_present(r, g):
            continue                      # absent protocol group: omitted, not zero-filled
        kv = [f"{c}={r[c]}" for c in cols if c in r.index and not _is_missing(r[c])]
        if kv:
            parts.append(f"[{g.upper()}] " + "; ".join(kv))
    if not ablate_ports and "dst_port" in r.index:
        parts.append(f"[PORT] dst_port={r['dst_port']}")
    return " | ".join(parts) if parts else "[EMPTY]"


# ------------------------------------------------------------------ CICIDS2017 (corrected)
_CIC_FAMILY = [("web attack", "Web Attack"), ("portscan", "PortScan"), ("port scan", "PortScan"),
               ("infiltration", "Infiltration"), ("bot", "Bot"), ("ddos", "DDoS"),
               ("dos", "DoS"), ("patator", "Brute Force"), ("heartbleed", "Heartbleed"),
               ("benign", "BENIGN")]


def cic_family(label: str, attempted_as_benign=True) -> str:
    l = str(label).strip().lower()
    if "attempted" in l and attempted_as_benign:
        return "BENIGN"
    if "infiltration" in l:          # 'Infiltration - Portscan' belongs to Infiltration
        return "Infiltration"
    for key, fam in _CIC_FAMILY:
        if key in l:
            return fam
    return "Other"


def load_cicids2017(data_dir: str, ablate_ports: bool, sample_frac=None, min_per_class=1000) -> Dataset:
    """Engelen et al. (2021) corrected CSVs, one per weekday."""
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        d = pd.read_csv(f, low_memory=False)
        d.columns = [c.strip() for c in d.columns]
        d["__day"] = os.path.basename(f).split(".")[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    all_cols = list(df.columns)
    n0 = len(df)
    feat_cols_for_dupes = [c for c in df.columns if c not in C.LEAKAGE_COLS["cicids2017"]]
    df = df.drop_duplicates(subset=feat_cols_for_dupes).reset_index(drop=True)
    print(f"[cicids2017] removed {n0 - len(df)} exact duplicate flows")

    label_col = "Label"
    df, _ = _subsample(df, df[label_col].map(cic_family), sample_frac, min_per_class, "cicids2017")
    fam = df[label_col].map(cic_family)
    y = (fam != "BENIGN").astype(int).values
    ts = pd.to_datetime(df["Timestamp"], errors="coerce", dayfirst=False)
    split = _chrono_split(ts.astype("int64"), df["__day"] + "|" + fam)

    src = "Source IP" if "Source IP" in df.columns else "Src IP"
    host_key, order = _host_hash(df[src]), ts.astype("int64").values
    leak = [c for c in C.LEAKAGE_COLS["cicids2017"] if c in df.columns]
    ports = [c for c in C.PORT_COLS["cicids2017"] if c in df.columns] if ablate_ports else []
    meta = {label_col, "__day", "Attempted Category"}
    num_cols = [c for c in df.columns if c not in set(leak) | set(ports) | meta
                and pd.api.types.is_numeric_dtype(df[c])]
    x_stat = df[num_cols].replace([np.inf, -np.inf], np.nan)
    rrer = df.apply(lambda r: build_rrer_flow_cic(r, ablate_ports), axis=1)
    m_avail = np.zeros((len(df), len(C.MASK_GROUPS)), dtype=np.float32)  # no app-layer text
    inv = _inventory(all_cols, set(num_cols), {"Protocol"}, set(leak), set(ports), meta)
    assert_no_leakage("cicids2017", x_stat, rrer, ablate_ports)
    return Dataset("cicids2017", x_stat, rrer, m_avail, y, fam, split, inv, host_key, order)


_PROTO = {6: "TCP", 17: "UDP", 1: "ICMP"}


def _bin(v, edges, names):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "unknown"
    for e, n in zip(edges, names):
        if v <= e:
            return n
    return names[-1]


def build_rrer_flow_cic(r, ablate_ports):
    """Flow-METADATA text (explicitly not application-layer semantics)."""
    flags = [f for f in ["FIN", "SYN", "RST", "PSH", "ACK", "URG"]
             if float(r.get(f"{f} Flag Count", 0) or 0) > 0]
    s = (f"[FLOWMETA] proto={_PROTO.get(int(r.get('Protocol', -1)), 'OTHER')}; "
         f"flags={','.join(flags) or 'none'}; "
         f"duration={_bin(r.get('Flow Duration'), [1e3, 1e5, 1e7], ['instant', 'short', 'medium', 'long'])}; "
         f"fwd_volume={_bin(r.get('Total Length of Fwd Packets', r.get('Total Length of Fwd Packet')), [0, 1e3, 1e5], ['empty', 'small', 'medium', 'large'])}")
    if not ablate_ports:
        s += f"; dst_port={r.get('Destination Port', r.get('Dst Port', 'na'))}"
    return s


# ------------------------------------------------------------------ CTU-13
def load_ctu13(scenario_files: dict, ablate_ports: bool, train=("9", "10"), val=(),
               test=("11",), sample_frac=None, min_per_class=1000) -> Dataset:
    """Scenario-disjoint CTU-13.

    `scenario_files` maps scenario id -> .binetflow path. Background flows are
    unlabeled in CTU-13 and are removed. Default: train 9 (Neris) + 10 (Rbot), with the
    chronologically last 15% of each (scenario x class) held out for validation, and
    test on the unseen capture 11 (Rbot). If `val` names scenarios, those are used as
    validation instead (e.g. train 9 / val 10 / test 11 = cross-family setting).
    """
    frames = []
    for sid, f in scenario_files.items():
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        d["__scn"] = str(sid)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    all_cols = list(df.columns)
    lab = df["Label"].astype(str)
    keep = lab.str.contains("Botnet", case=False) | lab.str.contains("Normal", case=False)
    df = df[keep].reset_index(drop=True)
    strata = df["__scn"] + "|" + np.where(df["Label"].str.contains("Botnet", case=False), "botnet", "normal")
    df, _ = _subsample(df, strata, sample_frac, min_per_class, "ctu13")    # per scenario x class
    y = df["Label"].str.contains("Botnet", case=False).astype(int).values
    split = np.where(df["__scn"].isin(train), "train",
                     np.where(df["__scn"].isin(val), "val",
                              np.where(df["__scn"].isin(test), "test", "unused"))).astype(object)
    if len(val) == 0:                               # carve validation from the end of each train scenario
        t = pd.to_datetime(df["StartTime"], errors="coerce").astype("int64")
        cls = np.where(df["Label"].str.contains("Botnet", case=False), "b", "n")
        for (scn, c), idx in df.groupby([df["__scn"], cls]).groups.items():
            if scn not in train:
                continue
            idx = np.asarray(list(idx))
            idx = idx[np.argsort(t.loc[idx].values, kind="stable")]
            split[idx[int(0.85 * len(idx)):]] = "val"

    host_key = _host_hash(df["SrcAddr"])
    order = pd.to_datetime(df["StartTime"], errors="coerce").astype("int64").values
    leak = [c for c in C.LEAKAGE_COLS["ctu13"] if c in df.columns]
    ports = [c for c in C.PORT_COLS["ctu13"] if c in df.columns] if ablate_ports else []
    num_cols = ["Dur", "TotPkts", "TotBytes", "SrcBytes"]
    x_stat = df[num_cols].apply(pd.to_numeric, errors="coerce")
    x_stat["bytes_per_pkt"] = x_stat["TotBytes"] / x_stat["TotPkts"].clip(lower=1)
    x_stat["src_byte_ratio"] = x_stat["SrcBytes"] / x_stat["TotBytes"].clip(lower=1)
    if not ablate_ports:
        for p in C.PORT_COLS["ctu13"]:
            x_stat[p] = pd.to_numeric(df[p].astype(str).apply(
                lambda v: int(v, 16) if v.startswith("0x") else v), errors="coerce")

    def rr(r):
        kv = [f"{c}={r[c]}" for c in C.CTU_RRER_FIELDS if not _is_missing(r.get(c))]
        if not ablate_ports:
            kv.append(f"Dport={r.get('Dport')}")
        return "[FLOWMETA] " + "; ".join(kv)

    rrer = df.apply(rr, axis=1)
    m_avail = np.zeros((len(df), len(C.MASK_GROUPS)), dtype=np.float32)
    y_class = pd.Series(np.where(y == 1, "botnet", "normal"))
    inv = _inventory(all_cols, set(num_cols) | (set() if ablate_ports else set(C.PORT_COLS["ctu13"])),
                     set(C.CTU_RRER_FIELDS), set(leak), set(ports), {"Label", "__scn"})
    assert_no_leakage("ctu13", x_stat, rrer, ablate_ports)
    return Dataset("ctu13", x_stat, rrer, m_avail, y, y_class, split, inv, host_key, order)


# ------------------------------------------------------------------ reporting
def split_report(ds: Dataset) -> pd.DataFrame:
    t = pd.crosstab(ds.y_class, ds.split)
    t.loc["TOTAL"] = t.sum()
    return t


def export_rrer_examples(ds: Dataset, out_path: str, n_per_kind=1):
    """Verbatim sanitized RRER strings for Listing 1 (HTTP injection, TLS normal, DNS)."""
    picks = []
    if ds.name == "ton_iot":
        r = ds.rrer
        cand = {
            "HTTP injection": (ds.y_class == "injection") & r.str.contains(r"\[HTTP\]"),
            "TLS normal": (ds.y_class == "normal") & r.str.contains(r"\[SSL\]"),
            "DNS query": r.str.contains(r"\[DNS\]") & ~r.str.contains(r"\[HTTP\]"),
        }
        for k, m in cand.items():
            if m.any():
                picks.append({"kind": k, "class": ds.y_class[m].iloc[0], "rrer": r[m].iloc[0]})
    else:
        for c in ds.y_class.unique()[:3]:
            m = ds.y_class == c
            picks.append({"kind": c, "class": c, "rrer": ds.rrer[m].iloc[0]})
    pd.DataFrame(picks).to_csv(out_path, index=False)
    return picks
