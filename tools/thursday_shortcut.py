#!/usr/bin/env python3
"""How much of web-attack detection on CICIDS2017 Thursday HTTP requests comes from shortcuts?

Trains the same classifiers on four views of each request, from the full request down to parameter
values only, and reports attack F1 and per-family recall (mean +/- SD over seeds).
  V1 full        method, URI, host, user agent, POST body
  V2 no-client   method, URI, POST body            (host and user agent removed)
  V3 payload     URI query string and POST body    (path removed as well)
  V4 values      parameter values only             (parameter names removed as well)
Models: character 3-5-gram TF-IDF + logistic regression, and (optional) frozen MiniLM + logistic regression.
Input: http_requests_labeled.csv.gz from the Thursday audit notebook. Attempted attacks and non-web attacks
are excluded. Usage: python tools/thursday_shortcut.py <labeled.csv.gz> <out.csv> [--minilm] [--seeds 0 1 2 3 4]
"""
import argparse
import numpy as np
import pandas as pd
from urllib.parse import urlsplit, parse_qsl, unquote_plus
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--minilm", action="store_true"); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
a = ap.parse_args()

r = pd.read_csv(a.inp, low_memory=False).fillna("")
r = r[(r.family == "BENIGN") | (r.family.isin(["WEB-BRUTEFORCE", "WEB-XSS", "WEB-SQLI"]))].reset_index(drop=True)
y = (r.family != "BENIGN").astype(int).values
q = r.uri.map(lambda u: urlsplit(u).query)
vals = lambda s: " ".join(v for _, v in parse_qsl(s, keep_blank_values=True))
views = {
    "V1-full": (r.method + " " + r.uri + " " + r.host + " " + r.user_agent + " " + r.body),
    "V2-no-client": (r.method + " " + r.uri + " " + r.body),
    "V3-payload": (q + " " + r.body),
    "V4-values": (q.map(vals) + " " + r.body.map(vals)),
}
views = {k: v.map(unquote_plus).str.slice(0, 1024) for k, v in views.items()}
emb = None
if a.minilm:
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2")
    def emb(texts):
        u = pd.unique(texts); e = st.encode(list(u), batch_size=512, show_progress_bar=False)
        idx = pd.Series(np.arange(len(u)), index=u); return e[idx[texts].values]
rows = []
for vname, X in views.items():
    E = emb(X.values) if emb else None
    for seed in a.seeds:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=r.family, random_state=seed)
        models = {"char-tfidf+LR": None}
        if emb: models["MiniLM+LR"] = None
        for mname in models:
            if mname == "char-tfidf+LR":
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=200000)
                Xtr, Xte = vec.fit_transform(X.values[tr]), vec.transform(X.values[te])
            else:
                Xtr, Xte = E[tr], E[te]
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed).fit(Xtr, y[tr])
            yh = clf.predict(Xte)
            row = dict(view=vname, model=mname, seed=seed, f1=f1_score(y[te], yh), precision=precision_score(y[te], yh),
                       recall=recall_score(y[te], yh), n_test=len(te), empty_text_share=float((X.values[te].astype(str).str.strip() == "").mean()) if False else float((pd.Series(X.values[te]).str.strip() == "").mean()))
            fam = r.family.values[te]
            for f in ("WEB-BRUTEFORCE", "WEB-XSS", "WEB-SQLI"):
                s = fam == f
                row[f"recall_{f}"] = float(yh[s].mean()) if s.any() else np.nan
            row["fpr_benign"] = float(yh[fam == "BENIGN"].mean())
            rows.append(row)
    print(vname, "done", flush=True)
out = pd.DataFrame(rows); out.to_csv(a.out, index=False)
print(out.groupby(["view", "model"])[["f1", "recall_WEB-BRUTEFORCE", "recall_WEB-XSS", "recall_WEB-SQLI", "fpr_benign"]]
      .agg(["mean", "std"]).round(3).to_string())
