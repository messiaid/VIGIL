# VIGIL — Availability-Aware Semantic-Statistical Fusion and Cost-Sensitive Policy Control for Network Intrusion Detection

Code, preprocessing scripts, configuration and per-seed result logs for the paper

> M. N. Benkaci, T. Habbi, O. BenYahia, A. Messiaid, "VIGIL: Availability-Aware Semantic-Statistical Fusion and
> Cost-Sensitive Policy Control for Network Intrusion Detection," submitted to *IEEE Open Journal of the Computer Society*.

Every number, table and figure in the paper is produced by this code. The exact outputs used in the paper are in
[`results/`](results) and [`figures/paper/`](figures/paper).

## Repository layout

| Path | Content |
|---|---|
| `vigil/data.py` | Dataset loaders, identifier removal + leakage audit, duplicate removal, splits, RRER construction, availability mask |
| `vigil/features.py` | Train-only preprocessing, cached sentence embeddings (`all-MiniLM-L12-v2`) |
| `vigil/models.py` | A1-Neural, A1-LGBM, A2-Semantic, A3-Concat, A3-Neural-GMU, A3-Hybrid-GMU (OOF LightGBM + availability-aware GMU) |
| `vigil/layer4.py` | Isolation Forest + Autoencoder (benign-train fit, validation normalization) |
| `vigil/policy.py` | Sequential SOC environment, PPO, Double DQN, Bayes-optimal cost-sensitive rule, static threshold |
| `vigil/stats.py` | Paired tests, symmetric t-intervals (asserted), Holm-Bonferroni correction |
| `vigil/latency.py` | Per-stage latency / throughput / memory profiling |
| `vigil/config.py` | All hyperparameters and reward values (Tables 5–6 of the paper) |
| `run_experiments.py` | Runs every stage and writes `results/*.csv` |
| `figures/make_figures.py` | Regenerates Figs. 3–8 from `results/*.csv` |
| `notebooks/VIGIL_colab.ipynb` | Google Colab notebook used to run all experiments |
| `results/` | Per-seed logs and summary tables used in the paper |

## Data

The datasets are public and are **not** redistributed here; see [`data/README.md`](data/README.md) for download
links and the expected folder layout:

* **TON_IoT Network** (`Train_Test_Network.csv`), UNSW Canberra — N. Moustafa, *Sustainable Cities and Society*, 2021.
* **Corrected CICIDS2017** (DistriNet re-extraction) — G. Engelen, V. Rimmer, W. Joosen, *IEEE SPW*, 2021.
* **CTU-13**, scenarios 9, 10, 11 (`.binetflow`) — S. García et al., *Computers & Security*, 2014.

## Installation

```bash
git clone https://github.com/messiaid/VIGIL.git
cd VIGIL
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the paper

The paper's results were produced on a Google Colab CPU runtime (Intel Xeon @ 2.20 GHz, no GPU) with the settings
below. The shared settings are:

```bash
COMMON="--nn-batch 1024 --nn-lr 3e-4 --max-epochs 30 --min-per-class 1000"
TON="--dataset ton_iot    --data data/Train_Test_Network.csv  --sample-frac 0.15"
CIC="--dataset cicids2017 --data data/cicids2017_corrected/   --sample-frac 0.03"
CTU="--dataset ctu13      --data data/ctu13/                  --sample-frac 0.10"
POL="--seeds 0 1 2 3 4 --sweep-seeds 0 1 --ppo-steps 30000 --ddqn-steps 30000"
```

Then run the stages in order:

```bash
# 1) detectors (10 seeds; ports kept and removed)
python run_experiments.py detectors $CTU $COMMON --seeds 0 1 2 3 4 5 6 7 8 9
python run_experiments.py detectors $TON $COMMON --seeds 0 1 2 3 4 5 6 7 8 9
python run_experiments.py detectors $CIC $COMMON --seeds 0 1 2 3 4 5 6 7 8 9 --ablate-ports True

# 2) availability-mask stress test (TON_IoT)
python run_experiments.py mask $TON $COMMON --ablate-ports True --seeds 0 1 2 3 4 5 6 7 8 9

# 3) decision layers + Layer-4 ablation + cost sweep (5 seeds)
python run_experiments.py policy --dataset ctu13      $COMMON --ablate-ports True --layer4-variants if+ae $POL
python run_experiments.py policy --dataset cicids2017 $COMMON --ablate-ports True --layer4-variants if+ae $POL
python run_experiments.py policy --dataset ton_iot    $COMMON --ablate-ports True $POL

# 4) leave-one-attack-family-out (CICIDS2017)
python run_experiments.py loao $CIC $COMMON --ablate-ports True --seeds 0 1 2 3 4

# 5) runtime profile
python run_experiments.py latency $TON $COMMON

# 6) summary tables and statistics, 7) figures
python run_experiments.py stats
python figures/make_figures.py --results results --artifacts artifacts --out figures/out
```

All stages resume automatically: seeds that are already in `results/*.csv` are skipped. Do not change sampling or
training settings between runs that write to the same `results/` folder.

## Guardrails implemented in the code

* **Leakage audit** (`vigil/data.py::assert_no_leakage`): a run aborts if `ts`, IP addresses, `Flow ID`, `StartTime`
  (and ports, when ablated) appear in the statistical features or as RRER keys, or if any IPv4 literal is in an RRER string.
* **Duplicate removal before splitting**: TON_IoT removes 117,118 of 211,043 records (55.5%); CICIDS2017 removes 10,541 flows.
* **Train-only fitting**: scalers, imputers, PCA, IF/AE and OOF folds use the training split; thresholds, isotonic
  calibration, Layer-4 normalization bounds and τ_A use the validation split.
* **Statistics**: `paired_significance_report` asserts that each 95% CI is centred on the mean paired difference;
  Holm-Bonferroni is applied across the family of planned comparisons.
* **Action mapping**: positive = {ALERT, BLOCK} (and events dropped by an active block); negative = {ALLOW, LOG}.

## Where each paper item comes from

| Paper item | File in `results/` |
|---|---|
| Table 3 (split counts) | `splits_*.csv` |
| Table 4 (field inventory), Listing 1 | `field_inventory_*.csv`, `rrer_examples_*.csv` |
| Tables 8, 12, 14 (detectors) | `detectors.csv`, `table_detectors_mean_sd.csv` |
| Table 9 (per class) | `per_class.csv`, `table_per_class.csv` |
| Table 10 (ports) | `detectors.csv` (column `ablate_ports`) |
| Table 11 (paired tests) | `final_significance.csv` (one Holm family over all rows) |
| Table 13 (LOAO) | `loao.csv` |
| Tables 15–17 (Layer 4, decision layers, actions) | `policy.csv`, `static_cost.csv`, `action_distribution.csv` |
| Table 18 (runtime) | `latency.csv` |
| Fig. 2 (mask stress) | `mask_stress.csv` |
| Figs. 3–8 | `figures/paper/*.pdf` |

Note: `static_cost.csv` gives the operational cost of A4-Thr, A4C and A4-Bandit without environment dynamics (the
setting in which the γ=0 bandit is trained and evaluated), computed from `action_distribution.csv` and the reward table.

## Citation

```bibtex
@article{benkaci2026vigil,
  author  = {Mohammed Nabil Benkaci and Tarek Habbi and Omar BenYahia and Abdesslam Messiaid},
  title   = {{VIGIL}: Availability-Aware Semantic-Statistical Fusion and Cost-Sensitive Policy Control for Network Intrusion Detection},
  journal = {IEEE Open Journal of the Computer Society},
  note    = {Under review},
  year    = {2026}
}
```

## License

Code: MIT (see `LICENSE`). The datasets are subject to the licenses of their original providers.

## Round-2 analyses (review)
`results/round2/` holds four analyses added during review, run with identical code, seeds, partitions and budgets on an AMD Ryzen 9 5900X + RTX 4090 workstation (`hardware_round2.txt`) using `notebooks/VIGIL_jupyterlab_gpu.ipynb`:

| Stage | Command | Output | Paper |
|---|---|---|---|
| maskdrop | `run_experiments.py maskdrop --dataset ton_iot ...` | `mask_stress.csv` (A3-Concat-ModDrop) | Fig. 2, Sec. V-B |
| fixedfpr | `run_experiments.py fixedfpr --dataset {cicids2017,ton_iot} ...` | `fixed_fpr.csv` | Sec. V-C |
| cachehit | `run_experiments.py cachehit --dataset {ton_iot,cicids2017,ctu13} ...` | `cache_measured.csv` | Table 20 |
| policy | `run_experiments.py policy ... --policy-out policy_v2.csv` | `policy_v2.csv`, `action_distribution_v2.csv` | Table 18 |

## Request-level audit of the CICIDS2017 Thursday capture
`notebooks/VIGIL_thursday_http_audit.ipynb` downloads `Thursday-WorkingHours.pcap` (8,302,500,180 bytes, SHA-256 in `results/thursday_audit/pcap_sha256.txt`), extracts every HTTP request (Zeek `http.log` fields plus the first 512 bytes of POST bodies) without external tools, labels each request with the corrected CICIDS2017 flow that has the same 4-tuple and contains its timestamp, and writes the audit report (`feasibility_report.txt`) used for Tables 7 and 9 of the paper.

## Round-3 controls (review)
Run with `notebooks/VIGIL_round3_experiments.ipynb` (code v8). Outputs in `results/round3/`:
`ablation.csv` (semantic-branch removal, shuffled text, tuned LightGBM; Table 14), `dup_inflation.csv` (TON_IoT with/without duplicate removal), `text_diversity.csv` (normalized diversity, train-test overlap), `thursday_shortcut.csv` (`tools/thursday_shortcut.py`; Table 8), `policy_cic.csv` (decision layers on CICIDS2017 in time order), `policy_sens_*.csv` (Table 19), `policy_v2b.csv` (repeat of `policy_v2.csv` in the same environment; identical).
