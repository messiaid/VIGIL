"""Central configuration for the VIGIL major-revision experiments.

Every value that appears in the manuscript (reward weights, architecture sizes,
split ratios, seeds) is defined here once, so the paper's reproducibility table
can be generated from this file instead of being typed by hand.
"""
from dataclasses import dataclass, field

SEEDS = list(range(10))                     # spec 4A: seeds 0..9
SPLIT = (0.70, 0.15, 0.15)                  # train / val / test
D_H = 128                                   # shared latent dimension d_h
SBERT_MODEL = "sentence-transformers/all-MiniLM-L12-v2"
SBERT_DIM = 384
PCA_SEM_DIM = 32                            # A3-Concat: PCA_32(x_sem)
ABLATE_PORTS_GRID = [False, True]

# ---------------------------------------------------------------- leakage
# Identifiers that must never reach x_stat or the RRER string (guardrail 2).
LEAKAGE_COLS = {
    "ton_iot": ["ts", "src_ip", "dst_ip", "uid", "id"],
    "cicids2017": ["Flow ID", "Source IP", "Destination IP", "Timestamp",
                   "Src IP", "Dst IP", "id"],
    "ctu13": ["StartTime", "SrcAddr", "DstAddr"],
}
PORT_COLS = {
    "ton_iot": ["src_port", "dst_port"],
    "cicids2017": ["Source Port", "Destination Port", "Src Port", "Dst Port"],
    "ctu13": ["Sport", "Dport"],
}

# ---------------------------------------------------------------- RRER fields
TON_RRER_GROUPS = {
    "core": ["proto", "service", "conn_state"],
    "http": ["http_method", "http_uri", "http_version", "http_user_agent",
             "http_status_code", "http_orig_mime_types", "http_resp_mime_types"],
    "dns": ["dns_query", "dns_qclass", "dns_qtype", "dns_rcode",
            "dns_AA", "dns_RD", "dns_RA", "dns_rejected"],
    "ssl": ["ssl_version", "ssl_cipher", "ssl_resumed", "ssl_established",
            "ssl_subject", "ssl_issuer"],
    "weird": ["weird_name", "weird_addl", "weird_notice"],
}
MASK_GROUPS = ["http", "dns", "ssl", "weird"]          # m_avail in {0,1}^4
# A group counts as PRESENT only if one of its key (string) fields is present.
# TON_IoT fills numeric code fields (dns_qclass, http_status_code, ...) with 0
# for non-matching protocols, so those must not decide presence.
GROUP_KEY_FIELDS = {
    "http": ["http_method", "http_uri", "http_user_agent"],
    "dns": ["dns_query"],
    "ssl": ["ssl_version", "ssl_cipher", "ssl_subject", "ssl_issuer"],
    "weird": ["weird_name"],
}
CTU_RRER_FIELDS = ["Proto", "Dir", "State", "sTos", "dTos"]
TON_CLASSES = ["normal", "scanning", "dos", "ddos", "injection", "xss",
               "password", "backdoor", "ransomware", "mitm"]
CIC_LOAO_FAMILIES = ["PortScan", "Bot", "Infiltration", "Web Attack"]


# ---------------------------------------------------------------- policy
@dataclass
class RewardConfig:
    lam_tp: float = 10.0
    lam_tn: float = 1.0
    lam_log: float = 2.0          # 0 < lam_log < lam_tp  (= 0.2 * lam_tp)
    lam_fn: float = 25.0
    lam_fp: float = 5.0
    lam_noise: float = 0.5
    c_op: dict = field(default_factory=lambda: {
        "ALLOW": 0.0, "LOG": 0.1, "ALERT": 0.5, "BLOCK": 1.5})

    def __post_init__(self):
        assert 0 < self.lam_log < self.lam_tp
        assert self.lam_fn > self.lam_fp > self.lam_noise > 0
        c = self.c_op
        assert c["ALLOW"] <= c["LOG"] < c["ALERT"] < c["BLOCK"]


ACTIONS = ["ALLOW", "LOG", "ALERT", "BLOCK"]
POSITIVE_ACTIONS = {"ALERT", "BLOCK"}       # binary mapping for metrics (Q4)
COST_RATIO_SWEEP = [2, 5, 10, 20]           # lam_fn / lam_fp


@dataclass
class SocEnvConfig:                         # Path A sequential MDP
    episode_len: int = 1024
    window_L: int = 5
    q_max: int = 20
    delta_q: float = 0.03
    k_block: int = 10
    overflow_penalty: float = 2.0
    avoided_damage: float = 1.0             # per suppressed malicious flow
    collateral: float = 1.0                 # per suppressed benign flow


@dataclass
class PPOConfig:
    gamma: float = 0.99                     # Path A only; Path B forces 0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    c_v: float = 0.5
    c_e: float = 0.01
    rollout_T: int = 2048
    k_epochs: int = 10
    minibatch: int = 256
    hidden: tuple = (256, 128)
    total_steps: int = 500_000


@dataclass
class DDQNConfig:
    gamma: float = 0.99
    lr: float = 1e-4
    buffer: int = 200_000
    batch: int = 256
    target_sync: int = 2000
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 200_000
    hidden: tuple = (256, 128)
    total_steps: int = 500_000


@dataclass
class TrainConfig:                          # neural detectors
    lr: float = 1e-4
    weight_decay: float = 1e-5
    batch: int = 256
    max_epochs: int = 50
    patience: int = 5


TRAIN_CFG = TrainConfig()                   # overridden from the command line (--nn-batch etc.)

LGBM_PARAMS = dict(n_estimators=500, num_leaves=63, learning_rate=0.05,
                   max_depth=-1, colsample_bytree=0.8, subsample=0.8,
                   subsample_freq=1, min_child_samples=50, verbose=-1)
IF_PARAMS = dict(n_estimators=200, max_samples=256, contamination="auto")
AE_LAYERS = (128, 64, 32, 64, 128)
LAYER4_ALPHA = (0.5, 0.5)                   # (alpha_IF, alpha_AE)
MASK_P_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
