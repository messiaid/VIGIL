"""Decision core: sequential SOC environment (Path A) / contextual bandit (Path B),
PPO, Double DQN, Bayes-optimal cost-sensitive rule, static threshold."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C

A_ALLOW, A_LOG, A_ALERT, A_BLOCK = range(4)
N_ACT = 4


def static_reward(y: int, u: int, rc: C.RewardConfig) -> float:
    """Eq. (13) without the dynamic terms."""
    r = 0.0
    if y == 1:
        r += rc.lam_tp if u in (A_ALERT, A_BLOCK) else (rc.lam_log if u == A_LOG else -rc.lam_fn)
    else:
        r += rc.lam_tn if u == A_ALLOW else (-rc.lam_noise if u == A_LOG else -rc.lam_fp)
    return r - rc.c_op[C.ACTIONS[u]]


def reward_matrix(rc: C.RewardConfig) -> np.ndarray:
    return np.array([[static_reward(y, u, rc) for u in range(N_ACT)] for y in (0, 1)])


@dataclass
class Evidence:
    """Per-event inputs to the decision core, already chronologically ordered."""
    h: np.ndarray        # (n, d_h)  fused representation
    A: np.ndarray        # (n,)
    b: np.ndarray        # (n,)
    s: np.ndarray        # (n, 3)    [p_hat, s_if, s_ae]
    m: np.ndarray        # (n, M)
    y: np.ndarray        # (n,)
    host: np.ndarray     # (n,)      environment-only key
    order: np.ndarray    # (n,)


class SocEnv:
    """Sequential SOC environment. sequential=False gives the Path-B bandit:
    no queue, no host memory, no block suppression, gamma must be 0."""

    def __init__(self, ev: Evidence, rc: C.RewardConfig, ec: C.SocEnvConfig = C.SocEnvConfig(),
                 sequential=True, rng=None):
        self.ev, self.rc, self.ec, self.seq = ev, rc, ec, sequential
        self.rng = rng or np.random.default_rng(0)
        idx = np.argsort(ev.order, kind="stable")
        T = ec.episode_len
        self.episodes = [idx[i:i + T] for i in range(0, len(idx), T)]
        d_h, M, L = ev.h.shape[1], ev.m.shape[1], ec.window_L
        self.state_dim = d_h + 1 + 1 + ev.s.shape[1] + M + (L * d_h if sequential else 0) + (3 if sequential else 0)

    # ---------------------------------------------------------------- episode control
    def reset(self, ep_idx=None):
        if ep_idx is None:
            ep_idx = self.rng.integers(len(self.episodes))
        self.ep = self.episodes[ep_idx]
        self.t = 0
        self.q = 0.0
        self.win = [np.zeros(self.ev.h.shape[1], np.float32)] * self.ec.window_L
        self.log_cnt, self.alert_cnt, self.blocked = {}, {}, {}
        self.auto = []            # (event index, auto action) for suppressed events
        self.comp = getattr(self, "comp", None) or {"static": 0.0, "overflow": 0.0, "avoided": 0.0, "collateral": 0.0}
        self._skip_suppressed()
        return self._state() if self.t < len(self.ep) else None

    def _skip_suppressed(self):
        """Events from a blocked host are dropped automatically (Path A only)."""
        self.r_auto = 0.0
        while self.seq and self.t < len(self.ep):
            i = self.ep[self.t]
            h = self.ev.host[i]
            if self.blocked.get(h, 0) > 0:
                self.blocked[h] -= 1
                if self.ev.y[i] == 1:
                    self.r_auto += self.ec.avoided_damage
                    self.comp["avoided"] += self.ec.avoided_damage
                else:
                    self.r_auto -= self.ec.collateral
                    self.comp["collateral"] -= self.ec.collateral
                self.auto.append((i, A_BLOCK))
                self.t += 1
            else:
                break

    def _state(self):
        i = self.ep[self.t]
        ev = self.ev
        parts = [ev.h[i], [ev.A[i]], [ev.b[i]], ev.s[i], ev.m[i]]
        if self.seq:
            self.win = self.win[1:] + [ev.h[i]]
            h = ev.host[i]
            parts += [np.concatenate(self.win), [self.q],
                      [min(self.log_cnt.get(h, 0), 5) / 5.0], [min(self.alert_cnt.get(h, 0), 5) / 5.0]]
        return np.concatenate([np.asarray(p, np.float32).ravel() for p in parts])

    def step(self, u: int):
        i = self.ep[self.t]
        y = int(self.ev.y[i])
        r = static_reward(y, u, self.rc)
        self.comp["static"] += r
        if self.seq:
            h = self.ev.host[i]
            if u == A_ALERT:
                if self.q >= 1.0:
                    r -= self.ec.overflow_penalty
                    self.comp["overflow"] -= self.ec.overflow_penalty
                self.alert_cnt[h] = self.alert_cnt.get(h, 0) + 1
            if u == A_LOG:
                self.log_cnt[h] = self.log_cnt.get(h, 0) + 1
            if u == A_BLOCK:
                self.blocked[h] = self.ec.k_block
            self.q = float(np.clip(self.q + (u == A_ALERT) / self.ec.q_max - self.ec.delta_q, 0, 1))
        self.t += 1
        self._skip_suppressed()
        r += self.r_auto
        done = self.t >= len(self.ep)
        return (None if done else self._state()), r, done, i


# ---------------------------------------------------------------- non-learned policies
def bayes_rule(p_cal: np.ndarray, rc: C.RewardConfig) -> np.ndarray:
    """Eq. (24): argmax_u p R(1,u) + (1-p) R(0,u) with calibrated p."""
    R = reward_matrix(rc)
    exp = np.outer(1 - p_cal, R[0]) + np.outer(p_cal, R[1])
    return exp.argmax(1)


def threshold_rule(p: np.ndarray, tau: float) -> np.ndarray:
    return np.where(p >= tau, A_ALERT, A_ALLOW)


def run_fixed_actions(env: SocEnv, actions_by_event: np.ndarray):
    """Roll a precomputed per-event action through the env (for Thr / Bayes)."""
    return evaluate(env, lambda s, i: actions_by_event[i])


def evaluate(env: SocEnv, act_fn):
    """Greedy evaluation over all episodes in order. act_fn(state, event_idx) -> action."""
    decided, total_r = [], 0.0
    env.comp = {"static": 0.0, "overflow": 0.0, "avoided": 0.0, "collateral": 0.0}
    for e in range(len(env.episodes)):
        s = env.reset(e)
        cur = env.ep[env.t] if s is not None else None
        while s is not None:
            u = int(act_fn(s, cur))
            s, r, done, i = env.step(u)
            decided.append((i, u))
            total_r += r
            cur = env.ep[env.t] if s is not None else None
        decided += env.auto
    idx = np.array([d[0] for d in decided])
    acts = np.array([d[1] for d in decided])
    evaluate.last_components = {k: -v for k, v in env.comp.items()}   # cost components (sum = op cost)
    return idx, acts, -total_r          # operational cost = negative return


# ---------------------------------------------------------------- PPO
def _mlp(d_in, hidden, d_out):
    import torch.nn as nn
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class PPOAgent:
    def __init__(self, state_dim, cfg: C.PPOConfig, seed=0, gamma=None):
        import torch
        torch.manual_seed(seed)
        self.t, self.cfg = torch, cfg
        self.gamma = cfg.gamma if gamma is None else gamma
        self.actor = _mlp(state_dim, cfg.hidden, N_ACT)
        self.critic = _mlp(state_dim, cfg.hidden, 1)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

    def act(self, s, greedy=False):
        t = self.t
        with t.no_grad():
            logits = self.actor(t.as_tensor(s).unsqueeze(0))
            if greedy:
                return int(logits.argmax())
            dist = t.distributions.Categorical(logits=logits)
            u = dist.sample()
            return int(u), float(dist.log_prob(u)), float(self.critic(t.as_tensor(s).unsqueeze(0)))

    def train(self, env: SocEnv, log_every=50_000):
        t, cfg = self.t, self.cfg
        steps, s = 0, env.reset()
        while steps < cfg.total_steps:
            S, U, LP, R, V, D = [], [], [], [], [], []
            for _ in range(cfg.rollout_T):
                u, lp, v = self.act(s)
                s2, r, done, _ = env.step(u)
                S.append(s); U.append(u); LP.append(lp); R.append(r); V.append(v); D.append(done)
                steps += 1
                s = env.reset() if done else s2
                while s is None:
                    s = env.reset()
            with t.no_grad():
                v_last = float(self.critic(t.as_tensor(s).unsqueeze(0)))
            adv, ret = self._gae(np.array(R), np.array(V), np.array(D), v_last)
            self._update(np.array(S), np.array(U), np.array(LP), adv, ret)
            if steps % log_every < cfg.rollout_T:
                print(f"  ppo steps={steps} mean_r={np.mean(R):.3f}")
        return self

    def _gae(self, R, V, D, v_last):
        g, lam = self.gamma, self.cfg.gae_lambda
        adv = np.zeros_like(R, dtype=np.float32)
        last = 0.0
        for k in reversed(range(len(R))):
            nv = v_last if k == len(R) - 1 else V[k + 1]
            nonterm = 1.0 - float(D[k])
            delta = R[k] + g * nv * nonterm - V[k]
            last = delta + g * lam * nonterm * last
            adv[k] = last
        return adv, adv + V

    def _update(self, S, U, LP, adv, ret):
        t, cfg = self.t, self.cfg
        S, U = t.as_tensor(S, dtype=t.float32), t.as_tensor(U)
        LP, adv, ret = (t.as_tensor(x, dtype=t.float32) for x in (LP, adv, ret))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(S)
        for _ in range(cfg.k_epochs):
            perm = t.randperm(n)
            for i in range(0, n, cfg.minibatch):
                b = perm[i:i + cfg.minibatch]
                dist = t.distributions.Categorical(logits=self.actor(S[b]))
                ratio = t.exp(dist.log_prob(U[b]) - LP[b])
                l_clip = t.min(ratio * adv[b], t.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv[b]).mean()
                l_ent = dist.entropy().mean()
                loss_a = -(l_clip + cfg.c_e * l_ent)                 # Alg. 1, line 13
                self.opt_a.zero_grad(); loss_a.backward(); self.opt_a.step()
                l_v = ((self.critic(S[b]).squeeze(-1) - ret[b]) ** 2).mean()
                loss_c = cfg.c_v * l_v                               # Alg. 1, line 14
                self.opt_c.zero_grad(); loss_c.backward(); self.opt_c.step()


# ---------------------------------------------------------------- Double DQN
class DDQNAgent:
    def __init__(self, state_dim, cfg: C.DDQNConfig, seed=0):
        import torch
        torch.manual_seed(seed)
        self.t, self.cfg = torch, cfg
        self.rng = np.random.default_rng(seed)
        self.q = _mlp(state_dim, cfg.hidden, N_ACT)
        self.q_tgt = _mlp(state_dim, cfg.hidden, N_ACT)
        self.q_tgt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buf_n, self.buf_i = 0, 0
        self.B = {"s": np.zeros((cfg.buffer, state_dim), np.float32),
                  "s2": np.zeros((cfg.buffer, state_dim), np.float32),
                  "u": np.zeros(cfg.buffer, np.int64), "r": np.zeros(cfg.buffer, np.float32),
                  "d": np.zeros(cfg.buffer, np.float32)}

    def act(self, s, eps=0.0, greedy=False):
        if not greedy and self.rng.random() < eps:
            return int(self.rng.integers(N_ACT))
        with self.t.no_grad():
            return int(self.q(self.t.as_tensor(s).unsqueeze(0)).argmax())

    def train(self, env: SocEnv):
        t, cfg = self.t, self.cfg
        s = env.reset()
        # exploration decays over at most half of the training budget (so short runs still exploit)
        decay = max(1, min(cfg.eps_decay_steps, cfg.total_steps // 2))
        sync = max(100, min(cfg.target_sync, cfg.total_steps // 20))
        for step in range(cfg.total_steps):
            eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * step / decay)
            u = self.act(s, eps)
            s2, r, done, _ = env.step(u)
            self._push(s, u, r, s2 if s2 is not None else np.zeros_like(s), done)
            s = env.reset() if done else s2
            while s is None:
                s = env.reset()
            if self.buf_n >= cfg.batch:
                self._learn()
            if step % sync == 0:
                self.q_tgt.load_state_dict(self.q.state_dict())
        return self

    def _push(self, s, u, r, s2, d):
        i = self.buf_i
        self.B["s"][i], self.B["u"][i], self.B["r"][i], self.B["s2"][i], self.B["d"][i] = s, u, r, s2, float(d)
        self.buf_i = (i + 1) % self.cfg.buffer
        self.buf_n = min(self.buf_n + 1, self.cfg.buffer)

    def _learn(self):
        t, cfg = self.t, self.cfg
        idx = self.rng.integers(self.buf_n, size=cfg.batch)
        g = lambda k: t.as_tensor(self.B[k][idx])
        S, U, R, S2, D = g("s"), g("u"), g("r"), g("s2"), g("d")
        with t.no_grad():
            a_star = self.q(S2).argmax(1, keepdim=True)                 # online net selects
            q_next = self.q_tgt(S2).gather(1, a_star).squeeze(1)       # target net evaluates
            target = R + cfg.gamma * (1 - D) * q_next
        q = self.q(S).gather(1, U.unsqueeze(1)).squeeze(1)
        loss = t.nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
