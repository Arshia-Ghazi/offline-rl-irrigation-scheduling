"""Stage 4: Offline RL policies, rule-based baselines, and 2-stage safety layer.

1. Logged Threshold Controller (behavior policy baseline, directly evaluated from logs + pi_beta)
2. FAO-56 ET Schedule (rule-based soil-water depletion baseline, also safety-layer fallback)
3. Behavior Cloning (DiscreteBC via d3rlpy)
4. Offline DQN (DiscreteCQL with alpha=0 via d3rlpy)
5. Discrete CQL (DiscreteCQL with alpha in {0.1, 0.5, 1, 2, 5, 10} via d3rlpy)
6. Discrete BCQ (DiscreteBCQ via d3rlpy)
7. Discrete IQL (native PyTorch implementation, twin Q + expectile V + AWR policy)
8. Two-stage Safety Layer wrapper (Stage 1: behavior support filter pi_beta(a|s) > tau;
   Stage 2: 24h root-zone lookahead -> fallback to FAO-56 ET action if theta_rz < MAD)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import d3rlpy
from d3rlpy.dataset import MDPDataset
from d3rlpy.constants import ActionSpace
from d3rlpy.models.encoders import VectorEncoderFactory
from d3rlpy.algos import (
    DiscreteCQLConfig,
    DiscreteBCQConfig,
    DiscreteBCConfig,
)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    d3rlpy.seed(seed)


def get_device_str() -> str:
    # For small 15-dim tabular MLPs, CPU with multi-process fold parallelism avoids
    # Windows CUDA kernel-launch overhead and runs 2-5x faster than single-stream GPU.
    return "cpu"


class PolicyBase:
    """Uniform inference interface for all learned and rule-based policies."""

    name: str = "base"

    def predict(self, states: np.ndarray) -> np.ndarray:
        """Return greedy discrete action IDs of shape (N,)."""
        raise NotImplementedError

    def predict_proba(self, states: np.ndarray, eps: float = 0.05, n_actions: int | None = None) -> np.ndarray:
        na = n_actions if n_actions is not None else self.n_actions
        a = self.predict(states)
        n = len(a)
        if eps <= 0.0:
            probs = np.zeros((n, na), dtype=float)
            probs[np.arange(n), a] = 1.0
            return probs
        probs = np.full((n, na), eps / max(na - 1, 1), dtype=float)
        probs[np.arange(n), a] = 1.0 - eps
        return probs


class D3RLPyPolicyWrapper(PolicyBase):
    """Wraps a trained d3rlpy discrete algorithm with state standardization."""

    def __init__(self, algo, mean: np.ndarray, std: np.ndarray, n_actions: int, name: str, stochastic_bc: bool = False):
        self.algo = algo
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-6)
        self.n_actions = n_actions
        self.name = name
        self.stochastic_bc = stochastic_bc

    def _norm(self, states: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(((states.astype(np.float32) - self.mean) / self.std).astype(np.float32))

    def predict(self, states: np.ndarray) -> np.ndarray:
        x = self._norm(states)
        return np.asarray(self.algo.predict(x), dtype=int).reshape(-1)

    @torch.no_grad()
    def predict_bc_proba(self, states: np.ndarray) -> np.ndarray:
        """Return learned softmax action probabilities from DiscreteBC imitator network."""
        x = torch.from_numpy(self._norm(states))
        imitator = self.algo.impl.modules.imitator
        out = imitator(x)
        if isinstance(out, tuple):
            out = out[0]
        if hasattr(out, "probs"):
            probs = out.probs.cpu().numpy()
        else:
            probs = F.softmax(out, dim=-1).cpu().numpy()
        probs = np.clip(probs, 1e-4, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs

    def predict_proba(self, states: np.ndarray, eps: float = 0.05, n_actions: int | None = None) -> np.ndarray:
        if self.stochastic_bc:
            return self.predict_bc_proba(states)
        return super().predict_proba(states, eps=eps, n_actions=n_actions)

    def predict_values(self, states: np.ndarray) -> np.ndarray:
        """Return Q(s, a) matrix of shape (N, n_actions) if Q-based, else zeros."""
        x = self._norm(states)
        n = len(x)
        q = np.zeros((n, self.n_actions), dtype=np.float32)
        for a in range(self.n_actions):
            act = np.full(n, a, dtype=np.int64)
            q[:, a] = self.algo.predict_value(x, act)
        return q


class FAO56RulePolicy(PolicyBase):
    """Rule-based FAO-56 ET depletion irrigation schedule.

    Triggers irrigation when root-zone (or sensor) moisture drops below MAD (theta_to_mad < 0)
    or when cumulative 24h ETc minus 24h rain exceeds a depletion threshold while moisture
    is near MAD, selecting an action proportional to recent ETc deficit.
    """

    def __init__(self, feature_cols: list[str], n_actions: int, rep_minutes: np.ndarray):
        self.feature_cols = feature_cols
        self.n_actions = n_actions
        self.rep_minutes = np.asarray(rep_minutes, dtype=float)
        self.name = "FAO56_ET"
        self.idx_to_mad = feature_cols.index("theta_s_to_mad")
        self.idx_etc24 = feature_cols.index("etc_past_24h")
        self.idx_rain24 = feature_cols.index("rain_past_24h")
        self.idx_irr24 = feature_cols.index("irr_min_past_24h_norm")
        self.idx_h_sin = feature_cols.index("hour_sin")
        self.idx_h_cos = feature_cols.index("hour_cos")

    def predict(self, states: np.ndarray) -> np.ndarray:
        to_mad = states[:, self.idx_to_mad]
        etc24 = states[:, self.idx_etc24]
        rain24 = states[:, self.idx_rain24]
        irr24_min = states[:, self.idx_irr24] * 60.0
        # Reconstruct hour from sin/cos to respect daytime irrigation window (06:00-18:00)
        angles = np.arctan2(states[:, self.idx_h_sin], states[:, self.idx_h_cos])
        hours = (angles / (2.0 * np.pi) * 24.0) % 24.0
        daytime = (hours >= 6.0) & (hours <= 18.0)

        net_demand = np.maximum(0.0, etc24 - 0.8 * rain24)
        actions = np.zeros(len(states), dtype=int)

        # Trigger if below MAD or high ET demand with low recent irrigation
        need_urgent = (to_mad < 0.0) & daytime & (irr24_min < 90.0)
        need_et = (to_mad < 0.15) & (net_demand > 3.5) & daytime & (irr24_min < 30.0)

        if self.n_actions == 2:
            actions[need_urgent | need_et] = 1
        else:
            # Map urgency/demand to discrete action levels 1 .. n_actions-1
            mid_act = max(1, self.n_actions // 2)
            high_act = self.n_actions - 1
            actions[need_et] = 1
            actions[need_urgent] = mid_act
            actions[need_urgent & (to_mad < -0.25)] = high_act
        return actions


class LoggedBehaviorPolicy(PolicyBase):
    """Stochastic behavior policy pi_beta(a|s) estimated by calibrated LightGBM."""

    def __init__(self, predict_proba_fn, n_actions: int):
        self._fn = predict_proba_fn
        self.n_actions = n_actions
        self.name = "Logged_Threshold"

    def predict(self, states: np.ndarray) -> np.ndarray:
        return np.argmax(self._fn(states), axis=1).astype(int)

    def predict_proba(self, states: np.ndarray, eps: float = 0.0, n_actions: int | None = None) -> np.ndarray:
        return self._fn(states)


# ---------------------------------------------------------------------------
# Native PyTorch Discrete IQL (Kostrikov et al., 2022)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: list[int] = (256, 256)):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            layers.append(nn.ReLU())
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiscreteIQLPolicy(PolicyBase):
    """Discrete Implicit Q-Learning (Kostrikov et al., 2022) implemented in PyTorch.

    - Expectile regression for V(s): L_2^tau(min(Q1_t, Q2_t)(s,a) - V(s))
    - TD backup for twin Q(s,a): (r + gamma * (1 - done) * V(s') - Q(s,a))^2
    - Advantage-Weighted Regression (AWR) for discrete policy pi(a|s):
      maximize E[clip(exp(beta * (Q(s,a) - V(s))), max=100) * log pi(a|s)]
    """

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        mean: np.ndarray,
        std: np.ndarray,
        hidden: list[int] = (256, 256),
        gamma: float = 0.99,
        expectile: float = 0.7,
        beta: float = 3.0,
        lr: float = 3e-4,
        tau_soft: float = 0.005,
        device: str | None = None,
        name: str = "DiscreteIQL",
    ):
        self.name = name
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-6)
        self.gamma = gamma
        self.expectile = expectile
        self.beta = beta
        self.tau_soft = tau_soft
        self.device = torch.device(device or get_device_str())

        self.q1 = MLP(state_dim, n_actions, list(hidden)).to(self.device)
        self.q2 = MLP(state_dim, n_actions, list(hidden)).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)
        self.v = MLP(state_dim, 1, list(hidden)).to(self.device)
        self.actor = MLP(state_dim, n_actions, list(hidden)).to(self.device)

        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)

    def _norm_tensor(self, states: np.ndarray) -> torch.Tensor:
        x = (states.astype(np.float32) - self.mean) / self.std
        return torch.from_numpy(x).to(self.device)

    def fit(
        self,
        s: np.ndarray,
        a: np.ndarray,
        r: np.ndarray,
        sn: np.ndarray,
        dones: np.ndarray,
        n_steps: int = 20000,
        batch_size: int = 256,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        s_t = self._norm_tensor(s)
        sn_t = self._norm_tensor(sn)
        a_t = torch.from_numpy(a.astype(np.int64)).to(self.device)
        r_t = torch.from_numpy(r.astype(np.float32)).to(self.device)
        # Continuing task: sensor gaps are truncations (never absorbing terminals),
        # so always bootstrap V(s') on valid (s, a, r, s') transitions.
        d_t = torch.zeros(len(s), dtype=torch.float32, device=self.device)
        n = len(s)

        self.q1.train(); self.q2.train(); self.v.train(); self.actor.train()
        for _ in range(n_steps):
            idx = rng.integers(0, n, size=batch_size)
            bs = s_t[idx]
            ba = a_t[idx]
            br = r_t[idx]
            bsn = sn_t[idx]
            bd = d_t[idx]

            # 1. V update (expectile loss)
            with torch.no_grad():
                qt1 = self.q1_target(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                qt2 = self.q2_target(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                qt = torch.minimum(qt1, qt2)
            v_pred = self.v(bs).squeeze(1)
            diff = qt - v_pred
            w_exp = torch.where(diff > 0, self.expectile, 1.0 - self.expectile)
            v_loss = torch.mean(w_exp * (diff ** 2))
            self.v_opt.zero_grad()
            v_loss.backward()
            self.v_opt.step()

            # 2. Twin Q update using V(s') (no OOD action evaluation!)
            with torch.no_grad():
                v_next = self.v(bsn).squeeze(1)
                target = br + self.gamma * (1.0 - bd) * v_next
            q1_pred = self.q1(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            q2_pred = self.q2(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
            q_loss = F.mse_loss(q1_pred, target) + F.mse_loss(q2_pred, target)
            self.q_opt.zero_grad()
            q_loss.backward()
            self.q_opt.step()

            # 3. AWR Actor update
            with torch.no_grad():
                adv = qt - self.v(bs).squeeze(1)
                weights = torch.clamp(torch.exp(self.beta * adv), max=100.0)
            logits = self.actor(bs)
            log_probs = F.log_softmax(logits, dim=-1).gather(1, ba.unsqueeze(1)).squeeze(1)
            actor_loss = -torch.mean(weights * log_probs)
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            # 4. Soft target update
            with torch.no_grad():
                for p, pt in zip(self.q1.parameters(), self.q1_target.parameters()):
                    pt.data.mul_(1.0 - self.tau_soft).add_(self.tau_soft * p.data)
                for p, pt in zip(self.q2.parameters(), self.q2_target.parameters()):
                    pt.data.mul_(1.0 - self.tau_soft).add_(self.tau_soft * p.data)

        self.q1.eval(); self.q2.eval(); self.v.eval(); self.actor.eval()

    @torch.no_grad()
    def predict(self, states: np.ndarray) -> np.ndarray:
        x = self._norm_tensor(states)
        logits = self.actor(x)
        return torch.argmax(logits, dim=-1).cpu().numpy().astype(int)

    @torch.no_grad()
    def predict_values(self, states: np.ndarray) -> np.ndarray:
        x = self._norm_tensor(states)
        q = torch.minimum(self.q1(x), self.q2(x))
        return q.cpu().numpy()


# ---------------------------------------------------------------------------
# Two-Stage Safety Layer Wrapper
# ---------------------------------------------------------------------------
class SafetyLayerWrapper(PolicyBase):
    """Wraps any policy with the two-stage safety layer:
    Stage 1: Restrict actions to behavior-supported set {a: pi_beta(a|s) > tau}.
             If raw action is unsupported, pick highest-Q supported action (or highest-pi_beta).
    Stage 2: 24-hour root-zone moisture projection using current moisture, ETc, rain, and
             chosen action; if projected theta_rz drops below MAD, replace with FAO-56 ET action.
    """

    def __init__(
        self,
        base_policy: PolicyBase,
        behavior_proba_fn,
        fao_policy: FAO56RulePolicy,
        feature_cols: list[str],
        tau: float = 0.05,
        n_actions: int = 4,
    ):
        self.base_policy = base_policy
        self.behavior_proba_fn = behavior_proba_fn
        self.fao_policy = fao_policy
        self.feature_cols = feature_cols
        self.tau = tau
        self.n_actions = n_actions
        self.name = f"{base_policy.name}+Safety"

        self.idx_to_mad = feature_cols.index("theta_s_to_mad")
        self.idx_etc24 = feature_cols.index("etc_past_24h")
        self.idx_rain24 = feature_cols.index("rain_past_24h")
        self.idx_future_rain = feature_cols.index("rain_next_24h") if "rain_next_24h" in feature_cols else None

    def predict_with_diagnostics(self, states: np.ndarray, full_states_for_behavior: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        raw_a = self.base_policy.predict(states)
        s_beh = full_states_for_behavior if full_states_for_behavior is not None else states
        p_beh = self.behavior_proba_fn(s_beh)

        # Stage 1: Behavior support filter
        chosen_prob = p_beh[np.arange(len(raw_a)), raw_a]
        stage1_trig = chosen_prob < self.tau
        a_s1 = raw_a.copy()

        if np.any(stage1_trig):
            # Prefer highest Q among supported actions if Q-values are available, else highest pi_beta
            has_q = hasattr(self.base_policy, "predict_values")
            if has_q:
                try:
                    q_vals = self.base_policy.predict_values(states[stage1_trig])
                    supported = p_beh[stage1_trig] >= self.tau
                    q_masked = np.where(supported, q_vals, -1e9)
                    best_sup = np.argmax(q_masked, axis=1)
                    # Fallback to argmax(p_beh) if no action >= tau
                    none_sup = ~np.any(supported, axis=1)
                    best_sup[none_sup] = np.argmax(p_beh[stage1_trig][none_sup], axis=1)
                    a_s1[stage1_trig] = best_sup
                except Exception:
                    a_s1[stage1_trig] = np.argmax(p_beh[stage1_trig], axis=1)
            else:
                a_s1[stage1_trig] = np.argmax(p_beh[stage1_trig], axis=1)

        # Stage 2: 24h moisture projection safety fallback to FAO-56
        # Approximate 24h normalized moisture change when choosing action a_s1 == 0
        to_mad = states[:, self.idx_to_mad]
        etc24 = states[:, self.idx_etc24]
        rain_proj = states[:, self.idx_future_rain] if self.idx_future_rain is not None else np.zeros(len(states))
        # Normalized depletion over 24h approx (ETc - 0.7*Rain) / 60mm effective AW
        proj_to_mad = to_mad - np.maximum(0.0, etc24 - 0.7 * rain_proj) / 60.0
        fao_a = self.fao_policy.predict(states)

        stage2_trig = (a_s1 == 0) & (proj_to_mad < 0.0) & (fao_a > 0)
        a_final = a_s1.copy()
        a_final[stage2_trig] = fao_a[stage2_trig]

        diag = {
            "stage1_trigger_rate": float(np.mean(stage1_trig)),
            "stage2_trigger_rate": float(np.mean(stage2_trig)),
            "any_trigger_rate": float(np.mean(stage1_trig | stage2_trig)),
        }
        return a_final, diag

    def predict(self, states: np.ndarray, full_states_for_behavior: np.ndarray | None = None) -> np.ndarray:
        a_final, _ = self.predict_with_diagnostics(states, full_states_for_behavior)
        return a_final

    def predict_proba(
        self,
        states: np.ndarray,
        eps: float = 0.05,
        n_actions: int | None = None,
        full_states_for_behavior: np.ndarray | None = None,
    ) -> np.ndarray:
        na = n_actions if n_actions is not None else self.n_actions
        a = self.predict(states, full_states_for_behavior)
        n = len(a)
        if eps <= 0.0:
            probs = np.zeros((n, na), dtype=float)
            probs[np.arange(n), a] = 1.0
            return probs
        probs = np.full((n, na), eps / max(na - 1, 1), dtype=float)
        probs[np.arange(n), a] = 1.0 - eps
        return probs


# ---------------------------------------------------------------------------
# Training helpers for d3rlpy algorithms
# ---------------------------------------------------------------------------
def build_d3rlpy_dataset(
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    sn: np.ndarray,
    timeouts: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    n_actions: int,
) -> MDPDataset:
    """Append final next-state sn[i] after each truncated segment (timeouts[i]==1)
    so d3rlpy preserves all valid (s_t, a_t, r_t, sn_t) transitions."""
    s_norm = ((s.astype(np.float32) - mean) / np.maximum(std, 1e-6)).astype(np.float32)
    sn_norm = ((sn.astype(np.float32) - mean) / np.maximum(std, 1e-6)).astype(np.float32)
    to_arr = timeouts.astype(int)

    obs_list, act_list, rew_list, term_list, to_list = [], [], [], [], []
    n = len(s_norm)
    start = 0
    for i in range(n):
        if to_arr[i] == 1 or i == n - 1:
            # Segment covers indices start..i (length L); emit L+1 entries with dummy final obs sn[i]
            obs_list.append(s_norm[start : i + 1])
            obs_list.append(sn_norm[i : i + 1])
            act_list.append(a[start : i + 1].astype(np.int64))
            act_list.append(np.array([0], dtype=np.int64))
            rew_list.append(r[start : i + 1].astype(np.float32))
            rew_list.append(np.array([0.0], dtype=np.float32))
            seg_len = i - start + 1
            term_list.append(np.zeros(seg_len + 1, dtype=np.float32))
            to_seg = np.zeros(seg_len + 1, dtype=np.float32)
            to_seg[-1] = 1.0
            to_list.append(to_seg)
            start = i + 1

    ds = MDPDataset(
        observations=np.ascontiguousarray(np.concatenate(obs_list, axis=0)),
        actions=np.ascontiguousarray(np.concatenate(act_list, axis=0)),
        rewards=np.ascontiguousarray(np.concatenate(rew_list, axis=0)),
        terminals=np.ascontiguousarray(np.concatenate(term_list, axis=0)),
        timeouts=np.ascontiguousarray(np.concatenate(to_list, axis=0)),
        action_space=ActionSpace.DISCRETE,
        action_size=n_actions,
    )
    assert ds.transition_count == n, f"Expected {n} transitions in MDPDataset, got {ds.transition_count}"
    return ds


def train_d3rlpy_policy(
    algo_type: str,
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    sn: np.ndarray,
    dones: np.ndarray,
    n_actions: int,
    seed: int = 42,
    n_steps: int = 6000,
    batch_size: int = 256,
    gamma: float = 0.99,
    lr: float = 3e-4,
    hidden_units: list[int] = (256, 256),
    alpha: float = 1.0,
    bcq_flexibility: float = 0.3,
    target_update_interval: int = 150,
) -> D3RLPyPolicyWrapper:
    set_all_seeds(seed)
    mean = s.mean(axis=0).astype(np.float32)
    std = np.maximum(s.std(axis=0).astype(np.float32), 1e-6)
    dataset = build_d3rlpy_dataset(s, a, r, sn, dones, mean, std, n_actions)
    enc = VectorEncoderFactory(hidden_units=list(hidden_units))
    device = get_device_str()

    stochastic_bc = False
    if algo_type in ("CQL", "DQN"):
        cql_alpha = 0.0 if algo_type == "DQN" else float(alpha)
        cfg = DiscreteCQLConfig(
            batch_size=batch_size,
            gamma=gamma,
            learning_rate=lr,
            encoder_factory=enc,
            n_critics=2,
            target_update_interval=target_update_interval,
            alpha=cql_alpha,
        )
        algo = cfg.create(device=device)
        name = "Offline_DQN" if algo_type == "DQN" else f"CQL_a{cql_alpha:g}"
    elif algo_type == "BCQ":
        cfg = DiscreteBCQConfig(
            batch_size=batch_size,
            gamma=gamma,
            learning_rate=lr,
            encoder_factory=enc,
            n_critics=2,
            target_update_interval=target_update_interval,
            action_flexibility=bcq_flexibility,
        )
        algo = cfg.create(device=device)
        name = "Discrete_BCQ"
    elif algo_type == "BC":
        cfg = DiscreteBCConfig(
            batch_size=batch_size,
            gamma=gamma,
            learning_rate=lr,
            encoder_factory=enc,
            beta=1e-4,  # Pure MLE cross-entropy without d3rlpy's 0.5 logit-shrinking penalty
        )
        algo = cfg.create(device=device)
        name = "Behavior_Cloning"
        stochastic_bc = True
    else:
        raise ValueError(f"Unknown d3rlpy algo_type: {algo_type}")

    algo.fit(
        dataset,
        n_steps=n_steps,
        n_steps_per_epoch=n_steps,
        show_progress=False,
        logger_adapter=d3rlpy.logging.NoopAdapterFactory(),
    )
    return D3RLPyPolicyWrapper(algo=algo, mean=mean, std=std, n_actions=n_actions, name=name, stochastic_bc=stochastic_bc)


def train_discrete_iql(
    s: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    sn: np.ndarray,
    dones: np.ndarray,
    n_actions: int,
    seed: int = 42,
    n_steps: int = 20000,
    batch_size: int = 256,
    gamma: float = 0.99,
    lr: float = 3e-4,
    hidden_units: list[int] = (256, 256),
    expectile: float = 0.7,
    beta: float = 3.0,
) -> DiscreteIQLPolicy:
    set_all_seeds(seed)
    mean = s.mean(axis=0).astype(np.float32)
    std = np.maximum(s.std(axis=0).astype(np.float32), 1e-6)
    policy = DiscreteIQLPolicy(
        state_dim=s.shape[1],
        n_actions=n_actions,
        mean=mean,
        std=std,
        hidden=list(hidden_units),
        gamma=gamma,
        expectile=expectile,
        beta=beta,
        lr=lr,
        name="Discrete_IQL",
    )
    policy.fit(s, a, r, sn, dones, n_steps=n_steps, batch_size=batch_size, seed=seed)
    return policy
