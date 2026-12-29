"""Zero-dependency 2-State Gaussian Hidden Markov Model (Baum-Welch EM + Viterbi)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class HMMRegimeResult:
    """State 0 = Low-Vol Calm/Bull; State 1 = High-Vol Stress/Crisis."""

    means: Tuple[float, float]
    vols: Tuple[float, float]
    transition_matrix: Tuple[Tuple[float, float], Tuple[float, float]]
    posteriors_crisis: List[float]
    viterbi_states: List[int]
    log_likelihood: float
    crisis_fraction: float


def _norm_pdf(x: float, mu: float, sigma: float) -> float:
    s = max(sigma, 1e-6)
    z = (x - mu) / s
    return max(1e-300, math.exp(-0.5 * z * z) / (s * math.sqrt(2.0 * math.pi)))


def fit_gaussian_hmm_2state(
    returns: Sequence[float],
    max_iter: int = 40,
    tol: float = 1e-6,
) -> HMMRegimeResult:
    """Fit 2-state Gaussian HMM via scaled Forward-Backward Baum-Welch EM and decode via Viterbi."""
    t_len = len(returns)
    if t_len < 20:
        raise ValueError("Need at least 20 return observations to fit 2-state HMM")

    mean_all = sum(returns) / t_len
    std_all = math.sqrt(sum((r - mean_all) ** 2 for r in returns) / t_len) or 0.01

    # Initialize: state 0 = calm (low vol), state 1 = crisis (high vol)
    pi = [0.7, 0.3]
    a = [[0.95, 0.05], [0.10, 0.90]]
    mu = [mean_all + 0.2 * std_all, mean_all - 0.3 * std_all]
    sig = [0.6 * std_all, 1.8 * std_all]

    prev_ll = -1e18
    gamma = [[0.5, 0.5] for _ in range(t_len)]
    ll = 0.0

    for _ in range(max_iter):
        # Forward pass with scaling
        alpha = [[0.0, 0.0] for _ in range(t_len)]
        scales = [0.0] * t_len
        b_em = [[_norm_pdf(r, mu[0], sig[0]), _norm_pdf(r, mu[1], sig[1])] for r in returns]

        for s in (0, 1):
            alpha[0][s] = pi[s] * b_em[0][s]
        scales[0] = max(alpha[0][0] + alpha[0][1], 1e-300)
        alpha[0][0] /= scales[0]
        alpha[0][1] /= scales[0]

        for t in range(1, t_len):
            for j in (0, 1):
                alpha[t][j] = (alpha[t - 1][0] * a[0][j] + alpha[t - 1][1] * a[1][j]) * b_em[t][j]
            scales[t] = max(alpha[t][0] + alpha[t][1], 1e-300)
            alpha[t][0] /= scales[t]
            alpha[t][1] /= scales[t]

        ll = sum(math.log(c) for c in scales)

        # Backward pass
        beta = [[1.0, 1.0] for _ in range(t_len)]
        for t in range(t_len - 2, -1, -1):
            for i in (0, 1):
                beta[t][i] = (a[i][0] * b_em[t + 1][0] * beta[t + 1][0] + a[i][1] * b_em[t + 1][1] * beta[t + 1][1]) / scales[t + 1]

        # E-step: gamma and xi
        xi_sum = [[0.0, 0.0], [0.0, 0.0]]
        for t in range(t_len):
            g0 = alpha[t][0] * beta[t][0]
            g1 = alpha[t][1] * beta[t][1]
            denom = max(g0 + g1, 1e-300)
            gamma[t][0] = g0 / denom
            gamma[t][1] = g1 / denom

        for t in range(t_len - 1):
            denom = 0.0
            tmp = [[0.0, 0.0], [0.0, 0.0]]
            for i in (0, 1):
                for j in (0, 1):
                    v = alpha[t][i] * a[i][j] * b_em[t + 1][j] * beta[t + 1][j]
                    tmp[i][j] = v
                    denom += v
            denom = max(denom, 1e-300)
            for i in (0, 1):
                for j in (0, 1):
                    xi_sum[i][j] += tmp[i][j] / denom

        # M-step
        pi = [max(1e-4, gamma[0][0]), max(1e-4, gamma[0][1])]
        pi_s = pi[0] + pi[1]
        pi = [pi[0] / pi_s, pi[1] / pi_s]

        for i in (0, 1):
            row_s = max(xi_sum[i][0] + xi_sum[i][1], 1e-12)
            a[i][0] = max(1e-4, min(0.9999, xi_sum[i][0] / row_s))
            a[i][1] = 1.0 - a[i][0]

        for s in (0, 1):
            w_sum = max(sum(gamma[t][s] for t in range(t_len)), 1e-9)
            mu[s] = sum(gamma[t][s] * returns[t] for t in range(t_len)) / w_sum
            var_s = sum(gamma[t][s] * (returns[t] - mu[s]) ** 2 for t in range(t_len)) / w_sum
            sig[s] = math.sqrt(max(var_s, 1e-7))

        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    # Label ordering: ensure state 0 is always lower-volatility regime
    if sig[0] > sig[1]:
        mu = [mu[1], mu[0]]
        sig = [sig[1], sig[0]]
        pi = [pi[1], pi[0]]
        a = [[a[1][1], a[1][0]], [a[0][1], a[0][0]]]
        gamma = [[g[1], g[0]] for g in gamma]

    # Viterbi decoding in log-space
    dp = [[0.0, 0.0] for _ in range(t_len)]
    ptr = [[0, 0] for _ in range(t_len)]
    for s in (0, 1):
        dp[0][s] = math.log(max(pi[s], 1e-12)) + math.log(_norm_pdf(returns[0], mu[s], sig[s]))
    for t in range(1, t_len):
        for j in (0, 1):
            c0 = dp[t - 1][0] + math.log(max(a[0][j], 1e-12))
            c1 = dp[t - 1][1] + math.log(max(a[1][j], 1e-12))
            if c0 >= c1:
                dp[t][j] = c0 + math.log(_norm_pdf(returns[t], mu[j], sig[j]))
                ptr[t][j] = 0
            else:
                dp[t][j] = c1 + math.log(_norm_pdf(returns[t], mu[j], sig[j]))
                ptr[t][j] = 1
    states = [0] * t_len
    states[-1] = 0 if dp[-1][0] >= dp[-1][1] else 1
    for t in range(t_len - 2, -1, -1):
        states[t] = ptr[t + 1][states[t + 1]]

    return HMMRegimeResult(
        means=(mu[0], mu[1]),
        vols=(sig[0], sig[1]),
        transition_matrix=((a[0][0], a[0][1]), (a[1][0], a[1][1])),
        posteriors_crisis=[g[1] for g in gamma],
        viterbi_states=states,
        log_likelihood=ll,
        crisis_fraction=sum(states) / t_len,
    )


def demo_regime_returns(seed: int = 42, n_days: int = 360) -> Tuple[List[float], List[int]]:
    """Synthetic equity returns alternating between Calm Bull (vol ~0.8%/d) and Crisis (vol ~2.8%/d)."""
    rng = random.Random(seed)
    state = 0
    rets: List[float] = []
    true_states: List[int] = []
    for _ in range(n_days):
        if state == 0:
            if rng.random() < 0.025:
                state = 1
        else:
            if rng.random() < 0.06:
                state = 0
        r = rng.gauss(0.0007, 0.0075) if state == 0 else rng.gauss(-0.0020, 0.0280)
        rets.append(r)
        true_states.append(state)
    return rets, true_states
