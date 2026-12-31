"""Zero-dependency local LM Studio Macro HMM Regime Allocation & Risk-Off Brief."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass

from .engine import HMMRegimeResult


@dataclass(frozen=True)
class RegimeStrategyMemo:
    """Structured HMM Market Regime Strategy Memo from local LM Studio or offline fallback."""

    source: str
    model: str
    memo: str


def _offline_fallback(res: HMMRegimeResult) -> str:
    calm_vol = res.vols[0] * math.sqrt(252.0) * 100.0
    crisis_vol = res.vols[1] * math.sqrt(252.0) * 100.0
    last_p = res.posteriors_crisis[-1] if res.posteriors_crisis else 0.0
    stance = "RISK-OFF / DEFENSIVE DE-LEVERAGING" if last_p >= 0.50 else "RISK-ON / CALM REGIME ALLOCATION"
    exp_crisis_days = 1.0 / max(1e-4, res.transition_matrix[1][0])
    return (
        f"HMM Market Regime Allocation Brief (Deterministic Offline Fallback) — {stance}\n"
        f"- Latest Regime Signal: Crisis Posterior={last_p:.1%} (Viterbi State={res.viterbi_states[-1]}); "
        f"Crisis Fraction over Sample={res.crisis_fraction:.1%}.\n"
        f"- State Volatilities: Calm Bull Ann Vol={calm_vol:.1f}% vs High-Vol Crisis Ann Vol={crisis_vol:.1f}% "
        f"({crisis_vol / max(0.1, calm_vol):.2f}x vol expansion).\n"
        f"- Persistence: P(Calm->Calm)={res.transition_matrix[0][0]:.3f}, P(Crisis->Crisis)={res.transition_matrix[1][1]:.3f} "
        f"(Expected Crisis Duration≈{exp_crisis_days:.1f} trading days).\n"
        f"- Tactical Rule: Scale equity beta linearly with (1 - P_crisis) and rotate excess risk budget into Treasury duration."
    )


def generate_regime_strategy_memo(
    res: HMMRegimeResult,
    base_url: str = "http://localhost:1234/v1",
    model: str = "local-model",
    timeout: float = 15.0,
) -> RegimeStrategyMemo:
    """Call local LM Studio OpenAI-compatible API for a macro regime allocation memo."""
    url = base_url.rstrip("/") + "/chat/completions"
    calm_vol = res.vols[0] * math.sqrt(252.0) * 100.0
    crisis_vol = res.vols[1] * math.sqrt(252.0) * 100.0
    last_p = res.posteriors_crisis[-1] if res.posteriors_crisis else 0.0
    prompt = (
        "You are a Systematic Macro & Regime-Switching Portfolio Manager. Provide a 4-bullet allocation memo:\n"
        f"Calm Ann Vol={calm_vol:.1f}%, Crisis Ann Vol={crisis_vol:.1f}%, Latest Crisis Posterior={last_p:.1%}\n"
        f"Transition Matrix: P00={res.transition_matrix[0][0]:.3f}, P11={res.transition_matrix[1][1]:.3f}, Crisis Share={res.crisis_fraction:.1%}"
    )
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a senior Systematic Macro Quant Portfolio Manager."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 350,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return RegimeStrategyMemo(source="lm_studio", model=data.get("model", model), memo=content)
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError):
        return RegimeStrategyMemo(source="offline_fallback", model="deterministic-macro-hmm", memo=_offline_fallback(res))
