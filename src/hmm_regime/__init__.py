"""2-State Gaussian Hidden Markov Model (Baum-Welch EM + Viterbi) Market Regime Detector."""

from .engine import (
    HMMRegimeResult,
    demo_regime_returns,
    fit_gaussian_hmm_2state,
)
from .lm_studio import RegimeStrategyMemo, generate_regime_strategy_memo
from .report import generate_html_report

__all__ = [
    "HMMRegimeResult",
    "fit_gaussian_hmm_2state",
    "demo_regime_returns",
    "RegimeStrategyMemo",
    "generate_regime_strategy_memo",
    "generate_html_report",
]
