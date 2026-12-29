"""2-State Gaussian Hidden Markov Model (Baum-Welch EM + Viterbi) Market Regime Detector."""

from .engine import (
    HMMRegimeResult,
    demo_regime_returns,
    fit_gaussian_hmm_2state,
)
from .report import generate_html_report

__all__ = [
    "HMMRegimeResult",
    "fit_gaussian_hmm_2state",
    "demo_regime_returns",
    "generate_html_report",
]
