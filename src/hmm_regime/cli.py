"""CLI for 2-State Gaussian HMM Market Regime Detector."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .engine import demo_regime_returns, fit_gaussian_hmm_2state
from .lm_studio import generate_regime_strategy_memo
from .report import generate_html_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="2-State Gaussian HMM Market Regime Detector (Baum-Welch + Viterbi)")
    parser.add_argument("--days", type=int, default=360)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--lm-studio", action="store_true", help="Generate macro regime brief via local LM Studio")
    parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="local-model")
    args = parser.parse_args(argv)

    rets, true_s = demo_regime_returns(n_days=args.days)
    res = fit_gaussian_hmm_2state(rets)
    acc = sum(1 for a, b in zip(res.viterbi_states, true_s) if a == b) / len(true_s)
    print(f"=== 2-State Gaussian HMM Regime Detector ({len(rets)} days) ===")
    print(f"  Calm Vol={res.vols[0]*(252**0.5)*100:.1f}% | Crisis Vol={res.vols[1]*(252**0.5)*100:.1f}% | Viterbi Accuracy={acc*100:.1f}%")
    if args.lm_studio:
        memo = generate_regime_strategy_memo(res, base_url=args.lm_studio_url, model=args.model)
        print(f"\n[{memo.source} | {memo.model}]\n{memo.memo}")
    if args.report is not None:
        generate_html_report(res, output_path=args.report)
        print(f"Saved HTML report to {args.report}")
    return 0
