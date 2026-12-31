"""Unit tests for hmm_regime."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from hmm_regime import (
    demo_regime_returns,
    fit_gaussian_hmm_2state,
    generate_html_report,
    generate_regime_strategy_memo,
)
from hmm_regime.cli import main as cli_main


class TestHMMRegime(unittest.TestCase):
    def test_recovers_calm_vs_crisis_volatilities(self) -> None:
        rets, _ = demo_regime_returns(seed=42, n_days=400)
        res = fit_gaussian_hmm_2state(rets)
        self.assertLess(res.vols[0], res.vols[1])
        self.assertGreater(res.vols[1] / res.vols[0], 2.0)

    def test_viterbi_decoding_matches_true_regimes_accurately(self) -> None:
        rets, true_s = demo_regime_returns(seed=42, n_days=400)
        res = fit_gaussian_hmm_2state(rets)
        acc = sum(1 for a, b in zip(res.viterbi_states, true_s) if a == b) / len(true_s)
        self.assertGreater(acc, 0.80)

    def test_transition_matrix_rows_sum_to_one_and_persistent(self) -> None:
        rets, _ = demo_regime_returns(seed=7, n_days=350)
        res = fit_gaussian_hmm_2state(rets)
        for row in res.transition_matrix:
            self.assertAlmostEqual(sum(row), 1.0, places=6)
        self.assertGreater(res.transition_matrix[0][0], 0.70)

    def test_posteriors_bounded_in_unit_interval(self) -> None:
        rets, _ = demo_regime_returns(seed=11, n_days=200)
        res = fit_gaussian_hmm_2state(rets)
        self.assertEqual(len(res.posteriors_crisis), len(rets))
        self.assertTrue(all(0.0 <= p <= 1.0 for p in res.posteriors_crisis))

    def test_short_series_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            fit_gaussian_hmm_2state([0.01] * 5)

    def test_warm_svg_html_report_generation(self) -> None:
        rets, _ = demo_regime_returns(seed=5, n_days=250)
        res = fit_gaussian_hmm_2state(rets)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hmm.html"
            doc = generate_html_report(res, output_path=out)
            self.assertTrue(out.exists())
            self.assertIn("<svg", doc)
            self.assertIn("HMM Market Regime", doc)

    def test_lm_studio_regime_memo_live_mock(self) -> None:
        rets, _ = demo_regime_returns(seed=42, n_days=220)
        res = fit_gaussian_hmm_2state(rets)
        fake = MagicMock()
        fake.__enter__.return_value = fake
        fake.read.return_value = json.dumps(
            {"model": "qwen2.5-14b", "choices": [{"message": {"content": "De-risk equity beta during high-vol regime."}}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=fake):
            memo = generate_regime_strategy_memo(res)
        self.assertEqual(memo.source, "lm_studio")
        self.assertIn("high-vol regime", memo.memo)

    def test_lm_studio_regime_memo_offline_fallback(self) -> None:
        rets, _ = demo_regime_returns(seed=42, n_days=220)
        res = fit_gaussian_hmm_2state(rets)
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            memo = generate_regime_strategy_memo(res, base_url="http://127.0.0.1:9/v1")
        self.assertEqual(memo.source, "offline_fallback")
        self.assertIn("HMM Market Regime", memo.memo)

    def test_cli_with_lm_studio_flag(self) -> None:
        with patch("urllib.request.urlopen", side_effect=OSError("offline")):
            rc = cli_main(["--days", "180", "--lm-studio"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
