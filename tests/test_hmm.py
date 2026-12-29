"""Unit tests for hmm_regime."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hmm_regime import demo_regime_returns, fit_gaussian_hmm_2state, generate_html_report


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


if __name__ == "__main__":
    unittest.main()
