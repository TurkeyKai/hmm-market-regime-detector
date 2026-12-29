"""Warm editorial HTML + SVG report for 2-State Gaussian HMM Regime Detector."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .engine import HMMRegimeResult


def _regime_svg(res: HMMRegimeResult) -> str:
    w, h = 760, 220
    pad_l, pad_r, pad_t, pad_b = 52, 20, 22, 36
    n = len(res.posteriors_crisis)

    def sx(i: int) -> float:
        return pad_l + (i / max(1, n - 1)) * (w - pad_l - pad_r)

    def sy(p: float) -> float:
        return pad_t + (1.0 - p) * (h - pad_t - pad_b)

    pts = " ".join(f"{sx(i):.1f},{sy(p):.1f}" for i, p in enumerate(res.posteriors_crisis))
    area = f"{sx(0):.1f},{sy(0.0):.1f} {pts} {sx(n - 1):.1f},{sy(0.0):.1f}"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="12" fill="#fffcf8" stroke="#efd8c2"/>'
        f'<polygon points="{area}" fill="#fed7aa" fill-opacity="0.65"/>'
        f'<polyline points="{pts}" fill="none" stroke="#c2410c" stroke-width="2.2"/>'
        f'<text x="{w / 2:.1f}" y="{h - 10}" text-anchor="middle" font-size="12" fill="#6b5545">Smoothed Posterior Probability of High-Vol Crisis Regime P(S_t = Crisis | Data)</text>'
        f'</svg>'
    )


def generate_html_report(res: HMMRegimeResult, output_path: Optional[Path] = None) -> str:
    a00, a01 = res.transition_matrix[0]
    a10, a11 = res.transition_matrix[1]
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>HMM Market Regime Detection Report</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:linear-gradient(135deg,#fdfaf5,#fff4e6,#fae8d0);color:#3d2b1f;margin:0;padding:32px;}}
.wrap{{max-width:960px;margin:0 auto;background:#fffcf8;border:1px solid #efd8c2;border-radius:18px;padding:32px;}}
h1{{color:#7c2d12;margin-top:0;}} h2{{color:#9a3412;border-bottom:1px solid #efd8c2;padding-bottom:6px;}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0;}}
.kpi{{background:#fff7ed;border:1px solid #fed7aa;border-radius:12px;padding:14px;}}
.kpi .lbl{{font-size:12px;color:#7c2d12;text-transform:uppercase;}} .kpi .val{{font-size:21px;font-weight:700;color:#c2410c;margin-top:4px;}}
table{{width:100%;border-collapse:collapse;margin-top:12px;}} th,td{{padding:9px 12px;border-bottom:1px solid #f3e2cf;text-align:left;}} th{{background:#fff4e6;color:#7c2d12;}}
</style></head><body><div class="wrap">
<h1>2-State Gaussian HMM Market Regime Detector</h1>
<div class="kpis">
  <div class="kpi"><div class="lbl">Calm Ann. Vol</div><div class="val">{res.vols[0]*(252**0.5)*100:.1f}%</div></div>
  <div class="kpi"><div class="lbl">Crisis Ann. Vol</div><div class="val">{res.vols[1]*(252**0.5)*100:.1f}%</div></div>
  <div class="kpi"><div class="lbl">Crisis Days %</div><div class="val">{res.crisis_fraction*100:.1f}%</div></div>
  <div class="kpi"><div class="lbl">Log-Likelihood</div><div class="val">{res.log_likelihood:.1f}</div></div>
</div>
<h2>Crisis Regime Posterior Probability Timeline</h2>
{_regime_svg(res)}
<h2>Estimated Transition Matrix</h2>
<table><thead><tr><th>From \\ To</th><th>State 0 (Calm Bull)</th><th>State 1 (High-Vol Crisis)</th></tr></thead>
<tbody>
<tr><td><strong>State 0 (Calm Bull)</strong></td><td>{a00*100:.1f}%</td><td>{a01*100:.1f}%</td></tr>
<tr><td><strong>State 1 (High-Vol Crisis)</strong></td><td>{a10*100:.1f}%</td><td>{a11*100:.1f}%</td></tr>
</tbody></table>
</div></body></html>"""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
    return html
