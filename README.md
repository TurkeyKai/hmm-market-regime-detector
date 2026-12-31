# 2-State Gaussian HMM Market Regime Detector (`hmm-market-regime-detector`)

> **Beginner-Friendly Bilingual Guide (English Primary + 中文详解)**  
> A **zero-dependency pure-Python** 2-state Gaussian **Hidden Markov Model (HMM)** implementing scaled Forward-Backward **Baum-Welch EM** and log-space **Viterbi decoding** to detect **Low-Vol Bull** vs **High-Vol Crisis** market regimes with warm SVG posterior timelines.  
> 零依赖纯 Python 实现两状态高斯**隐马尔可夫模型（HMM）**：包含缩放前向-后向 Baum-Welch EM 参数估计与 Viterbi 解码，实时识别低波牛市与高波危机状态。

---

## Step-by-Step Quickstart | 零基础分步运行指南

```bash
git clone https://github.com/TurkeyKai/hmm-market-regime-detector.git
cd hmm-market-regime-detector
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m hmm_regime --lm-studio --report docs/sample_hmm_report.html
open docs/sample_hmm_report.html
```

---

## Step-by-Step Beginner Walkthrough (EN + 中文详解)

1. **Step 1 — Latent Volatility States (理解隐藏市场状态)**  
   Markets silently switch between a **Calm Bull** state ($\sigma \approx 12\%$ p.a.) and a **High-Vol Crisis** state ($\sigma \approx 44\%$ p.a.) governed by a Markov transition matrix $A$.
2. **Step 2 — Scaled Baum-Welch EM Estimation (`fit_gaussian_hmm_2state`) (前向-后向缩放 EM 参数估计)**  
   Scaling each forward step prevents floating-point underflow on long return series while learning $(\mu_k, \sigma_k, A_{ij})$ directly from unlabeled returns.
3. **Step 3 — Viterbi Path & Posterior Crisis Probability (Viterbi 最优状态路径与危机后验概率)**  
   Decode the most likely historical regime sequence and extract daily crisis probabilities $P(S_t = \text{Crisis} \mid r_{1:T})$.
4. **Step 4 — Local LM Studio Macro Regime Brief (`--lm-studio`) (本地 LM Studio 宏观状态配置简报)**  
   Pass `--lm-studio` to query your local LM Studio server (`http://localhost:1234/v1/chat/completions`) for a tactical risk-on/risk-off allocation memo, with automatic offline deterministic fallback.

---

## Author | 作者

**Kai Teng (滕凯)** — Honours B.Sc. Specialist in Actuarial Science, University of Toronto · SOA Affiliate Member · [Portfolio](https://turkeykai.github.io)
