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
PYTHONPATH=src python3 -m hmm_regime --report docs/sample_hmm_report.html
open docs/sample_hmm_report.html
```

---

## Author | 作者

**Kai Teng (滕凯)** — Honours B.Sc. Specialist in Actuarial Science, University of Toronto · SOA Affiliate Member · [Portfolio](https://turkeykai.github.io)
