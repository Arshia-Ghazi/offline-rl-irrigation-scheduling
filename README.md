# Conservative Offline Reinforcement Learning with a Physics-Informed Safety Layer for Precision Irrigation Scheduling

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![d3rlpy](https://img.shields.io/badge/Offline%20RL-d3rlpy-1F2A5A)](https://github.com/takuseno/d3rlpy)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Interactive%20Simulation-1E8C7E)](https://arshia-ghazi.github.io/offline-rl-irrigation-scheduling/)
[![Paper PDF](https://img.shields.io/badge/Paper-English%20PDF-C8553D)](paper/main.pdf)

**Authors:** Seyed Ali Mirsaeed Ghazi, Peyman Babaei  
*Department of Computer Engineering, Science and Research Branch, Islamic Azad University, Tehran, Iran*

---

## Overview

Automated farm irrigation controllers predominantly rely on reactive single-depth moisture thresholds that ignore evaporative demand ($ET_c$), subsurface drainage, and delayed crop water stress. While reinforcement learning (RL) fits sequential irrigation control, **online field exploration risks crop loss** and **simulator-based training suffers from sim-to-real mismatch**.

This repository provides a complete, audited, end-to-end **Offline RL** pipeline that learns and evaluates safe irrigation policies **strictly from real logged farm sensor and actuator telemetry**—without online field exploration and without training inside a crop simulator:

- **Primary Dataset:** [Adamo et al. (2026), Mendeley Data V2](https://doi.org/10.17632/c837v6p8ph.2) — `11,165` valid hourly transitions across **5 sectors & 4 crops** (Open-field Tomato 1 & 2, Potted Tomato, Zucchini, Blueberry) in Apulia, Italy.
- **External Validation Dataset:** [Manzano et al. (2023), Mendeley Data V3](https://doi.org/10.17632/cjb4vy4mzj.3) — `1,475` flowmeter-verified transitions from a strawberry farm in Itaguá, Paraguay.
- **Weather & $ET_0/ET_c$:** Clean hourly ERA5 reanalysis with FAO-56 Penman–Monteith ($r = 0.9990$, $\text{MAE} = 0.0080\text{ mm/h}$ vs. Open-Meteo reference).

---

## Interactive Live Simulation Demo

Explore the trained controllers (`Logged Farm`, `Offline DQN`, `Discrete CQL`, and **`CQL + Two-Stage Safety`**) running side-by-side in a 14-day (336-hour) closed-loop 3-layer soil-water simulation on unseen held-out sectors—including exact **Stage-1 OOD blocks** and **Stage-2 FAO-56 rescues**:

👉 **[Launch Interactive Simulation Dashboard](https://arshia-ghazi.github.io/offline-rl-irrigation-scheduling/)** *(or open [`demo/irrigation_live_demo.html`](demo/irrigation_live_demo.html) locally in any browser)*

---

## Key Scientific Findings

### 1. Main Benchmark — 5 Leave-One-Sector-Out (LOSO) Folds × 5 Seeds (Adamo)

| Method | FQE Return | Paired Gain vs. Logged (462-Block 95% CI) | Sectors Won | Total Water Saving (95% CI) | `<MAD` Stress (`Δ` vs. Logged) | OOD Rate | ESS* | Shield (S1 / S2) |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| Logged Threshold | `-1.025` | `0.000` | — | `0.0%` | `23.7%` (`0.00 pp`) | `0.0%` | `24.0` | `0.0 / 0.0%` |
| FAO-56 ET Rule | `-0.825` | `+0.200 [+0.10, +0.32]` | `4/5` | `+67.0% [+62.5, +71.1]` | `21.4%` (`-2.26 pp`) | `8.4%` | `4.9` | `0.0 / 0.0%` |
| Behavior Cloning (stoch.) | `-1.342` | `-0.317 [-0.40, -0.21]` | `0/5` | `+51.4% [+44.5, +57.1]` | `25.3%` (`+1.56 pp`) | `4.0%` | `13.4` | `0.0 / 0.0%` |
| Offline DQN (`α=0`) | `-1.128` | `-0.104 [-0.28, -0.01]` | `1/5` | `-353.7% [-418.7, -300.4]` | `18.9%` (`-4.78 pp`) | `44.9%` | `0.9` | `0.0 / 0.0%` |
| DQN + Safety | `-0.882` | `+0.142 [-0.01, +0.23]` | `3/5` | `-142.7% [-188.8, -105.2]` | `21.6%` (`-2.13 pp`) | `14.0%` | `4.4` | `44.0 / 7.9%` |
| Discrete BCQ | `-0.987` | `+0.037 [-0.12, +0.17]` | `2/5` | `-334.4% [-397.1, -283.4]` | `21.0%` (`-2.68 pp`) | `45.4%` | `0.9` | `0.0 / 0.0%` |
| Discrete IQL | `-1.577` | `-0.552 [-0.62, -0.38]` | `0/5` | `+33.7% [+23.0, +43.6]` | `27.5%` (`+3.81 pp`) | `5.3%` | `8.8` | `0.0 / 0.0%` |
| Discrete CQL (raw, `α*`) | `-1.285` | `-0.260 [-0.36, -0.14]` | `1/5` | `+29.6% [+19.4, +38.7]` | `27.3%` (`+3.56 pp`) | `4.0%` | `9.6` | `0.0 / 0.0%` |
| **`CQL + Safety`** | **`-0.770`** | **`+0.255 [+0.12, +0.34]`** | **`4/5`** | **`+23.4% [+11.4, +33.7]`** | **`22.0%` (`-1.68 pp`)** | **`10.1%`** | **`4.4`** | **`2.3 / 10.4%`** |

*\*ESS averaged strictly across sectors with contiguous 24h windows (excluding 0-window Sector 3).*

- **Symmetry of Offline RL Failure Modes:** Unconstrained Q-learning (`Offline DQN`, `BCQ`) fails via **optimism** (`45%` OOD actions, `>330%` flooding), while unshielded conservative RL (`CQL`, `IQL`) eliminates OOD flooding (`4%–5%`) but fails via **pessimism** on unseen crops (`+3.56 to +3.81 pp` stress).
- **`CQL + Two-Stage Safety` Ranks #1 Overall:** Highest FQE return (`-0.770`, beating standalone FAO-56 `-0.825` and winning `4/5` unseen crops), **`+23.4%`** total water savings, **`-1.68 pp`** stress reduction (well inside the pre-registered `+2.0 pp` non-inferiority margin), **`19×` fewer Stage-1 OOD triggers** than `DQN + Safety` (`2.3%` vs. `44.0%`), and **#1 in supplementary closed-loop simulation** (`-3.007` vs. Logged `-5.150`, cutting simulated water `48%` and deep drainage `75%`).

![Experiment 1 Main Comparison](results/figures/fig3_main_comparison.png)

### 2. Conservatism Sweep, Pareto Frontier & Cross-Crop Transfer

- **Conservatism (`α` sweep, Exp. 3a):** Increasing `α` from `0 → 2.0` drops OOD actions **`12×`** (`38.6% → 3.2%`) and flips water saving from `-560.6%` to `+42.8%`.
- **Cross-Crop Transfer (Exp. 4):** `CQL + Safety` beats the unseen sector's logged controller on **4 of 5 sectors** (`S1 +0.112`, `S2 +0.140`, `S3 +0.470`, `S5 +0.708`), saving `+53.8%` on S1 and `+82.5%` on S2.
- **Root-Zone Ablation (Gate 1 & Exp. 2):** Single-depth topsoil probes fail Gate 1 open-loop validation (`RMSE 0.0415–0.2029`) because 3 of 10 subsurface hydraulic parameters (`k2, k3, beta2`) have zero gradient wrt topsoil $\theta_1$. Adding nudged 3-layer states + drainage penalty reduces estimated drainage `-15.6%` (vs. `-6.0%` sensor-only) only at the cost of `+2.5 pp` extra stress.

![Conservatism and Pareto](results/figures/fig4_alpha_and_pareto.png)
![Exp 2 and Cross-Crop Transfer](results/figures/fig5_exp2_and_transfer.png)

### 3. OPE Validity Checks (VC0–VC4) & External Validation (Manzano Strawberry)

- **VC0 All-Zero Convergence Audit:** Converged physically bounded FQE (`8,000` steps, `tau=0.08`, zero output-head weight decay) recovers **`99.52%–99.96%`** water reduction on an all-zero policy across all 5 sectors, proving true Bellman fixed-point convergence.
- **Manzano Telemetry Audit & External Turnaround:** Cross-tabulating relay state against flowmeter volume revealed `223 / 333` valve-open hours had zero water flow (`80%` of test tail) while `93` hours had `434–992 L/h` flow with `relay=0`. Grounding actions in measured flowmeter volume (`liters > 0`, `73.9%` multi-action support) enabled **`CQL`** (`-6.113`, `-11.6 pp` stress, `15.9%` OOD vs. DQN `33.2%`) and **`CQL + Safety`** (`-6.653`, `-9.5 pp` stress, `10.8%` OOD) to strongly outperform the logged controller (`-8.828`).

![OPE Validity and Manzano External Validation](results/figures/fig6_ope_and_manzano.png)

---

## Paper & Artifacts

- **Paper (PDF):** [`paper/main.pdf`](paper/main.pdf)
- **Interactive Simulation Demo:** [Live Web Dashboard](https://arshia-ghazi.github.io/offline-rl-irrigation-scheduling/) | [`demo/irrigation_live_demo.html`](demo/irrigation_live_demo.html)
- **Experimental Metrics & Figures:** [`results/metrics/`](results/metrics/) | [`results/figures/`](results/figures/)

---

## Repository Structure

```text
├── config.yaml                 # Single source of truth for thresholds, gates, weights, seeds
├── requirements.txt            # Python dependencies
├── src/
│   ├── fao56.py                # Open-Meteo ERA5 fetcher & hourly FAO-56 Penman-Monteith ET0/ETc
│   ├── preprocess.py           # Stage 1: Cleaning, causal .shift(1) histories, flowmeter Manzano
│   ├── root_zone.py            # Stage 2 (Gate 1): Vectorized 3-layer bucket model + DE calibration
│   ├── mdp_dataset.py          # Stage 3 (Gate 2): MDP builder, FrozenEstimator Platt calibration, 5-fold cross-fitting
│   ├── policies.py             # Stage 4: Logged, FAO-56, stochastic BC, DQN, CQL, BCQ, PyTorch IQL, Safety Shield
│   ├── ope.py                  # Stage 5: Converged 5-target FQE, 24h PD-WIS, block bootstrap, VC4 rollout
│   ├── experiments.py          # Stage 6: Full 5-fold LOSO × 5-seed benchmark, ablations & Manzano
│   ├── figures_tables.py       # Stage 7: Publication figures (PNG + vector PDF) & summary CSV
│   └── demo_simulation.py      # Standalone closed-loop simulation + interactive HTML generator
├── demo/                       # Interactive HTML simulation dashboard
├── docs/                       # GitHub Pages mirror of the live simulation dashboard
├── results/                    # Gate 1/2 reports, verified JSON metrics, and 6 publication figures
└── paper/main.pdf              # Full research paper (PDF)
```

---

## Reproduction

1. Download both public datasets from Mendeley Data ([Adamo et al. 2026](https://doi.org/10.17632/c837v6p8ph.2) and [Manzano et al. 2023](https://doi.org/10.17632/cjb4vy4mzj.3)) and set their paths in `config.yaml`.
2. Create a Python 3.12 environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
3. Run the end-to-end pipeline:
   ```bash
   python -m src.preprocess
   python -m src.root_zone
   python -m src.mdp_dataset
   python -m src.experiments --phase all
   python -m src.figures_tables
   python -m src.demo_simulation --sectors 1 5 --window-hours 336
   ```

---

## Citation

```bibtex
@article{ghazi2026offline_rl_irrigation,
  title   = {Conservative Offline Reinforcement Learning with a Physics-Informed Safety Layer for Precision Irrigation Scheduling from Logged Farm Telemetry},
  author  = {Ghazi, Seyed Ali Mirsaeed and Babaei, Peyman},
  year    = {2026},
  month   = {December},
  note    = {Department of Computer Engineering, Science and Research Branch, Islamic Azad University, Tehran, Iran}
}
```
