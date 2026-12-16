# Shot allocation for Nyström quantum kernel ridge regression

Code, data and per-run results for the article

> O. Primqulov et al., *Shot Allocation for Nyström Quantum Kernel Ridge Regression: Optimal Inference Sampling, Shot-Induced Regularisation and Shot-Aware Model Selection* (submitted).

All quantum kernels are computed by exact statevector simulation (an IQP-type embedding, and in E6 a layered hardware-efficient embedding); shot noise is sampled from the binomial model `Bin(M, k)/M`, and E7 adds simulated depolarising and read-out noise. No quantum hardware was used.

## Layout

| Path | Content |
|---|---|
| `code/qkernel.py` | statevector simulation of the IQP embedding and the fidelity kernel |
| `code/nqs.py` | Nyström KRR model, entry layout, closed-form sensitivities (Lemma 1), shot sampling, Neyman and block allocation |
| `code/alloc.py` | training-budget rules (uniform, landmark ×3, block oracle / two-stage, entry oracle / two-stage) and inference rules (uniform, oracle, two-stage, Algorithm 1) |
| `code/data.py`, `code/realdata.py` | data loading, splits, preprocessing |
| `code/exp.py` | experiments E0–E5 (see below) |
| `code/exp_rev.py` | additional experiments (version 1.1.0): E1c, E4i, E6, E7 and the spread check (see below) |
| `code/stats_rev.py` | data-set-level statistics: exact Wilcoxon tests on the six data-set means with Holm correction, two-level bootstrap intervals (`results/stats_rev.json`) |
| `code/make_tables.py` | LaTeX tables in `tables/` and the numbers quoted in the text (`results/summary.json`); runs `stats_rev.py` first |
| `code/make_figs.py` | the four figures in `figs/` |
| `data/` | copies of the five UCI data sets and the atomic-mass table |
| `results/` | one CSV per experiment and data set, `summary.json` |
| `tests/smoke_test.py` | fast checks of the sensitivity formulas and of the inference variance |
| `scripts/reproduce.sh` | regenerates everything (about 2.5 hours on two CPU cores) |

## Experiments

| Id | Question | Output |
|---|---|---|
| E0 | conditioning of the ridge system with a small and a unit coefficient penalty | `results/e0_airfoil.csv` |
| E1 | inference allocation: uniform vs two-stage vs oracle | `results/e1_*.csv` |
| E2 | Monte-Carlo check of the inference and training variance formulas | `results/e2_*.csv` |
| E3 | shot-aware vs noise-free choice of bandwidth and ridge | `results/e3_*.csv` |
| E4 | training allocation with small ridges (E4) and shot-aware ridges (E4b) | `results/e4_*.csv`, `results/e4b_*.csv` |
| E5 | number of landmarks vs shots per prediction | `results/e5_*.csv` |
| E1c | inference control: allocation in proportion to \|alpha\| alone, with the pilot, pooling and rounding of Algorithm 1 (same seeds as E1) | `results/e1c_*.csv` |
| spread | coefficient of variation of \|alpha\| and of sqrt(k(1-k)) over the landmarks | `results/spread_e1.csv` |
| E4i | training allocation with inductive two-stage rules (pilot training rows as queries; no test input used) | `results/e4i_*.csv` |
| E6 | second embedding (R_Y layers + CZ ring), CCPP and Wine | `results/e6_*.csv` |
| E7 | device noise (depolarising, read-out, both) with the IQP embedding, CCPP and Wine | `results/e7_*.csv` |

## Usage

```bash
pip install -r requirements.txt
python tests/smoke_test.py          # < 1 minute
cd code
python exp.py e1 airfoil            # one experiment on one data set
python exp_rev.py e1c airfoil       # one of the additional experiments
python make_tables.py && python make_figs.py
```

`exp.py` and `exp_rev.py` skip result files that already exist; delete a CSV to recompute it. All seeds are fixed.

## Versions

- **1.1.0**: adds `exp_rev.py` (E1c, E4i, E6, E7, spread) and `stats_rev.py`, data-set-level statistics in all tables, the inductive training rules, the robustness table `tab_robust.tex`, and checks of the new code in `tests/smoke_test.py`. Results of E0–E5 are unchanged.
- **1.0.0**: first release.

## Data

Airfoil self-noise (doi:10.24432/C5VW2C), Combined cycle power plant (doi:10.24432/C5002N), Concrete compressive strength (doi:10.24432/C5PK67), Energy efficiency (doi:10.24432/C51307) and Wine quality (doi:10.24432/C56S3T) from the UCI Machine Learning Repository (CC BY 4.0), and the AME2016-format atomic-mass table distributed with TeX Live (Wang et al., Chin. Phys. C 41, 030003, 2017).

## License

MIT (code). The data sets keep their own licences.
