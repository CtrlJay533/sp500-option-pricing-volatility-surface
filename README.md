# S&P 500 Option Pricing & Implied Volatility Surface Modeling

An empirical comparison of four distinct families of S&P 500 implied-volatility (IV) surface models:
1. **ISNN-2**: Hard-constrained, price-domain Input-Specified Neural Network
2. **HyperIV**: Volatility-domain hyper-network utilizing a Set-Transformer encoder
3. **HyperISNN**: A novel price-domain residual hyper-network (our design) emitting ISNN-2 weights
4. **SSVI**: Parametric arbitrage-free volatility surface calibrated daily

This project integrates all four models under a single, unified preprocessing pipeline, arbitrage filter, train/val/test split, and evaluation protocol (Phase-1 & Phase-2). The full theoretical write-up can be found in [main.tex](file:///Users/jayadityashah/Downloads/Parshv/report/main.tex).

---

## 🚀 Key Methodologies & Pipelines

| Code | Model Name | Family / Domain | Operational Paradigm | Arbitrage Guarantee |
| :--- | :--- | :--- | :--- | :--- |
| **A** | **ISNN-2** | Price-domain Neural Net | Trained per-day (2,000 Adam epochs) on normalized call prices. | **Hard-constrained** butterfly & calendar arbitrage-free by construction. |
| **B** | **HyperIV** | Volatility-domain Hyper-net | Trained once. Set-Transformer encodes daily quotes; a hyper-net emits weights for a tiny IV-MLP. | **Soft-penalized** (arbitrage penalty terms in loss). |
| **C** | **HyperISNN** *(Ours)* | Price-domain Hyper-net | Trained once. Residual hyper-net emits the strictly-positive weights of an ISNN-2. | **Hard-constrained** (via positive weight guarantees in ISNN-2). |
| **D** | **SSVI** | Parametric Surface | Calibrated per-day using L-BFGS-B (10 random restarts). | **Hard-constrained** (SVI parameter bounds). |

### Evaluation Protocol
- **Phase 1 (Same-Day Fit)**: Fits the models on same-day training quotes and evaluates their interpolation accuracy at the exact maturity ($T$) and moneyness ($k$) of the test-day market quotes.
- **Phase 2 (Next-Day Forecast)**: Predicts the next-day (12, 11) IV grid. We train a **VolGAN** forecaster on the historical daily surfaces of each pipeline to predict future grid surfaces.

---

## 📊 Empirical Results & Performance

All models were trained on OptionMetrics S&P 500 EOD quotes (2013–2017), validated on 2018 data, and evaluated on an out-of-sample **2019 test split** (252 days, ~153k market quotes).

### 1. Implied Volatility (IV) Domain Accuracy
*Results evaluated in decimal implied volatility units on the 2019 test split. $\Delta$ reports the relative change in Phase-2 MAE compared to the persistence baseline (negative is better).*

| Pipeline / Model | Phase-1 IV RMSE | Phase-1 IV MAE | Phase-2 IV RMSE | Phase-2 IV MAE | $\Delta$ over Persistence |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. ISNN-2** | 0.07370 | 0.05637 | 0.06442 | 0.05001 | +9.2% |
| **B. HyperIV** | 0.01306 | 0.00905 | 0.01701 | 0.01313 | -9.6% |
| **C. HyperISNN** | 0.08649 | 0.06861 | 0.07223 | 0.05925 | +4.3% |
| **D. SSVI** | **0.00774** | **0.00477** | **0.01741** | **0.01220** | **-28.6%** |

### 2. Dollar Price Domain Accuracy (Phase-1)
*Evaluating dollar-price reconstruction. "Native" indicates option prices are read directly from the model; "BS-priced" indicates predicted IV is converted to price via Black-Scholes.*

| Pipeline / Model | Price RMSE ($) | Price MAE ($) | Relative MAE | Evaluation Type |
| :--- | :---: | :---: | :---: | :--- |
| **A. ISNN-2** | 16.3009 | 13.0246 | 4.9103 | Native Price Head |
| **B. HyperIV** | 3.5069 | 2.1228 | 0.2515 | BS-priced (via IV) |
| **C. HyperISNN** | 26.5244 | 18.1509 | 2.1796 | Native Price Head |
| **D. SSVI** | **2.3464** | **1.2377** | **0.1184** | BS-priced (via IV) |

### 3. Wall-Clock Latency & Amortization Speedup
*Timing bench-marked on a single-thread M-series CPU over 30 test days (via `bench_timing.py`).*

| Operation | Median Cost (ms / day) | 95th Percentile (ms / day) | Speedup vs. SSVI |
| :--- | :---: | :---: | :---: |
| **SSVI Calibration** (L-BFGS-B, 10 restarts) | 154.50 ms | 241.60 ms | *Baseline (1x)* |
| **HyperIV Encoder Only** ($g_\theta(Z_t) \to \omega_t$) | 0.147 ms | 0.604 ms | **~1050x** |
| **HyperIV Encoder + Quote Evaluation** | 0.282 ms | 1.067 ms | **~547x** |

#### Key Takeaways:
1. **SSVI** achieves the highest fitting accuracy (IV RMSE 0.00774) but requires expensive daily optimization.
2. **HyperIV** provides near-SSVI quality (IV RMSE 0.01306) while running **500x+ faster at inference** by amortizing calibration.
3. **Hard-constrained price-domain models (ISNN-2, HyperISNN)** guarantee arbitrage-free surfaces but suffer from poor IV-domain accuracy. This is due to price-domain loss landscapes being dominated by deep ITM intrinsic value, which obscures the subtle IV structure.
4. **HyperISNN** demonstrates the viability of hyper-networks for price-domain structures, achieving a speedup of two orders of magnitude over the baseline ISNN-2 (which requires 2,000 training epochs per day).

---

## 📂 Repository Layout

```
.
├── code_files/
│   ├── shared/                  # Preprocessing & Moussa arbitrage filter
│   ├── pipeline_A_isnn/         # ISNN-2 implementation (per-day, price domain)
│   ├── pipeline_B_hyperiv/      # HyperIV (Set-Transformer + hyper-MLP)
│   ├── pipeline_C_hyperisnn/    # HyperISNN (Ours - price-domain hyper-network)
│   ├── pipeline_D_ssvi/         # SSVI parametric surface calibration
│   └── shared_eval/             # Unified evaluation, dataset loader, cross-pipeline runners
├── volgan/                      # Cont-Vuletić VolGAN implementation (Phase-2 grid forecasting)
├── report/                      # LaTeX academic report, slides & figures
├── papers/                      # Key reference literature (PDFs)
├── plots/                       # Generated analysis and comparison plots
├── uml_diagrams/                # Architecture diagrams for all pipelines
├── run_all.ipynb                # Main Jupyter Notebook pipeline entry point
└── README.md                    # This file
```

---

## 🔧 Installation & Data Setup

### 1. Data Directory Contract
Due to distribution limits and size, raw CSVs must reside in a directory named `data_csv` located **directly outside** of this project root folder:
```
Volatility_Surface_Modeling/
├── data_csv/                    # Raw OptionMetrics CSVs
│   ├── op_df.csv                # ~1.6 GB option quotes (columns: date, exdate, strike, cp_flag, etc.)
│   ├── St_df.csv                # Spot prices (daily SPX index close)
│   ├── fwd_df.csv               # Forward prices per maturity tenor
│   ├── discount_df.csv          # Risk-free discount factors
│   ├── list_exp.csv             # Tenor grid maturities (days)
│   └── list_mny.csv             # Moneyness grid levels
└── sp500-option-pricing-volatility-surface/ (This Repo)
    └── data/                    # Generated caches and trained models (Gitignored)
```
Refer to [data/README.md](file:///Users/jayadityashah/Downloads/Parshv/data/README.md) for detailed schema formats.

### 2. Execution
Initialize your environment, install dependencies, and run the pipeline runner notebook:
```bash
# Set up environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # Or install pytorch, scipy, pandas, matplotlib, jupyter

# Launch the unified training, evaluation and plotting script
jupyter notebook run_all.ipynb
```
*Note: Set `QUICK = True` in the notebook configuration cell to run a fast smoke-test using cached outputs (saved in `data/unified/quick/`).*

---

## 📚 References
- **Moussa (2025)**: *Arbitrage filtering of option prices: a simple real-time approach.*
- **Gatheral & Jacquier (2014)**: *Arbitrage-free SVI volatility surfaces.*
- **Jadoon et al. (2025)**: *Input-Specified Neural Networks (ISNN-2).*
- **Yang & Jacquier (2025)**: *HyperIV: Real-time Implied Volatility Surface Fitting.*
- **Cont & Vuletić (2025)**: *VolGAN: Forecasting implied volatility surfaces.*
