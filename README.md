# Transformer-Based Price Elasticity from Customer Behavioural Signals (Sparse Sales)

Estimates how price-sensitive each product is from **views → cart → checkout → payment attempt → purchase**,
for products with too few sales for classic demand models. Outputs an elasticity score, an
elastic / neutral / inelastic class, an uncertainty interval, and a guarded price recommendation.

Capstone A10-04, Dept. of CSE, Mohan Babu University (2026-27). Base paper: Guo & Zhang, *IEEE Access* 13 (2025) 72994–73001.

---

## 1. Quick start (laptop, CPU only)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
make install                                            # or: pip install -r requirements.txt
make test                                               # 16 tests incl. leakage tests (~10 s)
make quick                                              # whole pipeline on a small catalogue (~3 min)
make app                                                # dashboard  -> http://localhost:8501
make api                                                # REST API   -> http://localhost:8000/docs
```

Full experiment used in the report and paper (5 traffic levels × 7 models, ~45–60 min on 2 CPU cores):

```bash
make sweep                      # writes artifacts/results/*.csv, artifacts/figures/*.png, RESULTS.md
python -m elasticity.seeds      # extra training seeds for LSTM/GRU/Transformer (robustness)
python -m elasticity.paper_tables   # LaTeX tables for the paper (paper/tables/)
```

Docker: `docker compose up --build` (API on 8000, dashboard on 8501).
No `make` on Windows? Run the commands listed in the `Makefile` directly, with `PYTHONPATH` set to the project folder.

## 2. How the four issues in the original abstract are solved

| # | Problem | Fix in code | Where |
|---|---------|-------------|-------|
| 1 | Public data has no checkout / payment events | Funnel simulator adds them; REES46 loader sets `has_checkout_signals=0` and the model handles both | `simulator.py`, `rees46.py` |
| 2 | No ground-truth elasticity to measure error | Simulator assigns a true elasticity to every product | `simulator.py`, `evaluate.py` |
| 3 | Leakage (input and label from the same days) | Input = days **before** the price change; label = response **after**; split by product | `episodes.py`, `features.py`, `tests/test_leakage.py` |
| 4 | Zero sales breaks the formula | Market-normalised sales + calibrated funnel demand score + category shrinkage | `episodes.py` (`TargetBuilder`) |
| 5 | "Neutral" undefined | inelastic < 0.8 ≤ neutral ≤ 1.2 < elastic | `config.py` |
| 6 | Festival demand confused with discounts | Popularity-adjusted market traffic index | `episodes.py` (`market_index`) |
| 7 | No pricing rule | ±10% step, hold if neutral/unsure, cost + 10% floor | `pricing.py` |

## 3. Project layout

```
elasticity/
  config.py        all settings (simulator, episodes, training, pricing)
  simulator.py     behavioural funnel simulator with known elasticities
  rees46.py        real-data loader (Kaggle REES46) + simulator calibration
  episodes.py      price-change episodes, market index, leakage-safe labels
  features.py      event-day sequences (Transformer/RNN) + aggregates (XGBoost)
  models/          baselines.py (category mean, OLS, XGBoost), sequence.py (Transformer, LSTM, GRU)
  train.py         training loop, early stopping, MC-dropout inference, attention
  pricing.py       recommendation rule + backtest against true demand
  experiment.py    full sparsity sweep;   seeds.py  multi-seed robustness
  report.py        figures + RESULTS.md;  paper_tables.py  LaTeX tables
  inference.py     shared predictor used by API and dashboard
api/main.py        FastAPI: /health, /products, /products/{id}/elasticity, /predict
app/dashboard.py   Streamlit: product explorer, what-if slider, attention, model comparison
paper/             IEEE-format manuscript (main.tex) + preview build
tests/             unit tests (simulator, leakage, targets, pricing, models, REES46 loader)
```

## 4. Real data (REES46)

```bash
pip install kaggle   # needs ~/.kaggle/kaggle.json
kaggle datasets download -d mkechinov/ecommerce-behavior-data-from-multi-category-store -p data/
unzip data/ecommerce-behavior-data-from-multi-category-store.zip -d data/rees46
make rees46          # calibrates the simulator to REES46 and trains on real episodes
```
Real data has no ground truth, so it is evaluated against held-out episode labels.
`artifacts/results/sim_config_calibrated_rees46.json` can be passed to `python -m elasticity.cli sweep --config ...`
to rerun the whole study on a REES46-calibrated simulator.

## 5. API example

```bash
curl http://localhost:8000/products/42/elasticity
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "category": 3, "unit_cost": 300,
  "history": [{"day":1,"price":499,"views":40,"carts":3,"purchases":0},
              {"day":2,"price":499,"views":35,"carts":2,"purchases":1},
              {"day":3,"price":449,"views":52,"carts":5,"checkouts":2,"purchases":1}]}'
```

## 6. Key results (simulated catalogue, test products, MAE vs true elasticity)

See `artifacts/results/RESULTS.md` for all tables and `artifacts/figures/` for charts.

* Behavioural models cut the error of conventional sales-based OLS by **51% (full traffic) to 58% (5% traffic)**.
* Transformer: lowest MAE at 4 of 5 traffic levels and on cold products (<5 past sales), but its margin over LSTM/GRU is
  small and within seed-to-seed variation. XGBoost is competitive with dense data and for pricing decisions.
* Honest negatives (reported in the paper): MC-dropout intervals are over-confident; dense pretraining did not help;
  attention weights do not single out price-response days; the classifier under-predicts "neutral".

## 7. Viva cheat-sheet

* **Why not just use sales?** At 5% traffic a product sells ~0.1 units/day; one price change gives a response buried in noise (sales-OLS MAE 1.12).
* **Why a simulator?** Real data never tells you the true elasticity, so error can't be measured without one. It is calibrated to REES46 via `make rees46`.
* **How do you prevent leakage?** Inputs end the day before the price change; labels use only the days after it; products never cross splits. `tests/test_leakage.py` scrambles the future and checks inputs don't change.
* **Why Time2Vec?** Sparse products have irregular gaps between active days; fixed positions would treat a 1-day and a 20-day gap the same.
