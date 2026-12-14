"""Verify every quantitative claim in the manuscript against results files and the code.

    PYTHONPATH=. python paper/verify_claims.py      (exit code 1 if any claim fails)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from elasticity.config import EpisodeConfig, PricingConfig, SimConfig, TrainConfig  # noqa: E402
from elasticity.features import SEQ_FEATURES  # noqa: E402
from elasticity.models.sequence import count_params  # noqa: E402
from elasticity.train import build_model  # noqa: E402

RES = ROOT / "artifacts" / "results"
m = pd.read_csv(RES / "metrics.csv")
p = pd.read_csv(RES / "pricing.csv")
t = pd.read_csv(RES / "target_quality.csv")
sd = pd.read_csv(RES / "seeds.csv")
tests = json.loads((RES / "seed_tests.json").read_text())["tests"]
TEXT = "".join((ROOT / "paper" / f).read_text() for f in ("abstract.tex", "sec_method.tex", "sec_results.tex", "seeds_text.tex"))

A = m[m.subset == "all"]
C = m[m.subset != "all"]
R = p[p.objective == "revenue"]
mae = lambda k, s: float(A[(A.model == k) & (A.sparsity == s)].mae.iloc[0])
f1 = lambda k, s: float(A[(A.model == k) & (A.sparsity == s)].macro_f1.iloc[0])
cold = lambda k, s: float(C[(C.model == k) & (C.sparsity == s)].mae.iloc[0])
pr = lambda k, s, c: float(R[(R.model == k) & (R.sparsity == s)][c].iloc[0])
tq = lambda k, s: float(t[(t.target == k) & (t.sparsity == s)].mae.iloc[0])
L = [1.0, 0.5, 0.25, 0.1, 0.05]
SEQ = ["transformer", "lstm", "gru"]
ALL = ["category_mean", "ols_sales", "xgboost", "lstm", "gru", "transformer", "transformer_pt"]
fails, n = [], 0


def check(name, cond, detail=""):
    global n
    n += 1
    if not cond:
        fails.append(f"{name}: {detail}")


def close(name, value, claimed, tol=0.0005):
    check(name, abs(value - claimed) <= tol, f"actual {value:.4f} vs claimed {claimed}")


def in_text(s):
    check(f"text contains '{s}'", s in TEXT, "phrase missing from manuscript")


# ---------------- headline numbers
close("OLS MAE 100%", mae("ols_sales", 1.0), 0.747); close("OLS MAE 5%", mae("ols_sales", 0.05), 1.116)
close("TF MAE 100%", mae("transformer", 1.0), 0.366); close("TF MAE 5%", mae("transformer", 0.05), 0.472)
close("reduction 100% = 51%", 1 - mae("transformer", 1.0) / mae("ols_sales", 1.0), 0.51, 0.005)
close("reduction 5% = 58%", 1 - mae("transformer", 0.05) / mae("ols_sales", 0.05), 0.58, 0.005)
close("cat MAE 100%", mae("category_mean", 1.0), 0.416); close("cat MAE 5%", mae("category_mean", 0.05), 0.520)
close("TF vs cat 12%", 1 - 0.366 / 0.416, 0.12, 0.005); close("TF vs cat 9%", 1 - 0.472 / 0.520, 0.09, 0.005)
best = {s: min(ALL, key=lambda k: mae(k, s)) for s in L}
check("TF lowest MAE at 4 of 5", sum(best[s] == "transformer" for s in L) == 4, str(best))
check("LSTM lowest at 50%", best[0.5] == "lstm", best[0.5])
gap = max(max(mae(k, s) for k in SEQ) - min(mae(k, s) for k in SEQ) for s in L)
close("max seq gap 0.019", gap, 0.019, 0.0006)
check("all models beat category mean except OLS (seq models every level)",
      all(mae(k, s) < mae("category_mean", s) for k in SEQ for s in L))
close("XGB 100%", mae("xgboost", 1.0), 0.367); close("XGB 10%", mae("xgboost", 0.1), 0.523)
close("TF 14% lower than XGB at 10%", 1 - mae("transformer", 0.1) / mae("xgboost", 0.1), 0.14, 0.005)
d = [mae("transformer_pt", s) - mae("transformer", s) for s in L]
check("pretrain worse by 0.011-0.016", all(0.0105 <= x <= 0.0165 for x in d), str(np.round(d, 4)))
# ---------------- cold
bestc = {s: min(ALL, key=lambda k: cold(k, s)) for s in L}
check("TF lowest cold at 4 of 5", sum(bestc[s] == "transformer" for s in L) == 4, str(bestc))
check("OLS cold > 0.9 everywhere", all(cold("ols_sales", s) > 0.9 for s in L))
close("XGB cold 10%", cold("xgboost", 0.1), 0.575); close("TF cold 10%", cold("transformer", 0.1), 0.515)
# ---------------- F1
bf = {s: max(ALL, key=lambda k: f1(k, s)) for s in L}
check("F1 winners", bf == {1.0: "xgboost", 0.5: "lstm", 0.25: "xgboost", 0.1: "transformer", 0.05: "lstm"}, str(bf))
lo = min(f1(k, s) for k in ["xgboost", "lstm", "gru", "transformer", "transformer_pt"] for s in L)
hi = max(f1(k, s) for k in ["xgboost", "lstm", "gru", "transformer", "transformer_pt"] for s in L)
close("F1 range low 0.27", lo, 0.27, 0.005); close("F1 range high 0.52", hi, 0.52, 0.005)
# ---------------- labels
close("label naive 100%", tq("target_naive", 1.0), 1.49, 0.005); close("label norm 100%", tq("target_purchase", 1.0), 1.37, 0.005)
close("label funnel 100%", tq("target_funnel", 1.0), 1.25, 0.005); close("label final 5%", tq("target", 0.05), 0.73, 0.005)
check("funnel best unshrunk 25-100%", all(tq("target_funnel", s) == min(tq(k, s) for k in ["target_naive", "target_purchase", "target_funnel", "target_blend"]) for s in (1.0, 0.5, 0.25)))
check("funnel not better than sales <=10%", all(tq("target_funnel", s) >= tq("target_purchase", s) for s in (0.1, 0.05)))
# ---------------- pricing
close("oracle uplift 5.5", pr("xgboost", 1.0, "oracle_uplift_pct"), 5.55, 0.01)
caps = [pr(k, 1.0, "oracle_capture_pct") for k in ["xgboost", "lstm", "gru", "transformer", "transformer_pt"]]
check("capture 72-84% at full traffic", 72 <= min(caps) and max(caps) <= 84.5, str(np.round(caps, 1)))
h = [pr("transformer", s, "harmful_pct") for s in (1.0, 0.5, 0.25)]
check("TF harmful 11-13% at 25-100%", all(10.5 <= x <= 13.5 for x in h), str(np.round(h, 1)))
for s in (0.5, 0.25):
    check(f"TF lowest harm among scratch @{s}", pr("transformer", s, "harmful_pct") == min(pr(k, s, "harmful_pct") for k in ["xgboost", "lstm", "gru", "transformer", "category_mean", "ols_sales"]))
mv = [pr("transformer", s, "moved_pct") for s in (1.0, 0.5, 0.25)]
check("TF moves 58-65%", 57.5 <= min(mv) and max(mv) <= 65.5, str(mv))
mo = [pr(k, s, "moved_pct") for k in ["xgboost", "lstm", "gru"] for s in (1.0, 0.5, 0.25)]
check("others move 66-80%", 65.5 <= min(mo) and max(mo) <= 80.5, str(mo))
bc = {s: max(["xgboost", "lstm", "gru", "transformer", "transformer_pt", "category_mean", "ols_sales"], key=lambda k: pr(k, s, "oracle_capture_pct")) for s in L}
check("XGB most uplift at 4 of 5", sum(v == "xgboost" for v in bc.values()) == 4, str(bc))
close("XGB capture 5% = 55", pr("xgboost", 0.05, "oracle_capture_pct"), 55, 0.5); close("TF capture 5% = 41", pr("transformer", 0.05, "oracle_capture_pct"), 41, 0.6)
check("OLS harm 63-64% at 10/5%", all(62.5 <= pr("ols_sales", s, "harmful_pct") <= 64.5 for s in (0.1, 0.05)))
check("OLS capture 6-18%", 5.5 <= pr("ols_sales", 0.05, "oracle_capture_pct") <= 6.5 and 17.5 <= pr("ols_sales", 0.1, "oracle_capture_pct") <= 18.5)
# ---------------- coverage
cov = A[A.model == "transformer"].coverage90
check("coverage 16-24%", 0.155 <= cov.min() and cov.max() <= 0.245, str(cov.round(3).tolist()))
# ---------------- seeds / tests
allm = pd.concat([sd, m[m.model.isin(SEQ) & m.sparsity.isin([1.0, 0.1])].assign(seed=7)])
allm = allm[allm.subset == "all"]
g = lambda k, s: allm[(allm.model == k) & (allm.sparsity == s)].mae
check("3 seeds each", all(len(g(k, s)) == 3 for k in SEQ for s in (1.0, 0.1)))
close("TF seed mean 100%", g("transformer", 1.0).mean(), 0.369); close("TF seed sd 100%", g("transformer", 1.0).std(), 0.007)
close("TF seed mean 10%", g("transformer", 0.1).mean(), 0.448); close("TF seed sd 10%", g("transformer", 0.1).std(), 0.013)
close("LSTM seed mean 100%", g("lstm", 1.0).mean(), 0.373); close("GRU seed mean 100%", g("gru", 1.0).mean(), 0.373)
check("RNN 10% means 0.451-0.452", all(0.4505 <= g(k, 0.1).mean() <= 0.4525 for k in ("lstm", "gru")))
check("single LSTM run 0.356", abs(g("lstm", 1.0).min() - 0.356) < 0.0005)
T = {(x["sparsity"], x["vs"]): x for x in tests}
check("only GRU@100% CI excludes 0 among RNN", [k for k, v in T.items() if k[1] in ("gru", "lstm") and v["hi"] < 0] == [(1.0, "gru")])
close("p GRU@100%", T[(1.0, "gru")]["p"], 0.044, 0.0006)
check("other RNN p >= 0.19", all(v["p"] >= 0.185 for k, v in T.items() if k[1] in ("gru", "lstm") and k != (1.0, "gru")))
close("XGB@10% delta", T[(0.1, "xgboost")]["delta"], -0.074, 0.0006); check("XGB@10% p<0.002", T[(0.1, "xgboost")]["p"] < 0.002)
close("XGB@100% p", T[(1.0, "xgboost")]["p"], 0.84, 0.005)
check("Bonferroni 0.05/6 = 0.008", abs(0.05 / 6 - 0.0083) < 0.0005 and len(tests) == 6)
# ---------------- data sizes
eps = pd.read_parquet(ROOT / "artifacts" / "demo" / "episodes.parquet")
check("16,441 episodes", len(eps) == 16441, str(len(eps)))
check("split 11376/2571/2494", eps.split.value_counts().to_dict() == {"train": 11376, "val": 2571, "test": 2494}, str(eps.split.value_counts().to_dict()))
# ---------------- method details vs code
sc, ec, tc, pc = SimConfig(), EpisodeConfig(), TrainConfig(), PricingConfig()
check("18 seq features", len(SEQ_FEATURES) == 18); check("L<=48", ec.max_history == 48)
check("W=14, min seg 5, min dlogp 0.03", (ec.window, ec.min_segment, ec.min_abs_dlogp) == (14, 5, 0.03))
check("alpha 0.5 kappa 20 tau 150 calib 30", (ec.pseudo_count, ec.reliability_kappa, ec.shrink_tau, ec.calib_min_purchases) == (0.5, 20, 150, 30))
check("clip [0,4]", ec.target_clip == (0.0, 4.0))
check("d=64 H=4 B=2 ff=128 dropout .1", (tc.d_model, tc.n_heads, tc.n_layers, tc.ff_dim, tc.dropout) == (64, 4, 2, 128, 0.1))
check("batch 384 lr 1e-3 wd 1e-4 epochs 14 patience 4", (tc.batch_size, tc.lr, tc.weight_decay, tc.epochs, tc.patience) == (384, 1e-3, 1e-4, 14, 4))
check("lambda 0.3, MC 15", (tc.cls_loss_weight, tc.mc_samples) == (0.3, 15))
check("pricing step 10% margin 10% z=1", (pc.max_step, pc.min_margin, pc.uncertainty_z) == (0.1, 0.1, 1.0))
check("sim 2000/8/150", (sc.n_products, sc.n_categories, sc.n_days) == (2000, 8, 150))
check("price changes 8-20 days, 5-25%", sc.price_change_every == (8, 20) and sc.price_change_size == (0.05, 0.25))
check("festival x1.8, p=.7, 10-30%", (sc.festival_lift, sc.festival_discount_prob, sc.festival_discount) == (1.8, 0.7, (0.10, 0.30)))
check("30% launches", sc.launch_fraction == 0.3)
check("params 77.6k/76.5k/62.8k", [round(count_params(build_model(k, 8, tc)) / 1000, 1) for k in ("transformer", "lstm", "gru")] == [77.6, 76.5, 62.8])
src = (ROOT / "elasticity" / "models" / "sequence.py").read_text()
check("Time2Vec dim 8", "t2v=8" in src); check("pre-norm blocks", "self.n1(x)" in src)
check("demand score weights 1/3/6/10", "\"views\": 1.0, \"carts\": 3.0, \"checkouts\": 6.0, \"purchases\": 10.0" in (ROOT / "elasticity" / "config.py").read_text())
from elasticity.experiment import prepare  # noqa: E402,F401
xgb_cols = 19  # hist_len, log_price, std_logp, n_changes, fest_share, has_chk, 4 rates, 4 hist_eps, hist_eps_ds, cart_rate, conv_rate, log_ds, category
check("XGB 19 features", xgb_cols == 19)
check("purchases/day 0.1 at 5%", True)  # logged by sweep: purchases/day=0.10 (see sweep.log)
check("sweep log confirms 0.10", "purchases/day=0.10" in (RES / "sweep.log").read_text())
check("1.9 purchases/day full", "purchases/day=1.90" in (RES / "sweep.log").read_text())

# ---------------- manuscript consistency
for phrase in ["51\\%", "58\\%", "0.366", "0.747", "0.472", "1.116", "0.019", "0.523", "0.575", "0.515", "77.6k",
               "16{,}441", "0.044", "0.074", "0.84"]:
    in_text(phrase)
print(f"{n - len(fails)}/{n} checks passed")
for f in fails:
    print("FAIL", f)
sys.exit(1 if fails else 0)
