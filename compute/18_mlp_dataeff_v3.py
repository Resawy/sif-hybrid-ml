"""v3, п.3: эффективность по данным для MLP-ансамбля с ОДИНАКОВОЙ процедурой на всех долях: повтор r =
новая случайная подвыборка (default_rng(1000 + r), как у остальных моделей) + набор сидов S_(r mod 6) (models_def.SEED_SETS).
При 100 % подвыборка одна, повторы = 6 наборов сидов (прогнозы берутся из 17_mlp_seedsets.py, те же модели).
Запуск: python3 18_mlp_dataeff_v3.py A|C"""
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train"); Xt, Yt, dte = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")
inside = (dte["c/b"].values <= 0.4 + 1e-9) & (dte["a/c"].values <= 2 + 1e-9)


def P(var):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"]); return p


FRACS = [0.02, 0.05, 0.10, 0.20, 0.50]
REPS = {0.02: 10, 0.05: 10, 0.10: 10, 0.20: 10, 0.50: 6}


def run(frac, rep):
    rng = np.random.default_rng(1000 + rep)
    n = max(int(round(frac * len(X))), 10)
    idx = rng.choice(len(X), size=n, replace=False)
    seeds = SEED_SETS[rep % len(SEED_SETS)]
    rows = []
    for var in ("direct", "hybrid"):
        p = make_mlp_ens(var, point, P(var), seeds).fit(X[idx], Y[idx]).predict(Xt)
        mm = metrics(Yt, p); mi = metrics(Yt[inside], p[inside])
        rows.append(dict(frac=frac, rep=rep, seedset=f"S{rep % len(SEED_SETS)}", n_train=n, model="MLP", variant=var, **mm,
                         MRE_inside=mi["MRE"], MaxRE_inside=mi["MaxRE"], RMSE_inside=mi["RMSE"]))
    return rows


R = [x for rr in Parallel(n_jobs=2)(delayed(run)(f, r) for f in FRACS for r in range(REPS[f])) for x in rr]
Z = np.load(f"{RES}/mlp_seedsets_pred_{point}.npz")
for k in range(len(SEED_SETS)):
    for var in ("direct", "hybrid"):
        p = Z[f"S{k}_{var}_normal"]; mm = metrics(Yt, p); mi = metrics(Yt[inside], p[inside])
        R.append(dict(frac=1.0, rep=k, seedset=f"S{k}", n_train=len(X), model="MLP", variant=var, **mm,
                      MRE_inside=mi["MRE"], MaxRE_inside=mi["MaxRE"], RMSE_inside=mi["RMSE"]))
Dn = pd.DataFrame(R)
D = pd.read_csv(f"{TAB}/data_efficiency_raw_{point}.csv")
D.loc[D.model == "MLP", "model"] = "MLPens_v2"
D = pd.concat([D, Dn], ignore_index=True); D.to_csv(f"{TAB}/data_efficiency_raw_{point}.csv", index=False)
agg = D.groupby(["model", "variant", "frac", "n_train"]).agg(
    RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), MRE_mean=("MRE", "mean"), MRE_std=("MRE", "std"),
    MaxRE_mean=("MaxRE", "mean"), MaxRE_std=("MaxRE", "std"), R2_mean=("R2", "mean"), MRE_inside_mean=("MRE_inside", "mean"),
    n_rep=("MRE", "size")).reset_index()
agg.to_csv(f"{TAB}/data_efficiency_{point}.csv", index=False, float_format="%.5g")
# парное сравнение прямая vs гибрид по повторам (одинаковые подвыборки и наборы сидов)
from scipy import stats
pair = []
for f in sorted(Dn.frac.unique()):
    d = Dn[(Dn.frac == f) & (Dn.variant == "direct")].sort_values("rep").MRE.values
    h = Dn[(Dn.frac == f) & (Dn.variant == "hybrid")].sort_values("rep").MRE.values
    df_ = d - h
    pair.append(dict(frac=f, n_rep=len(df_), diff_mean=df_.mean(), diff_std=df_.std(ddof=1), ratio_mean=(d / h).mean(),
                     hybrid_better=f"{int((df_ > 0).sum())}/{len(df_)}", t_p=stats.ttest_rel(d, h).pvalue,
                     wilcoxon_p=stats.wilcoxon(d, h).pvalue if len(df_) >= 6 else np.nan))
PR = pd.DataFrame(pair); PR.to_csv(f"{TAB}/data_efficiency_paired_MLP_{point}.csv", index=False, float_format="%.5g")
J = load_json(f"data_efficiency_{point}.json"); J["table"] = agg.to_dict(orient="records"); J["paired_MLP_v3"] = PR.to_dict(orient="records")
save_json(J, f"data_efficiency_{point}.json")
print(agg[agg.model == "MLP"][["variant", "frac", "n_rep", "MRE_mean", "MRE_std", "MaxRE_mean", "MaxRE_std"]].round(3).to_string())
print(PR.round(4).to_string())
