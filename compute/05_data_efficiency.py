"""Шаг 5а: эффективность по данным. Случайные подвыборки train (2–100 %), оценка на официальном test.
Гиперпараметры -- подобранные на полном train (03_tune.py), при малых выборках не переподбираются.
Запуск: python3 05_data_efficiency.py A|C"""
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train")
Xt, Yt, dte = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")
inside = (dte["c/b"].values <= 0.4 + 1e-9) & (dte["a/c"].values <= 2 + 1e-9)


def params_of(fam, variant):
    p = dict(tune[f"{fam}|{variant}"]["best_params"])
    if "mlp__hidden_layer_sizes" in p: p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    return p


FRACS = [0.02, 0.05, 0.10, 0.20, 0.50, 1.00]
REPS = {0.02: 10, 0.05: 10, 0.10: 10, 0.20: 10, 0.50: 5, 1.00: 1}
jobs = [(f, r) for f in FRACS for r in range(REPS[f])]


def run(frac, rep):
    rng = np.random.default_rng(1000 + rep)
    n = max(int(round(frac * len(X))), 10)
    idx = rng.choice(len(X), size=n, replace=False) if frac < 1 else np.arange(len(X))
    rows = []
    for fam in FAMILIES:
        for var in ("direct", "hybrid"):
            m = make_model(fam, var, point, params_of(fam, var)).fit(X[idx], Y[idx])
            p = m.predict(Xt)
            mm = metrics(Yt, p); mi = metrics(Yt[inside], p[inside])
            rows.append(dict(frac=frac, rep=rep, n_train=n, model=fam, variant=var, **mm,
                             MRE_inside=mi["MRE"], MaxRE_inside=mi["MaxRE"], RMSE_inside=mi["RMSE"]))
    return rows


R = Parallel(n_jobs=2)(delayed(run)(f, r) for f, r in jobs)
D = pd.DataFrame([x for rr in R for x in rr])
nr = metrics(Yt, Y_NR_point(Xt, point)); nri = metrics(Yt[inside], Y_NR_point(Xt[inside], point))
D.to_csv(f"{TAB}/data_efficiency_raw_{point}.csv", index=False)
agg = D.groupby(["model", "variant", "frac", "n_train"]).agg(
    RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), MRE_mean=("MRE", "mean"), MRE_std=("MRE", "std"),
    MaxRE_mean=("MaxRE", "mean"), R2_mean=("R2", "mean"), MRE_inside_mean=("MRE_inside", "mean")).reset_index()
agg.to_csv(f"{TAB}/data_efficiency_{point}.csv", index=False, float_format="%.5g")
save_json(dict(NR_test=nr, NR_test_inside=nri, table=agg.to_dict(orient="records")), f"data_efficiency_{point}.json")
pd.set_option("display.width", 200)
print(agg.pivot_table(index=["frac"], columns=["model", "variant"], values="MRE_mean").round(3).to_string())
print("NR MRE", nr["MRE"])
