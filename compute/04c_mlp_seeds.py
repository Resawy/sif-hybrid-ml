"""Шаг 4г: устойчивость MLP к начальной инициализации: 6 значений random_state (42 и 0..4),
обучение на полном train, метрики на официальном test. Запуск: python3 04c_mlp_seeds.py A|C"""
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train"); Xt, Yt, _ = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")


def run(var, seed):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    p["mlp__random_state"] = seed
    m = make_model("MLP", var, point, p).fit(X, Y)
    return dict(variant=var, seed=seed, **metrics(Yt, m.predict(Xt)))


R = pd.DataFrame(Parallel(n_jobs=2)(delayed(run)(v, s) for v in ("direct", "hybrid") for s in (42, 0, 1, 2, 3, 4)))
R.to_csv(f"{TAB}/mlp_seeds_{point}.csv", index=False, float_format="%.5g")
A = R.groupby("variant")[["R2", "RMSE", "MRE", "MaxRE"]].agg(["mean", "std", "min", "max"])
print(R.round(4).to_string()); print(A.round(4).to_string())
save_json(dict(runs=R.to_dict(orient="records"),
               summary={v: {c: dict(mean=R[R.variant == v][c].mean(), std=R[R.variant == v][c].std())
                            for c in ("R2", "RMSE", "MRE", "MaxRE")} for v in ("direct", "hybrid")}), f"mlp_seeds_{point}.json")
