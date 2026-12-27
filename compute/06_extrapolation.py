"""Шаг 5б: экстраполяция.
(1) официальный test: геометрии с c/b = 0.45 и a/c = 2.025 (вне диапазона train) -- модели из 04_evaluate.py;
(2) обучение на train с a/t <= 0.6, проверка на всех геометриях (train+test) с a/t > 0.6;
(3) обучение на train с c/b <= 0.2, проверка на всех геометриях с c/b > 0.2;
(4) обучение на train с a/c <= 1.5, проверка на всех геометриях с a/c > 1.5.
Запуск: python3 06_extrapolation.py A|C"""
import sys, warnings, joblib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, dtr = get_xy(point, "train")
Xt, Yt, dte = get_xy(point, "test")
Xall = np.r_[X, Xt]; Yall = np.r_[Y, Yt]
tune = load_json(f"tune_{point}.json")


def params_of(fam, variant):
    p = dict(tune[f"{fam}|{variant}"]["best_params"])
    if "mlp__hidden_layer_sizes" in p: p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    return p


rows = []
models = joblib.load(f"{CD}/models/models_{point}.joblib")
for zone, msk in (("test c/b=0.45", dte["c/b"].values > 0.4 + 1e-9), ("test a/c=2.025", dte["a/c"].values > 2 + 1e-9)):
    rows.append(dict(scenario=zone, model="NR", variant="NR", n_eval=int(msk.sum()), **metrics(Yt[msk], Y_NR_point(Xt[msk], point))))
    for k, m in models.items():
        f, v = k.split("|")
        rows.append(dict(scenario=zone, model=f, variant=v, n_eval=int(msk.sum()), **metrics(Yt[msk], m.predict(Xt[msk]))))

SCEN = [("train a/t<=0.6 -> a/t>0.6", 1, 0.6), ("train c/b<=0.2 -> c/b>0.2", 2, 0.2), ("train a/c<=1.5 -> a/c>1.5", 0, 1.5)]


def run(name, j, thr, fam, var):
    tr = X[:, j] <= thr + 1e-9; ev = Xall[:, j] > thr + 1e-9
    m = make_model(fam, var, point, params_of(fam, var)).fit(X[tr], Y[tr])
    p = m.predict(Xall[ev])
    return dict(scenario=name, model=fam, variant=var, n_train=int(tr.sum()), n_eval=int(ev.sum()), **metrics(Yall[ev], p))


R = Parallel(n_jobs=2)(delayed(run)(n, j, t, f, v) for n, j, t in SCEN for f in FAMILIES for v in ("direct", "hybrid"))
for n, j, t in SCEN:
    ev = Xall[:, j] > t + 1e-9
    rows.append(dict(scenario=n, model="NR", variant="NR", n_eval=int(ev.sum()), **metrics(Yall[ev], Y_NR_point(Xall[ev], point))))
rows += R
D = pd.DataFrame(rows)
D.to_csv(f"{TAB}/extrapolation_{point}.csv", index=False, float_format="%.5g")
save_json(D.to_dict(orient="records"), f"extrapolation_{point}.json")
pd.set_option("display.width", 200)
print(D.pivot_table(index=["model", "variant"], columns="scenario", values="MRE").round(3).to_string())
print(D.pivot_table(index=["model", "variant"], columns="scenario", values="MaxRE").round(2).to_string())
