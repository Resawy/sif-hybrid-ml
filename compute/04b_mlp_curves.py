"""Шаг 4в: контроль переобучения MLP: (1) кривая потерь train/val по итерациям L-BFGS
(обучение порциями по 25 итераций с warm_start на 80 % train, контроль на 20 %),
(2) кривые обучения (learning_curve, 5-fold) для MLP и для лучших деревьев.
Запуск: python3 04b_mlp_curves.py A|C"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.base import clone
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train")
tune = load_json(f"tune_{point}.json")


def params_of(fam, variant):
    p = dict(tune[f"{fam}|{variant}"]["best_params"])
    if "mlp__hidden_layer_sizes" in p: p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    return p


Xa, Xv, Ya, Yv = train_test_split(X, Y, test_size=0.2, random_state=SEED)
out = {}
for var in ("direct", "hybrid"):
    m = make_model("MLP", var, point, params_of("MLP", var))
    pipe = m if var == "direct" else m.estimator
    pipe = clone(pipe); pipe.set_params(mlp__max_iter=25, mlp__warm_start=True)
    ya = Ya if var == "direct" else Ya / Y_NR_point(Xa, point)
    nra = 1 if var == "direct" else Y_NR_point(Xa, point); nrv = 1 if var == "direct" else Y_NR_point(Xv, point)
    rows = []
    for k in range(1, 121):  # до 3000 итераций
        pipe.fit(Xa, ya)
        pa = pipe.predict(Xa) * nra; pv = pipe.predict(Xv) * nrv
        rows.append(dict(iter=25 * k, train_RMSE=np.sqrt(np.mean((pa - Ya) ** 2)), val_RMSE=np.sqrt(np.mean((pv - Yv) ** 2))))
    out[f"loss_{var}"] = pd.DataFrame(rows)
    out[f"loss_{var}"].to_csv(f"{TAB}/mlp_loss_{point}_{var}.csv", index=False)
    print(var, rows[-1], flush=True)

sizes = np.array([0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
lc = []
for fam in FAMILIES:
    for var in ("direct", "hybrid"):
        ts, trs, vs = learning_curve(make_model(fam, var, point, params_of(fam, var)), X, Y, train_sizes=sizes, cv=cv5(),
                                     scoring="neg_root_mean_squared_error", n_jobs=2, shuffle=True, random_state=SEED)
        for i, n in enumerate(ts):
            lc.append(dict(model=fam, variant=var, n_train=int(n), train_RMSE=-trs[i].mean(), val_RMSE=-vs[i].mean(),
                           val_RMSE_std=vs[i].std()))
        print(fam, var, "done", flush=True)
pd.DataFrame(lc).to_csv(f"{TAB}/learning_curves_{point}.csv", index=False)
