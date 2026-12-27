"""v3, п.3: кривые обучения MLP той же процедурой, что итоговые модели: один запуск L-BFGS (без перезапусков),
траектория восстанавливается обучением с max_iter = k (L-BFGS детерминирован, первые k итераций совпадают с полным
запуском); проверка -- блочное разбиение (уровни a/c из первого фолда eval_grouped_splits, независимого от подбора);
ансамбль S0 (5 сетей) и отдельные сети; фактическое число итераций до остановки (n_iter_), проверка max_iter = 10000.
Запуск: python3 19_mlp_convergence.py A|C"""
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train"); Xt, Yt, _ = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")
_, tr, va = eval_grouped_splits(X)[0]
KS = [5, 10, 20, 40, 70, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000]


def P(var):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"]); return p


def run(var, seed, k):
    est = base_estimator("MLP").set_params(**P(var), mlp__random_state=seed, mlp__max_iter=k)
    m = (est if var == "direct" else HybridRegressor(est, point=point)).fit(np.ascontiguousarray(X[tr]), Y[tr])
    inner = m if var == "direct" else m.estimator_
    return dict(variant=var, seed=seed, k=k, n_iter=int(inner.named_steps["mlp"].n_iter_),
                p_tr=m.predict(X[tr]), p_va=m.predict(X[va]))


R = Parallel(n_jobs=2)(delayed(run)(v, s, k) for v in ("direct", "hybrid") for s in SEED_SETS[0] for k in KS)
rows = []
for v in ("direct", "hybrid"):
    for k in KS:
        rr = [r for r in R if r["variant"] == v and r["k"] == k]
        for r in rr:
            rows.append(dict(variant=v, kind="member", seed=r["seed"], k=k, n_iter=r["n_iter"],
                             train_RMSE=metrics(Y[tr], r["p_tr"])["RMSE"], val_RMSE=metrics(Y[va], r["p_va"])["RMSE"],
                             val_MRE=metrics(Y[va], r["p_va"])["MRE"]))
        ptr = np.mean([r["p_tr"] for r in rr], 0); pva = np.mean([r["p_va"] for r in rr], 0)
        rows.append(dict(variant=v, kind="ensemble", seed=-1, k=k, n_iter=max(r["n_iter"] for r in rr),
                         train_RMSE=metrics(Y[tr], ptr)["RMSE"], val_RMSE=metrics(Y[va], pva)["RMSE"], val_MRE=metrics(Y[va], pva)["MRE"]))
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/mlp_convergence_{point}.csv", index=False, float_format="%.6g")


# проверка: max_iter = 10000 при полном train (S0): число итераций и метрики на test
def full(var, seed, mi):
    est = base_estimator("MLP").set_params(**P(var), mlp__random_state=seed, mlp__max_iter=mi)
    m = (est if var == "direct" else HybridRegressor(est, point=point)).fit(np.ascontiguousarray(X), Y)
    inner = m if var == "direct" else m.estimator_
    return dict(variant=var, seed=seed, max_iter=mi, n_iter=int(inner.named_steps["mlp"].n_iter_), pred=m.predict(Xt))


F = Parallel(n_jobs=2)(delayed(full)(v, s, 10000) for v in ("direct", "hybrid") for s in SEED_SETS[0])
conv = {}
for v in ("direct", "hybrid"):
    ff = [f for f in F if f["variant"] == v]
    conv[v] = dict(n_iter=[f["n_iter"] for f in ff], test_ensemble_maxiter10000=metrics(Yt, np.mean([f["pred"] for f in ff], 0)))
conv["split"] = dict(n_train=int(len(tr)), n_val=int(len(va)), held_out="уровни a/c первого фолда eval_grouped_splits (seed 1042)")
save_json(conv, f"mlp_convergence_{point}.json")
print(D[D.kind == "ensemble"].round(5).to_string()); print(conv)
