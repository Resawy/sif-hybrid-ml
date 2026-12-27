"""Шаг 4а: подбор гиперпараметров (GridSearchCV / RandomizedSearchCV, только train).
CV -- блочная: 5 фолдов по уровням a/c + 5 фолдов по уровням a/t (models_def.grouped_cv), т.к. случайная
k-fold на регулярной сетке SIFBench оставляет в обучении соседние узлы и завышает точность деревьев
(см. results/randomcv_tuning).
Запуск: python3 03_tune.py A|C|max"""
import sys, time, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train")
res = {}
for fam in FAMILIES:
    for variant in ("direct", "hybrid"):
        t0 = time.time()
        est = make_model(fam, variant, point)
        pre = "" if variant == "direct" else "estimator__"
        grid = {pre + k: v for k, v in GRIDS[fam].items()}
        if fam == "MLP":
            gs = RandomizedSearchCV(est, grid, n_iter=MLP_NITER, cv=grouped_cv(X), scoring="neg_root_mean_squared_error",
                                    n_jobs=2, random_state=SEED, refit=False)
        else:
            gs = GridSearchCV(est, grid, cv=grouped_cv(X), scoring="neg_root_mean_squared_error", n_jobs=2, refit=False)
        gs.fit(X, Y)
        best = {k[len(pre):]: v for k, v in gs.best_params_.items()}
        res[f"{fam}|{variant}"] = dict(best_params=best, best_cv_rmse=-gs.best_score_,
                                       best_cv_rmse_std=float(gs.cv_results_["std_test_score"][gs.best_index_]),
                                       n_candidates=len(gs.cv_results_["params"]), time_s=time.time() - t0)
        cvr = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        cvr.to_csv(f"{TAB}/tune_{point}_{fam}_{variant}.csv", index=False)
        print(point, fam, variant, best, round(-gs.best_score_, 5), f"{time.time() - t0:.0f}s", flush=True)
        save_json(res, f"tune_{point}.json")
