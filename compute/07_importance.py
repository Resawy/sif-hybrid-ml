"""Шаг 6: важность признаков.
MDI (Mean Decrease in Impurity, feature_importances_ sklearn, нормирована: сумма = 1) -- по модели,
обученной на полном train; для гибрида MDI относится к модели поправки (цель Y_corr = Y/Y_NR).
Permutation importance -- на официальном test, 30 перестановок, метрика RMSE по Y (рост RMSE при
перемешивании признака), для гибрида -- сквозной прогноз Y_hyb = Y_NR*Y_corr и отдельно модель поправки.
Запуск: python3 07_importance.py A|C"""
import sys, warnings, joblib
import numpy as np, pandas as pd
from sklearn.inspection import permutation_importance
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
Xt, Yt, _ = get_xy(point, "test")
models = joblib.load(f"{CD}/models/models_{point}.joblib")
ev = load_json(f"eval_{point}.json")
best = ev["best"]
rows = []
for k, m in models.items():
    fam, var = k.split("|")
    est = m.estimator_ if var == "hybrid" else m
    if fam in ("DT", "RF", "GB"):
        mdi = est.feature_importances_
        for f, v in zip(FEATS, mdi):
            rows.append(dict(model=fam, variant=var, method="MDI (train)", target="Y_corr" if var == "hybrid" else "Y",
                             feature=f, mean=v, std=np.nan))
        if fam == "RF":  # разброс MDI по деревьям леса
            per = np.array([t.feature_importances_ for t in est.estimators_])
            for i, f in enumerate(FEATS):
                rows[-3 + i]["std"] = per[:, i].std()
    if fam in ("RF", "GB", "MLP") or k in (f"{best['direct']}|direct", f"{best['hybrid']}|hybrid"):
        pi = permutation_importance(m, Xt, Yt, scoring="neg_root_mean_squared_error", n_repeats=30, random_state=SEED, n_jobs=2)
        for i, f in enumerate(FEATS):
            rows.append(dict(model=fam, variant=var, method="permutation (test)", target="Y",
                             feature=f, mean=pi.importances_mean[i], std=pi.importances_std[i]))
        if var == "hybrid":
            yc = Yt / Y_NR_point(Xt, point)
            pi = permutation_importance(est, Xt, yc, scoring="neg_root_mean_squared_error", n_repeats=30, random_state=SEED, n_jobs=2)
            for i, f in enumerate(FEATS):
                rows.append(dict(model=fam, variant=var, method="permutation (test)", target="Y_corr",
                                 feature=f, mean=pi.importances_mean[i], std=pi.importances_std[i]))
D = pd.DataFrame(rows)
# доли (нормировка на сумму) для permutation
D["share"] = D.groupby(["model", "variant", "method", "target"])["mean"].transform(lambda s: s / s.sum())
D.to_csv(f"{TAB}/importance_{point}.csv", index=False, float_format="%.5g")
save_json(dict(best=best, rows=D.to_dict(orient="records")), f"importance_{point}.json")
pd.set_option("display.width", 200)
print(D.pivot_table(index=["model", "variant", "method", "target"], columns="feature", values="share").round(3).to_string())
print(D.pivot_table(index=["model", "variant", "method", "target"], columns="feature", values="mean").round(5).to_string())
