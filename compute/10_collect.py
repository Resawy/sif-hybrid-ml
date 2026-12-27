"""Шаг 10: сводка всех чисел в results.json и итоговые таблицы tables/*.csv."""
import json, glob, os
import numpy as np, pandas as pd
from common import *
from models_def import GRIDS, MLP_NITER, FAMILIES, NAMES_RU

R = {}
for f in sorted(glob.glob(f"{RES}/*.json")):
    R[os.path.basename(f)[:-5]] = load_json(os.path.basename(f))
R["_sources"] = {
    "nr_calibration": "01_nr_calibration.py", "calibration": "01_nr_calibration.py", "original_repro": "02_original_repro.py",
    "tune_*": "03_tune.py", "eval_*": "04_evaluate.py", "data_efficiency_*": "05_data_efficiency.py",
    "extrapolation_*": "06_extrapolation.py", "importance_*": "07_importance.py", "trends_*": "08_trends.py", "mlp_seeds_*": "04c_mlp_seeds.py", "grid_extension": "12_grid_extension.py",
    "mlp_ensemble_*": "13_mlp_ensemble.py (v2)", "data_efficiency_*/extrapolation_* (строки MLP)": "14_mlp_ens_dataeff_extrap.py (v2)",
    "tool_check": "11_check_tool.py", "nr_scale_free": "15_nr_scale_free.py (v3)", "cv_independent_*": "16_cv_independent.py (v3)",
    "mlp_seedsets_*": "17_mlp_seedsets.py (v3)", "data_efficiency_* (MLP, v3)": "18_mlp_dataeff_v3.py", "mlp_convergence_*": "19_mlp_convergence.py (v3)",
    "extrapolation_hybrid_vs_direct": "20_extrap_hybrid_vs_direct.py (v3)", "cv_vs_test_subsets": "21_cv_vs_test.py (v3)"}
with open(f"{CD}/results.json", "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)

# таблица гиперпараметров (v3: включая фиксированные параметры)
FIXED = {"DT": "criterion=squared_error; random_state=42",
         "RF": "n_estimators=300; criterion=squared_error; bootstrap=True; random_state=42",
         "GB": "loss=squared_error; random_state=42",
         "MLP": "Pipeline(StandardScaler, MLPRegressor); solver=lbfgs; max_iter=3000; tol=1e-8; max_fun=15000; "
                "ансамбль 5 сетей, random_state набора S0 = (42, 0, 1, 2, 3), прогноз -- среднее; входы в C-порядке; "
                "1 поток BLAS (threadpoolctl); подбор гиперпараметров -- для одиночной сети (random_state=42)"}
rows = []
for p in ("A", "C"):
    t = load_json(f"tune_{p}.json")
    for fam in FAMILIES:
        for v in ("direct", "hybrid"):
            e = t[f"{fam}|{v}"]
            rows.append(dict(point=p, model=fam, variant=v,
                             search=("RandomizedSearchCV, n_iter=%d" % MLP_NITER) if fam == "MLP" else "GridSearchCV",
                             grid="; ".join(f"{k}={v_}" for k, v_ in GRIDS[fam].items()),
                             chosen="; ".join(f"{k}={v_}" for k, v_ in e["best_params"].items()),
                             groupedCV_RMSE=e["best_cv_rmse"], n_candidates=e["n_candidates"],
                             fixed=FIXED[fam]))
pd.DataFrame(rows).to_csv(f"{TAB}/hyperparameters.csv", index=False, float_format="%.5g")

# основные таблицы результатов
for p in ("A", "C"):
    S = pd.read_csv(f"{TAB}/summary_{p}.csv")
    T = pd.DataFrame({"model": S.model, "variant": S.variant})
    for pre, nm in (("cv", "CV5x5"), ("grouped", "блочн.CV")):
        for c in ("R2", "RMSE", "MRE", "MaxRE"):
            d = 4 if c == "R2" else (5 if c == "RMSE" else 3)
            T[f"{nm} {c}"] = [f"{m:.{d}f} ± {s:.{d}f}" for m, s in zip(S[f"{pre}_{c}_mean"], S[f"{pre}_{c}_std"])]
    T["train(5x5) RMSE"] = S.trainfold_RMSE_mean.map(lambda x: f"{x:.5f}")
    for c in ("R2", "MAE", "RMSE", "MRE", "MaxRE"):
        T[f"test {c}"] = S[f"test_{c}"]
    T["test MRE a/t<=0.8"] = S["test_at_le_0.8_MRE"]; T["test MRE a/t>0.8"] = S["test_at_gt_0.8_MRE"]
    T["test MRE c/b=0.45"] = S["test_cb_0.45_MRE"]; T["test MRE a/c=2.025"] = S["test_ac_2.025_MRE"]
    # v3: блочная CV на разбиениях, независимых от подбора (16_cv_independent.py)
    CI = pd.read_csv(f"{TAB}/cv_independent_summary_{p}.csv")
    for c in ("R2", "RMSE", "MRE", "MaxRE"):
        d = 4 if c == "R2" else (5 if c == "RMSE" else 3)
        T[f"блочн.CV v3 {c}"] = [(lambda r: f"{r[c + '_mean'].iloc[0]:.{d}f} ± {r[c + '_std'].iloc[0]:.{d}f}")(CI[(CI.model == m) & (CI.variant == v)])
                                 for m, v in zip(S.model, S.variant)]
    # v3: MLP на test -- среднее ± std по 6 наборам сидов (17_mlp_seedsets.py)
    SS = load_json(f"mlp_seedsets_{p}.json")
    for c in ("R2", "RMSE", "MRE", "MaxRE"):
        T[f"test {c} (MLP: 6 наборов)"] = T[f"test {c}"].map(lambda x: f"{x:.5g}")
        for v in ("direct", "hybrid"):
            i = T.index[(T.model == "MLP") & (T.variant == v)][0]
            T.loc[i, f"test {c} (MLP: 6 наборов)"] = f"{SS[v][c]['mean']:.5g} ± {SS[v][c]['std']:.2g}"
    T.to_csv(f"{TAB}/main_results_{p}.csv", index=False, float_format="%.5g")
print("ok")
