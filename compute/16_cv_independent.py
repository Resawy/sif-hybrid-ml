"""v3, п.4: блочная CV для оценки на перестановках уровней, НЕЗАВИСИМЫХ от подбора гиперпараметров
(models_def.eval_grouped_splits: seeds 1042, 1043; 20 фолдов), все модели; MLP -- ансамбль S0.
Парный тест прямая vs гибрид -- только скорректированный t-тест Надо–Бенжио (Вилкоксон по зависимым фолдам убран).
Запуск: python3 16_cv_independent.py A|C"""
import sys, time, warnings
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train")
tune = load_json(f"tune_{point}.json")


def P(fam, var):
    p = dict(tune[f"{fam}|{var}"]["best_params"])
    if "mlp__hidden_layer_sizes" in p: p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    return p


SPL = eval_grouped_splits(X)
# проверка независимости от разбиений подбора
tuned = grouped_cv(X)
same = sum(any(np.array_equal(np.sort(va), np.sort(tv)) for _, tv in tuned) for _, _, va in SPL)


def run(i, fam, var):
    sch, tr, va = SPL[i]
    m = make_mlp_ens(var, point, P(fam, var)) if fam == "MLP" else make_model(fam, var, point, P(fam, var))
    m.fit(X[tr], Y[tr])
    return dict(fold=i, scheme=sch, model=fam, variant=var, **{f"val_{k}": v for k, v in metrics(Y[va], m.predict(X[va])).items()})


t0 = time.time()
jobs = [(i, f, v) for f in FAMILIES for v in ("direct", "hybrid") for i in range(len(SPL))]
F = pd.DataFrame(Parallel(n_jobs=2)(delayed(run)(*j) for j in jobs))
F = pd.concat([F, pd.DataFrame([dict(fold=i, scheme=s, model="NR", variant="NR",
                                     **{f"val_{k}": v for k, v in metrics(Y[va], Y_NR_point(X[va], point)).items()})
                                for i, (s, _, va) in enumerate(SPL)])], ignore_index=True)
F.to_csv(f"{TAB}/cv_independent_folds_{point}.csv", index=False)
S = F.groupby(["model", "variant"], sort=False).agg(**{f"{c}_{a}": (f"val_{c}", a) for c in ("R2", "RMSE", "MRE", "MaxRE") for a in ("mean", "std")}).reset_index()
S.to_csv(f"{TAB}/cv_independent_summary_{point}.csv", index=False, float_format="%.6g")
n_tr, n_va = len(X) * 4 / 5, len(X) / 5
sig = {}
for fam in FAMILIES:
    a = F[(F.model == fam) & (F.variant == "direct")].sort_values("fold"); b = F[(F.model == fam) & (F.variant == "hybrid")].sort_values("fold")
    r = {}
    for c in ("RMSE", "MRE"):
        d = a[f"val_{c}"].values - b[f"val_{c}"].values; k = len(d)
        tc = d.mean() / np.sqrt((1 / k + n_va / n_tr) * d.var(ddof=1))
        r[f"{c}_diff_mean"] = d.mean(); r[f"{c}_hybrid_better"] = f"{int((d > 0).sum())}/{k}"; r[f"{c}_p_NB"] = 2 * stats.t.sf(abs(tc), k - 1)
    sig[fam] = r
save_json(dict(n_folds=len(SPL), folds_identical_to_tuning=int(same), summary=S.to_dict(orient="records"), significance=sig,
               time_s=time.time() - t0), f"cv_independent_{point}.json")
pd.set_option("display.width", 250)
print("identical folds:", same); print(S.round(5).to_string()); print(pd.DataFrame(sig).T.to_string())
