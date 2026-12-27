"""Шаг 4б: оценка моделей с выбранными гиперпараметрами: повторная 5x5 k-fold CV на train,
метрики на train (контроль переобучения), официальный test, статистическая значимость прямой vs гибрид.
Запуск: python3 04_evaluate.py A|C|max"""
import sys, time, warnings, joblib
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedKFold
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, dtr = get_xy(point, "train")
Xt, Yt, dte = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")


def params_of(fam, variant):
    p = dict(tune[f"{fam}|{variant}"]["best_params"])
    if "mlp__hidden_layer_sizes" in p: p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    return p


KEYS = [(f, v) for f in FAMILIES for v in ("direct", "hybrid")]


def run_fold(i, tr, va):
    rows = []
    rows.append(dict(fold=i, model="NR", variant="NR", **{f"val_{k}": v for k, v in metrics(Y[va], Y_NR_point(X[va], point)).items()},
                     **{f"train_{k}": v for k, v in metrics(Y[tr], Y_NR_point(X[tr], point)).items()}))
    for fam, var in KEYS:
        m = make_model(fam, var, point, params_of(fam, var)).fit(X[tr], Y[tr])
        rows.append(dict(fold=i, model=fam, variant=var,
                         **{f"val_{k}": v for k, v in metrics(Y[va], m.predict(X[va])).items()},
                         **{f"train_{k}": v for k, v in metrics(Y[tr], m.predict(X[tr])).items()}))
    return rows


def grouped_splits(col, n_rep=3, n_folds=5):
    """Блочная CV: целые уровни параметра (a/c или a/t) исключаются из обучения -- имитирует прогноз
    между узлами сетки, как в официальном test (случайная k-fold на регулярной сетке оставляет соседей)."""
    lv = np.unique(X[:, col])
    for r in range(n_rep):
        perm = np.random.default_rng(SEED + r).permutation(lv)
        for k in range(n_folds):
            hold = perm[k::n_folds]
            va = np.where(np.isin(X[:, col], hold))[0]; tr = np.where(~np.isin(X[:, col], hold))[0]
            yield tr, va


t0 = time.time()
rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
SPL = [("random", tr, va) for tr, va in rkf.split(X)] + [("group_ac", tr, va) for tr, va in grouped_splits(0)] + \
      [("group_at", tr, va) for tr, va in grouped_splits(1)]
out = Parallel(n_jobs=2)(delayed(run_fold)(i, tr, va) for i, (_, tr, va) in enumerate(SPL))
F = pd.DataFrame([r for rr in out for r in rr])
F["scheme"] = F.fold.map({i: s for i, (s, _, _) in enumerate(SPL)})
F["scheme2"] = F.scheme.where(F.scheme == "random", "grouped")
F.to_csv(f"{TAB}/cv5x5_folds_{point}.csv", index=False)
print("CV done", f"{time.time() - t0:.0f}s", flush=True)

# ---- сводка CV ----
mcols = ["R2", "MAE", "RMSE", "MRE", "MaxRE"]
summ = []
for (mod, var), g0 in F.groupby(["model", "variant"], sort=False):
    r = dict(model=mod, variant=var)
    g = g0[g0.scheme == "random"]
    for c in mcols:
        r[f"cv_{c}_mean"] = g[f"val_{c}"].mean(); r[f"cv_{c}_std"] = g[f"val_{c}"].std(ddof=1)
        r[f"trainfold_{c}_mean"] = g[f"train_{c}"].mean()
    for sch in ("group_ac", "group_at", "grouped"):
        g = g0[(g0.scheme == sch) | (g0.scheme2 == sch)]
        for c in mcols:
            r[f"{sch}_{c}_mean"] = g[f"val_{c}"].mean(); r[f"{sch}_{c}_std"] = g[f"val_{c}"].std(ddof=1)
    summ.append(r)
S = pd.DataFrame(summ)

# ---- полное обучение на train и официальный test ----
preds = {"NR": Y_NR_point(Xt, point)}
preds_train = {"NR": Y_NR_point(X, point)}
models = {}
for fam, var in KEYS:
    m = make_model(fam, var, point, params_of(fam, var)).fit(X, Y)
    models[f"{fam}|{var}"] = m
    preds[f"{fam}|{var}"] = m.predict(Xt); preds_train[f"{fam}|{var}"] = m.predict(X)
joblib.dump(models, f"{CD}/models/models_{point}.joblib")
pd.DataFrame({k.replace("|", "_"): v for k, v in preds.items()} | {"Y_true": Yt, **{f: dte[f] for f in FEATS}}).to_csv(
    f"{TAB}/test_predictions_{point}.csv", index=False)
cb_out = dte["c/b"].values > 0.4 + 1e-9
ac_out = dte["a/c"].values > 2.0 + 1e-9
inside = ~cb_out & ~ac_out
for i, r in S.iterrows():
    k = "NR" if r.model == "NR" else f"{r.model}|{r.variant}"
    for c, v in metrics(Yt, preds[k]).items(): S.loc[i, f"test_{c}"] = v
    for c, v in metrics(Y, preds_train[k]).items(): S.loc[i, f"fulltrain_{c}"] = v
    for zone, msk in (("at_le_0.8", dte["a/t"].values <= 0.8), ("at_gt_0.8", dte["a/t"].values > 0.8),
                      ("cb_0.45", cb_out), ("ac_2.025", ac_out), ("inside_train_box", inside)):
        mm = metrics(Yt[msk], preds[k][msk])
        S.loc[i, f"test_{zone}_MRE"] = mm["MRE"]; S.loc[i, f"test_{zone}_MaxRE"] = mm["MaxRE"]
        S.loc[i, f"test_{zone}_RMSE"] = mm["RMSE"]; S.loc[i, f"test_{zone}_n"] = int(msk.sum())
S.to_csv(f"{TAB}/summary_{point}.csv", index=False, float_format="%.6g")

# ---- значимость: прямой vs гибрид ----
n_tr = len(X) * 4 / 5; n_va = len(X) / 5
sig = {}
rng = np.random.default_rng(SEED)
B = 5000
idx = rng.integers(0, len(Yt), size=(B, len(Yt)))
for fam in FAMILIES:
  r = {}
  for sch in ("random", "grouped"):
    a = F[(F.model == fam) & (F.variant == "direct") & (F.scheme2 == sch)].sort_values("fold")
    b = F[(F.model == fam) & (F.variant == "hybrid") & (F.scheme2 == sch)].sort_values("fold")
    # для блочной CV доля проверки также ~1/5
    for c in ("RMSE", "MRE"):
        d = a[f"val_{c}"].values - b[f"val_{c}"].values  # >0: гибрид лучше
        k = len(d); var = d.var(ddof=1)
        tcorr = d.mean() / np.sqrt((1 / k + n_va / n_tr) * var) if var > 0 else np.inf
        p_nb = 2 * stats.t.sf(abs(tcorr), k - 1)
        pre = "cv" if sch == "random" else "gcv"
        r[f"{pre}_{c}_diff_direct_minus_hybrid_mean"] = d.mean()
        r[f"{pre}_{c}_hybrid_better_folds"] = f"{int((d > 0).sum())}/{k}"
        r[f"{pre}_{c}_p_nadeau_bengio"] = p_nb
        r[f"{pre}_{c}_p_wilcoxon"] = stats.wilcoxon(d).pvalue
  ed = np.abs(preds[f"{fam}|direct"] - Yt); eh = np.abs(preds[f"{fam}|hybrid"] - Yt)
  dr = np.sqrt((ed[idx] ** 2).mean(1)) - np.sqrt((eh[idx] ** 2).mean(1))
  rd = (ed / Yt * 100); rh = (eh / Yt * 100)
  dm = rd[idx].mean(1) - rh[idx].mean(1)
  r["test_RMSE_diff_direct_minus_hybrid"] = float(np.sqrt((ed ** 2).mean()) - np.sqrt((eh ** 2).mean()))
  r["test_RMSE_diff_CI95"] = np.percentile(dr, [2.5, 97.5])
  r["test_RMSE_boot_share_hybrid_better"] = float((dr > 0).mean())
  r["test_MRE_diff_direct_minus_hybrid"] = float(rd.mean() - rh.mean())
  r["test_MRE_diff_CI95"] = np.percentile(dm, [2.5, 97.5])
  r["test_wilcoxon_abs_err_p"] = stats.wilcoxon(ed, eh).pvalue
  sig[fam] = r
# лучшие -- по RMSE блочной CV (только train); по случайной CV -- для справки
Sd = S[S.variant == "direct"].sort_values("grouped_RMSE_mean"); Sh = S[S.variant == "hybrid"].sort_values("grouped_RMSE_mean")
best = dict(direct=Sd.model.iloc[0], hybrid=Sh.model.iloc[0])
best_random_cv = dict(direct=S[S.variant == "direct"].sort_values("cv_RMSE_mean").model.iloc[0],
                      hybrid=S[S.variant == "hybrid"].sort_values("cv_RMSE_mean").model.iloc[0])
# сравнение лучших прямой и гибридной (могут быть разные семейства), блочная CV
a = F[(F.model == best["direct"]) & (F.variant == "direct") & (F.scheme2 == "grouped")].sort_values("fold")
b = F[(F.model == best["hybrid"]) & (F.variant == "hybrid") & (F.scheme2 == "grouped")].sort_values("fold")
d = a.val_RMSE.values - b.val_RMSE.values; k = len(d)
tcorr = d.mean() / np.sqrt((1 / k + n_va / n_tr) * d.var(ddof=1))
ed = np.abs(preds[f"{best['direct']}|direct"] - Yt); eh = np.abs(preds[f"{best['hybrid']}|hybrid"] - Yt)
dr = np.sqrt((ed[idx] ** 2).mean(1)) - np.sqrt((eh[idx] ** 2).mean(1))
sig["best_direct_vs_best_hybrid"] = dict(direct=best["direct"], hybrid=best["hybrid"], gcv_RMSE_diff=d.mean(),
                                         gcv_p_nadeau_bengio=2 * stats.t.sf(abs(tcorr), k - 1),
                                         gcv_p_wilcoxon=stats.wilcoxon(d).pvalue, gcv_hybrid_better_folds=f"{int((d > 0).sum())}/{k}",
                                         test_RMSE_diff_CI95=np.percentile(dr, [2.5, 97.5]),
                                         test_wilcoxon_abs_err_p=stats.wilcoxon(ed, eh).pvalue)
save_json(dict(summary=S.to_dict(orient="records"), significance=sig, best=best, best_random_cv=best_random_cv,
               n_train=len(X), n_test=len(Xt)), f"eval_{point}.json")
pd.set_option("display.width", 250)
print(S[["model", "variant", "cv_R2_mean", "cv_RMSE_mean", "cv_RMSE_std", "cv_MRE_mean", "cv_MaxRE_mean",
         "group_ac_MRE_mean", "group_at_MRE_mean", "grouped_RMSE_mean", "grouped_MRE_mean",
         "trainfold_RMSE_mean", "test_R2", "test_RMSE", "test_MRE", "test_MaxRE", "test_cb_0.45_MRE"]].round(5).to_string())
print(best); print(pd.DataFrame(sig).T.to_string())
