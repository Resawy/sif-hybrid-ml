"""v2, п.1: MLP как ансамбль 5 сетей (random_state = 42, 0, 1, 2, 3; среднее предсказаний; C-порядок).
Блочная CV (те же 30 фолдов, что в 04_evaluate.py) и официальный test для MLP прямой и гибридной;
разброс по сидам (метрики отдельных членов); парный тест прямая vs гибрид; обновление summary/eval/моделей.
Запуск: python3 13_mlp_ensemble.py A|C"""
import sys, time, warnings, joblib
import numpy as np, pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, dtr = get_xy(point, "train"); Xt, Yt, dte = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")


def P(var):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"]); return p


def grouped_splits(col, n_rep=3, n_folds=5):  # копия из 04_evaluate.py (те же фолды)
    lv = np.unique(X[:, col])
    for r in range(n_rep):
        perm = np.random.default_rng(SEED + r).permutation(lv)
        for k in range(n_folds):
            hold = perm[k::n_folds]
            yield np.where(~np.isin(X[:, col], hold))[0], np.where(np.isin(X[:, col], hold))[0]


SPL = [("group_ac", tr, va) for tr, va in grouped_splits(0)] + [("group_at", tr, va) for tr, va in grouped_splits(1)]


def run_fold(i, sch, tr, va):
    rows = []
    for var in ("direct", "hybrid"):
        m = make_mlp_ens(var, point, P(var)).fit(X[tr], Y[tr])
        mp = members_pred(m, X[va], point)
        mm = [metrics(Y[va], q) for q in mp]
        rows.append(dict(fold=i, scheme=sch, variant=var, **{f"val_{k}": v for k, v in metrics(Y[va], mp.mean(0)).items()},
                         **{f"member_{k}_mean": np.mean([d[k] for d in mm]) for k in ("RMSE", "MRE", "MaxRE")},
                         train_RMSE=metrics(Y[tr], m.predict(X[tr]))["RMSE"]))
    return rows


t0 = time.time()
F = pd.DataFrame([r for rr in Parallel(n_jobs=2)(delayed(run_fold)(i, s, tr, va) for i, (s, tr, va) in enumerate(SPL)) for r in rr])
F.to_csv(f"{TAB}/mlp_ens_groupedcv_folds_{point}.csv", index=False)
print("CV", f"{time.time() - t0:.0f}s", flush=True)

# полный train -> test
models = joblib.load(f"{CD}/models/models_{point}.joblib")
res = {}
preds = {}
for var in ("direct", "hybrid"):
    m = make_mlp_ens(var, point, P(var)).fit(X, Y)
    models[f"MLP|{var}"] = m
    mp = members_pred(m, Xt, point); preds[var] = mp.mean(0)
    mem = pd.DataFrame([metrics(Yt, q) for q in mp]); mem["seed"] = ENS_SEEDS
    g = F[F.variant == var]
    res[var] = dict(test_ensemble=metrics(Yt, preds[var]), fulltrain_ensemble=metrics(Y, m.predict(X)),
                    test_members=mem.to_dict(orient="records"),
                    test_members_mean={c: mem[c].mean() for c in ("R2", "RMSE", "MRE", "MaxRE")},
                    test_members_std={c: mem[c].std() for c in ("R2", "RMSE", "MRE", "MaxRE")},
                    grouped={c: dict(mean=g[f"val_{c}"].mean(), std=g[f"val_{c}"].std(ddof=1)) for c in ("R2", "MAE", "RMSE", "MRE", "MaxRE")},
                    grouped_member_mean={c: g[f"member_{c}_mean"].mean() for c in ("RMSE", "MRE", "MaxRE")},
                    group_ac_MRE=g[g.scheme == "group_ac"].val_MRE.mean(), group_at_MRE=g[g.scheme == "group_at"].val_MRE.mean())
joblib.dump(models, f"{CD}/models/models_{point}.joblib")

# значимость
a = F[F.variant == "direct"].sort_values("fold"); b = F[F.variant == "hybrid"].sort_values("fold")
n_tr = len(X) * 4 / 5; n_va = len(X) / 5
sig = {}
for c in ("RMSE", "MRE"):
    d = a[f"val_{c}"].values - b[f"val_{c}"].values; k = len(d)
    tc = d.mean() / np.sqrt((1 / k + n_va / n_tr) * d.var(ddof=1))
    sig[f"gcv_{c}_diff_direct_minus_hybrid_mean"] = d.mean(); sig[f"gcv_{c}_hybrid_better_folds"] = f"{int((d > 0).sum())}/{k}"
    sig[f"gcv_{c}_p_nadeau_bengio"] = 2 * stats.t.sf(abs(tc), k - 1); sig[f"gcv_{c}_p_wilcoxon"] = stats.wilcoxon(d).pvalue
rng = np.random.default_rng(SEED); idx = rng.integers(0, len(Yt), size=(5000, len(Yt)))
ed = np.abs(preds["direct"] - Yt); eh = np.abs(preds["hybrid"] - Yt)
dr = np.sqrt((ed[idx] ** 2).mean(1)) - np.sqrt((eh[idx] ** 2).mean(1))
dm = (ed / Yt * 100)[idx].mean(1) - (eh / Yt * 100)[idx].mean(1)
sig.update(test_RMSE_diff_direct_minus_hybrid=float(np.sqrt((ed ** 2).mean()) - np.sqrt((eh ** 2).mean())),
           test_RMSE_diff_CI95=np.percentile(dr, [2.5, 97.5]), test_MRE_diff_direct_minus_hybrid=float((ed / Yt).mean() * 100 - (eh / Yt).mean() * 100),
           test_MRE_diff_CI95=np.percentile(dm, [2.5, 97.5]), test_wilcoxon_abs_err_p=stats.wilcoxon(ed, eh).pvalue)
res["significance"] = sig

# обновление summary_*.csv, test_predictions_*.csv, eval_*.json
S = pd.read_csv(f"{TAB}/summary_{point}.csv")
T = pd.read_csv(f"{TAB}/test_predictions_{point}.csv")
cb_out = dte["c/b"].values > 0.4 + 1e-9; ac_out = dte["a/c"].values > 2 + 1e-9
for var in ("direct", "hybrid"):
    i = S.index[(S.model == "MLP") & (S.variant == var)][0]
    T[f"MLP1seed_{var}"] = T[f"MLP_{var}"]; T[f"MLP_{var}"] = preds[var]
    for c, v in res[var]["test_ensemble"].items(): S.loc[i, f"test_{c}"] = v
    for c, v in res[var]["fulltrain_ensemble"].items(): S.loc[i, f"fulltrain_{c}"] = v
    for c in ("R2", "MAE", "RMSE", "MRE", "MaxRE"):
        S.loc[i, f"grouped_{c}_mean"] = res[var]["grouped"][c]["mean"]; S.loc[i, f"grouped_{c}_std"] = res[var]["grouped"][c]["std"]
    S.loc[i, "group_ac_MRE_mean"] = res[var]["group_ac_MRE"]; S.loc[i, "group_at_MRE_mean"] = res[var]["group_at_MRE"]
    for zone, msk in (("at_le_0.8", dte["a/t"].values <= 0.8), ("at_gt_0.8", dte["a/t"].values > 0.8), ("cb_0.45", cb_out),
                      ("ac_2.025", ac_out), ("inside_train_box", ~cb_out & ~ac_out)):
        mm = metrics(Yt[msk], preds[var][msk])
        S.loc[i, f"test_{zone}_MRE"] = mm["MRE"]; S.loc[i, f"test_{zone}_MaxRE"] = mm["MaxRE"]; S.loc[i, f"test_{zone}_RMSE"] = mm["RMSE"]
    S.loc[i, "mlp_note"] = "v2: ансамбль 5 сидов (блочная CV, test, fulltrain); случайная CV 5x5 -- одна сеть (seed 42)"
S.to_csv(f"{TAB}/summary_{point}.csv", index=False, float_format="%.6g")
T.to_csv(f"{TAB}/test_predictions_{point}.csv", index=False)
E = load_json(f"eval_{point}.json")
E["summary"] = S.to_dict(orient="records"); E["significance"]["MLP_v1_single_seed"] = E["significance"].get("MLP")
E["significance"]["MLP"] = sig
Sd = S[S.variant == "direct"].sort_values("grouped_RMSE_mean"); Sh = S[S.variant == "hybrid"].sort_values("grouped_RMSE_mean")
E["best"] = dict(direct=Sd.model.iloc[0], hybrid=Sh.model.iloc[0])
E["mlp_ensemble_v2"] = {k: v for k, v in res.items() if k != "significance"}
save_json(E, f"eval_{point}.json"); save_json(res, f"mlp_ensemble_{point}.json")
for var in ("direct", "hybrid"):
    print(var, "grouped", {c: round(res[var]["grouped"][c]["mean"], 5) for c in ("RMSE", "MRE", "MaxRE")},
          "test", {k: round(v, 5) for k, v in res[var]["test_ensemble"].items()},
          "members", {c: (round(res[var]["test_members_mean"][c], 4), round(res[var]["test_members_std"][c], 4)) for c in ("MRE", "MaxRE")})
print(pd.Series(sig).to_string()); print(E["best"])
