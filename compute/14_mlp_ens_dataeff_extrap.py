"""v2, п.1: эффективность по данным и экстраполяция для MLP-ансамбля (5 сидов); те же подвыборки и сценарии,
что в 05_data_efficiency.py и 06_extrapolation.py; строки MLP в таблицах заменяются (одиночная сеть
сохраняется с model = 'MLP1seed'). Запуск: python3 14_mlp_ens_dataeff_extrap.py A|C"""
import sys, warnings, joblib
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train"); Xt, Yt, dte = get_xy(point, "test")
Xall = np.r_[X, Xt]; Yall = np.r_[Y, Yt]
tune = load_json(f"tune_{point}.json")
inside = (dte["c/b"].values <= 0.4 + 1e-9) & (dte["a/c"].values <= 2 + 1e-9)


def P(var):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"]); return p


FRACS = [0.02, 0.05, 0.10, 0.20, 0.50, 1.00]
REPS = {0.02: 10, 0.05: 10, 0.10: 10, 0.20: 10, 0.50: 5, 1.00: 1}


def run(frac, rep):
    rng = np.random.default_rng(1000 + rep)
    n = max(int(round(frac * len(X))), 10)
    idx = rng.choice(len(X), size=n, replace=False) if frac < 1 else np.arange(len(X))
    rows = []
    for var in ("direct", "hybrid"):
        m = make_mlp_ens(var, point, P(var)).fit(X[idx], Y[idx])
        mp = members_pred(m, Xt, point); p = mp.mean(0)
        mm = metrics(Yt, p); mi = metrics(Yt[inside], p[inside])
        rows.append(dict(frac=frac, rep=rep, n_train=n, model="MLP", variant=var, **mm, MRE_inside=mi["MRE"],
                         MaxRE_inside=mi["MaxRE"], RMSE_inside=mi["RMSE"],
                         member_MRE_mean=np.mean([metrics(Yt, q)["MRE"] for q in mp]),
                         member_MRE_std=np.std([metrics(Yt, q)["MRE"] for q in mp], ddof=1)))
    return rows


R = Parallel(n_jobs=2)(delayed(run)(f, r) for f in FRACS for r in range(REPS[f]))
Dn = pd.DataFrame([x for rr in R for x in rr])
D = pd.read_csv(f"{TAB}/data_efficiency_raw_{point}.csv")
D.loc[D.model == "MLP", "model"] = "MLP1seed"
D = pd.concat([D[D.model != "MLP"], Dn], ignore_index=True)
D.to_csv(f"{TAB}/data_efficiency_raw_{point}.csv", index=False)
agg = D.groupby(["model", "variant", "frac", "n_train"]).agg(
    RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), MRE_mean=("MRE", "mean"), MRE_std=("MRE", "std"),
    MaxRE_mean=("MaxRE", "mean"), R2_mean=("R2", "mean"), MRE_inside_mean=("MRE_inside", "mean"),
    member_MRE_mean=("member_MRE_mean", "mean"), member_MRE_seed_std=("member_MRE_std", "mean")).reset_index()
agg.to_csv(f"{TAB}/data_efficiency_{point}.csv", index=False, float_format="%.5g")
J = load_json(f"data_efficiency_{point}.json"); J["table"] = agg.to_dict(orient="records"); save_json(J, f"data_efficiency_{point}.json")
print(agg[agg.model == "MLP"][["variant", "frac", "MRE_mean", "MRE_std", "MaxRE_mean", "member_MRE_mean", "member_MRE_seed_std"]].round(3).to_string(), flush=True)

# экстраполяция
models = joblib.load(f"{CD}/models/models_{point}.joblib")
rows = []
for zone, msk in (("test c/b=0.45", dte["c/b"].values > 0.4 + 1e-9), ("test a/c=2.025", dte["a/c"].values > 2 + 1e-9)):
    for var in ("direct", "hybrid"):
        rows.append(dict(scenario=zone, model="MLP", variant=var, n_eval=int(msk.sum()), **metrics(Yt[msk], models[f"MLP|{var}"].predict(Xt[msk]))))
SCEN = [("train a/t<=0.6 -> a/t>0.6", 1, 0.6), ("train c/b<=0.2 -> c/b>0.2", 2, 0.2), ("train a/c<=1.5 -> a/c>1.5", 0, 1.5)]


def run2(name, j, thr, var):
    tr = X[:, j] <= thr + 1e-9; ev = Xall[:, j] > thr + 1e-9
    m = make_mlp_ens(var, point, P(var)).fit(X[tr], Y[tr])
    return dict(scenario=name, model="MLP", variant=var, n_train=int(tr.sum()), n_eval=int(ev.sum()), **metrics(Yall[ev], m.predict(Xall[ev])))


rows += Parallel(n_jobs=2)(delayed(run2)(n, j, t, v) for n, j, t in SCEN for v in ("direct", "hybrid"))
E = pd.read_csv(f"{TAB}/extrapolation_{point}.csv")
E.loc[E.model == "MLP", "model"] = "MLP1seed"
E = pd.concat([E, pd.DataFrame(rows)], ignore_index=True)
E.to_csv(f"{TAB}/extrapolation_{point}.csv", index=False, float_format="%.5g")
save_json(E.to_dict(orient="records"), f"extrapolation_{point}.json")
print(E[E.model.isin(["MLP", "NR"])].pivot_table(index=["model", "variant"], columns="scenario", values="MRE").round(3).to_string())
print(E[E.model.isin(["MLP", "NR"])].pivot_table(index=["model", "variant"], columns="scenario", values="MaxRE").round(2).to_string())
