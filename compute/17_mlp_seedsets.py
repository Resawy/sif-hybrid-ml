"""v3, п.2: устойчивость MLP-ансамбля. 6 независимых наборов сидов по 5 сетей (models_def.SEED_SETS),
прямая и гибридная модели, обучение на полном train, метрики на test; число итераций L-BFGS (n_iter_);
чувствительность к изменению Y_NR на 1 ulp (~1e-16) и к округлению C до 32,8254 (набор S0, гибрид).
Сохраняет прогнозы для иерархического бутстрепа. Запуск: python3 17_mlp_seedsets.py A|C"""
import sys, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sif_nr import Y_NR_point
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
X, Y, _ = get_xy(point, "train"); Xt, Yt, dte = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")


def P(var):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"]); return p


class PerturbedHybrid(HybridRegressor):
    """Гибрид, у которого Y_NR в цели обучения изменён на ulp (np.nextafter) -- проверка хаотичности L-BFGS."""
    def __init__(self, estimator=None, point="A", width=WIDTH, ulp=0):
        super().__init__(estimator, point, width); self.ulp = ulp

    def fit(self, X, y):
        X = np.asarray(X, float); ynr = Y_NR_point(X, self.point, self.width)
        for _ in range(abs(self.ulp)):
            ynr = np.nextafter(ynr, np.inf if self.ulp > 0 else -np.inf)
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y) / ynr)
        return self


def run(tag, var, seeds, mode="normal"):
    if mode.startswith("ulp"):
        m = PerturbedHybrid(SeedEnsemble(base_estimator("MLP").set_params(**P("hybrid")), seeds=seeds), point=point,
                            ulp=int(mode[3:])).fit(X, Y)
    elif mode == "Cround":
        Yr = Y * load_calib()["C"] / 32.8254  # Y при C, округлённой до 32,8254 (как в sif_tool v2)
        m = make_mlp_ens(var, point, P(var), seeds).fit(X, Yr)
    else:
        m = make_mlp_ens(var, point, P(var), seeds).fit(X, Y)
    mp = members_pred(m, Xt, point)
    if mode == "Cround":
        mp = mp * 32.8254 / load_calib()["C"]
    ens = m.estimator_ if var == "hybrid" else m
    return dict(tag=tag, variant=var, mode=mode, seeds=list(seeds), pred=mp.mean(0), members=mp,
                n_iter=[int(q.named_steps["mlp"].n_iter_) for q in ens.members_])


jobs = [(f"S{k}", v, s, "normal") for k, s in enumerate(SEED_SETS) for v in ("direct", "hybrid")]
jobs += [("S0", "hybrid", SEED_SETS[0], "ulp1"), ("S0", "hybrid", SEED_SETS[0], "ulp-1"), ("S0", "hybrid", SEED_SETS[0], "Cround")]
R = Parallel(n_jobs=2)(delayed(run)(*j) for j in jobs)
rows = []
for r in R:
    mm = metrics(Yt, r["pred"]); mem = [metrics(Yt, q) for q in r["members"]]
    rows.append(dict(tag=r["tag"], variant=r["variant"], mode=r["mode"], seeds=str(r["seeds"]), **mm,
                     member_MRE_mean=np.mean([d["MRE"] for d in mem]), member_MaxRE_mean=np.mean([d["MaxRE"] for d in mem]),
                     member_MaxRE_max=np.max([d["MaxRE"] for d in mem]),
                     n_iter_min=min(r["n_iter"]), n_iter_max=max(r["n_iter"]),
                     argmax_geom=int(np.argmax(np.abs(r["pred"] - Yt) / Yt))))
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/mlp_seedsets_{point}.csv", index=False, float_format="%.6g")
np.savez(f"{RES}/mlp_seedsets_pred_{point}.npz", Yt=Yt,
         **{f"{r['tag']}_{r['variant']}_{r['mode']}": r["pred"] for r in R})
N = D[D["mode"] == "normal"]
out = {"rows": D.to_dict(orient="records")}
for v in ("direct", "hybrid"):
    g = N[N.variant == v]
    out[v] = {c: dict(mean=g[c].mean(), std=g[c].std(ddof=1), min=g[c].min(), max=g[c].max()) for c in ("R2", "RMSE", "MRE", "MaxRE")}
d = N[N.variant == "direct"].set_index("tag"); h = N[N.variant == "hybrid"].set_index("tag")
diff = (d.MRE - h.MRE); diffmax = (d.MaxRE - h.MaxRE)
from scipy import stats
out["paired"] = dict(MRE_diff=diff.to_dict(), MRE_diff_mean=diff.mean(), MRE_diff_std=diff.std(ddof=1),
                     hybrid_better_sets=f"{int((diff > 0).sum())}/{len(diff)}", t_p=stats.ttest_1samp(diff, 0).pvalue,
                     MaxRE_diff=diffmax.to_dict(), MaxRE_diff_mean=diffmax.mean(), MaxRE_diff_std=diffmax.std(ddof=1),
                     hybrid_better_sets_MaxRE=f"{int((diffmax > 0).sum())}/{len(diffmax)}")
# иерархический бутстреп: случайный набор сидов (пара прямая/гибрид с одним индексом) + геометрии test
rng = np.random.default_rng(SEED); B = 5000
Pd = np.array([N[(N.variant == "direct") & (N.tag == f"S{k}")].index[0] for k in range(len(SEED_SETS))])
pred = {f"{r['tag']}_{r['variant']}": r["pred"] for r in R if r["mode"] == "normal"}
ed = np.array([np.abs(pred[f"S{k}_direct"] - Yt) / Yt * 100 for k in range(len(SEED_SETS))])
eh = np.array([np.abs(pred[f"S{k}_hybrid"] - Yt) / Yt * 100 for k in range(len(SEED_SETS))])
ks = rng.integers(0, len(SEED_SETS), B); ks2 = rng.integers(0, len(SEED_SETS), B); idx = rng.integers(0, len(Yt), (B, len(Yt)))
bd = np.array([ed[ks[b], idx[b]].mean() - eh[ks2[b], idx[b]].mean() for b in range(B)])
out["hier_bootstrap_MRE_diff"] = dict(mean=bd.mean(), CI95=np.percentile(bd, [2.5, 97.5]), share_hybrid_better=(bd > 0).mean())
save_json(out, f"mlp_seedsets_{point}.json")
pd.set_option("display.width", 250)
print(D[["tag", "variant", "mode", "R2", "RMSE", "MRE", "MaxRE", "member_MRE_mean", "member_MaxRE_max", "n_iter_min", "n_iter_max", "argmax_geom"]].round(4).to_string())
print({k: v for k, v in out.items() if k != "rows"})
