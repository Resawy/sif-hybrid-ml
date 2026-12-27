"""v3, п.3: диагностика «при 100 % train ошибка гибридной MLP в точке A выше, чем при 50 %».
Гипотезы: (1) эффективная регуляризация в MLPRegressor -- alpha/(2n)*||w||^2, при удвоении n ослабевает вдвое;
(2) ранняя остановка L-BFGS по критерию ftol scipy (абсолютное приращение ~2e-9 при малой функции потерь).
Опыты (точка A, гибрид и прямая, наборы S0-S2): 100 % с alpha*2 (как у 50 %); 50 % (подвыборки rep 0-2) с alpha/2;
фиксируются n_iter_ и итоговая функция потерь. Запуск: python3 22_mlp_100pct_diag.py"""
import warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from common import *
from models_def import *

warnings.filterwarnings("ignore")
point = "A"
X, Y, _ = get_xy(point, "train"); Xt, Yt, _ = get_xy(point, "test")
tune = load_json(f"tune_{point}.json")


def P(var, mult):
    p = dict(tune[f"MLP|{var}"]["best_params"]); p["mlp__hidden_layer_sizes"] = tuple(p["mlp__hidden_layer_sizes"])
    p["mlp__alpha"] = p["mlp__alpha"] * mult; return p


def run(var, frac, k, mult):
    if frac < 1:
        idx = np.random.default_rng(1000 + k).choice(len(X), size=int(round(frac * len(X))), replace=False)
    else:
        idx = np.arange(len(X))
    m = make_mlp_ens(var, point, P(var, mult), SEED_SETS[k]).fit(X[idx], Y[idx])
    ens = m if var == "direct" else m.estimator_
    nets = [q.named_steps["mlp"] for q in ens.members_]
    return dict(variant=var, frac=frac, set=f"S{k}", alpha_mult=mult, **metrics(Yt, m.predict(Xt)),
                n_iter_mean=np.mean([q.n_iter_ for q in nets]), loss_mean=np.mean([q.loss_ for q in nets]))


jobs = [(v, 1.0, k, 2.0) for v in ("direct", "hybrid") for k in range(3)] + [(v, 0.5, k, 0.5) for v in ("direct", "hybrid") for k in range(3)] \
     + [(v, 1.0, k, 1.0) for v in ("hybrid",) for k in range(1)] + [(v, 0.5, k, 1.0) for v in ("hybrid",) for k in range(1)]
D = pd.DataFrame(Parallel(n_jobs=2)(delayed(run)(*j) for j in jobs))
D.to_csv(f"{TAB}/mlp_100pct_diag_A.csv", index=False, float_format="%.6g")
save_json(D.to_dict(orient="records"), "mlp_100pct_diag_A.json")
print(D.groupby(["variant", "frac", "alpha_mult"])[["MRE", "MaxRE", "n_iter_mean", "loss_mean"]].mean().round(6).to_string())
