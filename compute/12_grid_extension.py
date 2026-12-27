"""v2, п.2: проверка границ сетки. Для моделей, у которых выбранное значение лежит на границе сетки
(MLP alpha = 1e-3 -- верхняя граница; GB n_estimators = 1500 -- верхняя граница), сетка расширяется
на один шаг (alpha = 1e-2; n_estimators = 3000) при прочих выбранных параметрах; та же блочная CV,
что при подборе (models_def.grouped_cv, 10 фолдов). Запуск: python3 12_grid_extension.py"""
import warnings
import numpy as np, pandas as pd
from sklearn.model_selection import cross_val_score
from common import *
from models_def import *

warnings.filterwarnings("ignore")
rows = []
for p in ("A", "C"):
    X, Y, _ = get_xy(p, "train")
    t = load_json(f"tune_{p}.json")
    for fam in ("MLP", "GB"):
        for var in ("direct", "hybrid"):
            e = t[f"{fam}|{var}"]; bp = dict(e["best_params"])
            if "mlp__hidden_layer_sizes" in bp: bp["mlp__hidden_layer_sizes"] = tuple(bp["mlp__hidden_layer_sizes"])
            key, new = ("mlp__alpha", 1e-2) if fam == "MLP" else ("n_estimators", 3000)
            edge = 1e-3 if fam == "MLP" else 1500
            if bp[key] != edge:
                continue
            q = dict(bp); q[key] = new
            s = -cross_val_score(make_model(fam, var, p, q), X, Y, cv=grouped_cv(X),
                                 scoring="neg_root_mean_squared_error", n_jobs=2)
            rows.append(dict(point=p, model=fam, variant=var, param=key, chosen=bp[key], extended=new,
                             groupedCV_RMSE_chosen=e["best_cv_rmse"], groupedCV_RMSE_extended=s.mean(),
                             rel_change_pct=(s.mean() / e["best_cv_rmse"] - 1) * 100))
            print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/grid_extension.csv", index=False, float_format="%.6g")
save_json(D.to_dict(orient="records"), "grid_extension.json")
