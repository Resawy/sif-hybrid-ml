"""v3, п.3 (справочно): уточнение сетки alpha MLP между 1e-3 и 1e-2 по той же блочной CV подбора (grouped_cv, одиночная сеть
random_state = 42, как при подборе). Результат в основные расчёты НЕ переносится (см. README). Запуск: python3 23_alpha_refine_check.py"""
import warnings
import numpy as np, pandas as pd
from sklearn.model_selection import cross_val_score
from common import *
from models_def import *

warnings.filterwarnings("ignore")
rows = []
for p in ("A", "C"):
    X, Y, _ = get_xy(p, "train"); t = load_json(f"tune_{p}.json")
    for var in ("direct", "hybrid"):
        bp = dict(t[f"MLP|{var}"]["best_params"]); bp["mlp__hidden_layer_sizes"] = tuple(bp["mlp__hidden_layer_sizes"])
        for mult in (1.0, 2.0, 5.0):
            q = dict(bp); q["mlp__alpha"] = bp["mlp__alpha"] * mult
            s = -cross_val_score(make_model("MLP", var, p, q), X, Y, cv=grouped_cv(X), scoring="neg_root_mean_squared_error", n_jobs=2)
            rows.append(dict(point=p, variant=var, alpha=q["mlp__alpha"], groupedCV_RMSE=s.mean())); print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/mlp_alpha_refine.csv", index=False, float_format="%.6g"); save_json(D.to_dict(orient="records"), "mlp_alpha_refine.json")
