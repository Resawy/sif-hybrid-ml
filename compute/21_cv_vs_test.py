"""v3, п.4: почему блочная CV занижает ошибку относительно test. Метрики test по подмножествам:
все; без c/b = 0,45; внутри области обучения (c/b <= 0,4, a/c <= 2); внутри области и a/t <= 0,8; узел a/c = 1,0;
сравнение с независимой блочной CV (16_cv_independent.py). MLP -- среднее по 6 наборам сидов (17_mlp_seedsets.py).
Запуск: python3 21_cv_vs_test.py"""
import numpy as np, pandas as pd
from common import *

rows = []
for p in ("A", "C"):
    T = pd.read_csv(f"{TAB}/test_predictions_{p}.csv"); y = T.Y_true.values
    Z = np.load(f"{RES}/mlp_seedsets_pred_{p}.npz")
    CV = pd.read_csv(f"{TAB}/cv_independent_summary_{p}.csv")
    subsets = {"all": np.ones(len(T), bool), "no_cb045": T["c/b"].values < 0.45 - 1e-9,
               "inside_box": (T["c/b"].values <= 0.4 + 1e-9) & (T["a/c"].values <= 2 + 1e-9),
               "inside_box_at_le_0.8": (T["c/b"].values <= 0.4 + 1e-9) & (T["a/c"].values <= 2 + 1e-9) & (T["a/t"].values <= 0.8),
               "ac_node_1.0": np.isclose(T["a/c"].values, 1.0)}
    for fam in ("NR", "DT", "RF", "GB", "MLP"):
        for var in (("NR",) if fam == "NR" else ("direct", "hybrid")):
            preds = [Z[f"S{k}_{var}_normal"] for k in range(6)] if fam == "MLP" else [T["NR"].values if fam == "NR" else T[f"{fam}_{var}"].values]
            cv = CV[(CV.model == fam) & (CV.variant == var)].iloc[0]
            for sn, m in subsets.items():
                ms = [metrics(y[m], q[m]) for q in preds]
                rows.append(dict(point=p, model=fam, variant=var, subset=sn, n=int(m.sum()),
                                 RMSE=np.mean([d["RMSE"] for d in ms]), MRE=np.mean([d["MRE"] for d in ms]),
                                 MaxRE=np.mean([d["MaxRE"] for d in ms]), cv_RMSE=cv.RMSE_mean, cv_MRE=cv.MRE_mean,
                                 ratio_RMSE_test_to_cv=np.mean([d["RMSE"] for d in ms]) / cv.RMSE_mean,
                                 ratio_MRE_test_to_cv=np.mean([d["MRE"] for d in ms]) / cv.MRE_mean))
D = pd.DataFrame(rows); D.to_csv(f"{TAB}/cv_vs_test_subsets.csv", index=False, float_format="%.5g")
save_json(D.to_dict(orient="records"), "cv_vs_test_subsets.json")
pd.set_option("display.width", 250)
print(D.pivot_table(index=["point", "model", "variant"], columns="subset", values="ratio_MRE_test_to_cv").round(2).to_string())
print(D.pivot_table(index=["point", "model", "variant"], columns="subset", values="MRE").round(3).to_string())
