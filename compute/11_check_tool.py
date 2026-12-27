"""Шаг 9: проверка модуля sif_tool/sif_tool.py: точность его гибридной модели на официальном test
и пример расчёта K. Запуск: python3 11_check_tool.py"""
import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import W
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(W, "sif_tool"))
import sif_tool
import numpy as np
from common import *

out = {}
# сверка с ансамблем из 13_mlp_ensemble.py (тест: совпадение прогнозов)
ens = {p: metrics(get_xy(p, "test")[1], np.load(f"{RES}/mlp_seedsets_pred_{p}.npz")["S0_hybrid_normal"]) for p in "AC"}
for p in "AC":
    Xt, Yt, _ = get_xy(p, "test")
    pr = sif_tool.y_nr(Xt[:, 0], Xt[:, 1], Xt[:, 2], sif_tool.PHI[p]) * np.mean([m.predict(np.ascontiguousarray(Xt)) for m in sif_tool._models()[p]], axis=0)
    out[f"test_{p}"] = metrics(Yt, pr)
    ref = np.load(f"{RES}/mlp_seedsets_pred_{p}.npz")["S0_hybrid_normal"]  # ансамбль S0 основного расчёта (17_mlp_seedsets.py)
    out[f"max_abs_diff_vs_S0_{p}"] = float(np.max(np.abs(pr - ref)))
out["main_table_ensemble_test"] = ens
out["example"] = sif_tool.predict(0.5, 0.4, 0.1, "A", sigma=100.0, a=0.004)
# v3: пример на тестовой геометрии SIFBench (вне узлов обучающей сетки) со сравнением с МКЭ
df = load_points(); C = load_calib()["C"]
g = df[(df.set == "test") & np.isclose(df["a/c"], 1.225) & np.isclose(df["a/t"], 0.625) & np.isclose(df["c/b"], 0.275)].iloc[0]
for pt, col in (("A", "K_A"), ("C", "K_C")):
    r = sif_tool.predict(1.225, 0.625, 0.275, pt)
    yf = g[col] / (C * np.sqrt(np.pi * 0.625))
    out[f"example_test_{pt}"] = dict(Y_FEM=yf, Y_NR=r["Y_NR"], Y_hyb=r["Y_hyb"], err_NR_pct=(r["Y_NR"] / yf - 1) * 100,
                                     err_hyb_pct=(r["Y_hyb"] / yf - 1) * 100, warnings=r["warnings"])
out["example_out_of_domain"] = sif_tool.predict(1.0, 0.85, 0.45, "C")
print(out)
save_json(out, "tool_check.json")
