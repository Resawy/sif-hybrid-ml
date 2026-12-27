"""Шаг 3: воспроизведение исходного результата автора (формула (3) + RF, data/original_subset_744.csv, 70/30, rs=42)
и разложение причин низкого R2 «аналитической модели»."""
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sif_nr import Y_NR_point
from common import *

u = pd.read_csv(f"{W}/data/original_subset_744.csv")
X = u[FEATS]; y = u["K-T"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)


def base_Y3(ac, at, cb):  # формула (3) статьи (calculate_base_Y в original_code.py)
    return 1.12 * (1 + 0.2 * ac ** 1.5) * (1 + 0.5 * at ** 1.2) * (1 + 0.8 * cb ** 2)


sigma, t_ref = 20.0, 1.0
K3 = sigma * np.sqrt(np.pi * Xte["a/t"] * t_ref) * base_Y3(Xte["a/c"], Xte["a/t"], Xte["c/b"])
out = {"n_rows": len(u), "n_train": len(Xtr), "n_test": len(Xte)}
out["formula3_sigma20_R2"] = r2_score(yte, K3)
out["formula3_sigma20_MAE"] = mean_absolute_error(yte, K3)
# в комментарии кода автора указано sigma = 15; проверка, какое sigma даёт R2 = 0.061 из статьи
K3_15 = 15.0 * np.sqrt(np.pi * Xte["a/t"]) * base_Y3(Xte["a/c"], Xte["a/t"], Xte["c/b"])
out["formula3_sigma15_R2"] = r2_score(yte, K3_15)
out["formula3_sigma15_MAE"] = mean_absolute_error(yte, K3_15)
out["formula3_corr_with_K"] = float(np.corrcoef(K3, yte)[0, 1])
# лучший масштаб (МНК) для формулы (3): исключает влияние произвольного sigma
k3 = np.sqrt(np.pi * Xte["a/t"]) * base_Y3(Xte["a/c"], Xte["a/t"], Xte["c/b"])
s_opt = float(np.sum(k3 * yte) / np.sum(k3 ** 2))
out["formula3_best_scale_sigma"] = s_opt
out["formula3_best_scale_R2"] = r2_score(yte, s_opt * k3)
# гибрид автора: RF на Y_true/Y_base
d = u.copy(); d["Yb"] = base_Y3(d["a/c"], d["a/t"], d["c/b"])
d["Yt"] = d["K-T"] / (sigma * np.sqrt(np.pi * d["a/t"] * t_ref)); d["k"] = d["Yt"] / d["Yb"]
keep = np.isfinite(d.k) & (d.k > 0.1) & (d.k < 10); out["hybrid_rows_kept"] = int(keep.sum())
d = d[keep]
Xh_tr, Xh_te, yh_tr, yh_te = train_test_split(d[FEATS], d["k"], test_size=0.3, random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(Xh_tr, yh_tr)
Kh = sigma * np.sqrt(np.pi * Xte["a/t"]) * base_Y3(Xte["a/c"], Xte["a/t"], Xte["c/b"]) * rf.predict(Xte)
out["author_hybrid_R2_K"] = r2_score(yte, Kh)
out["author_RF_direct_R2_K"] = r2_score(yte, RandomForestRegressor(n_estimators=100, random_state=42).fit(Xtr, ytr).predict(Xte))
# Ньюман–Раджу на той же тестовой части
Cc = load_calib()["C"]
for pt in ("A", "C", "max"):
    Knr = Cc * np.sqrt(np.pi * Xte["a/t"].values) * Y_NR_point(Xte.values, pt)
    out[f"NR_{pt}_vs_Kmax_R2"] = r2_score(yte, Knr)
    out[f"NR_{pt}_vs_Kmax_MRE_pct"] = float(np.mean(np.abs(Knr - yte) / yte) * 100)
# тренд формулы (3) по a/c против NR (a/t=0.5, c/b=0.1)
acs = np.array([0.2, 0.5, 1.0, 1.5, 2.0])
Xs = np.c_[acs, np.full(5, .5), np.full(5, .1)]
out["trend_ac"] = dict(a_c=acs, Y_formula3=base_Y3(acs, .5, .1), Y_NR_A=Y_NR_point(Xs, "A"), Y_NR_max=Y_NR_point(Xs, "max"))
# проверка, что user_700 = максимум вдоль фронта
df = load_points(); tr = df[df.set == "train"]
m = u.merge(tr, on=FEATS, how="left")
out["user700_found_in_train"] = int(m.K_max.notna().sum())
out["user700_max_rel_diff_to_Kmax_pct"] = float(np.nanmax(np.abs(m["K-T"] - m.K_max) / m.K_max * 100))
out["user700_phi_max_surface"] = int(((m.phi_max_deg < 7) | (m.phi_max_deg > 173)).sum())
out["user700_phi_max_near90_pm10"] = int(((m.phi_max_deg - 90).abs() <= 10).sum())
for k, v in out.items(): print(k, v)
save_json(out, "original_repro.json")
