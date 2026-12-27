"""v3, п.1 и п.5: метрики точности NR, НЕ зависящие от калибровочной константы C, и чувствительность к C.
(а) отношение K_C/K_A: NR против МКЭ; (б) разброс отношения r = K_FEM/(Y_NR*sqrt(pi*a/t)) (∝ K_FEM/K_NR) по точкам
и ошибка при оптимальном (для данной точки и данного набора) масштабе -- нижняя граница достижимой ошибки NR
при любой C; (в) метрики NR при C = C_A, C_C, медиана; (г) ошибка NR по c/b (A и C), ранговая корреляция с c/b.
Запуск: python3 15_nr_scale_free.py"""
import numpy as np, pandas as pd
from scipy import stats, optimize
from sif_nr import Y_NR_point
from common import *

df = load_points(); cal = load_json("nr_calibration.json"); Cm = cal["C"]; CA = cal["C_A"]; CC = cal["C_C"]
out = {}
sets = {"train": df.set == "train", "test": df.set == "test", "all": np.ones(len(df), bool)}
zones = {"all": lambda s: np.ones(len(s), bool), "a/t<=0.8": lambda s: s["a/t"].values <= 0.8, "a/t>0.8": lambda s: s["a/t"].values > 0.8}
# (а) отношение K_C/K_A
rows = []
for sn, sm in sets.items():
    s = df[sm]; X = s[FEATS].values
    rf = s.K_C.values / s.K_A.values; rn = Y_NR_point(X, "C") / Y_NR_point(X, "A")
    for zn, zf in zones.items():
        m = zf(s); e = (rn[m] - rf[m]) / rf[m] * 100
        rows.append(dict(set=sn, zone=zn, n=int(m.sum()), MRE=np.abs(e).mean(), MaxRE=np.abs(e).max(), bias=e.mean(),
                         R2=metrics(rf[m], rn[m])["R2"]))
T1 = pd.DataFrame(rows); T1.to_csv(f"{TAB}/nr_ratio_KC_KA.csv", index=False, float_format="%.5g"); out["ratio_KC_KA"] = T1.to_dict(orient="records")
print(T1.round(3).to_string())


# (б) масштабно-инвариантная точность по точкам
def best_scale(y, p, crit):
    f = (lambda s: np.mean(np.abs(s * p - y) / y)) if crit == "MRE" else (lambda s: np.max(np.abs(s * p - y) / y))
    return optimize.minimize_scalar(f, bounds=(0.8, 1.2), method="bounded", options=dict(xatol=1e-10)).x


rows = []
for pt, col in (("A", "K_A"), ("C", "K_C")):
    for sn, sm in sets.items():
        s = df[sm]; X = s[FEATS].values
        r = s[col].values / (Y_NR_point(X, pt) * np.sqrt(np.pi * s["a/t"].values))  # K_FEM / (K_NR при C=1)
        for zn, zf in zones.items():
            m = zf(s); rr = r[m]
            y = rr / np.median(rr); p = np.ones_like(y)  # Y_FEM/Y_NR в единицах медианы
            s1 = best_scale(y, p, "MRE"); s2 = best_scale(y, p, "MaxRE")
            rows.append(dict(point=pt, set=sn, zone=zn, n=int(m.sum()), ratio_mean=rr.mean(), ratio_std=rr.std(ddof=1),
                             ratio_CV_pct=rr.std(ddof=1) / rr.mean() * 100, ratio_min=rr.min(), ratio_max=rr.max(),
                             range_pct_of_median=(rr.max() - rr.min()) / np.median(rr) * 100,
                             MRE_at_optimal_scale=np.mean(np.abs(s1 * p - y) / y) * 100,
                             MaxRE_at_minimax_scale=np.max(np.abs(s2 * p - y) / y) * 100,
                             C_optimal_MRE=np.median(rr) * s1))
T2 = pd.DataFrame(rows); T2.to_csv(f"{TAB}/nr_scale_free.csv", index=False, float_format="%.5g"); out["scale_free"] = T2.to_dict(orient="records")
print(T2.round(3).to_string())
# (в) чувствительность к C
rows = []
for cn, Cv in (("C_A", CA), ("C_med", Cm), ("C_C", CC)):
    for pt, col in (("A", "K_A"), ("C", "K_C")):
        for sn in ("test", "all"):
            s = df[sets[sn]]; Yf = s[col].values / (Cv * np.sqrt(np.pi * s["a/t"].values)); P = Y_NR_point(s[FEATS].values, pt)
            mm = metrics(Yf, P); e = (P - Yf) / Yf * 100
            rows.append(dict(C_choice=cn, C=Cv, point=pt, set=sn, **mm, bias=e.mean(), share_within_5=(np.abs(e) <= 5).mean() * 100))
T3 = pd.DataFrame(rows); T3.to_csv(f"{TAB}/nr_C_sensitivity.csv", index=False, float_format="%.5g"); out["C_sensitivity"] = T3.to_dict(orient="records")
print(T3.round(3).to_string())
# (г) по c/b
rows = []
for pt, col, Cp in (("A", "K_A", CA), ("C", "K_C", CC)):
    s = df; X = s[FEATS].values; P = Y_NR_point(X, pt)
    r = s[col].values / (P * np.sqrt(np.pi * s["a/t"].values))
    for cb in sorted(s["c/b"].unique()):
        m = np.isclose(s["c/b"].values, cb)
        for cn, Cv in (("C_med", Cm), (f"C_{pt}", Cp)):
            Yf = s[col].values[m] / (Cv * np.sqrt(np.pi * s["a/t"].values[m])); e = (P[m] - Yf) / Yf * 100
            rows.append(dict(point=pt, c_b=cb, n=int(m.sum()), C_choice=cn, MRE=np.abs(e).mean(), MaxRE=np.abs(e).max(), bias=e.mean(),
                             MRE_at_le_0_8=np.abs(e[s["a/t"].values[m] <= 0.8]).mean(), ratio_median=np.median(r[m])))
T4 = pd.DataFrame(rows); T4.to_csv(f"{TAB}/nr_by_cb.csv", index=False, float_format="%.5g"); out["by_cb"] = T4.to_dict(orient="records")
for pt, col in (("A", "K_A"), ("C", "K_C")):
    for w in ("half", "full"):
        s = df[df.set == "train"]; X = s[FEATS].values
        r = s[col].values / (Y_NR_point(X, pt, w) * np.sqrt(np.pi * s["a/t"].values)); m = s["a/t"].values <= 0.8
        out[f"spearman_{pt}_{w}_atle08"] = stats.spearmanr(s["c/b"].values[m], r[m])[0]
        out[f"spearman_{pt}_{w}_all"] = stats.spearmanr(s["c/b"].values, r)[0]
print(T4.round(3).to_string()); print({k: round(v, 3) for k, v in out.items() if k.startswith("spearman")})
# проверка инвариантности относительных ошибок гибрида к C (GB-гибрид, точка A): обучение при C_A и C_med
from models_def import make_model
X, Y, _ = get_xy("A", "train"); Xt, Yt, _ = get_xy("A", "test")
p = dict(load_json("tune_A.json")["GB|hybrid"]["best_params"])
e = []
for Cv in (Cm, CA):
    k = Cm / Cv
    m = make_model("GB", "hybrid", "A", p).fit(X, Y * k); e.append(metrics(Yt * k, m.predict(Xt)))
out["GB_hybrid_A_invariance"] = dict(C_med=e[0], C_A=e[1])
print(out["GB_hybrid_A_invariance"])
save_json(out, "nr_scale_free.json")
