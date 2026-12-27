"""Шаг 1–2: проверка формулы NR, извлечение K_A, K_C, K_max, выбор трактовки b,
калибровка C = sigma*sqrt(t), точность NR на всех данных."""
import numpy as np, pandas as pd
from scipy import stats
from sif_nr import shape_factor_Q, boundary_correction_F, Y_NR, Y_NR_point, PHI_A, PHI_C
from common import *

out = {}
# --- 1. контрольные значения ---
out["check"] = {
    "Q(a/c=1)": float(shape_factor_Q(1.0)),
    "F(a/c=1,a/t=0,phi=90)": float(boundary_correction_F(1, 0, 0, PHI_A)),
    "Y(a/c=1,a/t=0,phi=90)": float(Y_NR(1, 0, 0, PHI_A)),
    "F(a/c=1,a/t=0,phi=0)": float(boundary_correction_F(1, 0, 0, 0.0)),
    "F(a/c=0.2,a/t=0.2,c/b=0,phi=90)": float(boundary_correction_F(0.2, 0.2, 0, PHI_A)),
    "F(a/c=2,a/t=0.2,c/b=0,phi=90)": float(boundary_correction_F(2, 0.2, 0, PHI_A)),
    "jump_at_ac1(a/t=0.5,c/b=0.2,phi=40deg)": float(boundary_correction_F(1 + 1e-9, .5, .2, np.deg2rad(40)) -
                                                    boundary_correction_F(1, .5, .2, np.deg2rad(40))),
}
df = load_points()
print(df.groupby("set").size())

# --- симметрия 6/174 ---
rel = (df.K_6 - df.K_174) / (0.5 * (df.K_6 + df.K_174)) * 100
out["symmetry_6_174_pct"] = dict(mean=rel.mean(), mean_abs=rel.abs().mean(), max_abs=rel.abs().max(),
                                 p95_abs=rel.abs().quantile(.95))
# симметрия вдоль всего фронта
raw = pd.read_csv(f"{W}/data/SURFACE_CRACK_TRAIN.csv")
Km = raw["K-T"].values.reshape(-1, 128)
sym = np.abs(Km - Km[:, ::-1]) / Km.mean(1, keepdims=True) * 100
out["symmetry_front_train_pct"] = dict(mean_abs=sym.mean(), max_abs=sym.max())
out["phi_max_distribution_train"] = dict(
    near_surface_6_or_174=int(((df.set == "train") & ((df.phi_max_deg < 7) | (df.phi_max_deg > 173))).sum()),
    near_90_pm10=int(((df.set == "train") & ((df.phi_max_deg - 90).abs() <= 10)).sum()),
    n=int((df.set == "train").sum()))

# --- 2. трактовка b и калибровка ---
tr = df[df.set == "train"]
X = tr[FEATS].values; at = tr["a/t"].values
calib = {}
for width in ("half", "full", "none"):
    r = {}
    for pt, col in (("A", "K_A"), ("C", "K_C")):
        ratio = tr[col].values / (Y_NR_point(X, pt, width) * np.sqrt(np.pi * at))
        m = at <= 0.8
        rho = stats.spearmanr(tr["c/b"].values[m], ratio[m])[0]
        # зависимость отношения от c/b: медианы по c/b при a/t<=0.8
        med_cb = {f"{cb:g}": float(np.median(ratio[m & (tr['c/b'].values == cb)])) for cb in sorted(tr['c/b'].unique())}
        r[pt] = dict(median=float(np.median(ratio)), median_at_le_0_8=float(np.median(ratio[m])),
                     cv_pct=float(ratio.std() / ratio.mean() * 100),
                     iqr_pct=float((np.percentile(ratio, 75) - np.percentile(ratio, 25)) / np.median(ratio) * 100),
                     p2_5=float(np.percentile(ratio, 2.5)), p97_5=float(np.percentile(ratio, 97.5)),
                     min=float(ratio.min()), max=float(ratio.max()),
                     spearman_ratio_vs_cb=float(rho), median_by_cb=med_cb)
    calib[width] = r
out["width_interpretation"] = calib
for w in calib:
    print(w, {p: (round(calib[w][p]["median"], 3), round(calib[w][p]["cv_pct"], 2), round(calib[w][p]["spearman_ratio_vs_cb"], 3))
              for p in "AC"})
# выбор: наименьший разброс (CV) суммарно по A и C
best = min(("half", "full"), key=lambda w: calib[w]["A"]["cv_pct"] + calib[w]["C"]["cv_pct"])
out["width_chosen"] = best
assert best == WIDTH, f"в common.WIDTH стоит {WIDTH}, по данным лучше {best}"
CA = calib[best]["A"]["median"]; CC = calib[best]["C"]["median"]
Cval = float(np.median(np.concatenate([
    tr.K_A.values / (Y_NR_point(X, "A", best) * np.sqrt(np.pi * at)),
    tr.K_C.values / (Y_NR_point(X, "C", best) * np.sqrt(np.pi * at))])))
out["C_A"] = CA; out["C_C"] = CC; out["C"] = Cval
out["C_A_minus_C_C_pct"] = (CA - CC) / Cval * 100
print("C_A=%.4f C_C=%.4f C=%.4f" % (CA, CC, Cval))
save_json({"C": Cval, "C_A": CA, "C_C": CC, "width": best}, "calibration.json")

# --- точность NR на всех данных (train+test), Y = K/(C sqrt(pi a/t)) ---
acc = {}
rows = []
for pt, col in (("A", "K_A"), ("C", "K_C"), ("max", "K_max")):
    for which in ("train", "test", "all"):
        s = df if which == "all" else df[df.set == which]
        Xs = s[FEATS].values
        Y = s[col].values / (Cval * np.sqrt(np.pi * s["a/t"].values))
        P = Y_NR_point(Xs, pt, best)
        for zone, m in (("all", np.ones(len(s), bool)), ("a/t<=0.8", s["a/t"].values <= 0.8),
                        ("a/t>0.8", s["a/t"].values > 0.8)):
            if m.sum() == 0: continue
            mm = metrics(Y[m], P[m]); re = np.abs(P[m] - Y[m]) / Y[m] * 100
            mm.update(n=int(m.sum()), share_within_5pct=float((re <= 5).mean() * 100),
                      bias_pct=float(np.mean((P[m] - Y[m]) / Y[m]) * 100))
            acc[f"{pt}|{which}|{zone}"] = mm
            rows.append(dict(point=pt, set=which, zone=zone, **mm))
out["NR_accuracy"] = acc
pd.DataFrame(rows).to_csv(f"{TAB}/nr_accuracy.csv", index=False, float_format="%.5g")
print(pd.DataFrame(rows).round(4).to_string())
save_json(out, "nr_calibration.json")

# --- чувствительность: точность NR при калибровке C отдельно по каждой точке ---
sens = {}
for pt, col, Cp in (("A", "K_A", CA), ("C", "K_C", CC)):
    for which in ("train", "test"):
        s = df[df.set == which]
        Y = s[col].values / (Cp * np.sqrt(np.pi * s["a/t"].values))
        sens[f"{pt}|{which}|C={Cp:.3f}"] = metrics(Y, Y_NR_point(s[FEATS].values, pt, best))
out["NR_accuracy_pointwise_C"] = sens
print(pd.DataFrame(sens).T.round(4))
print({k: out[k] for k in ("symmetry_6_174_pct", "symmetry_front_train_pct", "phi_max_distribution_train", "check")})
save_json(out, "nr_calibration.json")
