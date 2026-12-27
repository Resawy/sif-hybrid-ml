"""Общие функции: загрузка SIFBench, извлечение K в точках A и C, калибровка C, метрики,
гибридный регрессор, стиль рисунков."""
import json, os
import numpy as np
from threadpoolctl import threadpool_limits
# один поток BLAS: обучение MLP (L-BFGS, 3000 итераций) чувствительно к порядку суммирования в BLAS;
# без ограничения результаты в основном процессе и в процессах joblib немного различались бы
threadpool_limits(1)
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sif_nr import Y_NR, Y_NR_point

W = os.environ.get("SIF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CD = f"{W}/compute"
RES = f"{CD}/results"
TAB = f"{CD}/tables"
FIG = f"{CD}/figures"
for _d in (RES, TAB, FIG, f"{CD}/models"):
    os.makedirs(_d, exist_ok=True)
FEATS = ["a/c", "a/t", "c/b"]
WIDTH = "half"  # трактовка b в f_w, обоснована в 01_nr_calibration.py
SEED = 42


def extract_points(path):
    """Для каждой геометрии: K в A (phi=90, лин. интерполяция), K при 6 и 174 град., Kmax и phi_max."""
    d = pd.read_csv(path)
    rows = []
    for ci, s in d.groupby("c_index", sort=True):
        s = s.sort_values("phi")
        ph = s.phi.values; K = s["K-T"].values
        kA = np.interp(np.pi / 2, ph, K)
        im = int(np.argmax(K))
        rows.append(dict(c_index=int(ci), **{f: s[f].iloc[0] for f in FEATS},
                         K_A=kA, K_6=K[0], K_174=K[-1], K_C=0.5 * (K[0] + K[-1]),
                         K_max=K[im], phi_max_deg=np.degrees(ph[im])))
    return pd.DataFrame(rows)


def load_points():
    p = f"{RES}/points.pkl"
    if os.path.exists(p):
        return pd.read_pickle(p)
    tr = extract_points(f"{W}/data/SURFACE_CRACK_TRAIN.csv"); tr["set"] = "train"
    te = extract_points(f"{W}/data/SURFACE_CRACK_TEST.csv"); te["set"] = "test"
    df = pd.concat([tr, te], ignore_index=True)
    df.to_pickle(p)
    return df


def load_calib():
    with open(f"{RES}/calibration.json") as f:
        return json.load(f)


def get_xy(point, which="train"):
    """Возвращает X (n,3) и безразмерную цель Y для точки 'A', 'C' или 'max'."""
    df = load_points(); cal = load_calib(); Cc = cal["C"]
    s = df[df.set == which] if which in ("train", "test") else df
    X = s[FEATS].values
    K = s[{"A": "K_A", "C": "K_C", "max": "K_max"}[point]].values
    Y = K / (Cc * np.sqrt(np.pi * s["a/t"].values))
    return X, Y, s.reset_index(drop=True)


class HybridRegressor(BaseEstimator, RegressorMixin):
    """Гибрид: базовая модель учится на Y_corr = Y / Y_NR, прогноз Y_hyb = Y_NR * Y_corr."""

    def __init__(self, estimator=None, point="A", width=WIDTH):
        self.estimator = estimator; self.point = point; self.width = width

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.estimator_ = clone(self.estimator).fit(X, np.asarray(y) / Y_NR_point(X, self.point, self.width))
        return self

    def predict_corr(self, X):
        return self.estimator_.predict(np.asarray(X, float))

    def predict(self, X):
        X = np.asarray(X, float)
        return Y_NR_point(X, self.point, self.width) * self.estimator_.predict(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    re = np.abs(p - y) / np.abs(y) * 100
    ss = np.sum((y - p) ** 2); st = np.sum((y - y.mean()) ** 2)
    return dict(R2=1 - ss / st, MAE=float(np.mean(np.abs(p - y))), RMSE=float(np.sqrt(np.mean((p - y) ** 2))),
                MRE=float(re.mean()), MaxRE=float(re.max()))


def save_json(obj, name):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        if isinstance(o, tuple): return list(o)
        raise TypeError(type(o))
    with open(f"{RES}/{name}", "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=conv)


def load_json(name):
    with open(f"{RES}/{name}") as f:
        return json.load(f)


# ---------- стиль рисунков ----------
CM = 1 / 2.54


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Serif",
        "mathtext.it": "Liberation Serif:italic", "mathtext.bf": "Liberation Serif:bold",
        "mathtext.cal": "Liberation Serif:italic", "mathtext.sf": "Liberation Serif", "mathtext.tt": "Liberation Mono",
        "mathtext.fallback": "stix",
        "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "legend.handlelength": 2.2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 150, "lines.linewidth": 1.0,
        "axes.unicode_minus": False,
    })
    return plt


def comma_ticks(fig):
    """Десятичная запятая в подписях делений (русская типографика), одинаковое число знаков на оси."""
    import math
    from matplotlib.ticker import FuncFormatter, NullFormatter
    for ax in fig.axes:
        for axis, sc in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if sc == "log":
                def lf(v, p):
                    e = math.log10(v) if v > 0 else 0
                    if v > 0 and abs(e - round(e)) < 1e-9 and (v < 1e-3 or v > 1e4):
                        return f"$10^{{{int(round(e))}}}$"
                    return f"{v:g}".replace(".", ",")
                axis.set_major_formatter(FuncFormatter(lf))
                axis.set_minor_formatter(NullFormatter())
            elif sc == "linear" and axis.get_major_locator().__class__.__name__ != "FixedLocator":
                t = axis.get_majorticklocs()
                step = np.min(np.diff(t)) if len(t) > 1 else 1.0
                dec = max(0, -int(math.floor(math.log10(step) + 1e-9)))
                if abs(step * 10 ** dec - round(step * 10 ** dec)) > 1e-6: dec += 1
                axis.set_major_formatter(FuncFormatter(lambda v, p, d=dec: f"{v:.{d}f}".replace(".", ",").replace("-", "\u2212")))


def num(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def savefig(fig, name):
    comma_ticks(fig)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"{FIG}/{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)


def panel_label(ax, s, x=-0.02, y=-0.2):
    ax.text(0.5, y, s, transform=ax.transAxes, ha="center", va="top", fontsize=10)
