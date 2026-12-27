"""Шаг 7: физические тенденции на срезах. Узлы МКЭ -- реально существующие геометрии ОФИЦИАЛЬНОГО TEST
SIFBench (не участвовали в обучении). Кривые моделей -- на плотной сетке (200 точек).
Монотонность (имеет смысл только для срезов, где МКЭ монотонны): max_drawdown_pct -- наибольшая
просадка против тренда (% от среднего Y); доля интервалов плотной сетки, где приращение модели противоположно по знаку
общему тренду МКЭ на срезе (с допуском 1e-4 по Y), и максимальное «обратное» изменение.
Запуск: python3 08_trends.py A|C"""
import sys, warnings, joblib
import numpy as np, pandas as pd
from sif_nr import Y_NR_point
from common import *

warnings.filterwarnings("ignore")
point = sys.argv[1]
Xt, Yt, dte = get_xy(point, "test")
models = joblib.load(f"{CD}/models/models_{point}.joblib")
best = load_json(f"eval_{point}.json")["best"]
MK = {"NR": None, "direct": f"{best['direct']}|direct", "hybrid": f"{best['hybrid']}|hybrid"}
SL_AT = [(0.225, 0.175), (0.625, 0.275), (1.225, 0.375), (1.815, 0.175)]  # (a/c, c/b), переменная a/t
SL_AC = [(0.225, 0.275), (0.525, 0.275), (0.825, 0.275)]                    # (a/t, c/b), переменная a/c


def pred(key, Xq):
    return Y_NR_point(Xq, point) if key == "NR" else models[MK[key]].predict(Xq)


nodes, curves, stats_ = [], [], []
for kind, slices in (("a/t", SL_AT), ("a/c", SL_AC)):
    for s1, s2 in slices:
        if kind == "a/t":
            msk = np.isclose(dte["a/c"], s1) & np.isclose(dte["c/b"], s2); xv = "a/t"
            lo, hi = 0.2, 0.85
            mk = lambda v: np.c_[np.full_like(v, s1), v, np.full_like(v, s2)]
        else:
            msk = np.isclose(dte["a/t"], s1) & np.isclose(dte["c/b"], s2); xv = "a/c"
            lo, hi = 0.2, 2.0
            mk = lambda v: np.c_[v, np.full_like(v, s1), np.full_like(v, s2)]
        sid = f"{'Y(a/t)' if kind == 'a/t' else 'Y(a/c)'}: " + (f"a/c={s1}, c/b={s2}" if kind == "a/t" else f"a/t={s1}, c/b={s2}")
        sub = dte[msk].sort_values(xv); xn = sub[xv].values; Xn = sub[FEATS].values
        yn = Yt[msk][np.argsort(dte[msk][xv].values)]
        trend = np.sign(yn[-1] - yn[0])
        fem_mono = bool(np.all(np.sign(np.diff(yn)) == trend))
        grid = np.linspace(lo, hi, 200); Xg = mk(grid)
        for key in MK:
            pn = pred(key, Xn); pg = pred(key, Xg)
            d = np.diff(pg); viol = (np.sign(d) == -trend) & (np.abs(d) > 1e-4)
            m = metrics(yn, pn)
            # наибольшее «обратное» изменение относительно тренда (просадка от накопленного экстремума), % от Y
            z = pg * trend
            dd = float(np.max(np.maximum.accumulate(z) - z) / np.mean(np.abs(pg)) * 100)
            stats_.append(dict(slice=sid, kind=kind, model=key, n_nodes=len(yn), MRE=m["MRE"], MaxRE=m["MaxRE"],
                               RMSE=m["RMSE"], fem_trend=int(trend), fem_monotonic=fem_mono,
                               share_reverse_intervals=float(viol.mean()),
                               max_reverse_step=float(np.abs(d[viol]).max()) if viol.any() else 0.0,
                               max_drawdown_pct=dd,
                               model_node_trend_ok=bool(np.all(np.sign(np.diff(pn)) == trend))))
            curves += [dict(slice=sid, kind=kind, model=key, x=g, y=v) for g, v in zip(grid, pg)]
        nodes += [dict(slice=sid, kind=kind, x=a, y=b) for a, b in zip(xn, yn)]
pd.DataFrame(nodes).to_csv(f"{TAB}/trends_nodes_{point}.csv", index=False)
pd.DataFrame(curves).to_csv(f"{TAB}/trends_curves_{point}.csv", index=False)
S = pd.DataFrame(stats_); S.to_csv(f"{TAB}/trends_stats_{point}.csv", index=False, float_format="%.5g")
save_json(dict(best=best, stats=S.to_dict(orient="records")), f"trends_{point}.json")
pd.set_option("display.width", 220)
print(S.round(4).to_string())
