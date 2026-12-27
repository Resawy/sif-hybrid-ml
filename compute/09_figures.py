"""Шаг 8 (v4): рисунки для статьи (PNG 600 dpi + PDF + SVG). Шрифт Liberation Serif (метрически совместим
с Times New Roman), все надписи 10 pt; ширина рисунка ~16,5 см -- вставлять в текст в натуральную величину
(рекомендуемые ширины -- figures/CAPTIONS_v4.md). Терминология -- GLOSSARY_v4.md: на рисунках нет английских
сокращений. Различимость при чёрно-белой печати: у каждой модели свой маркер и тип линии.
Числа не пересчитываются: используются сохранённые результаты (tables/*.csv, results/*.json, *.npz).
Рисунок 1 (схема) -- fig1_scheme.py."""
import warnings
import numpy as np, pandas as pd
from common import *

warnings.filterwarnings("ignore")
plt = setup_mpl()
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# единый стиль моделей: цвет + маркер + линия (различимы в ч/б)
ST = {"NR": dict(c="#6e6e6e", m="o", ls=":", mfc="none", lab="формула Ньюмана–Раджу"),
      "direct": dict(c="#1f5fa8", m="s", ls="--", mfc="none", lab="чистое машинное обучение"),
      "hybrid": dict(c="#c0282d", m="^", ls="-", mfc="#c0282d", lab="гибридная модель")}
FAM = {"DT": "дерево решений", "RF": "случайный лес", "GB": "градиентный бустинг", "MLP": "нейронная сеть"}
FAM2 = {"DT": "дерево\nрешений", "RF": "случайный\nлес", "GB": "градиентный\nбустинг", "MLP": "нейронная\nсеть"}
VAR = {"direct": "чистая", "hybrid": "гибридная"}
IT = {"a/c": "$a/c$", "a/t": "$a/t$", "c/b": "$c/b$"}


def plabel(ax, s, y=-0.2):
    ax.text(0.5, y, s, transform=ax.transAxes, ha="center", va="top")


def handle(key, line=True, marker=True):
    st = ST[key]
    return Line2D([], [], color=st["c"], ls=st["ls"] if line else "", marker=st["m"] if marker else None,
                  mfc=st["mfc"], mec=st["c"], ms=5, lw=1.2, label=st["lab"])


# ---------- рис. 2, 3: МКЭ -- прогноз и относительная погрешность (тестовая выборка) ----------
def scatter_fig(p, name):
    T = pd.read_csv(f"{TAB}/test_predictions_{p}.csv")  # нейронная сеть -- ансамбль S0 (одна реализация)
    y = T.Y_true.values; at = T["a/t"].values
    pred = {"NR": T["NR"].values, "direct": T["MLP_direct"].values, "hybrid": T["MLP_hybrid"].values}
    fig = plt.figure(figsize=(16.5 * CM, 9.6 * CM))
    ax1 = fig.add_axes([0.085, 0.27, 0.36, 0.68]); ax2 = fig.add_axes([0.6, 0.27, 0.385, 0.68])
    lo, hi = y.min() * 0.93, y.max() * 1.05
    ax1.plot([lo, hi], [lo, hi], "k-", lw=0.7)
    for f in (1.05, 0.95):
        ax1.plot([lo, hi], [lo * f, hi * f], color="k", ls=(0, (1, 2)), lw=0.6)
    for key, sz in (("NR", 14), ("direct", 12), ("hybrid", 10)):
        st = ST[key]
        ax1.scatter(y, pred[key], s=sz, marker=st["m"], facecolors=st["mfc"] if st["mfc"] != "none" else "none",
                    edgecolors=st["c"], lw=0.6, alpha=0.9, zorder=3 if key != "NR" else 2)
    ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi); ax1.set_aspect("equal")
    ax1.set_xlabel(r"$Y_{\mathrm{FEM}}$ (МКЭ)"); ax1.set_ylabel(r"Прогноз $Y$")
    ax1.text(0.04, 0.96, "пунктир — ±5 %", transform=ax1.transAxes, va="top", ha="left")
    # б: модуль относительной погрешности по уровням a/t (точки + медиана)
    lev = np.sort(np.unique(np.round(at, 3)))
    off = {"NR": -0.016, "direct": 0.0, "hybrid": 0.016}
    for key in ("NR", "direct", "hybrid"):
        st = ST[key]
        e = np.maximum(np.abs(pred[key] - y) / y * 100, 2e-3)
        ax2.scatter(at + off[key], e, s=5, marker=st["m"], facecolors=st["mfc"] if st["mfc"] != "none" else "none",
                    edgecolors=st["c"], lw=0.4, alpha=0.45)
        med = [np.median(e[np.isclose(at, l)]) for l in lev]
        ax2.plot(lev + off[key], med, color=st["c"], ls=st["ls"], marker=st["m"], mfc=st["mfc"] if st["mfc"] != "none" else "white",
                 mec=st["c"], ms=6, lw=1.4, zorder=4)
    ax2.set_yscale("log"); ax2.set_ylim(2e-3, 40); ax2.set_yticks([0.01, 0.1, 1, 10])
    ax2.set_xlim(0.19, 0.86); ax2.set_xticks(lev); ax2.set_xticklabels([num(l, 3).rstrip("0") for l in lev], rotation=0)
    ax2.axvline(0.8, color="k", lw=0.6, ls="-.")
    ax2.text(0.795, 3.2e-3, "$a/t$ = 0,8", ha="right", va="bottom")
    ax2.set_xlabel(r"Относительная глубина трещины $a/t$"); ax2.set_ylabel("Относительная погрешность |δ|, %")
    fig.text(0.085 + 0.18, 0.115, "а", ha="center"); fig.text(0.6 + 0.19, 0.115, "б", ha="center")
    hh = [handle(k) for k in ("NR", "direct", "hybrid")]
    fig.legend(handles=hh, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
    savefig(fig, name); plt.close(fig)


scatter_fig("A", "fig2_scatter_A")
scatter_fig("C", "fig3_scatter_C")

# ---------- рис. 4: распределение относительной погрешности ----------
fig, axs = plt.subplots(1, 2, figsize=(16.5 * CM, 7.6 * CM), gridspec_kw=dict(wspace=0.25))
for ax, p, L in zip(axs, ("A", "C"), "аб"):
    T = pd.read_csv(f"{TAB}/test_predictions_{p}.csv")
    bins = np.arange(-10, 20.01, 0.25)
    for key, c in (("NR", "NR"), ("direct", "MLP_direct"), ("hybrid", "MLP_hybrid")):
        st = ST[key]
        e = (T[c] - T.Y_true) / T.Y_true * 100
        ax.hist(np.clip(e, bins[0], bins[-1]), bins=bins, histtype="step", color=st["c"], ls=st["ls"], lw=1.2)
    ax.set_yscale("log"); ax.set_xlim(*((-4, 19) if p == "A" else (-8, 5)))
    ax.set_xlabel("Относительная погрешность δ, %"); ax.set_ylabel("Число геометрий" if p == "A" else "")
    plabel(ax, L, -0.25)
fig.subplots_adjust(bottom=0.33)
fig.legend(handles=[handle(k, marker=False) for k in ("NR", "direct", "hybrid")], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
savefig(fig, "fig4_error_hist"); plt.close(fig)

# ---------- рис. 5: эффективность по данным ----------
fig, axs = plt.subplots(1, 2, figsize=(16.5 * CM, 9.0 * CM), gridspec_kw=dict(wspace=0.22))
for ax, p, L in zip(axs, ("A", "C"), "аб"):
    D = pd.read_csv(f"{TAB}/data_efficiency_{p}.csv"); nr = load_json(f"data_efficiency_{p}.json")["NR_test"]["MRE"]
    for fam, var, ls, mk in (("MLP", "direct", "--", "s"), ("MLP", "hybrid", "-", "^"), ("GB", "direct", "--", "D"), ("GB", "hybrid", "-", "v")):
        s = D[(D.model == fam) & (D.variant == var)].sort_values("n_train")
        c = ST[var]["c"]
        ax.errorbar(s.n_train, s.MRE_mean, yerr=s.MRE_std.fillna(0), fmt=mk + ls, ms=4.5, lw=1.1, capsize=2, color=c,
                    mfc=c if fam == "MLP" and var == "hybrid" else "white", alpha=1.0 if fam == "MLP" else 0.75)
    ax.axhline(nr, color=ST["NR"]["c"], ls=":", lw=1.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5]); ax.set_ylim(0.08, 9)
    ax.set_xlabel("Число геометрий в обучающей выборке")
    ax.set_ylabel(r"$\bar{\delta}$ на тестовой выборке, %" if p == "A" else "")
    plabel(ax, L, -0.3)
hh = [Line2D([], [], color=ST["NR"]["c"], ls=":", lw=1.3, label="формула Ньюмана–Раджу"),
      Line2D([], [], color=ST["direct"]["c"], ls="--", marker="s", mfc="white", label="чистая модель, нейронная сеть"),
      Line2D([], [], color=ST["hybrid"]["c"], ls="-", marker="^", mfc=ST["hybrid"]["c"], label="гибридная модель, нейронная сеть"),
      Line2D([], [], color=ST["direct"]["c"], ls="--", marker="D", mfc="white", alpha=0.75, label="чистая модель, градиентный бустинг"),
      Line2D([], [], color=ST["hybrid"]["c"], ls="-", marker="v", mfc="white", alpha=0.75, label="гибридная модель, градиентный бустинг")]
fig.subplots_adjust(bottom=0.42)
fig.legend(handles=hh, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=1.2)
savefig(fig, "fig5_data_efficiency"); plt.close(fig)


# ---------- рис. 6: важность признаков ----------
def round_sum(v, d=2):
    """Округление долей до d знаков с компенсацией (метод наибольших остатков): сумма подписей = 1,00."""
    v = np.asarray(v, float) / np.sum(v); k = 10 ** d
    fl = np.floor(v * k).astype(int); rem = int(round(k - fl.sum()))
    for i in np.argsort(-(v * k - fl))[:rem]: fl[i] += 1
    return [num(q / k, d) for q in fl]


# а, в -- по снижению ошибки в узлах (MDI), градиентный бустинг в обеих схемах;
# б, г -- по перестановке признака на тестовой выборке, нейронная сеть (чистое машинное обучение -- по Y, гибридная -- по Y_corr)
fig, axs = plt.subplots(2, 2, figsize=(16.5 * CM, 13.0 * CM), gridspec_kw=dict(wspace=0.3, hspace=0.42))
x = np.arange(3); w = 0.36
HATCH = {"direct": "", "hybrid": "////"}
for row, p in enumerate(("A", "C")):
    I = pd.read_csv(f"{TAB}/importance_{p}.csv")
    for col, (method, fams, tgt) in enumerate((("MDI (train)", ("GB", "GB"), (None, None)),
                                               ("permutation (test)", ("MLP", "MLP"), ("Y", "Y_corr")))):
        ax = axs[row, col]
        for j, v in enumerate(("direct", "hybrid")):
            q = I[(I.model == fams[j]) & (I.variant == v) & (I.method == method)]
            if tgt[j]: q = q[q.target == tgt[j]]
            s = q.set_index("feature").loc[FEATS]; tot = s["mean"].sum()
            vals = s["mean"] / tot
            ax.bar(x + (j - 0.5) * w, vals, w, color="white" if v == "hybrid" else ST[v]["c"], edgecolor=ST[v]["c"],
                   hatch=HATCH[v], lw=0.8, yerr=(s["std"] / tot) if col == 1 else None, capsize=2, error_kw=dict(lw=0.6))
            for xi, val, lb in zip(x + (j - 0.5) * w, vals, round_sum(vals.values)):
                ax.text(xi, val + 0.03, lb, ha="center", va="bottom")
        ax.set_xticks(x); ax.set_xticklabels([IT[f] for f in FEATS]); ax.set_ylim(0, 1.18)
        ax.set_ylabel("Важность (по снижению\nошибки в узлах)" if col == 0 else "Важность (по\nперестановке признака)")
        plabel(ax, "абвг"[2 * row + col], -0.15)
fig.subplots_adjust(bottom=0.16)
fig.legend(handles=[Patch(facecolor=ST["direct"]["c"], edgecolor=ST["direct"]["c"], label=r"чистое машинное обучение (цель $Y$)"),
                    Patch(facecolor="white", edgecolor=ST["hybrid"]["c"], hatch="////", label=r"гибридная модель (цель $Y_{\mathrm{corr}}$)")],
           loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
savefig(fig, "fig6_importance"); plt.close(fig)


# ---------- рис. 7, 8: физические срезы ----------
def trends_fig(p, name):
    N = pd.read_csv(f"{TAB}/trends_nodes_{p}.csv"); Cv = pd.read_csv(f"{TAB}/trends_curves_{p}.csv")
    fig, axs = plt.subplots(1, 2, figsize=(16.5 * CM, 10.0 * CM), gridspec_kw=dict(wspace=0.27))
    pal = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
    for ax, kind, L in zip(axs, ("a/t", "a/c"), "аб"):
        sl = list(dict.fromkeys(N[N.kind == kind].slice))
        for i, s in enumerate(sl):
            nn = N[N.slice == s]
            ax.plot(nn.x, nn.y, "o", ms=4, mfc="none", mec=pal[i], mew=0.9)
            for key in ("NR", "direct", "hybrid"):
                cc = Cv[(Cv.slice == s) & (Cv.model == key)]
                ax.plot(cc.x, cc.y, ST[key]["ls"], color=pal[i], lw=1.0)
        lbl = lambda s: s.split(": ")[1].replace(".", ",").replace(", c", "; c").replace("a/c=", "$a/c$ = ").replace("a/t=", "$a/t$ = ").replace("c/b=", "$c/b$ = ")
        h1 = [Line2D([], [], color=pal[i], lw=1.4, label=lbl(s)) for i, s in enumerate(sl)]
        ax.legend(handles=h1, loc="upper left" if kind == "a/t" else "upper right", handlelength=1.5)
        lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_, hi_ + (0.6 if kind == "a/t" else 0.35) * (hi_ - lo_))
        ax.set_xlabel(IT[kind]); ax.set_ylabel(r"$Y_\mathrm{A}$" if p == "A" else r"$Y_\mathrm{C}$")
        plabel(ax, L, -0.17)
    h2 = [Line2D([], [], color="k", ls="", marker="o", mfc="none", label="МКЭ (тестовая выборка)"),
          Line2D([], [], color="k", ls=":", label="формула Ньюмана–Раджу"),
          Line2D([], [], color="k", ls="--", label="чистое машинное обучение"),
          Line2D([], [], color="k", ls="-", label="гибридная модель")]
    fig.subplots_adjust(bottom=0.3)
    fig.legend(handles=h2, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    savefig(fig, name); plt.close(fig)


trends_fig("A", "fig7_trends_A")
trends_fig("C", "fig8_trends_C")

# ---------- рис. 9: контроль переобучения (дополнительные материалы) ----------
fig = plt.figure(figsize=(16.5 * CM, 17.5 * CM))
ax = fig.add_axes([0.13, 0.62, 0.36, 0.35])
CVG = pd.read_csv(f"{TAB}/mlp_convergence_A.csv")  # та же процедура, что у итоговых моделей (19_mlp_convergence.py)
for v in ("direct", "hybrid"):
    s = CVG[(CVG.variant == v) & (CVG.kind == "ensemble")]
    ax.plot(s.k, s.train_RMSE, "-", color=ST[v]["c"], lw=1.2, marker=ST[v]["m"], ms=3.5, mfc=ST[v]["mfc"], label=f"{ST[v]['lab']}: обучение")
    ax.plot(s.k, s.val_RMSE, "--", color=ST[v]["c"], lw=1.2, marker=ST[v]["m"], ms=3.5, mfc="white", label=f"{ST[v]['lab']}: проверка")
    nmax = CVG[(CVG.variant == v) & (CVG.kind == "member") & (CVG.k == CVG.k.max())].n_iter.max()
    ax.axvline(nmax, color=ST[v]["c"], lw=0.6, ls=":")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Число итераций обучения")
ax.set_ylabel("Среднеквадратичная\nошибка по $Y$")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=2.0)
plabel(ax, "а", -0.2)
ax = fig.add_axes([0.13, 0.13, 0.84, 0.33])
S = pd.read_csv(f"{TAB}/summary_A.csv"); S = S[S.model != "NR"].reset_index(drop=True)
CI = pd.read_csv(f"{TAB}/cv_independent_summary_A.csv")
S["cvind_RMSE"] = [CI[(CI.model == m) & (CI.variant == v)].RMSE_mean.iloc[0] for m, v in zip(S.model, S.variant)]
SS = load_json("mlp_seedsets_A.json")
for v in ("direct", "hybrid"):
    S.loc[(S.model == "MLP") & (S.variant == v), "test_RMSE"] = SS[v]["RMSE"]["mean"]
xx = np.arange(len(S))
mk = [("fulltrain_RMSE", "обучающая выборка", "v", "0.35", "0.35"), ("cv_RMSE_mean", "случайная перекрёстная проверка", "o", "#2ca02c", "none"),
      ("cvind_RMSE", "блочная перекрёстная проверка", "s", "#7b3fa0", "none"), ("test_RMSE", "тестовая выборка", "D", "k", "none")]
for col, lb, m, c, fc in mk:
    vv = np.maximum(S[col].values, 2e-5)  # у дерева решений ошибка на обучающей выборке ~1e-17 -- показана на уровне 2e-5
    ax.plot(xx, vv, m, color=c, ms=6, mfc=fc, mec=c, label=lb, mew=1.0)
ax.set_yscale("log"); ax.set_ylim(1e-5, 3.0); ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
ax.set_xticks(xx); ax.set_xticklabels([VAR[v] for v in S.variant])
for i in range(0, len(S), 2):
    ax.text(i + 0.5, -0.12, FAM2[S.model[i]], transform=ax.get_xaxis_transform(), ha="center", va="top")
    if i: ax.axvline(i - 0.5, color="0.7", lw=0.5)
ax.set_xlim(-0.5, len(S) - 0.5)
ax.set_ylabel("Среднеквадратичная\nошибка по $Y$"); ax.legend(loc="upper center", ncol=2, handletextpad=0.2, columnspacing=1.0, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
plabel(ax, "б", -0.3)
savefig(fig, "fig9_overfitting"); plt.close(fig)
print("ok")
