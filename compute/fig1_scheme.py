"""Рисунок 1: схема пластины с полуэллиптической поверхностной трещиной.
Параметрический угол по Ньюману–Раджу: точка фронта x = c*cos(phi), y = a*sin(phi); phi отсчитывается от
свободной поверхности; построение -- через вспомогательную окружность радиуса c (случай a/c <= 1):
луч под углом phi до окружности, затем проекция параллельно оси симметрии на эллипс."""
import numpy as np
from common import setup_mpl, savefig, CM, panel_label
plt = setup_mpl()
from matplotlib.patches import Polygon, FancyArrowPatch

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5 * CM, 6.6 * CM), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.08))

# ---- (а) аксонометрия пластины ----
ax = ax1
ax.set_aspect("equal"); ax.axis("off")
L, H, T = 4.0, 3.0, 0.8           # ширина 2b, высота, толщина (в условных единицах)
dx, dy = 0.55, 0.45               # смещение по толщине (косоугольная проекция)
front = np.array([[0, 0], [L, 0], [L, H], [0, H]])
top = np.array([[0, H], [L, H], [L + dx, H + dy], [dx, H + dy]])
side = np.array([[L, 0], [L + dx, dy], [L + dx, H + dy], [L, H]])
for P, fc in ((front, "#f2f2f2"), (top, "#e0e0e0"), (side, "#d0d0d0")):
    ax.add_patch(Polygon(P, closed=True, fc=fc, ec="k", lw=0.7))
# трещина на передней грани (плоскость трещины y = H/2), фронт уходит вглубь (по толщине)
yc = H / 2; c = 0.9; a = 0.55
th = np.linspace(0, np.pi, 100)
xs = L / 2 + c * np.cos(th); ds = a * np.sin(th)
ax.plot([L / 2 - c, L / 2 + c], [yc, yc], "k", lw=1.4)
# стрелки нагрузки
for x in np.linspace(0.4, L - 0.4, 5):
    ax.add_patch(FancyArrowPatch((x, H + 0.05), (x, H + 0.75), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="k"))
    ax.add_patch(FancyArrowPatch((x, -0.05), (x, -0.75), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="k"))
ax.text(L + 0.2, H + 0.55, r"$\sigma$", fontsize=10, style="italic")
ax.text(L + 0.2, -0.75, r"$\sigma$", fontsize=10, style="italic")
# размеры 2b и t
ax.annotate("", (0, -0.95), (L, -0.95), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(L / 2, -1.12, r"$2b$", ha="center", va="top")
ax.annotate("", (L + 0.12, 0.0), (L + 0.12 + dx, dy), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(L + 0.5 + dx / 2, dy / 2 - 0.12, r"$t$", ha="left", va="center")
ax.text(L / 2, yc - 0.12, r"$2c$", ha="center", va="top")
ax.set_xlim(-0.3, L + 1.2); ax.set_ylim(-1.5, H + 1.0)
panel_label(ax1, "а", y=0.0)

# ---- (б) плоскость трещины ----
ax = ax2
ax.set_aspect("equal"); ax.axis("off")
B, Tt = 3.6, 1.9
c, a = 1.45, 0.95
ax.add_patch(Polygon([[-B, 0], [B, 0], [B, -Tt], [-B, -Tt]], closed=True, fc="#f2f2f2", ec="k", lw=0.7))
th = np.linspace(0, np.pi, 200)
ax.fill(np.r_[c * np.cos(th)], np.r_[-a * np.sin(th)], fc="#bdbdbd", ec="k", lw=1.0)
# вспомогательная окружность радиуса c и угол phi
phi = np.deg2rad(50)
tt = np.linspace(0, np.pi / 2, 100)
circ_r = c
ax.plot(circ_r * np.cos(tt), -circ_r * np.sin(tt), ls=":", color="k", lw=0.6)
Pc = (circ_r * np.cos(phi), -circ_r * np.sin(phi)); Pe = (c * np.cos(phi), -a * np.sin(phi))
ax.plot([0, Pc[0]], [0, Pc[1]], "k", lw=0.6)
ax.plot([Pc[0], Pe[0]], [Pc[1], Pe[1]], "k:", lw=0.6)
ax.plot(*Pe, "ko", ms=2.5)
arc = np.linspace(0, phi, 30)
ax.plot(0.45 * np.cos(arc), -0.45 * np.sin(arc), "k", lw=0.6)
ax.text(0.55 * np.cos(phi / 2), -0.55 * np.sin(phi / 2) - 0.02, r"$\varphi$", ha="left", va="top")
# точки A и C
ax.plot(0, -a, "ko", ms=3.5); ax.text(0.08, -a - 0.08, "A", ha="left", va="top")
# точка C -- приповерхностная, первый узел МКЭ SIFBench: phi = 6 град. (и 174 град.), а не выход на поверхность (phi = 0)
p6 = np.deg2rad(6.0)
ax.plot(c * np.cos(p6), -a * np.sin(p6), "ko", ms=3.5); ax.text(c + 0.06, -0.12, r"C ($\varphi$ = 6°)", ha="left", va="top")
ax.plot(-c * np.cos(p6), -a * np.sin(p6), "ko", ms=3.5); ax.text(-c - 0.06, -0.12, r"C ($\varphi$ = 174°)", ha="right", va="top")
# размеры
ax.annotate("", (0, 0.25), (c, 0.25), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(c / 2, 0.3, r"$c$", ha="center", va="bottom")
ax.plot([0, 0], [0, 0.32], "k", lw=0.4); ax.plot([c, c], [0.05, 0.32], "k", lw=0.4)
ax.annotate("", (0, 0), (0, -a), arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))  # a: от поверхности по оси симметрии до A
ax.text(-0.07, -a / 2, r"$a$", ha="right", va="center")
ax.annotate("", (B + 0.15, 0), (B + 0.15, -Tt), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(B + 0.22, -Tt / 2, r"$t$", ha="left", va="center")
ax.annotate("", (-B, -Tt - 0.2), (B, -Tt - 0.2), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(0, -Tt - 0.27, r"$2b$", ha="center", va="top")
ax.set_xlim(-B - 0.2, B + 0.6); ax.set_ylim(-Tt - 1.0, 0.75)
panel_label(ax2, "б", y=0.0)
savefig(fig, "fig1_scheme")
