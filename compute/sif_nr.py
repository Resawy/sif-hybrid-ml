"""Эмпирическая формула Ньюмана–Раджу (Newman J.C., Raju I.S., NASA TM-83200, 1981)
для полуэллиптической поверхностной трещины в пластине конечной ширины при растяжении.

    K = S * sqrt(pi*a/Q) * F(a/c, a/t, c/b, phi),
    F = [M1 + M2 (a/t)^2 + M3 (a/t)^4] * g * f_phi * f_w,

phi -- параметрический (эллиптический) угол, phi = 90 град. -- самая глубокая точка (A),
phi = 0/180 град. -- выход фронта на свободную поверхность (C).
b -- ПОЛУширина пластины (ширина пластины 2b) в обозначениях Ньюмана–Раджу.

Безразмерный КИН Y = K / (S sqrt(pi a)) = F / sqrt(Q).
Область применимости по NASA TM-83200: 0 < a/c <= 2, 0 <= a/t < 1 (рекомендация a/t < 0.8
по точности), c/b < 0.5, 0 <= phi <= pi.
Все функции векторизованы (numpy broadcasting).
"""
import numpy as np


def shape_factor_Q(ac):
    ac = np.asarray(ac, dtype=float)
    return np.where(ac <= 1.0, 1.0 + 1.464 * ac ** 1.65, 1.0 + 1.464 * (1.0 / ac) ** 1.65)


def boundary_correction_F(ac, at, cb, phi, width="half"):
    """Граничная поправка F. width='half': b -- полуширина (как у NR);
    width='full': переданное cb трактуется как c/W, W -- полная ширина (т.е. b_NR = W/2)."""
    ac, at, cb, phi = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (ac, at, cb, phi)))
    le = ac <= 1.0
    ca = 1.0 / ac
    # a/c <= 1
    M1a = 1.13 - 0.09 * ac
    M2a = -0.54 + 0.89 / (0.2 + ac)
    M3a = 0.5 - 1.0 / (0.65 + ac) + 14.0 * np.clip(1.0 - ac, 0, None) ** 24
    ga = 1.0 + (0.1 + 0.35 * at ** 2) * (1.0 - np.sin(phi)) ** 2
    fpa = (ac ** 2 * np.cos(phi) ** 2 + np.sin(phi) ** 2) ** 0.25
    # a/c > 1
    M1b = np.sqrt(ca) * (1.0 + 0.04 * ca)
    M2b = 0.2 * ca ** 4
    M3b = -0.11 * ca ** 4
    gb = 1.0 + (0.1 + 0.35 * ca * at ** 2) * (1.0 - np.sin(phi)) ** 2
    fpb = (ca ** 2 * np.sin(phi) ** 2 + np.cos(phi) ** 2) ** 0.25
    M1 = np.where(le, M1a, M1b); M2 = np.where(le, M2a, M2b); M3 = np.where(le, M3a, M3b)
    g = np.where(le, ga, gb); fphi = np.where(le, fpa, fpb)
    if width == "half":
        arg = np.pi * cb / 2.0 * np.sqrt(at)
    elif width == "full":
        arg = np.pi * cb * np.sqrt(at)
    elif width == "none":
        arg = np.zeros_like(cb)
    else:
        raise ValueError(width)
    fw = np.sqrt(1.0 / np.cos(arg))
    return (M1 + M2 * at ** 2 + M3 * at ** 4) * g * fphi * fw


def Y_NR(ac, at, cb, phi, width="half"):
    """Безразмерный КИН по Ньюману–Раджу: Y = F/sqrt(Q) = K/(S sqrt(pi a))."""
    return boundary_correction_F(ac, at, cb, phi, width) / np.sqrt(shape_factor_Q(ac))


PHI_A = np.pi / 2
PHI_C = np.deg2rad(6.0)  # первая точка фронта SIFBench


def Y_NR_point(X, point, width="half"):
    """X: массив (n,3) [a/c, a/t, c/b]; point: 'A' (phi=90), 'C' (phi=6 град.) или 'max'
    (максимум по фронту на сетке SIFBench 6...174 град., 128 точек)."""
    X = np.asarray(X, dtype=float)
    ac, at, cb = X[:, 0], X[:, 1], X[:, 2]
    if point == "A":
        return Y_NR(ac, at, cb, PHI_A, width)
    if point == "C":
        return Y_NR(ac, at, cb, PHI_C, width)
    if point == "max":
        phis = np.deg2rad(np.linspace(6, 174, 128))
        return Y_NR(ac[:, None], at[:, None], cb[:, None], phis[None, :], width).max(axis=1)
    raise ValueError(point)


def applicability(ac, at, cb):
    """Список предупреждений об области применимости NR."""
    w = []
    if not (0 < ac <= 2):
        w.append("a/c вне 0 < a/c <= 2 (область формулы Ньюмана–Раджу)")
    if at >= 0.8:
        w.append("a/t >= 0.8: формула Ньюмана–Раджу экстраполируется (рекомендовано a/t < 0.8)")
    if cb >= 0.5:
        w.append("c/b >= 0.5: вне области формулы Ньюмана–Раджу")
    return w


if __name__ == "__main__":
    # самопроверка по известным значениям
    print("Q(a/c=1) =", shape_factor_Q(1.0), "(ожидается 2.464)")
    print("F(a/c=1, a/t->0, c/b->0, phi=90) =", boundary_correction_F(1.0, 0.0, 0.0, PHI_A), "(ожидается 1.04)")
    print("F(a/c=1, a/t->0, phi=0) =", boundary_correction_F(1.0, 0.0, 0.0, 0.0), "(ожидается 1.04*1.1=1.144)")
    print("Y(a/c=1, phi=90) =", Y_NR(1.0, 0.0, 0.0, PHI_A), "= 1.04/sqrt(2.464) =", 1.04 / np.sqrt(2.464))
    print("непрерывность при a/c=1: ", boundary_correction_F(1 - 1e-9, 0.5, 0.2, 0.7),
          boundary_correction_F(1 + 1e-9, 0.5, 0.2, 0.7))
