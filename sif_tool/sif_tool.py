"""sif_tool -- расчёт коэффициента интенсивности напряжений (КИН) для полуэллиптической
поверхностной трещины в пластине при растяжении гибридной моделью
«эмпирическая формула Ньюмана–Раджу (NASA TM-83200, 1981) + ML-поправка».

    Y_hyb = Y_NR(a/c, a/t, c/b, phi) * Y_corr(a/c, a/t, c/b),   K = sigma * sqrt(pi*a) * Y_hyb,

где Y = K/(sigma sqrt(pi a)) -- безразмерный КИН; Y_corr предсказывает ансамбль из 5 нейронных сетей MLP (разные random_state, среднее; гиперпараметры -- PARAMS),
обученный на данных МКЭ SIFBench (официальная обучающая выборка, 2518 геометрий);
точка фронта: 'A' -- самая глубокая (phi = 90 град.), 'C' -- приповерхностная точка phi = 6 град. (первый узел МКЭ SIFBench, не выход на поверхность phi = 0).
Точность Y_hyb относительно МКЭ ~0,15 % (средняя); абсолютный K дополнительно содержит неопределённость
масштаба ~±1,5 % (калибровочная постоянная SIFBench sigma*sqrt(t) не задана, C_A и C_C различаются на 3 %).
b -- полуширина пластины (как у Ньюмана–Раджу; так же лучше согласуются данные SIFBench).

Область обучения: 0.2 <= a/c <= 2.0; 0.2 <= a/t <= 0.85; 0.01 <= c/b <= 0.4.
Область применимости формулы NR: 0 < a/c <= 2, a/t < 0.8, c/b < 0.5.
Вне этих областей выдаются предупреждения (результат -- экстраполяция).

Использование:
    from sif_tool import predict                           # функция
    predict(0.5, 0.4, 0.1, 'A', sigma=100.0, a=0.004)      # sigma в МПа, a в м -> K в МПа*м^0.5
    python3 sif_tool.py --ac 0.5 --at 0.4 --cb 0.1 --point A --sigma 100 --a 0.004
    python3 sif_tool.py                                    # интерактивный ввод

При первом запуске модель (5 сетей, ~1–2 мин) обучается по CSV SIFBench (путь -- переменная окружения SIFBENCH_TRAIN
или --train) и сохраняется в sif_tool_model.joblib рядом со скриптом; далее загружается.
Требования: python 3, numpy, pandas, scikit-learn, joblib.
"""
import argparse, math, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "sif_tool_model.joblib")
DEFAULT_TRAIN = os.environ.get("SIFBENCH_TRAIN", os.path.join(HERE, "..", "data", "SURFACE_CRACK_TRAIN.csv"))
C_CALIB = None          # калибровочная постоянная sigma*sqrt(t) данных SIFBench (подставляется ниже)
ENS_SEEDS = (42, 0, 1, 2, 3)  # сиды ансамбля MLP
PARAMS = {}             # гиперпараметры модели поправки для точек A и C (подставляются ниже)
TRAIN_BOX = {"a/c": (0.2, 2.0), "a/t": (0.2, 0.85), "c/b": (0.01, 0.4)}
PHI = {"A": np.pi / 2, "C": np.deg2rad(6.0)}  # C -- приповерхностная точка, первый узел МКЭ SIFBench (phi = 6 град.), не phi = 0

# >>> значения, полученные в compute/ (01_nr_calibration.py, 03_tune.py)
C_CALIB = 32.82536241819929  # полная точность (v3): округление до 32,8254 меняет обучение L-BFGS
PARAMS = {'A': ('MLP', {'hidden_layer_sizes': (128, 128), 'alpha': 0.001, 'activation': 'relu'}), 'C': ('MLP', {'hidden_layer_sizes': (128, 128), 'alpha': 0.001, 'activation': 'relu'})}  # лучшая гибридная модель по блочной CV (04_evaluate.py, 13_mlp_ensemble.py)
# <<<


def y_nr(ac, at, cb, phi):
    """Безразмерный КИН по эмпирической формуле Ньюмана–Раджу (растяжение), Y = F/sqrt(Q)."""
    ac, at, cb, phi = (np.asarray(v, dtype=float) for v in (ac, at, cb, phi))
    le = ac <= 1.0
    ca = 1.0 / ac
    Q = np.where(le, 1 + 1.464 * ac ** 1.65, 1 + 1.464 * ca ** 1.65)
    M1 = np.where(le, 1.13 - 0.09 * ac, np.sqrt(ca) * (1 + 0.04 * ca))
    M2 = np.where(le, -0.54 + 0.89 / (0.2 + ac), 0.2 * ca ** 4)
    M3 = np.where(le, 0.5 - 1 / (0.65 + ac) + 14 * np.clip(1 - ac, 0, None) ** 24, -0.11 * ca ** 4)
    g = np.where(le, 1 + (0.1 + 0.35 * at ** 2) * (1 - np.sin(phi)) ** 2,
                 1 + (0.1 + 0.35 * ca * at ** 2) * (1 - np.sin(phi)) ** 2)
    fphi = np.where(le, (ac ** 2 * np.cos(phi) ** 2 + np.sin(phi) ** 2) ** 0.25,
                    (ca ** 2 * np.sin(phi) ** 2 + np.cos(phi) ** 2) ** 0.25)
    fw = np.sqrt(1 / np.cos(np.pi * cb / 2 * np.sqrt(at)))
    return (M1 + M2 * at ** 2 + M3 * at ** 4) * g * fphi * fw / np.sqrt(Q)


def _train(path):
    import pandas as pd
    try:  # один поток BLAS: результат L-BFGS чувствителен к порядку суммирования (как в расчётах статьи)
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    d = pd.read_csv(path)
    rows = []
    for _, s in d.groupby("c_index", sort=True):
        s = s.sort_values("phi"); K = s["K-T"].values
        rows.append((s["a/c"].iloc[0], s["a/t"].iloc[0], s["c/b"].iloc[0],
                     np.interp(np.pi / 2, s.phi.values, K), 0.5 * (K[0] + K[-1])))
    R = np.array(rows); X = R[:, :3]
    models = {}
    for j, pt in ((3, "A"), (4, "C")):
        Y = R[:, j] / (C_CALIB * np.sqrt(np.pi * X[:, 1]))
        ycorr = Y / y_nr(X[:, 0], X[:, 1], X[:, 2], PHI[pt])
        kind, prm = PARAMS[pt]
        X = np.ascontiguousarray(X); ycorr = np.ascontiguousarray(ycorr)
        if kind == "MLP":  # ансамбль из 5 сетей с разными random_state, прогноз -- среднее
            models[pt] = [Pipeline([("scaler", StandardScaler()),
                                    ("mlp", MLPRegressor(solver="lbfgs", max_iter=3000, tol=1e-8, random_state=s, **prm))]).fit(X, ycorr)
                          for s in ENS_SEEDS]
        else:
            models[pt] = [GradientBoostingRegressor(random_state=42, **prm).fit(X, ycorr)]
    import joblib
    joblib.dump(models, MODEL_FILE)
    return models


_MODELS = None


def _models(train_path=None):
    global _MODELS
    if _MODELS is None:
        import joblib
        if os.path.exists(MODEL_FILE) and train_path is None:
            _MODELS = joblib.load(MODEL_FILE)
        else:
            _MODELS = _train(train_path or DEFAULT_TRAIN)
    return _MODELS


def check_domain(ac, at, cb):
    """Предупреждения о выходе за область обучения и область применимости формулы NR."""
    w = []
    for name, v in (("a/c", ac), ("a/t", at), ("c/b", cb)):
        lo, hi = TRAIN_BOX[name]
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            w.append(f"{name} = {v:g} вне области обучения [{lo:g}; {hi:g}] -- экстраполяция ML-поправки")
    if not (0 < ac <= 2): w.append("a/c вне 0 < a/c <= 2 -- вне области формулы Ньюмана–Раджу")
    if at >= 0.8: w.append("a/t >= 0.8 -- формула Ньюмана–Раджу рекомендована при a/t < 0.8")
    if cb >= 0.5: w.append("c/b >= 0.5 -- вне области формулы Ньюмана–Раджу")
    return w


def predict(ac, at, cb, point="A", sigma=None, a=None, train_path=None):
    """Возвращает словарь: Y_NR, Y_corr, Y_hyb и (если заданы sigma и a) K = sigma*sqrt(pi*a)*Y_hyb,
    а также список предупреждений. Единицы K -- единицы sigma, умноженные на sqrt(единицы a)."""
    point = point.upper()
    if point not in PHI: raise ValueError("point: 'A' или 'C'")
    if ac <= 0 or at <= 0 or cb < 0 or at >= 1: raise ValueError("нужно a/c > 0, 0 < a/t < 1, c/b >= 0")
    ynr = float(y_nr(ac, at, cb, PHI[point]))
    ycorr = float(np.mean([m.predict(np.array([[ac, at, cb]]))[0] for m in _models(train_path)[point]]))
    res = dict(point=point, Y_NR=ynr, Y_corr=ycorr, Y_hyb=ynr * ycorr, warnings=check_domain(ac, at, cb))
    if sigma is not None and a is not None:
        res["K_NR"] = sigma * math.sqrt(math.pi * a) * ynr
        res["K"] = sigma * math.sqrt(math.pi * a) * res["Y_hyb"]
    return res


def _print(r):
    print(f"Точка {r['point']}:  Y_NR = {r['Y_NR']:.4f}   Y_corr = {r['Y_corr']:.4f}   Y_hyb = {r['Y_hyb']:.4f}")
    if "K" in r:
        print(f"  K (гибрид) = {r['K']:.4g}    K (Ньюман–Раджу) = {r['K_NR']:.4g}")
    for w in r["warnings"]:
        print("  ПРЕДУПРЕЖДЕНИЕ:", w)


def main(argv=None):
    p = argparse.ArgumentParser(description="КИН полуэллиптической поверхностной трещины (NR + ML-поправка)")
    p.add_argument("--ac", type=float); p.add_argument("--at", type=float); p.add_argument("--cb", type=float)
    p.add_argument("--point", default="A", choices=["A", "C", "a", "c"])
    p.add_argument("--sigma", type=float, help="номинальное напряжение (например, МПа)")
    p.add_argument("--a", type=float, help="глубина трещины (например, м)")
    p.add_argument("--train", help="путь к SURFACE_CRACK_TRAIN.csv (переобучить модель)")
    x = p.parse_args(argv)
    warnings.filterwarnings("ignore")
    if x.ac is None:  # интерактивный режим
        while True:
            try:
                ac = float(input("a/c: ")); at = float(input("a/t: ")); cb = float(input("c/b: "))
                pt = (input("точка фронта A/C [A]: ").strip() or "A")
                s = input("sigma (Enter -- пропустить): ").strip()
                a = input("a (Enter -- пропустить): ").strip() if s else ""
                _print(predict(ac, at, cb, pt, float(s) if s else None, float(a) if a else None, x.train))
                x.train = None
            except ValueError as e:
                print("Ошибка ввода:", e)
            if input("Продолжить? (y/n): ").strip().lower() != "y":
                break
    else:
        _print(predict(x.ac, x.at, x.cb, x.point, x.sigma, x.a, x.train))


if __name__ == "__main__":
    main()
