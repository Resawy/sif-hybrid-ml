"""Определения моделей и сеток гиперпараметров (подбор только на train, 5-fold)."""
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from common import HybridRegressor, SEED

FAMILIES = ["DT", "RF", "GB", "MLP"]
NAMES_RU = {"DT": "Дерево решений", "RF": "Случайный лес", "GB": "Градиентный бустинг", "MLP": "Нейронная сеть (MLP)"}


def base_estimator(fam):
    if fam == "DT":
        return DecisionTreeRegressor(random_state=SEED)
    if fam == "RF":
        return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=1)
    if fam == "GB":
        return GradientBoostingRegressor(random_state=SEED)
    if fam == "MLP":
        return Pipeline([("scaler", StandardScaler()),
                         ("mlp", MLPRegressor(solver="lbfgs", max_iter=3000, tol=1e-8, random_state=SEED))])
    raise ValueError(fam)


GRIDS = {
    "DT": {"max_depth": [6, 8, 10, 12, 15, None], "min_samples_leaf": [1, 2, 4, 8], "min_samples_split": [2, 5, 10]},
    "RF": {"max_depth": [None, 12, 20], "min_samples_leaf": [1, 2, 4], "max_features": [0.34, 0.67, 1.0]},
    "GB": {"n_estimators": [500, 1500], "learning_rate": [0.03, 0.1], "max_depth": [3, 4, 5, 6], "subsample": [0.8, 1.0]},
    "MLP": {"mlp__hidden_layer_sizes": [(32, 32), (64, 64), (128, 128), (64, 64, 64), (128, 128, 128)],
            "mlp__activation": ["tanh", "relu"], "mlp__alpha": [1e-6, 1e-5, 1e-4, 1e-3]},
}
MLP_NITER = 16  # RandomizedSearchCV для MLP (полная сетка 40 сочетаний)


def make_model(fam, variant, point, params=None):
    est = base_estimator(fam)
    if params:
        est.set_params(**params)
    return est if variant == "direct" else HybridRegressor(est, point=point)


def cv5(seed=SEED):
    return KFold(n_splits=5, shuffle=True, random_state=seed)


def grouped_cv(X, n_folds=5, seed=SEED):
    """Блочная CV для подбора гиперпараметров: 5 фолдов по уровням a/c + 5 фолдов по уровням a/t
    (весь уровень параметра исключается из обучения). Возвращает список (train_idx, val_idx)."""
    X = np.asarray(X)
    out = []
    for col in (0, 1):
        lv = np.random.default_rng(seed).permutation(np.unique(X[:, col]))
        for k in range(n_folds):
            hold = lv[k::n_folds]
            m = np.isin(X[:, col], hold)
            out.append((np.where(~m)[0], np.where(m)[0]))
    return out


from sklearn.base import BaseEstimator, RegressorMixin, clone as _clone

ENS_SEEDS = (42, 0, 1, 2, 3)


class SeedEnsemble(BaseEstimator, RegressorMixin):
    """v2: ансамбль из нескольких MLP с разными random_state (среднее предсказаний).
    Входной массив приводится к C-порядку (результат L-BFGS зависит от порядка хранения)."""

    def __init__(self, estimator=None, seeds=ENS_SEEDS):
        self.estimator = estimator; self.seeds = seeds

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=float); y = np.ascontiguousarray(y, dtype=float)
        self.members_ = [_clone(self.estimator).set_params(mlp__random_state=s).fit(X, y) for s in self.seeds]
        return self

    def predict_members(self, X):
        X = np.ascontiguousarray(X, dtype=float)
        return np.array([m.predict(X) for m in self.members_])

    def predict(self, X):
        return self.predict_members(X).mean(0)


SEED_SETS = [(42, 0, 1, 2, 3), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14), (15, 16, 17, 18, 19),
             (20, 21, 22, 23, 24), (25, 26, 27, 28, 29)]  # v3: 6 независимых наборов по 5 сетей; S0 -- основной


def make_mlp_ens(variant, point, params, seeds=ENS_SEEDS):
    est = SeedEnsemble(base_estimator("MLP").set_params(**params), seeds=tuple(seeds))
    return est if variant == "direct" else HybridRegressor(est, point=point)


def members_pred(model, X, point):
    """Предсказания Y отдельных членов ансамбля (для разброса по сидам)."""
    from sif_nr import Y_NR_point
    if isinstance(model, HybridRegressor):
        return Y_NR_point(np.asarray(X, float), point)[None, :] * model.estimator_.predict_members(X)
    return model.predict_members(X)


def eval_grouped_splits(X, n_rep=2, n_folds=5, base_seed=1042):
    """v3: блочная CV для ОЦЕНКИ с перестановками уровней, независимыми от подбора (seed 42):
    seeds 1042, 1043 -> 2 x (5 фолдов по a/c + 5 по a/t) = 20 фолдов."""
    X = np.asarray(X)
    out = []
    for r in range(n_rep):
        for col, nm in ((0, "group_ac"), (1, "group_at")):
            lv = np.random.default_rng(base_seed + r).permutation(np.unique(X[:, col]))
            for k in range(n_folds):
                m = np.isin(X[:, col], lv[k::n_folds])
                out.append((nm, np.where(~m)[0], np.where(m)[0]))
    return out
