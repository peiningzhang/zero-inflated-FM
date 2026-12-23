"""MEPS expenditure prediction baselines with unified sampling API."""

from __future__ import annotations

import json
import time
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, TweedieRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

try:
    import statsmodels.api as sm
except ImportError:
    sm = None

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

from src.baselines.probability_calibration import BaselineCalibrator, logits_from_p0


def _rmse(y, pred) -> float:
    return float(np.sqrt(mean_squared_error(y, pred)))


def _mape(y, pred) -> float:
    mask = y > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y[mask] - pred[mask]) / y[mask])))


class BaselinePredictor(ABC):
    name: str
    _calibrator: BaselineCalibrator | None = None

    def set_calibrator(self, calibrator: BaselineCalibrator | None) -> None:
        self._calibrator = calibrator

    @abstractmethod
    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        ...

    @abstractmethod
    def predict_point(self, x: np.ndarray) -> np.ndarray:
        ...

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        """Log-odds for P(Y=0|X) before post-hoc calibration."""
        raise NotImplementedError

    def predict_p0(self, x: np.ndarray, calibrated: bool = True) -> np.ndarray:
        lg = self.raw_zero_logits(x)
        if calibrated and self._calibrator is not None:
            return self._calibrator.prob_zero(lg)
        return 1.0 / (1.0 + np.exp(-lg))

    @abstractmethod
    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        ...

    def fit_predict_metrics(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        k: int = 200,
        seed: int = 42,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0
        pred = self.predict_point(x_test)
        samples = self.sample(x_test, k=k, seed=seed)
        return {
            "rmse": _rmse(y_test, pred),
            "mae": float(mean_absolute_error(y_test, pred)),
            "mape": _mape(y_test, pred),
            "train_time_sec": elapsed,
            "samples": samples,
            "predict_point": pred,
            "predict_p0": self.predict_p0(x_test),
        }


class _LogisticZeroStage:
    def __init__(self) -> None:
        self.clf = LogisticRegression(max_iter=500, class_weight="balanced")

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        is_pos = (y > 0).astype(int)
        self.clf.fit(x, is_pos)

    def zero_logits(self, x: np.ndarray) -> np.ndarray:
        return -self.clf.decision_function(x)

    def p0(self, x: np.ndarray) -> np.ndarray:
        return np.clip(1.0 / (1.0 + np.exp(self.clf.decision_function(x))), 0.0, 1.0)

    def p_pos(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(x)[:, 1]


def _bernoulli_zero_samples(p0: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """(n, k) mask: 1 => draw is zero."""
    n = len(p0)
    u = rng.uniform(size=(n, k))
    return (u < p0[:, None]).astype(np.float32)


class TwoPartGBRPredictor(BaselinePredictor):
    """Legacy two-part: logistic + GBR on log(Y+)."""

    name = "two_part_gbr"

    def __init__(self) -> None:
        self.stage1 = _LogisticZeroStage()
        self.reg = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=0)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.stage1.fit(x_train, y_train)
        mask = y_train > 0
        self.reg.fit(x_train[mask], np.log1p(y_train[mask]))

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        return self.stage1.zero_logits(x)

    def predict_point(self, x: np.ndarray) -> np.ndarray:
        p_pos = self.stage1.p_pos(x)
        amt = np.expm1(self.reg.predict(x))
        return np.clip(p_pos * amt, 0, None)

    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        p0 = self.predict_p0(x)
        is_zero = _bernoulli_zero_samples(p0, k, rng)
        log_amt = self.reg.predict(x)
        noise = rng.normal(0, 0.25, size=(len(x), k))
        draws = np.expm1(log_amt[:, None] + noise)
        draws = np.clip(draws, 0, None)
        return np.where(is_zero > 0, 0.0, draws).astype(np.float32)


class TwoPartLogNormalPredictor(BaselinePredictor):
    name = "two_part_lognormal"

    def __init__(self) -> None:
        self.stage1 = _LogisticZeroStage()
        self.reg = LinearRegression()
        self.sigma_: float = 0.4

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.stage1.fit(x_train, y_train)
        mask = y_train > 0
        log_y = np.log1p(y_train[mask])
        self.reg.fit(x_train[mask], log_y)
        resid = log_y - self.reg.predict(x_train[mask])
        self.sigma_ = float(max(np.std(resid, ddof=1), 0.05))

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        return self.stage1.zero_logits(x)

    def predict_point(self, x: np.ndarray) -> np.ndarray:
        p_pos = self.stage1.p_pos(x)
        mu = self.reg.predict(x)
        amt = np.expm1(mu + 0.5 * self.sigma_**2)
        return np.clip(p_pos * amt, 0, None)

    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        p0 = self.predict_p0(x)
        is_zero = _bernoulli_zero_samples(p0, k, rng)
        mu = self.reg.predict(x)
        log_draws = rng.normal(mu[:, None], self.sigma_, size=(len(x), k))
        draws = np.expm1(log_draws)
        return np.where(is_zero > 0, 0.0, np.clip(draws, 0, None)).astype(np.float32)


class TwoPartGammaPredictor(BaselinePredictor):
    name = "two_part_gamma"

    def __init__(self) -> None:
        self.stage1 = _LogisticZeroStage()
        self._glm = None
        self._fallback = LinearRegression()
        self._use_glm = False
        self.shape_: float = 2.0

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.stage1.fit(x_train, y_train)
        mask = y_train > 0
        x_pos = x_train[mask]
        y_pos = y_train[mask]
        if sm is not None and len(y_pos) > x_pos.shape[1] + 5:
            try:
                self._glm = sm.GLM(
                    y_pos,
                    sm.add_constant(x_pos, has_constant="add"),
                    family=sm.families.Gamma(sm.families.links.Log()),
                ).fit()
                self._use_glm = True
                mu = self._glm.predict(sm.add_constant(x_pos, has_constant="add"))
                resid = y_pos / np.clip(mu, 1e-6, None)
                self.shape_ = float(max(1.0 / np.var(resid, ddof=1), 0.5))
                return
            except Exception as exc:
                warnings.warn(f"Gamma GLM failed, using log-OLS fallback: {exc}")
        self._use_glm = False
        log_y = np.log1p(y_pos)
        self._fallback.fit(x_pos, log_y)
        resid = log_y - self._fallback.predict(x_pos)
        self.shape_ = float(max(2.0, 1.0 / max(np.var(resid), 0.01)))

    def _mu_pos(self, x: np.ndarray) -> np.ndarray:
        if self._use_glm and self._glm is not None:
            return np.clip(
                self._glm.predict(sm.add_constant(x, has_constant="add")),
                1e-6,
                None,
            )
        return np.expm1(self._fallback.predict(x))

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        return self.stage1.zero_logits(x)

    def predict_point(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.stage1.p_pos(x) * self._mu_pos(x), 0, None)

    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        p0 = self.predict_p0(x)
        is_zero = _bernoulli_zero_samples(p0, k, rng)
        mu = self._mu_pos(x)
        scale = np.clip(mu / self.shape_, 1e-6, None)
        draws = rng.gamma(self.shape_, scale[:, None], size=(len(x), k))
        return np.where(is_zero > 0, 0.0, np.clip(draws, 0, None)).astype(np.float32)


class TweediePredictor(BaselinePredictor):
    name = "tweedie"

    def __init__(self, power: float = 1.5) -> None:
        self.reg = TweedieRegressor(power=power, alpha=1.0, max_iter=500)
        self.sigma_: float = 1.0

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.reg.fit(x_train, y_train)
        pred = np.clip(self.reg.predict(x_train), 0, None)
        resid = y_train - pred
        self.sigma_ = float(max(np.std(resid), 1.0))

    def predict_point(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.reg.predict(x), 0, None)

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        mu = self.predict_point(x)
        p0 = np.clip(np.exp(-mu / (self.sigma_ + 1e-6)), 1e-6, 1.0 - 1e-6)
        return logits_from_p0(p0)

    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        mu = self.predict_point(x)
        p0 = self.predict_p0(x)
        is_zero = _bernoulli_zero_samples(p0, k, rng)
        noise = rng.normal(0, self.sigma_, size=(len(x), k))
        draws = np.clip(mu[:, None] + noise, 0, None)
        return np.where(is_zero > 0, 0.0, draws).astype(np.float32)


class TwoPartTreePredictor(BaselinePredictor):
    """Two-part with tree regressor on log(Y+)."""

    def __init__(self, backend: str = "xgb") -> None:
        self.backend = backend
        self.name = "two_part_lgbm" if backend == "lgbm" else "two_part_xgb"
        self.stage1 = _LogisticZeroStage()
        self.reg = None
        self.resid_std_: float = 0.3

    def _make_reg(self):
        if self.backend == "lgbm" and LGBMRegressor is not None:
            return LGBMRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.8,
                n_jobs=-1,
                random_state=0,
                verbose=-1,
            )
        if XGBRegressor is not None:
            return XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.8,
                tree_method="hist",
                n_jobs=-1,
                random_state=0,
            )
        return GradientBoostingRegressor(n_estimators=80, max_depth=4, random_state=0)

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.stage1.fit(x_train, y_train)
        mask = y_train > 0
        self.reg = self._make_reg()
        log_y = np.log1p(y_train[mask])
        self.reg.fit(x_train[mask], log_y)
        resid = log_y - self.reg.predict(x_train[mask])
        self.resid_std_ = float(max(np.std(resid, ddof=1), 0.05))

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        return self.stage1.zero_logits(x)

    def predict_point(self, x: np.ndarray) -> np.ndarray:
        p_pos = self.stage1.p_pos(x)
        amt = np.expm1(self.reg.predict(x))
        return np.clip(p_pos * amt, 0, None)

    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        p0 = self.predict_p0(x)
        is_zero = _bernoulli_zero_samples(p0, k, rng)
        log_mu = self.reg.predict(x)
        log_draws = rng.normal(log_mu[:, None], self.resid_std_, size=(len(x), k))
        draws = np.expm1(log_draws)
        return np.where(is_zero > 0, 0.0, np.clip(draws, 0, None)).astype(np.float32)


class SuperLearnerCVPredictor(BaselinePredictor):
    """Two-stage CV super learner on HC-243."""

    name = "super_learner_cv"

    def __init__(self, n_folds: int = 3, seed: int = 42) -> None:
        self.stage1 = _LogisticZeroStage()
        self.n_folds = n_folds
        self.seed = seed
        self.weights_: dict[str, float] = {}
        self.predictors_: dict[str, BaselinePredictor] = {}
        self._fitted = False

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self.stage1.fit(x_train, y_train)
        candidates: dict[str, BaselinePredictor] = {
            "tweedie": TweediePredictor(),
            "two_part_gamma": TwoPartGammaPredictor(),
            "two_part_lognormal": TwoPartLogNormalPredictor(),
        }
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        oof = {name: np.zeros(len(y_train), dtype=np.float64) for name in candidates}
        for train_idx, val_idx in kf.split(x_train):
            x_tr, y_tr = x_train[train_idx], y_train[train_idx]
            x_va = x_train[val_idx]
            for name, model in candidates.items():
                m = type(model)()
                m.fit(x_tr, y_tr)
                oof[name][val_idx] = m.predict_point(x_va)

        errors = {name: mean_squared_error(y_train, pred) for name, pred in oof.items()}
        inv = {name: 1.0 / max(err, 1e-6) for name, err in errors.items()}
        total = sum(inv.values())
        self.weights_ = {name: w / total for name, w in inv.items()}

        self.predictors_ = {name: type(model)() for name, model in candidates.items()}
        for model in self.predictors_.values():
            model.fit(x_train, y_train)
        self._fitted = True

    def predict_point(self, x: np.ndarray) -> np.ndarray:
        pred = np.zeros(len(x), dtype=np.float64)
        for name, w in self.weights_.items():
            pred += w * self.predictors_[name].predict_point(x)
        return np.clip(pred, 0, None)

    def raw_zero_logits(self, x: np.ndarray) -> np.ndarray:
        return self.stage1.zero_logits(x)

    def sample(self, x: np.ndarray, k: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        names = list(self.weights_.keys())
        weights = np.array([self.weights_[n] for n in names])
        weights /= weights.sum()
        choice = rng.choice(len(names), size=k, p=weights)
        out = np.zeros((len(x), k), dtype=np.float32)
        p0 = self.predict_p0(x)
        is_zero = _bernoulli_zero_samples(p0, k, rng)
        for j, name in enumerate(names):
            mask_j = choice == j
            if not mask_j.any():
                continue
            cols = np.where(mask_j)[0]
            sub = self.predictors_[name].sample(x, len(cols), seed + j)
            out[:, cols] = sub
        return np.where(is_zero > 0, 0.0, out).astype(np.float32)


# Backward-compatible functional API
def two_part_predict(x_train, y_train, x_test) -> np.ndarray:
    m = TwoPartGBRPredictor()
    m.fit(x_train, y_train)
    return m.predict_point(x_test)


def tweedie_predict(x_train, y_train, x_test) -> np.ndarray:
    m = TweediePredictor()
    m.fit(x_train, y_train)
    return m.predict_point(x_test)


def super_learner_simple(x_train, y_train, x_test) -> np.ndarray:
    p1 = two_part_predict(x_train, y_train, x_test)
    p2 = tweedie_predict(x_train, y_train, x_test)
    return 0.5 * (p1 + p2)


def _xgb_predict(x_train, y_train, x_test) -> np.ndarray:
    m = TwoPartTreePredictor(backend="xgb")
    m.stage1.fit(x_train, y_train)
    mask = y_train > 0
    m.reg = m._make_reg()
    m.reg.fit(x_train[mask], np.log1p(y_train[mask]))
    return m.predict_point(x_test)


def gbm_predict(x_train, y_train, x_test, model) -> np.ndarray:
    m = TwoPartGBRPredictor()
    m.stage1.fit(x_train, y_train)
    mask = y_train > 0
    m.reg = model
    m.reg.fit(x_train[mask], np.log1p(y_train[mask]))
    return m.predict_point(x_test)


def get_baseline_registry(skip_lgbm: bool = False) -> dict[str, BaselinePredictor]:
    registry: dict[str, BaselinePredictor] = {
        "two_part_gbr": TwoPartGBRPredictor(),
        "two_part_gamma": TwoPartGammaPredictor(),
        "two_part_lognormal": TwoPartLogNormalPredictor(),
        "tweedie": TweediePredictor(),
        "two_part_xgb": TwoPartTreePredictor(backend="xgb"),
        "super_learner_cv": SuperLearnerCVPredictor(),
        "super_learner_simple": _SimpleSuperLearnerWrapper(),
        "random_forest": _RFTwoPartWrapper(),
    }
    if not skip_lgbm and LGBMRegressor is not None:
        registry["two_part_lgbm"] = TwoPartTreePredictor(backend="lgbm")
    return registry


class _SimpleSuperLearnerWrapper(BaselinePredictor):
    name = "super_learner_simple"

    def fit(self, x_train, y_train) -> None:
        self._x_train, self._y_train = x_train, y_train
        self.stage1 = _LogisticZeroStage()
        self.stage1.fit(x_train, y_train)

    def raw_zero_logits(self, x) -> np.ndarray:
        return self.stage1.zero_logits(x)

    def predict_point(self, x) -> np.ndarray:
        return super_learner_simple(self._x_train, self._y_train, x)

    def sample(self, x, k, seed) -> np.ndarray:
        mu = self.predict_point(x)
        return np.repeat(mu[:, None], k, axis=1).astype(np.float32)


class _RFTwoPartWrapper(BaselinePredictor):
    name = "random_forest"

    def set_calibrator(self, calibrator: BaselineCalibrator | None) -> None:
        super().set_calibrator(calibrator)
        self._inner.set_calibrator(calibrator)

    def fit(self, x_train, y_train) -> None:
        self._inner = TwoPartGBRPredictor()
        self._inner.stage1.fit(x_train, y_train)
        mask = y_train > 0
        self._inner.reg = RandomForestRegressor(
            n_estimators=100, max_depth=12, n_jobs=-1, random_state=0
        )
        self._inner.reg.fit(x_train[mask], np.log1p(y_train[mask]))

    def raw_zero_logits(self, x) -> np.ndarray:
        return self._inner.raw_zero_logits(x)

    def predict_point(self, x) -> np.ndarray:
        return self._inner.predict_point(x)

    def sample(self, x, k, seed) -> np.ndarray:
        return self._inner.sample(x, k, seed)


def fit_predict_baselines(data: dict[str, np.ndarray]) -> dict[str, Any]:
    """Legacy point-metric API."""
    x_train, y_train = data["train"]
    x_test, y_test = data["test"]
    models = {
        "two_part": lambda: two_part_predict(x_train, y_train, x_test),
        "tweedie": lambda: tweedie_predict(x_train, y_train, x_test),
        "xgboost": lambda: _xgb_predict(x_train, y_train, x_test),
        "random_forest": lambda: gbm_predict(
            x_train, y_train, x_test,
            RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=0),
        ),
        "super_learner": lambda: super_learner_simple(x_train, y_train, x_test),
    }
    results = {}
    for name, fn in models.items():
        t0 = time.perf_counter()
        pred = fn()
        elapsed = time.perf_counter() - t0
        results[name] = {
            "rmse": _rmse(y_test, pred),
            "mae": mean_absolute_error(y_test, pred),
            "mape": _mape(y_test, pred),
            "train_time_sec": elapsed,
        }
    return results


def fit_predict_baselines_unified(
    data: dict[str, tuple[np.ndarray, np.ndarray]],
    models: list[str] | None = None,
    k: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit baselines and return point preds + samples for unified metrics."""
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_test, y_test = data["test"]
    registry = get_baseline_registry()
    if models:
        registry = {k: registry[k] for k in models if k in registry}

    out: dict[str, Any] = {}
    for name, model in registry.items():
        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        train_sec = time.perf_counter() - t0
        p0_val = model.predict_p0(x_val)
        p0_test = model.predict_p0(x_test)
        samples_test = model.sample(x_test, k=k, seed=seed)
        out[name] = {
            "train_time_sec": train_sec,
            "predict_point": model.predict_point(x_test),
            "p0_val": p0_val,
            "p0_test": p0_test,
            "samples_test": samples_test,
        }
    out["_splits"] = {
        "y_val": y_val,
        "y_test": y_test,
        "x_val": x_val,
        "x_test": x_test,
    }
    return out
