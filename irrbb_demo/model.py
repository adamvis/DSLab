"""Estimation and inference for the sigmoid IRRBB deposit pass-through model.

The model treats the deposit rate as a logistic ("S-curve") function of the
market rate:

    deposit_rate(r) = d_min + (d_max - d_min) / (1 + exp(-k * (r - r0)))

Pass-through -- how much of a change in market rates gets passed on to the
deposit rate -- is the derivative of this curve, d(deposit_rate)/dr. Because
the curve is a logistic, that derivative is a bell-shaped function of the
rate level: pass-through is weak near the floor (deep negative/zero rates,
where banks resist cutting further) and near the cap (very high rates,
where the deposit franchise saturates), and strongest around the inflection
point r0. That is the "pass-through is not constant, it depends on the
level of rates" behaviour this whole demo exists to show.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import curve_fit


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _deposit_curve(r: np.ndarray, d_min: float, d_max: float, k: float, r0: float) -> np.ndarray:
    return d_min + (d_max - d_min) * _sigmoid(k * (r - r0))


@dataclass
class SigmoidPassThroughParams:
    d_min: float
    d_max: float
    k: float
    r0: float

    def as_dict(self) -> dict:
        return asdict(self)


class SigmoidPassThroughModel:
    """Nonlinear-least-squares estimator + predictor for the pass-through curve."""

    def __init__(self, params: SigmoidPassThroughParams | None = None):
        self.params = params
        self.cov_: np.ndarray | None = None

    @property
    def is_fitted(self) -> bool:
        return self.params is not None

    def fit(self, market_rate: np.ndarray, deposit_rate: np.ndarray) -> "SigmoidPassThroughModel":
        market_rate = np.asarray(market_rate, dtype=float)
        deposit_rate = np.asarray(deposit_rate, dtype=float)

        # Reasonable starting guesses / bounds for rates expressed in % points.
        p0 = [deposit_rate.min(), deposit_rate.max() + 0.5, 1.0, float(np.median(market_rate))]
        bounds = (
            [-2.0, 0.0, 0.01, -10.0],
            [2.0, 15.0, 20.0, 15.0],
        )

        popt, pcov = curve_fit(
            _deposit_curve,
            market_rate,
            deposit_rate,
            p0=p0,
            bounds=bounds,
            maxfev=20000,
        )
        self.params = SigmoidPassThroughParams(*popt)
        self.cov_ = pcov
        return self

    def _require_fit(self) -> SigmoidPassThroughParams:
        if self.params is None:
            raise RuntimeError("Model is not fitted yet. Call .fit(...) first.")
        return self.params

    def predict(self, market_rate: np.ndarray) -> np.ndarray:
        """Predicted deposit rate level at a given market rate."""
        p = self._require_fit()
        return _deposit_curve(np.asarray(market_rate, dtype=float), **p.as_dict())

    def pass_through(self, market_rate: np.ndarray) -> np.ndarray:
        """Marginal (instantaneous) pass-through beta(r) = d(deposit_rate)/dr."""
        p = self._require_fit()
        r = np.asarray(market_rate, dtype=float)
        s = _sigmoid(p.k * (r - p.r0))
        return p.k * (p.d_max - p.d_min) * s * (1.0 - s)

    def metrics(self, market_rate: np.ndarray, deposit_rate: np.ndarray) -> dict:
        pred = self.predict(market_rate)
        resid = np.asarray(deposit_rate, dtype=float) - pred
        rmse = float(np.sqrt(np.mean(resid**2)))
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((deposit_rate - np.mean(deposit_rate)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        return {"rmse": rmse, "r2": r2}

    def to_dict(self) -> dict:
        return self._require_fit().as_dict()

    @classmethod
    def from_dict(cls, d: dict) -> "SigmoidPassThroughModel":
        return cls(SigmoidPassThroughParams(**d))
