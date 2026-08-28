"""Synthetic IRRBB deposit pass-through data generator.

Simulates a multi-year monthly market-rate path that sweeps through a
low/negative-rate regime and a hiking cycle (mirroring 2005-2024 EUR rate
history without using any real/proprietary data), and a deposit rate that
responds to the market rate through a *known* sigmoid pass-through curve
plus noise. Because the ground-truth curve is known, estimation results
produced later in the pipeline can be checked against it directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Ground-truth pass-through curve parameters (rates expressed in % points).
# deposit_rate(r) = D_MIN + (D_MAX - D_MIN) * sigmoid(K * (r - R0))
TRUE_PARAMS = {
    "d_min": 0.05,   # floor deposit rate: banks won't go far below zero for retail sight deposits
    "d_max": 3.20,   # cap deposit rate: pass-through saturates even at high market rates
    "k": 1.15,       # steepness of the transition
    "r0": 2.00,      # inflection point (% market rate) where pass-through accelerates
}

SEGMENT = "retail_sight_eur"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def true_deposit_curve(r: np.ndarray, d_min: float, d_max: float, k: float, r0: float) -> np.ndarray:
    """Deposit rate as an S-curve of the market rate."""
    return d_min + (d_max - d_min) * sigmoid(k * (r - r0))


def true_marginal_pass_through(r: np.ndarray, d_min: float, d_max: float, k: float, r0: float) -> np.ndarray:
    """Instantaneous pass-through beta(r) = d(deposit_rate)/d(market_rate).

    This is the derivative of the logistic curve above: a bell-shaped
    function of the rate level, near zero in the floor/cap regions and
    maximal around the inflection point r0. This is the "pass-through
    is not constant, it depends on the level of rates" behaviour.
    """
    s = sigmoid(k * (r - r0))
    return k * (d_max - d_min) * s * (1.0 - s)


def _simulate_market_rate_path(n_months: int, seed: int) -> np.ndarray:
    """Piecewise target schedule + mean-reverting (OU) noise around it.

    The schedule deliberately sweeps from a pre-crisis level, through a
    prolonged near-zero/negative regime, through a hiking cycle, to a
    plateau -- so the resulting sample covers the full domain of the
    sigmoid and the pass-through parameters stay identifiable.
    """
    rng = np.random.default_rng(seed)

    # Regime breakpoints (in months) and their target rate levels (%).
    breakpoints = [0, 60, 132, 168, n_months]
    levels = [3.5, -0.4, -0.4, 4.2, 3.6]

    target = np.interp(
        np.arange(n_months),
        breakpoints,
        levels,
    )

    # Ornstein-Uhlenbeck deviations around the moving target.
    kappa = 0.35   # mean-reversion speed
    sigma = 0.18   # monthly shock size (% points)
    dev = np.zeros(n_months)
    for t in range(1, n_months):
        dev[t] = dev[t - 1] + kappa * (0 - dev[t - 1]) + sigma * rng.standard_normal()

    return target + dev


def simulate_deposit_dataset(
    n_months: int = 240,
    start_date: str = "2005-01-01",
    noise_sd: float = 0.05,
    noise_rho: float = 0.35,
    seed: int = 42,
    params: dict | None = None,
) -> pd.DataFrame:
    """Build the synthetic (market_rate, deposit_rate) monthly panel.

    Returns a DataFrame with columns:
      event_timestamp, segment, market_rate, deposit_rate,
      true_deposit_rate, true_pass_through
    The `true_*` columns are the noiseless ground truth, kept only for
    validating the estimation step in the demo -- they are dropped before
    features are pushed into Feast / used for training.
    """
    p = {**TRUE_PARAMS, **(params or {})}
    rng = np.random.default_rng(seed + 1)

    market_rate = _simulate_market_rate_path(n_months, seed)
    true_deposit = true_deposit_curve(market_rate, **p)
    true_pt = true_marginal_pass_through(market_rate, **p)

    # AR(1) noise so residuals look like realistic sluggish deposit repricing
    # rather than iid measurement error, without changing the point estimates
    # a curve fit would recover.
    noise = np.zeros(n_months)
    for t in range(1, n_months):
        noise[t] = noise_rho * noise[t - 1] + noise_sd * rng.standard_normal()
    deposit_rate = np.clip(true_deposit + noise, a_min=0.0, a_max=None)

    dates = pd.date_range(start=start_date, periods=n_months, freq="MS")

    df = pd.DataFrame(
        {
            "event_timestamp": dates,
            "segment": SEGMENT,
            "market_rate": market_rate,
            "deposit_rate": deposit_rate,
            "true_deposit_rate": true_deposit,
            "true_pass_through": true_pt,
        }
    )
    return df


if __name__ == "__main__":
    df = simulate_deposit_dataset()
    print(df.head())
    print(df.describe())
