"""Merton's jump-diffusion model: Black-Scholes plus occasional sudden jumps.

Between jumps the price moves as in Black-Scholes. Jumps arrive at random, ``jump_rate`` times a
year on average, and each multiplies the price by exp(J) with J ~ Normal(jump_mean, jump_vol²).
A negative ``jump_mean`` means crashes, which is enough to produce a realistic volatility smile.
"""

import numpy as np
from numpy.typing import ArrayLike

from optionspricer import black_scholes
from optionspricer.payoffs import FloatArray, OptionKind


def price(
    kind: OptionKind,
    spot: float,
    strike: ArrayLike,
    expiry: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    *,
    jump_rate: float,
    jump_mean: float,
    jump_vol: float,
) -> FloatArray:
    """Price a European option.

    Given exactly n jumps, the final price is still lognormal, so Black-Scholes applies with an
    adjusted rate and volatility. The answer is the average over n, weighted by its probability.
    """
    log_growth = jump_mean + jump_vol**2 / 2
    mean_jump = float(np.exp(log_growth) - 1)
    intensity = jump_rate * (1 + mean_jump) * expiry

    total: FloatArray = np.zeros(np.shape(strike))
    weight = float(np.exp(-intensity))
    terms = int(intensity + 12 * np.sqrt(intensity) + 20)  # the rest are negligible
    for n in range(terms):
        rate_n = rate - jump_rate * mean_jump + n * log_growth / expiry
        vol_n = np.sqrt(vol**2 + n * jump_vol**2 / expiry)
        total += weight * black_scholes.price(kind, spot, strike, expiry, rate_n, vol_n, dividend)
        weight *= intensity / (n + 1)
    return np.asarray(total)[()]


def simulate_paths(
    spot: float,
    drift: float,
    vol: float,
    expiry: float,
    *,
    jump_rate: float,
    jump_mean: float,
    jump_vol: float,
    steps: int,
    paths: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Simulate prices with jumps, returning shape (paths, steps + 1).

    The drift is reduced to offset the average jump, so ``drift`` is still the expected return.
    """
    dt = expiry / steps
    mean_jump = np.exp(jump_mean + jump_vol**2 / 2) - 1
    shape = (paths, steps)
    jumps = rng.poisson(jump_rate * dt, shape)
    log_returns = (
        (drift - jump_rate * mean_jump - vol**2 / 2) * dt
        + vol * np.sqrt(dt) * rng.standard_normal(shape)
        + jump_mean * jumps
        + jump_vol * np.sqrt(jumps) * rng.standard_normal(shape)
    )
    log_paths = np.cumsum(log_returns, axis=1)
    return np.asarray(spot * np.exp(np.pad(log_paths, ((0, 0), (1, 0)))))
