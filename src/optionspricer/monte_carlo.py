"""Monte Carlo: pricing by averaging the payoff over simulated futures.

Slower than a formula, and its answer has a margin of error. In return it can price almost
anything, including payoffs that depend on the whole path.
"""

from dataclasses import dataclass

import numpy as np

from optionspricer.black_scholes import check_inputs
from optionspricer.payoffs import FloatArray, OptionKind, payoff


@dataclass(frozen=True)
class Estimate:
    """An average and how far off it is likely to be."""

    value: float
    std_error: float

    @property
    def interval(self) -> tuple[float, float]:
        """95% confidence interval."""
        return self.value - 1.96 * self.std_error, self.value + 1.96 * self.std_error


def estimate(samples: FloatArray) -> Estimate:
    """Average independent samples. The error falls as 1/√n: four times the work halves it."""
    return Estimate(float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(samples.size)))


def simulate_paths(
    spot: float,
    drift: float,
    vol: float,
    expiry: float,
    *,
    steps: int,
    paths: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Simulate geometric Brownian motion, returning shape (paths, steps + 1).

    Uses the exact solution of the equation, so there is no error from the step size. For
    pricing, pass drift = rate - dividend. For real-world paths, pass the expected return.
    """
    check_inputs(spot, 1, expiry, vol)
    dt = expiry / steps
    shocks = rng.standard_normal((paths, steps))
    log_returns = (drift - vol**2 / 2) * dt + vol * np.sqrt(dt) * shocks
    log_paths = np.cumsum(log_returns, axis=1)
    return np.asarray(spot * np.exp(np.pad(log_paths, ((0, 0), (1, 0)))))


def price(
    kind: OptionKind,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    *,
    paths: int = 100_000,
    rng: np.random.Generator,
    antithetic: bool = False,
    control_variate: bool = False,
) -> Estimate:
    """Price a European option, optionally with variance reduction.

    antithetic: pair every random draw z with -z, so lucky and unlucky draws offset.
    control_variate: the simulated stock price has a known average, so measure how far the
        sample missed it and correct the option price by the same token.

    Both options draw ``paths`` terminal prices in total, so their errors compare fairly.
    """
    check_inputs(spot, strike, expiry, vol)
    if antithetic:
        half = rng.standard_normal(paths // 2)
        z = np.stack([half, -half])
    else:
        z = rng.standard_normal((1, paths))

    growth = (rate - dividend - vol**2 / 2) * expiry
    terminal = spot * np.exp(growth + vol * np.sqrt(expiry) * z)
    discount = np.exp(-rate * expiry)
    # A pair (z, -z) is not independent, so each pair's average counts as one sample.
    values = (discount * payoff(kind, terminal, strike)).mean(axis=0)

    if control_variate:
        control = (discount * terminal).mean(axis=0)
        known_mean = spot * np.exp(-dividend * expiry)
        covariance = np.cov(values, control)
        beta = covariance[0, 1] / covariance[1, 1]
        values = values - beta * (control - known_mean)

    return estimate(values)
