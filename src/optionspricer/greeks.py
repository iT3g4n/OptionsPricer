"""Sensitivities of the Black-Scholes price, in closed form.

Units are the raw calculus ones: vega and rho are per 1.00 change in volatility or rate (divide
by 100 for "per percentage point"), and theta is per year (divide by 365 for "per day").
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from optionspricer.black_scholes import d1_d2
from optionspricer.payoffs import FloatArray, OptionKind, sign


@dataclass(frozen=True)
class Greeks:
    """Every sensitivity of one option, or arrays of them."""

    delta: FloatArray  # dV/dS
    gamma: FloatArray  # d²V/dS²
    vega: FloatArray  # dV/dσ
    theta: FloatArray  # dV/dt, the change as calendar time passes
    rho: FloatArray  # dV/dr
    vanna: FloatArray  # d²V/dS dσ
    volga: FloatArray  # d²V/dσ²


def normal_pdf(x: FloatArray) -> FloatArray:
    """Density of the standard normal distribution."""
    return np.asarray(np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi))


def greeks(
    kind: OptionKind,
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    rate: ArrayLike,
    vol: ArrayLike,
    dividend: ArrayLike = 0.0,
) -> Greeks:
    """Return every Greek of a European option.

    Needs expiry > 0 and vol > 0. At expiry the payoff has a kink at the strike, where delta
    jumps and gamma is infinite.
    """
    if np.any(np.asarray(expiry) <= 0) or np.any(np.asarray(vol) <= 0):
        raise ValueError("greeks need expiry > 0 and vol > 0")

    w = sign(kind)
    d1, d2 = d1_d2(spot, strike, expiry, rate, vol, dividend)
    S, K, T, r, sigma, q = (
        np.asarray(x, dtype=float) for x in (spot, strike, expiry, rate, vol, dividend)
    )
    root_t = np.sqrt(T)
    stock = S * np.exp(-q * T)
    cash = K * np.exp(-r * T)
    vega = stock * normal_pdf(d1) * root_t

    return Greeks(
        delta=w * np.exp(-q * T) * ndtr(w * d1),
        gamma=np.exp(-q * T) * normal_pdf(d1) / (S * sigma * root_t),
        vega=vega,
        theta=(
            -stock * normal_pdf(d1) * sigma / (2 * root_t)
            - w * r * cash * ndtr(w * d2)
            + w * q * stock * ndtr(w * d1)
        ),
        rho=w * T * cash * ndtr(w * d2),
        vanna=-np.exp(-q * T) * normal_pdf(d1) * d2 / sigma,
        volga=vega * d1 * d2 / sigma,
    )
