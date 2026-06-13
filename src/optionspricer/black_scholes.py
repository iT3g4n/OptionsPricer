"""The Black-Scholes-Merton formula for European options.

Notation used throughout the package:

    spot      S   price of the underlying today
    strike    K   price the option lets you trade at
    expiry    T   years until the option expires
    rate      r   risk-free rate, continuously compounded
    vol       σ   annualised volatility of log returns (0.2 means 20%)
    dividend  q   continuous dividend yield

Every argument except ``kind`` can be an array, and arrays broadcast together.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from optionspricer.payoffs import FloatArray, OptionKind, sign


def check_inputs(spot: ArrayLike, strike: ArrayLike, expiry: ArrayLike, vol: ArrayLike) -> None:
    """Raise ValueError if the inputs cannot describe a real option."""
    for name, value in (("spot", spot), ("strike", strike)):
        if np.any(np.asarray(value) <= 0):
            raise ValueError(f"{name} must be positive")
    for name, value in (("expiry", expiry), ("vol", vol)):
        if np.any(np.asarray(value) < 0):
            raise ValueError(f"{name} cannot be negative")


def d1_d2(
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    rate: ArrayLike,
    vol: ArrayLike,
    dividend: ArrayLike = 0.0,
) -> tuple[FloatArray, FloatArray]:
    """Return d1 and d2.

    N(d2) is the risk-neutral probability that a call finishes in the money.
    N(d1) is the same probability when wealth is measured in shares instead of cash.
    """
    check_inputs(spot, strike, expiry, vol)
    expiry, vol = np.asarray(expiry, dtype=float), np.asarray(vol, dtype=float)
    carry = (np.asarray(rate, dtype=float) - np.asarray(dividend, dtype=float)) * expiry
    log_moneyness = np.log(np.asarray(spot, dtype=float) / np.asarray(strike, dtype=float)) + carry
    total_vol = vol * np.sqrt(expiry)

    # With no randomness left the outcome is certain, so d1 is +inf, -inf, or 0 exactly at the
    # money. The formula then collapses to the discounted payoff of the forward.
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(log_moneyness == 0, 0.0, log_moneyness / total_vol)
    return scaled + total_vol / 2, scaled - total_vol / 2


def price(
    kind: OptionKind,
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    rate: ArrayLike,
    vol: ArrayLike,
    dividend: ArrayLike = 0.0,
) -> FloatArray:
    """Price a European option.

        call = S·exp(-qT)·N(d1) - K·exp(-rT)·N(d2)
        put  = K·exp(-rT)·N(-d2) - S·exp(-qT)·N(-d1)

    >>> round(float(price("call", spot=42, strike=40, expiry=0.5, rate=0.10, vol=0.20)), 2)
    4.76
    """
    w = sign(kind)
    d1, d2 = d1_d2(spot, strike, expiry, rate, vol, dividend)
    expiry = np.asarray(expiry, dtype=float)
    stock_leg = np.asarray(spot) * np.exp(-np.asarray(dividend) * expiry) * ndtr(w * d1)
    cash_leg = np.asarray(strike) * np.exp(-np.asarray(rate) * expiry) * ndtr(w * d2)
    return np.asarray(w * (stock_leg - cash_leg))[()]
