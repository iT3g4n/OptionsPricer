"""Running Black-Scholes backwards: which volatility explains a market price?"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from optionspricer.black_scholes import check_inputs
from optionspricer.greeks import normal_pdf
from optionspricer.payoffs import FloatArray, OptionKind, sign


def implied_vol(
    kind: OptionKind,
    option_price: ArrayLike,
    spot: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    rate: ArrayLike,
    dividend: ArrayLike = 0.0,
) -> FloatArray:
    """Return the volatility at which Black-Scholes gives ``option_price``.

    Returns NaN where there is none: the price is at or below its no-arbitrage minimum, or at or
    above its maximum. Real quotes do this often enough that one should not stop a whole chain.

    Method: Newton's method, with bisection as a safety net.

    1. Only time value depends on volatility, so strip out the intrinsic value. By put-call
       parity what remains is the price of the out-of-the-money option at the same strike.
    2. As a function of volatility, that price is S-shaped, steepest at √(2·|ln(F/K)|/T).
       Starting there, Newton's method cannot jump past the answer to higher volatilities.
    3. For lower volatilities the price falls away like exp(-1/σ²), which Newton handles badly,
       so solve for the logarithm of the price there instead.
    """
    check_inputs(spot, strike, expiry, 0)
    V, S, K, T, r, q = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (option_price, spot, strike, expiry, rate, dividend))
    )
    forward = S * np.exp((r - q) * T)
    intrinsic = np.maximum(sign(kind) * (forward - K), 0.0)

    # Scaled by √(F·K), every option depends on just two numbers: moneyness x <= 0 and total
    # volatility s = σ√T.
    target = (V * np.exp(r * T) - intrinsic) / np.sqrt(forward * K)
    x = -np.abs(np.log(forward / K))
    solvable = (target > 0) & (target < np.exp(x / 2)) & (T > 0)

    total_vol = np.full(V.shape, np.nan)
    total_vol[solvable] = _solve(target[solvable], x[solvable])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(total_vol / np.sqrt(T))[()]


def _scaled_price(x: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Scaled price of an out-of-the-money option, and its slope in total volatility s."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(x == 0, 0.0, x / s)
    d1, d2 = ratio + s / 2, ratio - s / 2
    value = np.exp(x / 2) * ndtr(d1) - np.exp(-x / 2) * ndtr(d2)
    return value, np.exp(x / 2) * normal_pdf(d1)


def _solve(target: FloatArray, x: FloatArray) -> FloatArray:
    steepest = np.sqrt(-2 * x)
    use_log = target < _scaled_price(x, steepest)[0]
    low = np.where(use_log, 0.0, steepest)
    high = np.where(use_log, steepest, steepest + 20)  # 20 is past where the price saturates
    s = steepest

    for _ in range(100):
        value, slope = _scaled_price(x, s)
        low = np.where(value < target, s, low)
        high = np.where(value > target, s, high)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = np.where(
                use_log,
                s - np.log(value / target) * value / slope,
                s - (value - target) / slope,
            )
        inside = (newton >= low) & (newton <= high)  # False for NaN too
        updated = np.where(inside, newton, (low + high) / 2)
        if np.all(np.abs(updated - s) <= 1e-14 * updated):
            return updated
        s = updated
    return s
