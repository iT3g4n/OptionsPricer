"""Delta hedging: the argument behind Black-Scholes, run as an experiment.

Sell an option for its Black-Scholes price, then hold delta shares and keep the rest in cash,
adjusting as the stock moves. If the theory is right, the portfolio ends up worth exactly what
is owed to the option's buyer.
"""

from dataclasses import dataclass

import numpy as np

from optionspricer import black_scholes
from optionspricer.greeks import greeks
from optionspricer.payoffs import FloatArray, OptionKind, payoff


@dataclass(frozen=True)
class HedgeResult:
    """Outcome of hedging along each path."""

    portfolio: FloatArray
    """Stock plus cash, shape (paths, steps + 1). Starts as the premium received."""
    pnl: FloatArray
    """Profit at expiry after paying the option's buyer, one per path."""


def hedge_short_option(
    kind: OptionKind,
    spots: FloatArray,
    strike: float,
    expiry: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    *,
    cost_rate: float = 0.0,
) -> HedgeResult:
    """Sell one option and delta hedge it along every row of ``spots``.

    ``vol`` is the volatility used to price and hedge. The paths can have any other volatility,
    or jumps, which is how to see what happens when the model is wrong.

    ``cost_rate`` is charged on the value of every trade: 0.001 means 0.1%.
    """
    steps = spots.shape[1] - 1
    dt = expiry / steps
    portfolio = np.empty_like(spots)
    portfolio[:, 0] = black_scholes.price(kind, spots[:, 0], strike, expiry, rate, vol, dividend)
    shares = np.zeros(len(spots))

    for i in range(steps):
        spot, next_spot = spots[:, i], spots[:, i + 1]
        delta = greeks(kind, spot, strike, expiry - i * dt, rate, vol, dividend).delta
        cost = cost_rate * np.abs(delta - shares) * spot
        cash = portfolio[:, i] - delta * spot - cost
        shares = delta
        portfolio[:, i + 1] = cash * np.exp(rate * dt) + shares * next_spot * np.exp(dividend * dt)

    final = spots[:, -1]
    portfolio[:, -1] -= cost_rate * np.abs(shares) * final  # close the position
    return HedgeResult(portfolio, portfolio[:, -1] - payoff(kind, final, strike))
