"""Binomial trees: pricing by working backwards through up and down moves.

This is the Cox-Ross-Rubinstein tree. Each step multiplies the price by u = exp(σ√Δt) or
d = 1/u. As the steps shrink, the tree approaches the lognormal world of Black-Scholes, but
unlike the formula it can also check at every node whether early exercise pays.
"""

from dataclasses import dataclass

import numpy as np

from optionspricer.black_scholes import check_inputs
from optionspricer.payoffs import FloatArray, OptionKind, payoff


@dataclass(frozen=True)
class TreeResult:
    """A tree price, plus where early exercise starts to pay."""

    price: float
    times: FloatArray
    exercise_boundary: FloatArray
    """Spot price at which to exercise, per time. NaN where no node in the tree exercises."""


def solve_tree(
    kind: OptionKind,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    *,
    steps: int = 500,
    american: bool = False,
) -> TreeResult:
    """Price one option on a recombining tree, European by default."""
    check_inputs(spot, strike, expiry, vol)
    if expiry == 0 or vol == 0:
        raise ValueError("the tree needs expiry > 0 and vol > 0")
    if steps < 1:
        raise ValueError("steps must be at least 1")

    dt = expiry / steps
    up = np.exp(vol * np.sqrt(dt))
    down = 1 / up
    # The one probability that makes the stock earn the risk-free rate on average.
    p = (np.exp((rate - dividend) * dt) - down) / (up - down)
    if not 0 < p < 1:
        raise ValueError(
            f"risk-neutral probability {p:.3f} is outside (0, 1): use more steps, because each "
            "move is too small to keep up with the interest rate"
        )
    discount = np.exp(-rate * dt)

    # Node j of step i has had j up moves, so its price is spot * u^(2j - i).
    values = payoff(kind, spot * up ** (2.0 * np.arange(steps + 1) - steps), strike)
    boundary = np.full(steps + 1, np.nan)
    boundary[-1] = strike

    for i in range(steps - 1, -1, -1):
        values = discount * (p * values[1:] + (1 - p) * values[:-1])
        if american:
            spots = spot * up ** (2.0 * np.arange(i + 1) - i)
            exercise = payoff(kind, spots, strike)
            pays = (exercise > values) & (exercise > 0)
            if pays.any():
                # Puts exercise when the price is low, calls when it is high.
                boundary[i] = spots[pays].min() if kind == "put" else spots[pays].max()
            values = np.maximum(values, exercise)

    return TreeResult(float(values[0]), np.linspace(0, expiry, steps + 1), boundary)


def price(
    kind: OptionKind,
    spot: float,
    strike: float,
    expiry: float,
    rate: float,
    vol: float,
    dividend: float = 0.0,
    *,
    steps: int = 500,
    american: bool = False,
) -> float:
    """Return just the tree price. See ``solve_tree`` for the exercise boundary."""
    return solve_tree(
        kind, spot, strike, expiry, rate, vol, dividend, steps=steps, american=american
    ).price
