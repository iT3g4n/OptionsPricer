"""Option chains: a synthetic one, real ones from a CSV file, and the smile inside either."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from optionspricer import jump_diffusion
from optionspricer.implied_vol import implied_vol
from optionspricer.payoffs import FloatArray

CSV_COLUMNS = ("spot", "expiry", "strike", "call", "put")


@dataclass(frozen=True)
class OptionChain:
    """Mid-market prices of calls and puts that share one expiry."""

    spot: float
    expiry: float
    strikes: FloatArray
    calls: FloatArray
    puts: FloatArray


def parity_forward(chain: OptionChain) -> tuple[float, float]:
    """Read the forward price and discount factor out of the option prices themselves.

    Put-call parity says C - P = D·(F - K), a straight line in the strike. Its slope gives the
    discount factor D and its intercept gives the forward F, so there is no need to guess the
    interest rate or the dividends. Only strikes within 10% of spot are used, because those
    options trade most.
    """
    near = np.abs(chain.strikes / chain.spot - 1) < 0.10
    if near.sum() < 2:
        raise ValueError("need at least two strikes within 10% of spot to fit the forward")
    slope, intercept = np.polyfit(chain.strikes[near], (chain.calls - chain.puts)[near], 1)
    return float(-intercept / slope), float(-slope)


def smile(chain: OptionChain) -> FloatArray:
    """Implied volatility at each strike, from whichever option is out of the money.

    Those are the ones that trade, and their whole price is time value. NaN marks quotes that no
    volatility can explain.
    """
    forward, discount = parity_forward(chain)
    rate = -np.log(discount) / chain.expiry
    dividend = rate - np.log(forward / chain.spot) / chain.expiry
    args = (chain.spot, chain.strikes, chain.expiry, rate, dividend)
    return np.where(
        chain.strikes < forward,
        implied_vol("put", chain.puts, *args),
        implied_vol("call", chain.calls, *args),
    )


def synthetic_chains() -> list[OptionChain]:
    """Made-up index options at four expiries. This is NOT market data.

    Prices come from the jump-diffusion model, rounded to the nearest 0.05 as real quotes are.
    """
    spot, rate, dividend = 5000.0, 0.04, 0.013
    chains = []
    for expiry in (1 / 12, 0.25, 0.5, 1.0):
        width = 0.55 * np.sqrt(expiry)
        low, high = spot * np.exp(-width), spot * np.exp(0.6 * width)
        strikes = np.arange(np.ceil(low / 25) * 25, high, 25.0)
        calls, puts = (
            np.round(
                jump_diffusion.price(
                    kind,
                    spot,
                    strikes,
                    expiry,
                    rate,
                    0.12,
                    dividend,
                    jump_rate=0.7,
                    jump_mean=-0.11,
                    jump_vol=0.09,
                )
                / 0.05
            )
            * 0.05
            for kind in ("call", "put")
        )
        chains.append(OptionChain(spot, expiry, strikes, calls, puts))
    return chains


def write_chains(path: Path, chains: list[OptionChain]) -> None:
    """Save chains as CSV, one row per strike."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_COLUMNS)
        for chain in chains:
            for strike, call, put in zip(chain.strikes, chain.calls, chain.puts, strict=True):
                writer.writerow([chain.spot, chain.expiry, strike, call, put])


def read_chains(path: Path) -> list[OptionChain]:
    """Load chains saved by ``write_chains``, in order of expiry."""
    rows: dict[tuple[float, float], list[tuple[float, float, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            spot, expiry, strike, call, put = (float(row[name]) for name in CSV_COLUMNS)
            rows[expiry, spot].append((strike, call, put))
    chains = []
    for (expiry, spot), quotes in sorted(rows.items()):
        strikes, calls, puts = np.array(sorted(quotes)).T
        chains.append(OptionChain(spot, expiry, strikes, calls, puts))
    return chains
