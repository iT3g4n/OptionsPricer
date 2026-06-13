"""What an option is worth on the day it expires."""

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

type OptionKind = Literal["call", "put"]
type FloatArray = NDArray[np.float64]


def sign(kind: OptionKind) -> int:
    """Return +1 for a call and -1 for a put.

    Calls and puts are mirror images, so this sign lets one formula cover both.
    """
    if kind == "call":
        return 1
    if kind == "put":
        return -1
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def payoff(kind: OptionKind, spot: ArrayLike, strike: ArrayLike) -> FloatArray:
    """Value at expiry: max(S - K, 0) for a call, max(K - S, 0) for a put."""
    spot, strike = np.asarray(spot, dtype=float), np.asarray(strike, dtype=float)
    return np.asarray(np.maximum(sign(kind) * (spot - strike), 0.0))
