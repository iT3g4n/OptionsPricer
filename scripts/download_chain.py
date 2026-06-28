"""Download real S&P 500 index (SPX) option quotes to data/spx_chain.csv.

    uv run scripts/download_chain.py

SPX options are European, so Black-Scholes applies to them directly. Options on the SPY fund are
American and would not do. The data folder is ignored by git: quotes from Yahoo Finance are for
personal use, not for publishing.
"""

import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yfinance as yf

from optionspricer.market import OptionChain, write_chains

OUTPUT = Path(__file__).parents[1] / "data" / "spx_chain.csv"
TARGET_DAYS = (30, 91, 182, 365)


def main() -> None:
    ticker = yf.Ticker("^SPX")
    today = datetime.now(UTC).date()
    days = {date: (datetime.fromisoformat(date).date() - today).days for date in ticker.options}
    if not days:
        sys.exit("Yahoo Finance returned no expiry dates. Try again in a few minutes.")
    spot = float(ticker.history(period="1d")["Close"].iloc[-1])

    chains = []
    for date in sorted({min(days, key=lambda d: abs(days[d] - target)) for target in TARGET_DAYS}):
        quotes = ticker.option_chain(date)
        # A zero bid means nobody is buying, so the mid price would be meaningless.
        calls, puts = (side[side.bid > 0] for side in (quotes.calls, quotes.puts))
        both = calls.merge(puts, on="strike", suffixes=("_call", "_put"))
        both = both[(both.strike / spot).between(0.6, 1.4)].drop_duplicates("strike")
        print(f"{date}: {len(both)} strikes with live quotes")
        if len(both) >= 10:
            chains.append(
                OptionChain(
                    spot=spot,
                    expiry=days[date] / 365,
                    strikes=both.strike.to_numpy(float),
                    calls=np.asarray((both.bid_call + both.ask_call) / 2, dtype=float),
                    puts=np.asarray((both.bid_put + both.ask_put) / 2, dtype=float),
                )
            )

    if not chains:
        sys.exit("No live quotes. Run this while US markets are open (9:30 to 16:15 New York).")
    OUTPUT.parent.mkdir(exist_ok=True)
    write_chains(OUTPUT, chains)
    print(f"Saved {len(chains)} expiries to {OUTPUT}")


if __name__ == "__main__":
    main()
