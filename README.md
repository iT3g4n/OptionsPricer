# OptionsPricer

**Why does Black-Scholes work, and where does it break?**

This project answers both by building the theory from scratch: a small Python library, and eight notebooks that derive each result and then check it by experiment.

![Profit from selling an option and hedging it monthly, weekly and daily. The more often it is hedged, the closer the profit is to zero.](docs/images/hedging.png)

*Sell an option for its Black-Scholes price, then hedge it. The more often you trade, the closer your profit gets to zero on every path. The price is the cost of building the option, not a forecast.*

## The notebooks

They assume calculus and basic probability. Stochastic calculus is built up from coin flips. GitHub shows them with all charts, so there is nothing to install.

| | Notebook | The main idea |
|---|---|---|
| 1 | [Options and put-call parity](notebooks/01_options_and_parity.ipynb) | Some price relationships need no model at all |
| 2 | [Brownian motion and Itô's lemma](notebooks/02_brownian_motion_and_ito.ipynb) | Why $(dW)^2 = dt$, and what it changes |
| 3 | [Deriving Black-Scholes](notebooks/03_deriving_black_scholes.ipynb) | Two routes, hedging and averaging, to one formula |
| 4 | [The Greeks](notebooks/04_greeks.ipynb) | Gamma and theta are two sides of one trade |
| 5 | [Delta hedging](notebooks/05_delta_hedging.ipynb) | A hedged option is a bet on volatility |
| 6 | [Binomial trees](notebooks/06_binomial_trees.ipynb) | The same theory using algebra, plus early exercise |
| 7 | [Monte Carlo](notebooks/07_monte_carlo.ipynb) | Honest error bars, and how to shrink them |
| 8 | [Implied volatility and the smile](notebooks/08_implied_volatility_and_the_smile.ipynb) | What option prices say about crashes |

Each one ends with the questions an interviewer might ask, and answers.

## Where it breaks

If Black-Scholes were exactly right, every option on the same index would imply the same volatility. They do not. Adding occasional crashes to the model is enough to reproduce the pattern seen in real index options:

![Implied volatility falls as the strike rises, most steeply for short expiries](docs/images/smile.png)

Option prices also reveal the probability distribution behind them. It has a far fatter left tail than Black-Scholes allows:

![The distribution implied by option prices has a fat left tail compared with the Black-Scholes one](docs/images/density.png)

*These two charts use synthetic prices from a jump-diffusion model, not market data. [A script](scripts/download_chain.py) fetches real S&P 500 option quotes for your own use.*

## The library

```python
from optionspricer import black_scholes, trees
from optionspricer.greeks import greeks
from optionspricer.implied_vol import implied_vol

option = {"spot": 100, "strike": 105, "expiry": 0.5, "rate": 0.04, "vol": 0.25}

black_scholes.price("call", **option)  # 5.78
greeks("call", **option).delta  # 0.470
trees.price("put", **option, american=True)  # 8.99
implied_vol("call", 6.50, 100, 105, 0.5, 0.04)  # 0.276
```

| Module | What it does |
|---|---|
| `black_scholes` | European prices with dividends, on whole arrays at once |
| `greeks` | Delta, gamma, vega, theta, rho, vanna and volga in closed form |
| `implied_vol` | Newton's method from a safe starting point, with bisection as backup |
| `trees` | Cox-Ross-Rubinstein trees, American options, exercise boundary |
| `monte_carlo` | Simulation with antithetic and control variates |
| `hedging` | Delta hedging along any price paths, with trading costs |
| `jump_diffusion` | Merton's model with sudden jumps |
| `market` | Option chains, the forward price implied by parity, the smile |

The pricing methods are written from scratch. NumPy and SciPy supply only arrays and the normal distribution.

## How the results are checked

The notebooks check each result as they go:

- **Independent methods agree.** The formula matches direct integration, and trees and simulation converge on it.
- **The theory holds.** The Greeks satisfy the Black-Scholes equation, and profits from hedging at the wrong volatility match the predicted amount.
- **Errors are the right size.** Tree error halves when steps double, hedging error follows its theoretical formula, and 95% Monte Carlo intervals contain the true price about 95% of the time.

![A binomial tree and a Monte Carlo simulation both converge on the Black-Scholes price](docs/images/convergence.png)

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). It installs Python and everything else.

```
git clone https://github.com/iT3g4n/OptionsPricer
cd OptionsPricer
uv sync --all-extras
uv run jupyter lab notebooks
```

## Limits

This is for learning, not for trading. Volatility and interest rates are constant, dividends are a continuous yield and not separate payments, and there is no calibration of the jump model to market data.

## Further reading

- Black and Scholes (1973), *The Pricing of Options and Corporate Liabilities*
- Merton (1976), *Option Pricing When Underlying Stock Returns Are Discontinuous*
- Cox, Ross and Rubinstein (1979), *Option Pricing: A Simplified Approach*
- Breeden and Litzenberger (1978), *Prices of State-Contingent Claims Implicit in Option Prices*
- Hull, *Options, Futures, and Other Derivatives*
