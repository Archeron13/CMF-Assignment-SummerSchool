#%%
import numpy as np
import optuna
import pandas as pd
import matplotlib.pyplot as plt

from backtest import OptimizationBounds, run_optimized_backtest, strategy_backtest
from portfolio import calculate_portfolio_equity, calculate_portfolio_returns, expand_static_weights, run_risk_parity_portfolio
from pull_data import pull_data


#%%
PERIOD_MIN = 500
PERIOD_MAX = 4000
SCALE_MIN = 0.001
SCALE_MAX = 10.0
N_TRIALS = 250
PAIRS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]

optuna.logging.set_verbosity(optuna.logging.WARNING)


def sharpe_ratio(returns: pd.Series) -> float:
    returns = returns.fillna(0.0)
    return float(returns.mean() / (returns.std(ddof=0) + 1e-12) * np.sqrt(365))


def split_latest_12_months(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = data.sort_index()
    latest = data.index.max()
    start = latest - pd.DateOffset(months=12)
    split = start + pd.DateOffset(months=6)
    sample = data.loc[data.index >= start]
    return sample.loc[sample.index < split], sample.loc[sample.index >= split]


def load_pair_data(pair: str, months: int = 12) -> pd.DataFrame:
    data_path = pull_data(pair, months=months)
    data = pd.read_csv(data_path, parse_dates=["datetime"])
    data = data.set_index("datetime")
    data["log_ret"] = np.log(data["close"]).diff()
    return data


def build_portfolio_returns(
    market_data_dict: dict[str, pd.DataFrame],
    optimized_params: dict[str, list[float | int]],
) -> pd.DataFrame:
    strategy_returns = {}

    for ticker, data in market_data_dict.items():
        params = optimized_params[ticker]
        _, eq = strategy_backtest(data, params)
        strategy_returns[ticker] = eq

    return pd.DataFrame(strategy_returns).dropna(how="all").fillna(0.0)


def portfolio_train_test_stats(
    name: str,
    train_returns: pd.Series,
    test_returns: pd.Series,
) -> dict[str, float | str]:
    train_equity = calculate_portfolio_equity(train_returns)
    test_equity = calculate_portfolio_equity(test_returns)
    return {
        "name": name,
        "train_total_return": float(train_equity.iloc[-1] - 1),
        "test_total_return": float(test_equity.iloc[-1] - 1),
        "train_sharpe": sharpe_ratio(train_returns),
        "test_sharpe": sharpe_ratio(test_returns),
    }


def plot_portfolio_equity(
    static_returns: pd.Series,
    dynamic_returns: pd.Series,
    split_date: pd.Timestamp,
) -> None:
    static_equity = calculate_portfolio_equity(static_returns)
    dynamic_equity = calculate_portfolio_equity(dynamic_returns)

    plt.figure()
    plt.plot(static_equity.index, static_equity, label="Static Risk Parity")
    plt.plot(dynamic_equity.index, dynamic_equity, label="Dynamic Risk Parity")
    plt.axvline(x=split_date, color="red", label="Train/Test Split")
    plt.title("Portfolio Equity Curve")
    plt.xlabel("datetime")
    plt.ylabel("equity")
    plt.legend()


def main() -> None:
    bounds = OptimizationBounds(
        period_min=PERIOD_MIN,
        period_max=PERIOD_MAX,
        scale_min=SCALE_MIN,
        scale_max=SCALE_MAX,
    )

    market_data_dict = {}
    optimized_params = {}
    stats_by_ticker = []

    for pair in PAIRS:
        ticker = pair.split("/")[0]
        data = load_pair_data(pair, months=12)
        market_data_dict[ticker] = data

        stats, _, study = run_optimized_backtest(
            data,
            n_trials=N_TRIALS,
            plot=False,
            slippage=0.00001,
            show_progress_bar=False,
            bounds=bounds,
        )
        optimized_params[ticker] = [study.best_params["period"], study.best_params["scale"]]
        stats["ticker"] = ticker
        stats_by_ticker.append(stats)

    asset_stats = pd.concat(stats_by_ticker, ignore_index=True)
    asset_summary = asset_stats[
        [
            "ticker",
            "period",
            "scale",
            "train_strategy_sharpe",
            "test_strategy_sharpe",
            "train_buy_hold_sharpe",
            "test_buy_hold_sharpe",
        ]
    ]

    returns_matrix = build_portfolio_returns(market_data_dict, optimized_params)
    portfolio_train, portfolio_test = split_latest_12_months(returns_matrix)

    static_train_returns, static_train_weights, _ = run_risk_parity_portfolio(portfolio_train)
    static_weights = static_train_weights.iloc[-1]
    static_test_weights = expand_static_weights(static_weights, portfolio_test.index)
    static_test_returns = calculate_portfolio_returns(portfolio_test, static_test_weights)
    static_returns = pd.concat([static_train_returns, static_test_returns]).sort_index()

    dynamic_returns, dynamic_weights, dynamic_equity = run_risk_parity_portfolio(
        returns_matrix,
        lookback_days=60,
        rebalance_days=15,
    )
    dynamic_train_returns = dynamic_returns.reindex(portfolio_train.index).fillna(0.0)
    dynamic_test_returns = dynamic_returns.reindex(portfolio_test.index).fillna(0.0)
    dynamic_returns = pd.concat([dynamic_train_returns, dynamic_test_returns]).sort_index()

    comparison = pd.DataFrame(
        [
            portfolio_train_test_stats("static_risk_parity", static_train_returns, static_test_returns),
            portfolio_train_test_stats("dynamic_risk_parity", dynamic_train_returns, dynamic_test_returns),
        ]
    )

    print("Asset strategy summary")
    print(asset_summary)
    print("\nStatic risk parity weights")
    print(static_weights)
    print("\nDynamic risk parity latest weights")
    print(dynamic_weights.iloc[-1])
    print("\nPortfolio comparison")
    print(comparison)
    plot_portfolio_equity(static_returns, dynamic_returns, portfolio_test.index.min())
    plt.show()


if __name__ == "__main__":
    main()

# %%
