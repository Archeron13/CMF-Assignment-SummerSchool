from __future__ import annotations

import datetime

import numpy as np
import optuna
import pandas as pd
from pydantic import BaseModel, Field, model_validator


class OptimizationBounds(BaseModel):
    period_min: int = Field(default=10, ge=1)
    period_max: int = Field(default=4000, ge=1)
    scale_min: float = Field(default=0.001, gt=0)
    scale_max: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def validate_ranges(self) -> "OptimizationBounds":
        if self.period_min > self.period_max:
            raise ValueError("period_min must be <= period_max")
        if self.scale_min > self.scale_max:
            raise ValueError("scale_min must be <= scale_max")
        return self


def _validate_strategy_data(data: pd.DataFrame) -> pd.DataFrame:
    if "log_ret" not in data.columns:
        raise ValueError("data must contain a 'log_ret' column")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("data index must be a pandas DatetimeIndex")

    validated = data.sort_index().copy()
    validated["log_ret"] = pd.to_numeric(validated["log_ret"], errors="coerce")
    return validated.dropna(subset=["log_ret"])


def statistics_calc(
    eq: pd.Series,
    bh: pd.Series,
    name: str = "Strategy",
    plot: bool = False,
    in_sample_end: str = "",
) -> pd.DataFrame:
    eq = eq.fillna(0).astype(float)
    bh = bh.reindex(eq.index).fillna(0).astype(float)

    equity_curve = np.exp(eq.cumsum())
    benchmark_curve = np.exp(bh.cumsum())
    drawdown = equity_curve / equity_curve.cummax() - 1

    periods_per_year = 365
    total_return = float(equity_curve.iloc[-1] - 1) if not equity_curve.empty else 0.0
    benchmark_total_return = float(benchmark_curve.iloc[-1] - 1) if not benchmark_curve.empty else 0.0
    annual_return = float(np.exp(eq.mean() * periods_per_year) - 1) if len(eq) else 0.0
    annual_vol = float(eq.std(ddof=0) * np.sqrt(periods_per_year)) if len(eq) else 0.0
    sharpe_ratio = float(eq.mean() / (eq.std(ddof=0) + 1e-12) * np.sqrt(periods_per_year)) if len(eq) else 0.0
    benchmark_sharpe_ratio = float(bh.mean() / (bh.std(ddof=0) + 1e-12) * np.sqrt(periods_per_year)) if len(bh) else 0.0
    max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0

    if plot:
        import matplotlib.pyplot as plt

        plt.figure()
        plt.plot(equity_curve.index, equity_curve, label=name)
        plt.plot(benchmark_curve.index, benchmark_curve, label="BuyHold")
        if in_sample_end != "":
            plt.axvline(x=pd.Timestamp(in_sample_end), color="red")
        plt.title("Equity Curve")
        plt.legend()

    return pd.DataFrame(
        [
            {
                "name": name,
                "total_return": total_return,
                "annual_return": annual_return,
                "annual_vol": annual_vol,
                "sharpe_ratio": sharpe_ratio,
                "max_drawdown": max_drawdown,
                "benchmark_total_return": benchmark_total_return,
                "benchmark_sharpe_ratio": benchmark_sharpe_ratio,
            }
        ]
    )


def strategy_backtest(
    data: pd.DataFrame,
    params: list[float | int],
    plot: bool = False,
    in_sample_end: str = "",
    slippage: float = 0.00001,
    pos_limit: int = 10,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Long/short trend-following strategy backtest.

    The input dataframe must already contain a DatetimeIndex and a `log_ret` column.
    """
    data = _validate_strategy_data(data)

    period = int(params[0])
    scale = float(params[1])

    features = pd.DataFrame(index=data.index)

    features["signal"] = data["log_ret"].ewm(com=period).mean()

    features["absSignal"] = np.abs(features["signal"]).shift(1)
    features["signal_vol"] = features["absSignal"].ewm(com=200).mean() + 1e-9

    features["absRet"] = np.abs(data["log_ret"])
    features["EmaAbsRet"] = features["absRet"].ewm(com=20).mean().shift(1) * np.sqrt(20)
    features["vol"] = features["EmaAbsRet"].ewm(com=200).mean() * np.sqrt(200) + 1e-9

    raw_position = (features["signal"] / features["signal_vol"] / features["vol"] * scale).shift(1)
    features["position"] = raw_position.fillna(0).astype(int)

    features["position"] = features["position"].shift(1).fillna(0).astype(int)
    features["position"] = features["position"].clip(lower=-pos_limit, upper=pos_limit)

    eq = (data["log_ret"] * features["position"] - slippage * features["position"].diff().abs()).fillna(0)
    eq = eq.resample("1D").agg("sum")
    bh = data["log_ret"].fillna(0).resample("1D").agg("sum")

    stats = statistics_calc(eq, bh, name="TrendFollowing_LongShort", plot=plot, in_sample_end=in_sample_end)
    stats["period"] = period
    stats["scale"] = scale
    stats["pos_limit"] = pos_limit

    if plot:
        import matplotlib.pyplot as plt

        plt.figure()
        position_to_plot = features["position"]
        plt.plot(position_to_plot.index, position_to_plot)
        if in_sample_end != "":
            plt.axvline(x=pd.Timestamp(in_sample_end), color="red")
        plt.title("position")
        plt.xlabel("datetime")

    return stats, eq


def opt_backtest(train: pd.DataFrame, period: int, scale: float) -> float:
    stats_current, _ = strategy_backtest(train, [period, scale])
    return float(stats_current["sharpe_ratio"].iloc[0])


def objective(trial: optuna.Trial, train: pd.DataFrame, bounds: OptimizationBounds | None = None) -> float:
    bounds = bounds or OptimizationBounds()
    period = trial.suggest_int("period", bounds.period_min, bounds.period_max, log=True)
    scale = trial.suggest_float("scale", bounds.scale_min, bounds.scale_max, log=True)

    obj_value = opt_backtest(train, period, scale)
    if np.isnan(obj_value):
        return 0.0
    return obj_value


def split_latest_12_months(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    data = _validate_strategy_data(data)
    if data.empty:
        raise ValueError("data is empty after validation")

    latest = data.index.max()
    start = latest - pd.DateOffset(months=12)
    split = start + pd.DateOffset(months=6)

    sample = data.loc[data.index >= start]
    train = sample.loc[sample.index < split]
    test = sample.loc[sample.index >= split]

    if train.empty or test.empty:
        raise ValueError("data must contain enough history for a latest-12-month 6/6 train/test split")

    return train, test, split


def optimize_strategy(
    train: pd.DataFrame,
    n_trials: int = 500,
    show_progress_bar: bool = True,
    bounds: OptimizationBounds | None = None,
) -> optuna.Study:
    bounds = bounds or OptimizationBounds()
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda trial: objective(trial, train, bounds), n_trials=n_trials, show_progress_bar=show_progress_bar, n_jobs=1)
    return study


def run_optimized_backtest(
    data: pd.DataFrame,
    n_trials: int = 500,
    plot: bool = False,
    slippage: float = 0.00001,
    show_progress_bar: bool = True,
    bounds: OptimizationBounds | None = None,
) -> tuple[pd.DataFrame, pd.Series, optuna.Study]:
    train, test, split = split_latest_12_months(data)
    bounds = bounds or OptimizationBounds()
    study = optimize_strategy(train, n_trials=n_trials, show_progress_bar=show_progress_bar, bounds=bounds)
    params = [study.best_params["period"], study.best_params["scale"]]
    train_stats, _ = strategy_backtest(train, params, slippage=slippage)
    stats, eq = strategy_backtest(test, params, slippage=slippage)
    if plot:
        strategy_backtest(pd.concat([train, test]), params, plot=True, in_sample_end=split.strftime("%Y-%m-%d"), slippage=slippage)
    stats["train_start"] = train.index.min()
    stats["train_end"] = train.index.max()
    stats["test_start"] = test.index.min()
    stats["test_end"] = test.index.max()
    stats["train_strategy_sharpe"] = float(train_stats["sharpe_ratio"].iloc[0])
    stats["test_strategy_sharpe"] = float(stats["sharpe_ratio"].iloc[0])
    stats["train_buy_hold_sharpe"] = float(train_stats["benchmark_sharpe_ratio"].iloc[0])
    stats["test_buy_hold_sharpe"] = float(stats["benchmark_sharpe_ratio"].iloc[0])
    stats["n_trials"] = n_trials
    stats["period_min"] = bounds.period_min
    stats["period_max"] = bounds.period_max
    stats["scale_min"] = bounds.scale_min
    stats["scale_max"] = bounds.scale_max
    return stats, eq, study


__all__ = [
    "objective",
    "opt_backtest",
    "optimize_strategy",
    "OptimizationBounds",
    "run_optimized_backtest",
    "split_latest_12_months",
    "statistics_calc",
    "strategy_backtest",
]
