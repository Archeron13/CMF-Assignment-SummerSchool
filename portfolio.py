from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.optimize import minimize


class RiskParityConfig(BaseModel):
    lookback_days: int = Field(default=60, ge=2)
    rebalance_days: int = Field(default=15, ge=1)
    min_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    max_weight: float = Field(default=1.0, ge=0.0, le=1.0)


def _validate_returns_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    if returns.empty:
        raise ValueError("returns matrix cannot be empty")
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns matrix index must be a pandas DatetimeIndex")

    validated = returns.sort_index().copy()
    validated = validated.apply(pd.to_numeric, errors="coerce")
    validated = validated.dropna(how="all")
    if validated.empty:
        raise ValueError("returns matrix has no numeric returns")
    return validated.fillna(0.0)


def _regularize_covariance(cov: pd.DataFrame | np.ndarray) -> np.ndarray:
    cov_array = np.asarray(cov, dtype=float)
    cov_array = np.nan_to_num(cov_array, nan=0.0, posinf=0.0, neginf=0.0)
    cov_array = (cov_array + cov_array.T) / 2.0
    return cov_array + np.eye(cov_array.shape[0]) * 1e-12


def _risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    portfolio_var = float(weights @ cov @ weights)
    if portfolio_var <= 0:
        return np.zeros_like(weights)
    marginal_risk = cov @ weights
    return weights * marginal_risk / np.sqrt(portfolio_var)


def calculate_static_risk_parity_weights(
    returns: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.Series:
    """
    Calculate long-only equal-risk-contribution weights from a returns window.

    Portfolio weights are capital allocations to strategy sleeves, so they are
    constrained to 0 <= weight <= 1 and sum exactly to 1. Directional shorting
    belongs inside each strategy return stream, not in the portfolio allocator.
    """
    returns = _validate_returns_matrix(returns)
    assets = returns.columns
    n_assets = len(assets)
    if n_assets == 0:
        raise ValueError("returns matrix must have at least one asset column")
    if min_weight * n_assets > 1 or max_weight * n_assets < 1:
        raise ValueError("weight bounds are infeasible for sum-to-1 constraint")

    cov = _regularize_covariance(returns.cov())
    initial = np.full(n_assets, 1.0 / n_assets)
    bounds = [(min_weight, max_weight) for _ in range(n_assets)]
    constraints = ({"type": "eq", "fun": lambda weights: np.sum(weights) - 1.0},)

    def objective(weights: np.ndarray) -> float:
        risk_contrib = _risk_contributions(weights, cov)
        target = np.mean(risk_contrib)
        return float(np.sum((risk_contrib - target) ** 2))

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )

    if not result.success:
        vol = np.sqrt(np.diag(cov))
        inv_vol = 1.0 / np.maximum(vol, 1e-12)
        weights = inv_vol / inv_vol.sum()
    else:
        weights = np.asarray(result.x, dtype=float)

    weights = np.clip(weights, min_weight, max_weight)
    weights = weights / weights.sum()
    return pd.Series(weights, index=assets, name="weight")


def calculate_equal_risk_contribution_weights(
    returns: pd.DataFrame,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.Series:
    return calculate_static_risk_parity_weights(returns, min_weight=min_weight, max_weight=max_weight)


def expand_static_weights(
    weights: pd.Series,
    index: pd.DatetimeIndex,
) -> pd.DataFrame:
    daily_weights = pd.DataFrame([weights.to_dict()] * len(index), index=index)
    daily_weights.index.name = "datetime"
    return daily_weights[weights.index]


def calculate_dynamic_risk_parity_weights(
    returns: pd.DataFrame,
    lookback_days: int = 60,
    rebalance_days: int = 15,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    returns = _validate_returns_matrix(returns)
    config = RiskParityConfig(
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        min_weight=min_weight,
        max_weight=max_weight,
    )

    weights_by_date: dict[pd.Timestamp, pd.Series] = {}
    for i in range(config.lookback_days, len(returns), config.rebalance_days):
        rebalance_date = returns.index[i]
        window = returns.iloc[i - config.lookback_days : i]
        weights_by_date[rebalance_date] = calculate_static_risk_parity_weights(
            window,
            min_weight=config.min_weight,
            max_weight=config.max_weight,
        )

    if not weights_by_date:
        first_weight_date = returns.index[0]
        weights_by_date[first_weight_date] = calculate_static_risk_parity_weights(
            returns,
            min_weight=config.min_weight,
            max_weight=config.max_weight,
        )

    rebalance_weights = pd.DataFrame.from_dict(weights_by_date, orient="index")
    rebalance_weights.index.name = "datetime"
    daily_weights = rebalance_weights.reindex(returns.index).ffill()
    daily_weights = daily_weights.fillna(rebalance_weights.iloc[0])
    return daily_weights[returns.columns]


def calculate_rolling_risk_parity_weights(
    returns: pd.DataFrame,
    lookback_days: int = 60,
    rebalance_days: int = 15,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.DataFrame:
    return calculate_dynamic_risk_parity_weights(
        returns,
        lookback_days=lookback_days,
        rebalance_days=rebalance_days,
        min_weight=min_weight,
        max_weight=max_weight,
    )


def calculate_portfolio_returns(returns: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    returns = _validate_returns_matrix(returns)
    weights = weights.reindex(returns.index).ffill().fillna(0.0)
    weights = weights.reindex(columns=returns.columns).fillna(0.0)
    return (returns * weights).sum(axis=1).rename("portfolio_log_ret")


def calculate_portfolio_equity(portfolio_returns: pd.Series) -> pd.Series:
    return np.exp(portfolio_returns.fillna(0.0).cumsum()).rename("portfolio_equity")


def run_risk_parity_portfolio(
    returns: pd.DataFrame,
    lookback_days: int | None = None,
    rebalance_days: int | None = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    returns = _validate_returns_matrix(returns)
    if lookback_days is None or rebalance_days is None:
        static_weights = calculate_static_risk_parity_weights(returns, min_weight=min_weight, max_weight=max_weight)
        weights = expand_static_weights(static_weights, returns.index)
    else:
        weights = calculate_dynamic_risk_parity_weights(
            returns,
            lookback_days=lookback_days,
            rebalance_days=rebalance_days,
            min_weight=min_weight,
            max_weight=max_weight,
        )
    portfolio_returns = calculate_portfolio_returns(returns, weights)
    portfolio_equity = calculate_portfolio_equity(portfolio_returns)
    return portfolio_returns, weights, portfolio_equity


__all__ = [
    "RiskParityConfig",
    "calculate_dynamic_risk_parity_weights",
    "calculate_equal_risk_contribution_weights",
    "calculate_portfolio_equity",
    "calculate_portfolio_returns",
    "calculate_rolling_risk_parity_weights",
    "calculate_static_risk_parity_weights",
    "expand_static_weights",
    "run_risk_parity_portfolio",
]
