import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt

from quantpy_feature.calculations.strategy import (
    convert_log_pnl_pandas,
    subtract_log_cost,
)


def _get_plot_config(kw: dict) -> tuple[tuple[int, int], str]:
    """Extract plotting configuration from keyword arguments."""
    figsize = kw.get("figsize", (20, 10))
    yscale = kw.get("yscale", "linear")
    return figsize, yscale


def _calculate_plain_sharpe(df: pd.DataFrame) -> float:
    """Calculate the annualised plain Sharpe ratio from log returns."""
    simple_returns = np.exp(df["strategy_log_returns"]) - 1
    return simple_returns.mean() / simple_returns.std() * np.sqrt(365)


def _prepare_strategy_pnl(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate cumulative strategy PnL and its moving average."""
    df['strategy_returns'] = np.exp(df["strategy_log_returns"]) - 1
    df["pnl"] = (1 + df["strategy_returns"]).cumprod()
    df["pnl_ma_20"] = df["pnl"].rolling(20).mean()
    return df


def _plot_strategy_pnl(
    df: pd.DataFrame,
    *,
    figsize: tuple[int, int],
    yscale: str,
    sharpe: float,
) -> None:
    """Plot strategy PnL and configure the plot."""
    plt.subplots(figsize=figsize)
    plt.grid()
    plt.yscale(yscale)
    plt.plot(df["datetime"], df["pnl"])
    plt.title(f"Sharpe: {sharpe}, Number of trades: {len(df)}")


def _aggregate_strategy_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate strategy log returns by datetime."""
    return df.groupby("datetime", as_index=False).agg(
        {"strategy_log_returns": "mean"}
    )


def plot_strategy_log_rets(
    df: pd.DataFrame,
    pnl_col: str = "pnl",
    **kw,
) -> pd.DataFrame:
    """Plot cumulative PnL from pre-computed strategy log returns.

    Takes a DataFrame containing pre-computed logarithmic strategy returns and
    plots the resulting cumulative PnL curve. The function computes a plain
    Sharpe ratio from the simple (arithmetic) returns and displays it along
    with the trade count in the plot title.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with at least the columns ``'datetime'``, ``'pnl'``, and
        ``'strategy_log_returns'``.
    pnl_col : str, default ``"pnl"``
        Name of the column in *df* that holds the cumulative PnL values to plot.
    **kw
        Additional keyword arguments forwarded to plotting configuration.

    Returns
    -------
    pd.DataFrame
        The input *df* is returned unchanged (legacy interface support).
    """
    figsize, yscale = _get_plot_config(kw)
    sharpe_plain = _calculate_plain_sharpe(df)

    df = _prepare_strategy_pnl(df)

    _plot_strategy_pnl(
        df,
        figsize=figsize,
        yscale=yscale,
        sharpe=sharpe_plain,
    )

    return df


def plot_strategy_from_position(
    df: pl.DataFrame | pl.LazyFrame,
    returns_col: str,
    position_col: str = "position",
    cost: float = 0.2 / 100,
    **kw,
) -> pd.DataFrame:
    """Compute strategy PnL from position & returns columns and plot the result.

    Given a DataFrame (or LazyFrame) containing asset returns and position
    signals, this function subtracts transaction costs from the log returns,
    aggregates the resulting log returns by datetime (averaging across assets),
    converts them to cumulative PnL, and delegates plotting to
    :func:`plot_strategy_log_rets`.

    Parameters
    ----------
    df : pl.DataFrame | pl.LazyFrame
        Input data with at least the columns *returns_col*, *position_col*,
        and ``'datetime'``.
    returns_col : str
        Name of the column containing the logarithmic asset returns.
    position_col : str, default ``"position"``
        Name of the column containing the position signal (e.g. -1, 0, 1).
    cost : float, default ``0.002`` (0.2 %)
        One-way transaction cost expressed as a fraction of notional.
    **kw
        Additional keyword arguments forwarded to
        :func:`plot_strategy_log_rets`.

    Returns
    -------
    pd.DataFrame
        Final pandas DataFrame containing the strategy returns and PnL.
    """
    figsize, yscale = _get_plot_config(kw)

    df = subtract_log_cost(
        df=df,
        returns_col=returns_col,
        cost=cost,
        position_col=position_col,
    )

    df_pandas = df.filter(pl.col(position_col) != 0).collect().to_pandas()
    df_pandas = _aggregate_strategy_returns(df_pandas)
    df_pandas = convert_log_pnl_pandas(df_pandas=df_pandas)

    return plot_strategy_log_rets(
        df=df_pandas,
        pnl_col="pnl",
        figsize=figsize,
        yscale=yscale,
    )
