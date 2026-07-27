import pandas as pd
import numpy as np
import polars as pl


def subtract_log_cost(
    df: pl.DataFrame | pl.LazyFrame,
    returns_col: str,
    cost: float = 0.2 / 100,
    position_col: str = "position",
) -> pl.DataFrame | pl.LazyFrame:
    """Subtract logarithmic cost.

    Example:
    -------
        df = subtract_log_cost(df=df, returns_col='fut_log_returns', cost=0.2/100, position_col="position")

    Args:
        df (pl.LazyFrame | pl.DataFrame) - OHLCV dataframe with logarithmic returns and positions
        returns_col (str) - column that holds future logarithmic returns
        cost (float) - slippage (Default: 0.2 %)
        position_col (str) - holds position value, used to multiply returns. (position)

    Returns:
        pl.DataFrame | pl.LazyFrame
    """

    df = df.with_columns(
        strategy_log_returns=(
            pl.col(returns_col) * pl.col(position_col)
            + pl.when(pl.col(position_col).abs() == 1)
            .then(np.log(1 - cost))
            .otherwise(0)
        )
    )

    return df


def convert_log_pnl_pandas(df_pandas: pd.DataFrame) -> pd.DataFrame:
    """Convert logarithmic strategy returns to raw PnL.

    Example:
    --------
        df = subtract_log_cost(df=df, returns_col='fut_log_returns', cost=0.2/100, position_col="position")
        df_pandas = df.to_pandas()
        df_pandas = (
            df_pandas
            .groupby("datetime", as_index=False)
            .agg({
                "strategy_log_returns": "mean",
            })
        )
        df_pandas = convert_log_pnl_pandas(df_pandas=df_pandas)

    Args:
        df_pandas (pd.DataFrame) - dataframe with column 'strategy_log_returns'

    Returns:
        pd.DataFrame
    """

    equity = np.exp(df_pandas["strategy_log_returns"].cumsum())
    df_pandas["pnl"] = equity
    return df_pandas


def calc_strategy_log_returns_w_cost(  # Dupllicate since its already used elsewhere
    df: pl.DataFrame | pl.LazyFrame,
    returns_col: str,
    cost: float = 0.2 / 100,
    position_col: str = "position",
) -> pl.DataFrame | pl.LazyFrame:
    """Subtract logarithmic cost.

    Example:
    -------
        df = subtract_log_cost(df=df, returns_col='fut_log_returns', cost=0.2/100, position_col="position")

    Args:
        df (pl.LazyFrame | pl.DataFrame) - OHLCV dataframe with logarithmic returns and positions
        returns_col (str) - column that holds future logarithmic returns
        cost (float) - slippage (Default: 0.2 %)
        position_col (str) - holds position value, used to multiply returns. (position)

    Returns:
        pl.DataFrame | pl.LazyFrame
    """

    df = df.with_columns(
        strategy_log_returns=(
            pl.col(returns_col) * pl.col(position_col)
            + pl.when(pl.col(position_col).abs() == 1)
            .then(np.log(1 - cost))
            .otherwise(0)
        )
    )

    return df


def calc_pnl_from_log_strategy_returns(
    df_pandas: pd.DataFrame,
) -> pd.DataFrame:  # Dupllicate since its already used elsewhere
    """Convert logarithmic strategy returns to raw PnL.

    Example:
    --------
        df = subtract_log_cost(df=df, returns_col='fut_log_returns', cost=0.2/100, position_col="position")
        df_pandas = df.to_pandas()
        df_pandas = (
            df_pandas
            .groupby("datetime", as_index=False)
            .agg({
                "strategy_log_returns": "mean",
            })
        )
        df_pandas = convert_log_pnl_pandas(df_pandas=df_pandas)

    Args:
        df_pandas (pd.DataFrame) - dataframe with column 'strategy_log_returns'

    Returns:
        pd.DataFrame
    """

    equity = np.exp(df_pandas["strategy_log_returns"].cumsum())
    df_pandas["pnl"] = equity
    return df_pandas
