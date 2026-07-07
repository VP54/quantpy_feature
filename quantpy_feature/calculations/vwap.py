import polars as pl
from quantpy_feature.calculations import calc_rolling_value
from quantpy_feature.decorators import cast_to_lazy


@cast_to_lazy
def calc_vwap(
    df: pl.DataFrame,
    window: int,
    datetime_col: str,
    vol_col: str = "volume_usd",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> pl.LazyFrame:
    """Calculate rolling VWAP.
    
    Args:
    -----
        df (pl.DataFrame) - 
        window (int) - window to compute rolling sum for VWAP
        vol_col (str) - column holding volume  (Default: "volume_usd")
        high_col (str) - column holding high (Default: "high")
        low_col (str) - column holding low (Default: "low")
        close_col (str) - column holding close (Default: "close")

    Returns:
    -------
        pl.LazyFrame
    """
    df = (
        df
        .sort([datetime_col])
        .with_columns(
            typical_price=(pl.col(high_col) + pl.col(low_col) + pl.col(close_col)) / 3,
        )
        .with_columns(pv=pl.col(vol_col) * pl.col("typical_price"))
    )

    df = calc_rolling_value(
        df=df,
        col_name="pv",
        window=window,
        over_col="ticker",
        transformation="sum",
        output_col="nominator",
    )
    df = calc_rolling_value(
        df=df,
        col_name="volume_usd",
        window=window,
        over_col="ticker",
        transformation="sum",
        output_col="denominator",
    )

    df = (
        df
        .with_columns(vwap=pl.col("nominator") / pl.col("denominator"))
        .drop("nominator", "denominator", "pv", "typical_price")
    )
    return df


@cast_to_lazy
def calc_rolling_vwap(
    df: pl.DataFrame,
    window_vwap: int,
    window_mean: int,
    vol_col: str = "volume_usd",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    datetime_col: str="timestamp",
) -> pl.LazyFrame:
    """Calculate rolling VWAP.
    
    Args:
    -----
        df (pl.DataFrame) - 
        window_vwap (int) - window to compute rolling sum for VWAP
        window_mean (int) - window for smoothing of already calculate VWAP
        vol_col (str) - column holding volume  (Default: "volume_usd")
        high_col (str) - column holding high (Default: "high")
        low_col (str) - column holding low (Default: "low")
        close_col (str) - column holding close (Default: "close")

    Returns:
    -------
        pl.LazyFrame
    """
    df = calc_vwap(
        df=df,
        window=window_vwap,
        high_col=high_col,
        vol_col=vol_col,
        close_col=close_col,
        low_col=low_col,
        datetime_col=datetime_col,
    )
    df = calc_rolling_value(
        df=df,
        col_name="vwap",
        window=window_mean,
        transformation="mean",
        over_col="ticker",
        output_col="rolling_vwap",
    )
    return df
