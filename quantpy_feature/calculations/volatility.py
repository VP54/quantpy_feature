from typing import Literal
import polars as pl
from quantpy_feature.calculations import calc_rolling_value
from quantpy_feature.decorators import cast_to_lazy


@cast_to_lazy
def calc_volatility(
    df: pl.DataFrame,
    col_name: str,
    method: Literal["rolling", "immediate"],
    windows: int | list[int] = 20,
    annualize_num: int=365,
    
) -> pl.LazyFrame:
    """calculate volatility from returns / log_returns.
    
    Args:
    ----
        df: pl.DataFrame - 
        col_name: str - column name to calculate vol from. (returns/log returns)
        method: Literal['rolling', 'immediate'] - method to calculate volatility from immediate/rolling values.
        window: int - window length
        annualize_num: int=365 - calc annualized volatility (365 days * num intervals)
    """
    match method:
        case "rolling":
            volatility_col_name = "rolling_log_volatility" if "log" in col_name else "rolling_volatility"
            windows = [windows] if isinstance(windows, int) else windows
            for w in windows:
                df = calc_rolling_value(
                    df=df,
                    col_name=col_name,
                    window=w,
                    transformation="std",
                    over_col="ticker",
                    output_col=f"{volatility_col_name}_{w}",
                )
                df = df.with_columns(
                    (pl.col(f"{volatility_col_name}_{w}") * annualize_num).alias(f"{volatility_col_name}_{w}_annualized")
                )
        case "immediate":
            df = df.with_columns(volatility=pl.col("returns").std())
            df = df.with_columns(pl.col("volatility") * annualize_num)

    return df
