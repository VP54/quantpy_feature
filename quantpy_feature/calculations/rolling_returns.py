import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy
from quantpy_feature.models.dataclasses import Frequency



@cast_to_lazy
def calc_past_rolling_rets_day_aware_lazy(
        df: pl.LazyFrame | pl.DataFrame,
        data_freq: str,
        intervals: list[int] | int,
        close_col: str = "close",
        should_log_transform: bool = True,
) -> pl.LazyFrame:
    """Momentum factor as past returns.

    Args:
    ----
        df: pl.LazyFrame | pl.DataFrame
        data_freq: str
        intervals: List[int] | int
        ret_col: str
        day_chunk: int = 1
            day_chunk is how many times should the day chunked into. To regulate for non-daily returns.
    """
    minutes_in_day = 1440
    num_intervals = int(minutes_in_day / Frequency.from_string(data_freq))
    intervals = intervals if isinstance(intervals, list) else [intervals]

    exprs = [
        pl.col(close_col).pct_change(num_intervals * interval).over("ticker").alias(f"returns_{interval}d")
        for interval in intervals
    ]
    exprs_log = [
        pl.col(close_col).log().diff(num_intervals * interval).over("ticker").alias(f"log_returns_{interval}d")
        for interval in intervals
    ]

    _exprs = exprs_log if should_log_transform else exprs
    df = df.with_columns(_exprs)
    return df


@cast_to_lazy
def calc_past_rolling_rets_lazy(
        df: pl.LazyFrame | pl.DataFrame,
        intervals: list[int] | int,
        close_col: str = "close",
        should_log_transform: bool = True,
        over_col="ticker"
) -> pl.LazyFrame:
    """Momentum factor as past returns.

    Args:
    ----
        df: pl.LazyFrame | pl.DataFrame
        data_freq: str
        intervals: List[int] | int
        ret_col: str
        day_chunk: int = 1
            day_chunk is how many times should the day chunked into. To regulate for non-daily returns.
    """
    intervals = intervals if isinstance(intervals, list) else [intervals]

    exprs = [
        pl.col(close_col).pct_change(interval).over(over_col).alias(f"returns_{interval}")
        for interval in intervals
    ]
    exprs_log = [
        pl.col(close_col).log().diff(interval).over(over_col).alias(f"log_returns_{interval}")
        for interval in intervals
    ]

    _exprs = exprs_log if should_log_transform else exprs
    df = df.with_columns(_exprs)
    return df
