import polars as pl
from quantpy_feature.decorators import cast_to_lazy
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


def expr_simple(intervals, close_col, over_col, output_col):
    lst = []
    for interval in intervals:
        output_col = output_col or f"returns_{interval}"
        if interval > 0:
            expr = pl.col(close_col).pct_change(interval).over(over_col).alias(output_col)
        elif interval < 0:
            denominator = pl.col(close_col).shift(interval).over(over_col) - 1
            expr = (pl.col(close_col) / denominator).alias(output_col)
        else:
            continue
        lst.append(expr)
    return lst

def expr_log(intervals, close_col, over_col):
    lst = []
    for interval in intervals:
        print(interval)
        if interval > 0:
            expr = pl.col(close_col).log().diff(interval).over(over_col).alias(f"log_returns_{interval}")
        elif interval < 0:
            shift_expr = pl.col(close_col).log().shift(interval).over(over_col)
            expr = (shift_expr - pl.col(close_col).log()).alias(f"returns_{interval}")
        else:
            continue
        lst.append(expr)
    return lst

@cast_to_lazy
def calc_past_rolling_rets_lazy(
        df: pl.LazyFrame | pl.DataFrame,
        intervals: list[int] | int,
        close_col: str = "close",
        should_log_transform: bool = True,
        over_col="ticker",
        output_col: str = None
) -> pl.LazyFrame:
    """Momentum factor as past returns.

    Args:
    ----
        df: pl.LazyFrame | pl.DataFrame
        data_freq: str
        intervals: List[int] | int
        over_col: str
        output_col (str) - name of the col
    """
    intervals = intervals if isinstance(intervals, list) else [intervals]

    exprs_simple = expr_simple(intervals=intervals, close_col=close_col, over_col=over_col, output_col=output_col)
    exprs_log = expr_log(intervals=intervals, close_col=close_col, over_col=over_col)

    _exprs = exprs_log if should_log_transform else exprs_simple
    df = df.with_columns(_exprs)
    return df
