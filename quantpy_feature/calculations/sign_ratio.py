import polars as pl

from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def calc_sign_ratio(
    df: pl.DataFrame | pl.LazyFrame,
    col: str,
    window: int,
    over_col: str = "ticker",
) -> pl.LazyFrame:
    """Calculate rolling sign ratio.

    Sign ratio measures the fraction of non-zero return days
    that were positive over the rolling window.

    Formula:
        SR = up_days / (up_days + down_days)

    A value of 1 indicates all positive return days.
    A value of 0 indicates all negative return days.
    A value of 0.5 indicates an equal number of up and down days.

    Args:
        df: Input DataFrame or LazyFrame.
        col: Return column, e.g. "log_returns" or "returns".
        window: Rolling window size.
        over_col: Column defining independent time series.

    Returns:
        LazyFrame with the sign ratio feature.
    """

    if "log_returns" not in col and "returns" not in col:
        raise ValueError(
            f"Unsupported return column: {col!r}. "
            "Expected a column containing 'log_returns' or 'returns'."
        )

    up_days = (
        (pl.col(col) > 0)
        .cast(pl.Float64)
        .rolling_sum(window)
        .over(over_col)
    )

    down_days = (
        (pl.col(col) < 0)
        .cast(pl.Float64)
        .rolling_sum(window)
        .over(over_col)
    )

    denominator = (up_days + down_days).clip(lower_bound=1e-12)

    return (
        df.with_columns(
            up_days=up_days,
            down_days=down_days,
        )
        .with_columns(
            (
                pl.col("up_days")
                / (pl.col("up_days") + pl.col("down_days")).clip(lower_bound=1e-12)
            ).alias(f"sign_ratio_{window}")
        )
        .drop("up_days", "down_days")
    )