import polars as pl

from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def calc_trend_efficiency(
    df: pl.DataFrame | pl.LazyFrame,
    col: str,
    window: int,
    over_col: str = "ticker",
) -> pl.LazyFrame:
    """Calculate trend efficiency ratio.

    Trend efficiency measures how efficiently price moved in one
    direction over a rolling window.

    Log-return formula:
        TE = abs(sum(log_returns)) / sum(abs(log_returns))

    Simple-return formula:
        TE = abs(prod(1 + pct_returns) - 1) / sum(abs(pct_returns))

    A value close to 1 indicates a highly directional move.
    A value close to 0 indicates substantial back-and-forth movement.

    Args:
        df: Input DataFrame or LazyFrame.
        col: Return column, e.g. "log_returns" or "pct_returns".
        window: Rolling window size.
        over_col: Column defining independent time series.

    Returns:
        LazyFrame with the trend efficiency feature.
    """

    if "log_returns" in col:
        nominator = pl.col(col).rolling_sum(window).abs().over(over_col)

    elif "returns" in col:
        nominator = (1 + pl.col(col)).rolling_prod(window).sub(1).abs().over(over_col)

    else:
        raise ValueError(
            f"Unsupported return column: {col!r}. "
            "Expected 'log_returns' or 'pct_returns'."
        )

    denominator = (
        pl.col(col).abs().rolling_sum(window).clip(lower_bound=1e-12).over(over_col)
    )

    df = (
        df.with_columns(nominator=nominator, denominator=denominator,)
        .with_columns(
            (pl.col("nominator") / pl.col("denominator")).alias(f"trend_efficiency_{window}")
        )
        .drop("nominator", "denominator")
    )

    return df
