import polars as pl

from quantpy_feature.calculations import calc_rolling_value


def min_max_scaler(
    df: pl.DataFrame | pl.LazyFrame,
    col_name: str,
    window: int,
    over_col: str = "ticker",
):
    """
    Example:
    -------
        df = min_max_scaler(df=df, col_name="prev_vwap_close_distance", window=10, over_col="ticker")

    Formula:
    -------
        roll_min = rolling_min(value)
        roll_max = rolling_max(value)

        min_max = (value - roll_min) / (roll_max - roll_min)
    """
    roll_min_col_name = f"{col_name}_roll_min"
    roll_max_col_name = f"{col_name}_roll_max"
    min_max_col_name = f"{col_name}_min_max"

    df = calc_rolling_value(df=df, window=window, transformation="max", over_col=over_col, col_name=col_name, output_col=roll_max_col_name)
    df = calc_rolling_value(df=df, window=window, transformation="min", over_col=over_col, col_name=col_name, output_col=roll_min_col_name)

    df = (
        df
        .with_columns(
            numerator = (pl.col(col_name).over(over_col) - pl.col(roll_min_col_name).over(over_col)),
            denominator = (pl.col(roll_max_col_name).over(over_col) - pl.col(roll_min_col_name).over(over_col)),
        )
        .with_columns(
            (2 * pl.col("numerator") / pl.col("denominator") - 1).alias(min_max_col_name)
        )
    )

    return df




