import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def within_extrema_periods_agg_lazy(
    df: pl.DataFrame | pl.LazyFrame,
    col: str,
    window: int,
    m: int,
    mode: str = "max"
) -> pl.LazyFrame:
    """
    Vectorized extrema periods calculation, applied per ticker using .over("ticker").

    For each row, computes:
      - rolling max/min over the last `window` rows per ticker
      - periods since the last extremum
      - boolean flag whether within m periods of last extremum
    """
    if mode not in {"max", "min"}:
        raise ValueError("mode must be either 'max' or 'min'")
    suffix = "max" if mode == "max" else "min"

    roll_col = (
        pl.col(col).rolling_max(window_size=window).over("ticker").alias(f"roll_{suffix}")
        if mode == "max"
        else pl.col(col).rolling_min(window_size=window).over("ticker").alias(f"roll_{suffix}")
    )

    is_extremum = (pl.col(col) == pl.col(f"roll_{suffix}")).alias(f"is_{suffix}")
    idx = pl.arange(0, pl.len()).over("ticker").alias("idx")

    df = df.with_columns([idx, roll_col])
    df = df.with_columns(is_extremum)

    # Compute everything in one .with_columns for speed
    df = df.with_columns(
        pl.when(pl.col(f"is_{suffix}"))
          .then(pl.col("idx"))
          .otherwise(None)
          .fill_null(strategy="forward")
          .over("ticker")
          .alias(f"last_{suffix}_idx"),
    )
    # Periods since last extremum and within m
    df = (
        df
        .with_columns(
            (pl.col("idx") - pl.col(f"last_{suffix}_idx")).alias(f"periods_since_{suffix}")
        )
        .with_columns(
            (pl.col(f"periods_since_{suffix}") <= m).cast(pl.Int8).alias(f"within_m_periods_of_{suffix}")
        )
    )

    return df



# @cast_to_lazy
# def within_extrema_periods_agg(
#     df: pd.DataFrame,
#     window: int,
#     m: int,
#     col: str="close",
#     mode: str = "max"
# ) -> pd.DataFrame:
#     """
#     Flag rows where the current value is within m periods
#     of the last rolling max/min in a window of size n.

#     Parameters
#     ----------
#     df : pd.DataFrame
#         Input DataFrame
#     col : str
#         Column name to compute rolling extrema on
#     window : int
#         Rolling window size
#     m : int
#         Number of periods to consider "within" the extrema
#     mode : str
#         "max" or "min"

#     Returns
#     -------
#     pd.DataFrame
#         DataFrame with extra columns:
#         - roll_max / roll_min
#         - periods_since_max / periods_since_min
#         - within_m_periods_of_max / within_m_periods_of_min
#     """
#     if mode not in {"max", "min"}:
#         raise ValueError("mode must be either 'max' or 'min'")

#     suffix = "max" if mode == "max" else "min"

#     # Rolling extrema
#     if mode == "max":
#         df = calc_rolling_value(df=df, col_name=col, window=window, transformation="max", over_col="ticker", output_col="roll_max")
#         df = df.with_columns(is_max = pl.col("roll_max") == pl.col(col))
#     else:
#         df = calc_rolling_value(df=df, col_name=col, window=window, transformation="min", over_col="ticker", output_col="roll_min")
#         df = df.with_columns(is_min = pl.col("roll_min") == pl.col(col))

#     df = df.with_columns(idx=pl.row_index().over("ticker").alias("idx"))


#     # Last index where extremum occurred
#     extremum_col = f"is_{suffix}"
#     df = (
#         df
#         .with_columns(
#             pl.when(
#                 pl.col(extremum_col)
#             )
#             .then(
#                 pl.col("idx")
#             )
#             .otherwise(None)
#             .alias(f"last_{suffix}_idx")
#         )
#         .with_columns(pl.col(f"last_{suffix}_idx").fill_null(strategy="forward").alias(f"last_{suffix}_idx"))
#         .with_columns((pl.col("idx") - pl.col(f"last_{suffix}_idx")).alias(f"periods_since_{suffix}"))
#         .with_columns(
#             (pl.col(f"periods_since_{suffix}") <= m).cast(pl.Int8).alias(f"within_m_periods_of_{suffix}")
#         )
#     )
#     return df
