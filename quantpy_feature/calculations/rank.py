import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def rank_on_col_lazy(
    df: pl.DataFrame | pl.LazyFrame,
    col_to_rank: str,
    over_col: str="datetime",
    method: str="dense",
    descending: bool=False,  # from smallest to highest
    output_col: str = None
) -> pl.LazyFrame:
    """Rank dataframe on column given ranking order. Create new column from it.

    Args:
    ----
        df: (pl.DataFrame) - OHLCV dataframe to rank on column.
        col_to_rank: (str) - column to use for ranking.
        over_col: (str) - column to use for over-rank.
        method: (str) - method to use for ranking. Default -> 'dense'.
        descending: (bool) - whether to rank ascending or descending order. Default -> False. From smallest to highest.

    Returns:
    -------
        pl.DataFrame
    """
    col_name = output_col or f"rank_{col_to_rank}"
    df = (
        df
        .with_columns(
            pl.col(col_to_rank).rank(method=method, descending=descending).over(over_col).alias(col_name)
        )
    )
    return df
