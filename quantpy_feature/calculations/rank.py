import polars as pl
from quantpy_feature.decorators import cast_to_lazy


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


def rank_asc_desc(
    df: pl.DataFrame | pl.LazyFrame,
    col_to_rank: str,
    over_col: str="datetime",
) -> pl.LazyFrame:
    """Rank data both ascending and descending and name them rank_asc/rank_desc.
    
    Args:
    ----
        df: pl.DataFrame | pl.LazyFrame,
        col_to_rank: str,
        over_col: str="datetime",
    """

    df = rank_on_col_lazy(df=df, col_to_rank=col_to_rank, over_col=over_col, descending=False, output_col="rank_asc")
    df = rank_on_col_lazy(df=df, col_to_rank=col_to_rank, over_col=over_col, descending=True, output_col="rank_desc")
    return df