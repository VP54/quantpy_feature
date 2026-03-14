import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy
from quantpy_feature.calculations.rank import rank_on_col_lazy
from quantpy_feature.calculations.shift_col import shift_columns_lazy


@cast_to_lazy
def get_positions_by_metric_cutoff_lazy(
    df: pl.DataFrame | pl.LazyFrame,
    cutoff: int,
    should_shift_cutoff: bool,
    rank_col: str="timestamp",
    over_col: str="ticker",
    position_upper_cutoff: int=1,
    position_lower_cutoff: int=-1,
    rank_column_name: str="_rank",
) -> pl.LazyFrame:
    upper_cutuff_col_name = "upper_cutoff" if should_shift_cutoff else "prev_upper_cutoff"
    lower_cutuff_col_name = "lower_cutoff" if should_shift_cutoff else "prev_lower_cutoff"

    df = rank_on_col_lazy(df=df, col_to_rank="volume_usd", over_col=rank_col, method="dense", descending=True, output_col=rank_column_name)
    df = shift_columns_lazy(df=df, cols=rank_column_name, over_col=over_col, shift=1)
    df = (
        df
        .with_columns(pl.len().over(rank_col).alias("max_rank"))
        .with_columns(
            upper_cutoff = pl.lit(cutoff),
            lower_cutoff = pl.col("max_rank") - pl.lit(cutoff),
        )
    )

    if should_shift_cutoff:
        df = shift_columns_lazy(df=df, cols=['upper_cutoff', "lower_cutoff"], shift=1, over_col=over_col)    

    df = (
        df
        .with_columns(
            pl.when(pl.col(rank_column_name) <= pl.col(upper_cutuff_col_name))  # rank==3, cutoff=5, max=52 -> must be lower
            .then(position_upper_cutoff)
            .when(pl.col(rank_column_name) >= pl.col(lower_cutuff_col_name))  # rank == 50, cutoff=47, max=52 -> must be greater
            .then(position_lower_cutoff)
            .otherwise(0)
            .alias("position")
        )
    )

    return df
