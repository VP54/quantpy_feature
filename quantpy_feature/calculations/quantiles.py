import polars as pl
from sklearn.preprocessing import KBinsDiscretizer
from quantpy_feature.decorators.change_to_eager import cast_to_eager
from quantpy_feature.decorators import cast_to_lazy


@cast_to_eager
def calc_quantiles_lazy(
    df: pl.LazyFrame | pl.DataFrame,
    col_name: str,
    n_bins: int = 10,
) -> pl.LazyFrame:
    # col_name = rank_col[5:]
    kbd = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile', quantile_method="averaged_inverted_cdf")
    bins = kbd.fit_transform(df.select(col_name).to_numpy().reshape(-1, 1)).astype(int).ravel()
    df = (
        df
        .lazy()
        .with_columns(
            pl.Series(f"{col_name}_quantile", bins)
        )
    )
    return df


@cast_to_lazy
def calc_quantiles_per_group_lazy(
    df: pl.LazyFrame | pl.DataFrame,
    col_name: str,
    group_col: str = "datetime",
    n_bins: int = 10,
) -> pl.LazyFrame:
    """Calculate quantiles for a column in a DataFrame, grouped by another column.
    
    Args:
        df (pl.LazyFrame | pl.DataFrame): Input DataFrame.
        col_name (str): Name of the column to calculate quantiles for.
        group_col (str, optional): Name of the column to group by. Defaults to "datetime".
        n_bins (int, optional): Number of quantile bins. Defaults to 10.
        
    Returns:    
        pl.LazyFrame: DataFrame with an additional column containing quantile ranks.
    """

    value = pl.col(col_name).fill_nan(None)

    rank = value.rank(method="average").over(group_col)
    group_size = value.count().over(group_col)

    return df.with_columns(
        pl.when(value.is_null())
        .then(None)
        .when(group_size <= 1)
        .then(1)
        .otherwise(
            (
                ((rank - 1) / (group_size - 1) * n_bins)
                .floor()
                .clip(0, n_bins - 1)
                + 1
            )
        )
        .cast(pl.Int8)
        .alias(f"{col_name}_quantile")
    )
