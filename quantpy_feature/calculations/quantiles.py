import polars as pl
from sklearn.preprocessing import KBinsDiscretizer
from quantpy_feature.decorators.change_to_eager import cast_to_eager
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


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

def map_quantiles_to_column(
    df: pl.DataFrame,
    value_col: str,
    quantile_cols: list[str],
    new_col: str,
) -> pl.DataFrame:
    """
    Maps each value in `value_col` to a quantile index based on quantile columns.
    Example quantile columns: ["quantile_0", "quantile_1", "quantile_2", "quantile_3", ...]
    """

    # Build a chain of pl.when().then().otherwise() expressions
    expr = None
    for i in range(len(quantile_cols) - 1):
        lower = pl.col(quantile_cols[i])
        upper = pl.col(quantile_cols[i + 1])
        condition = (pl.col(value_col) >= lower) & (pl.col(value_col) < upper)
        if expr is None:
            expr = pl.when(condition).then(pl.lit(i))
        else:
            expr = expr.when(condition).then(pl.lit(i))

    # Handle values >= last quantile (or < first)
    expr = expr.otherwise(pl.lit(len(quantile_cols) - 1))

    return df.with_columns(expr.alias(new_col))


@cast_to_lazy
def calc_quantiles_per_group_lazy(
        df: pl.LazyFrame | pl.DataFrame,
        col_name: str,
        group_col: str = "timestamp",
        n_bins: int = 10,
        should_map: bool = True,
) -> pl.LazyFrame:
    """Calculate quantile per group."""
    QUANTILES = [i / n_bins for i in range(n_bins)]
    quantiles = (
        df
        .group_by(group_col)
        .agg(
            pl.col(col_name).quantile(q).alias(str(int(q * 10))) for q in QUANTILES
        )
    )
    df = df.join(quantiles, on=group_col)
    if should_map:
        df = map_quantiles_to_column(df=df, value_col=col_name, new_col=f"{col_name}_quantile", quantile_cols=[str(i) for i in range(n_bins)], )
        COLS_TO_DROP = [f"{i}" for i in range(n_bins)]
        df = df.drop(COLS_TO_DROP)
    return df


