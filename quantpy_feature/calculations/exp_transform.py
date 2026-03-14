import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def exp_transform_lazy(df: pl.DataFrame | pl.LazyFrame, cols: list[str] | str) -> pl.LazyFrame:
    cols = cols if isinstance(cols, list) else [cols]
    exprs = [
        pl.col(col).exp().alias(col[4:])
        if "log_" in col[:4]
        else pl.col(col).exp().alias(f"exp_{col}")
        for col in cols
    ]
    df = df.with_columns(*exprs)
    return df