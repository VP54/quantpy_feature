import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def log_transform(df: pl.DataFrame | pl.LazyFrame, cols: list[str] | str, should_add_1: bool) -> pl.LazyFrame:
    cols = cols if isinstance(cols, list) else [cols]
    exprs = [
        (1 + pl.col(col)).log().alias(f"log_{col}")  # for returns needed to be normal
        if should_add_1
        else pl.col(col).log().alias(f"log_{col}")
        for col in cols
    ]
    df = df.with_columns(*exprs)
    return df