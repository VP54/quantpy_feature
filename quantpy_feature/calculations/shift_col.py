import polars as pl
from quantpy_feature.decorators import cast_to_lazy, sort_by


@cast_to_lazy
@sort_by(descending=False, by="timestamp")
def shift_columns_lazy(
    df: pl.DataFrame | pl.LazyFrame,
    cols: list[str] | str,
    shift: int=1,
    over_col: str="ticker",
    add_shift_to_column_name=False,
) -> pl.LazyFrame:
    prefix: str = "prev" if shift > 0 else "fut"
    cols = [cols] if isinstance(cols, str) else cols
    col_names = {
        col: f"{prefix}_{col}_{shift}" if add_shift_to_column_name else f"{prefix}_{col}"
        for col in cols
    }
    df = (
        df
        .with_columns(
            [
                pl.col(col).shift(shift).over(over_col).alias(col_names.get(col))
                for col in cols
            ]
        )
        .drop_nulls(subset=col_names.values())
    )
    return df