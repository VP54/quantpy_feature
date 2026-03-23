from typing import Literal
import polars as pl
from quantpy_feature.decorators import cast_to_lazy


def get_expr(
    transformation: Literal["max", "min", "mean", "std", "sum"],
    col_name: str,
    window: int,
    over_col: str,
    output_col: str | None
) -> pl.Expr:
    __TRANSFORMATIONS = {
        "max": pl.col(col_name).rolling_max(window),
        "min": pl.col(col_name).rolling_min(window),
        "mean": pl.col(col_name).rolling_mean(window),
        "std": pl.col(col_name).rolling_std(window),
        "sum": pl.col(col_name).rolling_sum(window),
    }
    _alias = output_col if output_col else f"rolling_{transformation}_{window}"
    transformation = __TRANSFORMATIONS.get(transformation).over(over_col).alias(_alias)
    return transformation


@cast_to_lazy
def calc_rolling_value(
        df: pl.DataFrame | pl.LazyFrame,
        col_name: str,
        window: int | list[int],
        transformation: Literal["max", "min", "mean", "std", "sum"],
        over_col: str = "ticker",
        output_col: str = None
) -> pl.LazyFrame:
    window = window if isinstance(window, list) else [window]
    exprs = [get_expr(transformation=transformation, col_name=col_name, window=_window, over_col=over_col, output_col=output_col) for _window in window]
    df = df.with_columns(*exprs)
    return df
