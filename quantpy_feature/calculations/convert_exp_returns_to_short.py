import polars as pl


def from_exp_to_short(df):
    df = df.with_columns(
        returns_short = -(pl.col("returns_-2d") - 1)
    )
    return df
