import polars as pl


def load_ohlcv():
    df = pl.read_parquet("./quantpy_feature/data/ohlcv.parquet")
    return df
