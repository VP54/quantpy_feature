import polars as pl
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def calc_mkt_cap(
    df: pl.DataFrame,
    cmc_dataset: pl.DataFrame | None = None,
    cmc_dataset_path: str = "../data/data/cmc/cmc_mkt_cap.parquet",
) -> pl.DataFrame:
    """
    Calculate rescaled market cap for each ticker based on current close prices
    and reference CMC market cap data.

    Args:
    ----
        df (pl.DataFrame): OHLCV data containing 'ticker' and 'close'
        cmc_dataset (pl.DataFrame | None): optional preloaded CMC dataset
        cmc_dataset_path (str): path to CMC parquet file

    Returns:
    --------
        pl.DataFrame: input DataFrame with an added 'mkt_cap' column
    """
    # Load market cap data if not provided
    mkt_cap = pl.scan_parquet(cmc_dataset_path) if cmc_dataset is None else cmc_dataset

    # Ensure columns are named consistently
    # Expecting: ['ticker', 'price', 'market_cap']
    mkt_cap = mkt_cap.select([
        pl.col("ticker"),
        pl.col("price"),
        pl.col("market_cap")
    ])

    # Join on ticker to get matching price and market_cap
    df = df.join(mkt_cap, on="ticker", how="left")

    # Calculate rescaled market cap
    df = df.with_columns(
        ((pl.col("close") / pl.col("price")) * pl.col("market_cap")).alias("mkt_cap")
    )

    # Drop redundant columns if desired
    df = df.drop(["price", "market_cap"])

    return df
