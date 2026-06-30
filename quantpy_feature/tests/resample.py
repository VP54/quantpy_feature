import polars as pl
from quantpy_feature.resample import PolarsResampler



df_odd = (
    pl.read_csv("./quantpy_feature/tests/data/hourly_odd.csv")
    .select("datetime", "open", "high", "low", "close", "volume", "ticker")
    .with_columns(
        datetime = pl.col("datetime").str.to_datetime(),
        date=pl.col("datetime").str.to_datetime().dt.date(),
        returns = pl.col("close").pct_change()
    )
)

df = (
    pl.read_csv("./quantpy_feature/tests/data/hourly.csv")
    .select("datetime", "open", "high", "low", "close", "volume", "ticker")
    .with_columns(
        datetime = pl.col("datetime").str.to_datetime(),
        date=pl.col("datetime").str.to_datetime().dt.date(),
        returns = pl.col("close").pct_change()
    )
)

analytical_result = (
    pl.read_csv("./quantpy_feature/tests/data/2h.csv")
    .select("datetime", "open", "high", "low", "close", "volume", "ticker")
    .with_columns(
        datetime = pl.col("datetime").str.to_datetime(),
        date=pl.col("datetime").str.to_datetime().dt.date(),
        returns = pl.col("close").pct_change()
    )
)

analytical_result_flagged = (
    pl.read_csv("./quantpy_feature/tests/data/result_flagged.csv")
    .select("datetime", "open", "high", "low", "close", "volume", "ticker")
    .with_columns(
        datetime = pl.col("datetime").str.to_datetime(),
        date=pl.col("datetime").str.to_datetime().dt.date(),
        returns = pl.col("close").pct_change()
    )
)
analytical_result_unflagged = (
    pl.read_csv("./quantpy_feature/tests/data/result_unflagged.csv")
    .select("datetime", "open", "high", "low", "close", "volume", "ticker")
    .with_columns(
        datetime = pl.col("datetime").str.to_datetime(),
        date=pl.col("datetime").str.to_datetime().dt.date(),
        returns = pl.col("close").pct_change()
    )
)


COLUMNS_TO_ROUND = ["open", "high", "low", "close", "volume", "returns"]
CUSTOM_AGG = [pl.col("open").first(), pl.col("low").min(), pl.col("volume").sum()]

def test_resample_happy(df, analytical_result, **params):
    resampler = PolarsResampler("custom", custom_agg_columns=CUSTOM_AGG)
    output_df = resampler.resample(df=df, mins=120, sort_by="datetime", datetime_col="datetime", **params).collect()

    analytical_result = analytical_result.select(output_df.columns)
    exprs = [
        pl.col(col).round(5)
        for col in COLUMNS_TO_ROUND
    ]

    output_df = output_df.with_columns(exprs)
    analytical_result = analytical_result.with_columns(exprs)
    assert analytical_result.equals(output_df), "resample failed"
    print("succeeded")


test_resample_happy(df=df, analytical_result=analytical_result, LOG_OUTPUT=True)
test_resample_happy(df=df_odd, analytical_result=analytical_result_unflagged, LOG_OUTPUT=True)
test_resample_happy(df=df_odd, analytical_result=analytical_result_flagged, OVERWRITE_DATETIME_GROUPBY=True, LOG_OUTPUT=True)
