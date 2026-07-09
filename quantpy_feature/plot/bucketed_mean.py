import polars as pl
import matplotlib.pyplot as plt
from quantpy_feature.decorators.change_to_lazy import cast_to_lazy


@cast_to_lazy
def _plot_wo_groups(
    df: pl.LazyFrame,
    return_cols: list[str],
    signal_col: str,
    n_buckets: int,
    agg_lst: list
) -> pl.DataFrame | pl.LazyFrame:
    """Plot bucketed data with quantile grouping"""
    df_agg = (
        df.with_columns(
            pl.col(signal_col).qcut(n_buckets, allow_duplicates=True).alias("bucket")
        )
        .group_by(["bucket"])
        .agg(agg_lst)
        .sort(signal_col)
    )

    df_pd = df_agg.collect().to_pandas()

    df_pd.plot(
        x="bucket",
        y=return_cols,
        kind="bar",
        title=f"Future Returns by {signal_col} Bucket | No explicit groups",
    )
    plt.axhline(0)
    plt.tight_layout()
    plt.show()
    return df_agg


def _plot_w_groups(
    df: pl.LazyFrame,
    return_cols: list[str],
    signal_col: str,
    n_buckets: int,
    n_groups: int,
    group_col: str,
    agg_lst: list
) -> pl.DataFrame | pl.LazyFrame:
    """Plot bucketed data without quantile grouping"""
    df_agg = (
        df.with_columns(
            pl.col(signal_col).qcut(n_buckets, allow_duplicates=True).alias("bucket")
        )
        .group_by(["bucket", group_col])
        .agg(agg_lst)
        .sort(signal_col)
    )

    df_pd = df_agg.collect().to_pandas()

    if n_groups is not None:
        group_values = range(n_groups)
    else:
        group_values = sorted(df_pd[group_col].dropna().unique())

    for g in sorted(group_values):
        sub = df_pd[df_pd[group_col] == g].copy()
        if sub.empty:
            continue

        sub = sub.sort_values("bucket")

        print(df_pd)

        sub.plot(
            x="bucket",
            y=return_cols,
            kind="bar",
            title=f"Future Returns by {signal_col} Bucket | {group_col}: {g}",
        )
        plt.axhline(0)
        plt.tight_layout()
        plt.show()

    return df_agg


@cast_to_lazy
def plot_bucketed_returns(
    df: pl.LazyFrame,
    signal_col: str,
    return_cols: list[str],
    n_buckets: int = 20,
    group_col: str | None = None,
    n_groups: int | None = None,
) -> pl.LazyFrame:
    """Plot bucketed mean returns by signal and group.

    Example usage:
    -------------
        plot_bucketed_returns(
            df=df,
            signal_col="t_test",
            group_col="volume_usd_quantile",
            return_cols=[
                "fut_log_returns_-1",
                "fut_log_returns_-5",
                "fut_log_returns_-9",
            ],
            n_buckets=20,
            n_groups=10,
        )

    Args:
        df (pl.LazyFrame): Input DataFrame.
        signal_col (str): Column to bucket by.
        group_col (str): Column to group by within each bucket.
        return_cols (list[str]): Columns containing returns to plot.
        n_buckets (int, optional): Number of buckets to create. Defaults to 20.
        n_groups (int | None, optional): Number of groups to plot. If None, plots all groups. Defaults to None.
    """
    lst = [pl.mean(col).alias(col) for col in return_cols] + [
        pl.col(signal_col).first()
    ]

    if group_col:
        df_agg = _plot_w_groups(
            df=df,
            return_cols=return_cols,
            signal_col=signal_col,
            n_buckets=n_buckets,
            n_groups=n_groups,
            group_col=group_col,
            agg_lst=lst
        )

    else:
        df_agg = _plot_wo_groups(
            df=df,
            return_cols=return_cols,
            signal_col=signal_col,
            n_buckets=n_buckets,
            agg_lst=lst
        )
    return df_agg
