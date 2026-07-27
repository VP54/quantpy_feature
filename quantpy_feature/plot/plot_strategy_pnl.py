import numpy as np
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
from quantpy_feature.calculations.strategy import convert_log_pnl_pandas, subtract_log_cost


def plot_strategy_log_rets(df: pd.DataFrame, pnl_col: str = "pnl", **kw) -> pd.DataFrame:
    """Plot cumulative PnL from pre-computed strategy log returns.

    Takes a DataFrame containing pre-computed logarithmic strategy returns and
    plots the resulting cumulative PnL curve. The function computes a plain
    Sharpe ratio from the simple (arithmetic) returns and displays it along with
    the trade count in the plot title.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with at least the columns ``'datetime'``, ``'pnl'``, and
        ``'strategy_log_returns'``.
    pnl_col : str, default ``"pnl"``
        Name of the column in *df* that holds the cumulative PnL values to plot.
    **kw
        Additional keyword arguments forwarded to :func:`matplotlib.pyplot.subplots`
        and axis configuration:

        - ``figsize`` : tuple, default ``(20, 10)``
            Figure dimensions ``(width, height)`` in inches.
        - ``yscale`` : str, default ``"linear"``
            Scale of the y-axis (e.g. ``"linear"``, ``"log"``).

    Returns
    -------
    pd.DataFrame
        The input *df* is returned unchanged (legacy interface support).

    Notes
    -----
    The displayed Sharpe ratio is a **plain** (non-annualised, non-risk-free)
    ratio computed as:

    .. math::

        \\text{Sharpe} = \\frac{\\mu_{\\text{simple}}}{\\sigma_{\\text{simple}}}
        \\times \\sqrt{365}

    where :math:`\\mu_{\\text{simple}}` and :math:`\\sigma_{\\text{simple}}` are
    the mean and standard deviation of the simple returns
    :math:`e^{\\text{strategy\\_log\\_returns}} - 1`.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "datetime": pd.date_range("2024-01-01", periods=5, freq="D"),
    ...     "pnl": [0.0, 0.01, 0.03, 0.02, 0.05],
    ...     "strategy_log_returns": [0.0, 0.01, 0.02, -0.01, 0.03],
    ... })
    >>> plot_strategy_log_rets(df)  # doctest: +SKIP
    """

    figsize = kw.get("figsize", (20, 10))
    yscale = kw.get("yscale", "linear")
    simple_returns = np.exp(df["strategy_log_returns"]) - 1
    sharpe_plain = simple_returns.mean() / simple_returns.std() * np.sqrt(365)

    plt.subplots(figsize=figsize)
    plt.grid()
    plt.yscale(yscale)
    plt.plot(df['datetime'], df['pnl'])
    plt.title(f"Sharpe: {sharpe_plain}, Number of trades: {len(df)}")


def plot_strategy_from_position(
    df: pl.DataFrame | pl.LazyFrame,
    returns_col: str,
    position_col: str = "position",
    cost: float = 0.2 / 100,
    **kw
) -> pd.DataFrame:
    """Compute strategy PnL from position & returns columns and plot the result.

    Given a DataFrame (or LazyFrame) containing asset returns and position
    signals, this function subtracts transaction costs from the log returns,
    aggregates the resulting log returns by datetime (averaging across assets),
    converts them to cumulative PnL via
    :func:`~quantpy_feature.calculations.convert_log_pnl_pandas`, and finally
    delegates the plotting to :func:`plot_strategy_log_rets`.

    Parameters
    ----------
    df : pl.DataFrame | pl.LazyFrame
        Input data with at least the columns *returns_col*, *position_col*,
        and ``'datetime'``.
    returns_col : str
        Name of the column containing the logarithmic asset returns.
    position_col : str, default ``"position"``
        Name of the column containing the position signal (e.g. -1, 0, 1).
    cost : float, default ``0.002`` (0.2 %)
        One-way transaction cost expressed as a fraction of notional.
    **kw
        Additional keyword arguments forwarded to
        :func:`plot_strategy_log_rets`:

        - ``figsize`` : tuple, default ``(20, 10)``
        - ``yscale`` : str, default ``"linear"``

    Returns
    -------
    df_pandas
        The function displays the plot via :mod:`matplotlib.pyplot` and returns final pandas df.

    Examples
    --------
    >>> import polars as pl
    >>> df = pl.DataFrame({
    ...     "datetime": ["2024-01-01", "2024-01-02"],
    ...     "returns": [0.01, -0.005],
    ...     "position": [1, 0],
    ... })
    >>> plot_strategy_from_position(df, returns_col="returns")  # doctest: +SKIP

    See Also
    --------
    plot_strategy_log_rets : Underlying plotting routine.
    """
    figsize = kw.get("figsize", (20, 10))
    yscale = kw.get("yscale", "linear")
    df = subtract_log_cost(
        df=df, returns_col=returns_col, cost=cost, position_col=position_col
    )
    df_pandas = df.collect().to_pandas()
    df_pandas = df_pandas.groupby("datetime", as_index=False).agg(
        {
            "strategy_log_returns": "mean",
        }
    )
    df_pandas = convert_log_pnl_pandas(df_pandas=df_pandas)

    plot_strategy_log_rets(df=df_pandas, pnl_col="pnl", figsize=figsize, yscale=yscale)
    return df_pandas
