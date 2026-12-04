from ..utils.register_polars_namespace import register_namespace
from .quantiles import calc_quantiles_per_group_lazy, calc_quantiles_lazy
from .rolling_returns import calc_past_rolling_rets_lazy
from .rolling_value import calc_rolling_value, calc_rolling_ewm_value
from .volume_usd import calc_volume_in_usd
from .convert_exp_returns_to_short import from_exp_to_short
from .exp_transform import exp_transform_lazy
from .log import log_transform
from .get_position_by_cutoff import get_positions_by_metric_cutoff_lazy
from .min_max_normalizer import min_max_scaler
from .num_intervals_within_extrema import within_extrema_periods_agg_lazy
from .rank import rank_on_col_lazy, rank_asc_desc
from .scale_mkt_cap import calc_mkt_cap
from .shift_col import shift_columns_lazy
from .z_score_normalizer import z_score_scaler
from .volatility import calc_volatility
from .vwap import calc_vwap, calc_rolling_vwap
from .clip import clip_pandas, clip_polars
from .t_test import calc_crit_t_test_value, calc_rolling_t_test_values
from .strategy import convert_log_pnl_pandas, subtract_log_cost
from .trend_efficiancy import calc_trend_efficiency
from .sign_ratio import calc_sign_ratio
from .beta import calc_rolling_beta, calc_rolling_beta_asymmetry
from .breakout import get_local_maxima_ix


_POLARS_NAMESPACES = {
    "calc_quantiles_lazy": calc_quantiles_lazy,
    "calc_past_rolling_rets_lazy": calc_past_rolling_rets_lazy,
    "calc_rolling_value": calc_rolling_value,
    "calc_volume_in_usd": calc_volume_in_usd,
    "exp_transform_lazy": exp_transform_lazy,
    "log_transform": log_transform,
    "min_max_scaler": min_max_scaler,
    "rank_on_col_lazy": rank_on_col_lazy,
    "calc_mkt_cap": calc_mkt_cap,
    "shift_columns_lazy": shift_columns_lazy,
    "z_score_scaler": z_score_scaler,
    "calc_volatility": calc_volatility,
    "calc_vwap": calc_vwap,
    "clip_polars": clip_polars,
    "calc_trend_efficiency": calc_trend_efficiency,
    "calc_sign_ratio": calc_sign_ratio,
    "calc_rolling_beta": calc_rolling_beta,
    "get_local_maxima_ix": get_local_maxima_ix,
    "calc_quantiles_per_group_lazy": calc_quantiles_per_group_lazy,
    "calc_rolling_ewm_value": calc_rolling_ewm_value,
    "get_positions_by_metric_cutoff_lazy": get_positions_by_metric_cutoff_lazy,
    "within_extrema_periods_agg_lazy": within_extrema_periods_agg_lazy,
    "rank_asc_desc": rank_asc_desc,
    "calc_rolling_vwap": calc_rolling_vwap,
    "from_exp_to_short": from_exp_to_short,
    "calc_rolling_t_test_values": calc_rolling_t_test_values,
    "subtract_log_cost": subtract_log_cost,
    "calc_rolling_beta_asymmetry": calc_rolling_beta_asymmetry,
}


for _name, _function in _POLARS_NAMESPACES.items():
    register_namespace(_name, _function)


__all__ = list(_POLARS_NAMESPACES)