import polars as pl
import pandas as pd
from src.data.loader import FavoritaLoader, FavoritaSubset
from src.data.feature_engineering import build_feature_table
from src.forecasting.naive_forecaster import naive_lag1_forecast, naive_seasonal_forecast
from src.forecasting.lgbm_forecaster import to_lgbm_frame, fit_and_forecast, time_based_split
from src.forecasting.evaluator import evaluate

loader = FavoritaLoader('data/raw')
df = loader.load_master(FavoritaSubset(
    store_nbr=[1, 2, 3], item_family='GROCERY I',
    date_start='2016-01-01', date_end='2016-12-31',
))
df = build_feature_table(df)

# naive, on this exact subset
df_naive = naive_lag1_forecast(df)
df_naive = naive_seasonal_forecast(df_naive)

pdf = to_lgbm_frame(df)
_, test = time_based_split(pdf, horizon_days=28)
test_min = pd.Timestamp(test['date'].min()).date()
test_max = pd.Timestamp(test['date'].max()).date()
print('Test window:', test_min, 'to', test_max)

eval_df = df_naive.filter(
    (pl.col('date') >= pl.lit(test_min)) & (pl.col('date') <= pl.lit(test_max))
    & pl.col('naive_seasonal_pred').is_not_null()
)
y_true = eval_df['unit_sales'].to_numpy()
print('naive_lag1:      ', evaluate(y_true, eval_df['naive_lag1_pred'].to_numpy()).summary())
print('naive_seasonal:  ', evaluate(y_true, eval_df['naive_seasonal_pred'].to_numpy()).summary())

result = fit_and_forecast(pdf, horizon_days=28, objective='tweedie')
print('LightGBM tweedie:', evaluate(result.test_true, result.test_pred).summary())
print()
print('TFT (already trained):    RMSE: 8.102 | MAE: 3.635 | MAPE: 65.5%')
