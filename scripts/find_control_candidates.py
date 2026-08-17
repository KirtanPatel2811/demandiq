
import polars as pl
from src.data.loader import FavoritaLoader, FavoritaSubset

loader = FavoritaLoader('data/raw')
df = loader.load_master(FavoritaSubset(store_nbr=[1,2,3,4,5], date_start='2016-01-01', date_end='2016-12-31'))

candidates = (
    df.filter((pl.col('store_nbr') == 4) & (pl.col('family') == 'GROCERY I'))
    .group_by('item_nbr')
    .agg(
        pl.col('onpromotion').sum().alias('n_promo_days'),
        pl.col('unit_sales').mean().alias('avg_sales'),
        pl.col('unit_sales').std().alias('sales_std'),
        pl.len().alias('n_rows'),
    )
    .sort('n_promo_days')
)
print('Our treated item (215896) for reference:')
print(candidates.filter(pl.col('item_nbr') == 215896))
print()
print('Candidates with near-zero promotion, sorted by promo days:')
print(candidates.filter(pl.col('n_promo_days') <= 5).sort('avg_sales', descending=True).head(15))

