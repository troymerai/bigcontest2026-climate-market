import sys, time, numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
from joblib import Parallel, delayed
DATA, OUT = sys.argv[1], sys.argv[2]
d = pd.read_csv(DATA, dtype={'ksic_group': str}, low_memory=False)
d = d[(d.cell_used == 1) & (~d.industry.str.contains('종합병원'))].copy()
f = pd.read_csv(f'{OUT}/folds.csv'); f['date'] = f.date.astype(str)
d['date'] = d.date.astype(str); d = d.merge(f, on='date')
d['y'] = np.log1p(d.amount); d['rain_log'] = np.log1p(d.rain_sum_day)
dt = pd.to_datetime(d.date); d['trend'] = (dt - pd.to_datetime(d.year.astype(str) + '-07-01')).dt.days
d['month_f'] = d.month; d['ds'] = np.where(d['data'] == '강남·춘천', '강남·춘천', '경기')
BASE = ['region', 'dow', 'month_f', 'is_holiday', 'is_chuseok_break', 'is_month_end', 'trend', 'year']; WX = ['tmax_day', 'rain_log']
CAT = ['region', 'dow', 'month_f']
for c in CAT: d[c + '_code'] = d[c].astype('category').cat.codes
def xmat(df, vars):
    return pd.get_dummies(df[vars], columns=[c for c in CAT if c in vars], dtype=float)
XP = dict(objective='reg:squarederror', eta=0.05, max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, nthread=1)
LP = dict(objective='regression', learning_rate=0.05, num_leaves=63, min_data_in_leaf=20, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=1, verbose=-1)
def job(ind, k):
    dd = d[d.industry == ind]; tr = dd[dd.fold != k]; te = dd[dd.fold == k]
    out = te[['industry', 'ds', 'region', 'date', 'fold', 'amount', 'y', 'heat', 'rain']].copy()
    for wx in (True, False):
        vars = BASE + (WX if wx else []); sfx = '' if wx else '_noWX'
        Xa = xmat(dd, vars); Xtr, Xte = Xa.loc[tr.index], Xa.loc[te.index]
        mx = xgb.train(XP, xgb.DMatrix(Xtr, label=tr.y), num_boost_round=1000)
        out['XGBoost' + sfx] = mx.predict(xgb.DMatrix(Xte))
        lv = [v + '_code' if v in CAT else v for v in vars]
        ml = lgb.train(LP, lgb.Dataset(tr[lv], label=tr.y, categorical_feature=[v + '_code' for v in CAT if v in vars]), num_boost_round=1000)
        out['LightGBM' + sfx] = ml.predict(te[lv])
    return out
t0 = time.time()
jobs = [(i, k) for i in sorted(d.industry.unique()) for k in range(1, 6)]
res = Parallel(n_jobs=2)(delayed(job)(i, k) for i, k in jobs)
pd.concat(res).to_csv(f'{OUT}/oof_tree.csv', index=False)
print('tree time', round(time.time() - t0), 's')
