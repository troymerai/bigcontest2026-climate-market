import sys, numpy as np, pandas as pd
OUT = sys.argv[1]
g = pd.read_csv(f'{OUT}/oof_predictions.csv'); t = pd.read_csv(f'{OUT}/oof_tree.csv')
for x in (g, t): x['date'] = x.date.astype(str)
k = ['industry', 'region', 'date']
o = g.merge(t[k + ['XGBoost', 'XGBoost_noWX', 'LightGBM', 'LightGBM_noWX']], on=k)
assert len(o) == len(g) == len(t)
o.to_csv(f'{OUT}/oof_all.csv', index=False)
M = ['기준', 'HGAM', 'XGBoost', 'LightGBM']
def wape(a, p): return 100 * np.abs(a - np.maximum(np.expm1(p), 0)).sum() / a.sum()
def ev(df):
    r = {}
    for m in M:
        r[m] = dict(WAPE=wape(df.amount, df[m]), logMAE=np.abs(df.y - df[m]).mean())
        nw = m + '_noWX' if m != '기준' else None
        if nw and nw in df: r[m]['날씨기여'] = wape(df.amount, df[nw]) - r[m]['WAPE']
    return pd.DataFrame(r).T
rows = []
for name, df in [('전체', o)] + list(o.groupby('ds')):
    e = ev(df); e.insert(0, 'ds', name); rows.append(e)
perf = pd.concat(rows).round(3); perf.to_csv(f'{OUT}/perf_overall.csv', encoding='utf-8-sig'); print(perf)
ind = o.groupby('industry').apply(lambda df: pd.Series({m: wape(df.amount, df[m]) for m in M})).round(2)
ind.to_csv(f'{OUT}/perf_by_industry.csv', encoding='utf-8-sig'); print(ind.sort_values('HGAM'))
