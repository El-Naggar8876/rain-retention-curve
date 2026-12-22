"""Step 11c: storage deficit before each event from the daily water balance (Eq. 7) for a grid of capacity W and factor ke.
The choice of W and ke is made later, inside the station folds of step 12 (training stations only).
Start value W/2; missing rain counts as zero; missing reference ET takes the station mean.
Usage: python 11c_sf_candidates.py <out_all_Z dir>"""
import sys, itertools, numpy as np, pandas as pd
src = sys.argv[1]; d = pd.read_parquet(f'{src}/daily_all.parquet').sort_values(['station_name', 'date']); e = pd.read_csv(f'{src}/events_used.csv', parse_dates=['start'], usecols=['station', 'start'])
caps, ks = [75, 125, 175, 250, 350], [0.5, 0.75, 1.0, 1.25]
def balance(P, ET, cap, k):
    D = np.empty(len(P)); x = cap / 2
    for i in range(len(P)):
        x = x + k * ET[i] * (1 - x / cap) - P[i]; x = 0.0 if x < 0 else (cap if x > cap else x); D[i] = x
    return D
cols = {}
for name, g in d.groupby('station_name', sort=False):
    ev = e[e.station == name]
    if ev.empty: continue
    P = g['P_CALC'].fillna(0).to_numpy(float); ET = g['ETref'].fillna(g['ETref'].mean()).to_numpy(float); pos = pd.Series(np.arange(len(g)), index=g['date'].to_numpy()); pre = pos.reindex(ev.start.to_numpy()).to_numpy() - 1
    for cap, k in itertools.product(caps, ks): cols.setdefault(f'Dm_{cap}_{k}', []).append(pd.Series(balance(P, ET, cap, k)[pre], index=ev.index))
for key in cols: e[key] = pd.concat(cols[key]).astype('float32')
e.to_parquet(f'{src}/sf_candidates.parquet', index=False); print(src, e.shape, e.isna().sum().sum())
