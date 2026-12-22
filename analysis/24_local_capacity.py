"""Step 24 (plan step C): does a local capacity help the sensor-free version?
Three ways to set the capacity W of the daily water balance (Eq. 7), ke = 1.25 as in the paper:
 global   one W for all stations (grid, chosen on training stations)
 texture  W = a * AWC(texture, Saxton and Rawls 2006) * 1000 mm, texture from the ISMN static file (HWSD); a chosen on training stations
 range    W = a * measured storage range of the station (needs sensors once; shows what a locally known capacity would give)
The curve (n, k) is fitted on training stations for each choice; scores are for left-out stations (same 5 folds).
Usage: python 24_local_capacity.py <out_all dir> <res dir> <station_diagnosis.csv> <ismn_static.csv> <out dir>"""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
src, res, diag, stat, out = sys.argv[1:6]
d = pd.read_parquet(f'{src}/daily_all.parquet', columns=['station_name', 'date', 'P_CALC', 'ETref']).sort_values(['station_name', 'date'])
e = pd.read_csv(f'{res}/events_final.csv.gz', parse_dates=['start']); t = pd.read_csv(diag).set_index('station')
s = pd.read_csv(stat); s['key'] = s.network + ':' + s.station; s = s.drop_duplicates('key').set_index('key')
def awc(row):
    v = []
    for z in ['0.00', '0.30']:
        S, C, oc = row.get(f'sand fraction_{z}'), row.get(f'clay fraction_{z}'), row.get(f'organic carbon_{z}')
        if pd.isna(S) or pd.isna(C) or pd.isna(oc): continue
        S, C = (S / 100 if S >= 1 else S), (C / 100 if C >= 1 else C); om = 1.72 * oc
        a = -0.024 * S + 0.487 * C + 0.006 * om + 0.005 * S * om - 0.013 * C * om + 0.068 * S * C + 0.031; wp = a + 0.14 * a - 0.02
        b = -0.251 * S + 0.195 * C + 0.011 * om + 0.006 * S * om - 0.027 * C * om + 0.452 * S * C + 0.299; fc = b + 1.283 * b * b - 0.374 * b - 0.015; v.append(fc - wp)
    return np.mean(v) * 1000 if v else np.nan
t['awc'] = [awc(s.loc[k]) if k in s.index else np.nan for k in t.index]
def balance(P, ET, cap, k=1.25):
    D = np.empty(len(P)); x = cap / 2
    for i in range(len(P)):
        x = x + k * ET[i] * (1 - x / cap) - P[i]; x = 0.0 if x < 0 else (cap if x > cap else x); D[i] = x
    return D
grids = dict(glob=[75, 125, 175, 250, 350], texture=[0.5, 0.75, 1.0, 1.5, 2.0], range=[0.5, 0.75, 1.0, 1.25, 1.5]); cols = {}
for name, g in d.groupby('station_name', sort=False):
    ev = e[e.station == name]
    if ev.empty: continue
    P = g['P_CALC'].fillna(0).to_numpy(float); ET = g['ETref'].fillna(g['ETref'].mean()).to_numpy(float); pre = pd.Series(np.arange(len(g)), index=g['date'].to_numpy()).reindex(ev.start.to_numpy()).to_numpy() - 1
    for kind, gr in grids.items():
        for a in gr:
            cap = a if kind == 'glob' else a * (t.awc[name] if kind == 'texture' else t.range[name])
            cols.setdefault((kind, a), []).append(pd.Series(balance(P, ET, max(cap, 10.0))[pre] if np.isfinite(cap) else np.nan, index=ev.index))
for key in cols: e[f'{key[0]}_{key[1]}'] = pd.concat(cols[key])
P, ET, R, fold = (e[c].to_numpy(float) for c in ['P', 'ET', 'Rs', 'fold'])
def curve(Pe, C, n): C = np.maximum(C, 1e-6); x = np.maximum(Pe, 0) / C; return C * x / (1 + x ** n) ** (1 / n)
def fit(i, Dx): return minimize(lambda q: np.mean((curve(P[i] - abs(q[1]) * ET[i], Dx[i], max(q[0], 0.2)) - R[i]) ** 2), [1.5, 0.5], method='Nelder-Mead').x
def r2(o, p): return round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 4)
def cv(kind, mask):
    p = np.full(len(e), np.nan); ch = []
    for k in range(5):
        tr, te = mask & (fold != k), mask & (fold == k); best = None
        for a in grids[kind]:
            Dx = e[f'{kind}_{a}'].to_numpy(float); q = fit(tr, Dx); m = np.mean((curve(P[tr] - abs(q[1]) * ET[tr], Dx[tr], max(q[0], 0.2)) - R[tr]) ** 2)
            if best is None or m < best[0]: best = (m, a, q, Dx)
        _, a, q, Dx = best; p[te] = curve(P[te] - abs(q[1]) * ET[te], Dx[te], max(q[0], 0.2)); ch.append(a)
    return p, ch
allm = np.ones(len(e), bool); soil = e.station.map(t.awc).notna().to_numpy(); small = e.station.map(t.range).to_numpy() < 75; arm = (e.net == 'ARM').to_numpy(); Rz = {}
for label, mask, kinds in [('all stations', allm, ['glob', 'range']), ('stations with soil texture', soil, ['glob', 'texture', 'range'])]:
    for kind in kinds:
        p, ch = cv(kind, mask); Rz[f'{label} | {kind}'] = dict(events=int(mask.sum()), stations=int(e.station[mask].nunique()), chosen=ch, r2=r2(R[mask], p[mask]), rmse=round(float(np.sqrt(np.mean((p[mask] - R[mask]) ** 2))), 3),
            r2_range_lt75=r2(R[mask & small], p[mask & small]), r2_ARM=r2(R[mask & arm], p[mask & arm]) if (mask & arm).any() else None); print(label, kind, Rz[f'{label} | {kind}'], flush=True)
from scipy.stats import spearmanr
Rz['spearman range ~ awc'] = [round(float(v), 3) for v in spearmanr(t.range, t.awc, nan_policy='omit')]; Rz['awc_mm_per_m median'] = round(float(t.awc.median()), 1); print(Rz['spearman range ~ awc'])
json.dump(Rz, open(f'{out}/results_local_capacity.json', 'w'), indent=1)
