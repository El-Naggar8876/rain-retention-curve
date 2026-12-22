"""Quick test, step 5: is the sensor needed? Room before each rain from a plain daily water balance (rain and
reference ET only, same settings at every station) instead of the measured soil moisture.
Target: measured storage gain in 0-100 cm. Settings fitted on four fifths of the stations, tested on the fifth."""
import sys, json, itertools, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
src, out = sys.argv[1], sys.argv[2]
d = pd.read_parquet(src).sort_values(['station_name', 'date'])
e = pd.read_csv(f'{out}/events_used.csv', parse_dates=['start'])
T = d['T_HR_AVG']; Rs = (d['SOLARAD'] if 'SOLARAD' in d else pd.Series(np.nan, index=d.index)).clip(lower=0) * 0.0864
delta = 4098 * 0.6108 * np.exp(17.27 * T / (T + 237.3)) / (T + 237.3) ** 2
d['ET'] = (0.65 * delta / (delta + 0.066) * Rs / 2.45).clip(lower=0)
if 'ETref' in d: d['ET'] = d['ETref']          # all-network table of step 9 brings its own reference ET
caps, ks = [75, 125, 175, 250, 350], [0.5, 0.75, 1.0]
def balance(P, ET, cap, k):
    """Deficit below the upper limit (mm) at the end of each day; rain beyond the room is lost."""
    D = np.empty(len(P)); x = cap / 2
    for i in range(len(P)):
        x = x + k * ET[i] * (1 - x / cap) - P[i]
        x = 0.0 if x < 0 else (cap if x > cap else x)
        D[i] = x
    return D
cols = {}
for name, g in d.groupby('station_name', sort=False):
    ev = e[e.station == name]
    if ev.empty: continue
    P = g['P_CALC'].fillna(0).to_numpy(float); ET = g['ET'].fillna(g['ET'].mean()).to_numpy(float)
    pos = pd.Series(np.arange(len(g)), index=g['date'].to_numpy())
    pre = pos.reindex(ev.start.to_numpy()).to_numpy() - 1          # day before the rain
    for cap, k in itertools.product(caps, ks):
        cols.setdefault((cap, k), []).append(pd.Series(balance(P, ET, cap, k)[pre], index=ev.index))
for key in cols: e[f'Dm_{key[0]}_{key[1]}'] = pd.concat(cols[key])
def curve(P, C, n):
    C = np.maximum(C, 1e-6); x = np.maximum(P, 0) / C
    return C * x / (1 + x ** n) ** (1 / n)
def met(o, p):
    return dict(rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 2), bias=round(float(np.mean(p - o)), 2),
                r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 3))
P, ETw, R, Dobs = e.P.to_numpy(), e.ET.to_numpy(), e.Rs.to_numpy(), e.D.to_numpy()
def fit(Pt, Et, Dt, Rt):
    f = lambda q: np.mean((curve(Pt - q[1] * Et, Dt, max(q[0], 0.2)) - Rt) ** 2)
    r = minimize(f, [1.5, 0.5], method='Nelder-Mead'); return r.x, r.fun
pred = {k: np.full(len(e), np.nan) for k in ['measured_room', 'balance_room', 'no_room']}
chosen = []
for tr, te in GroupKFold(n_splits=5).split(e, groups=e.station):
    q, _ = fit(P[tr], ETw[tr], Dobs[tr], R[tr]); pred['measured_room'][te] = curve(P[te] - q[1] * ETw[te], Dobs[te], q[0])
    best = None
    for cap, k in itertools.product(caps, ks):
        Dm = e[f'Dm_{cap}_{k}'].to_numpy(); q, v = fit(P[tr], ETw[tr], Dm[tr], R[tr])
        if best is None or v < best[0]: best = (v, cap, k, q)
    _, cap, k, q = best; chosen.append(dict(cap=cap, k=k, n=round(float(q[0]), 2), loss=round(float(q[1]), 2)))
    Dm = e[f'Dm_{cap}_{k}'].to_numpy(); pred['balance_room'][te] = curve(P[te] - q[1] * ETw[te], Dm[te], q[0])
    a = np.sum(P[tr] * R[tr]) / np.sum(P[tr] ** 2); pred['no_room'][te] = a * P[te]
    e.loc[e.index[te], 'Dm_best'] = Dm[te]
big = P >= 10
res = dict(settings_per_fold=chosen, event_all={k: met(R, v) for k, v in pred.items()}, event_P10={k: met(R[big], v[big]) for k, v in pred.items()},
           room_corr=round(float(np.corrcoef(e.Dm_best, Dobs)[0, 1]), 3),
           room_corr_within_station=round(float(e.groupby('station').apply(lambda s: np.corrcoef(s.Dm_best, s.D)[0, 1], include_groups=False).median()), 3))
for k, v in pred.items(): e['sf_' + k] = v
e['dep_model'] = pd.cut(e.Dm_best / e.Dm_best.groupby(e.station).transform('max'), [-0.01, 0.25, 0.5, 0.75, 1.01], labels=['0-25', '25-50', '50-75', '75-100'])
b = e[big].groupby('dep_model', observed=True).agg(n=('P', 'size'), P=('P', 'sum'), Rs=('Rs', 'sum')); b['capture'] = (b.Rs / b.P).round(3)
res['capture_by_modelled_depletion_P10'] = b[['n', 'capture']].reset_index().to_dict('records')
e[['station', 'start', 'P', 'ET', 'D', 'Dm_best', 'Rs', 'sf_measured_room', 'sf_balance_room', 'sf_no_room']].to_csv(f'{out}/events_sensor_free.csv', index=False)
json.dump(res, open(f'{out}/results_sensor_free.json', 'w'), indent=1); print(json.dumps(res, indent=1))
