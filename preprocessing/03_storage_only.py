"""Quick test, step 3: same test with the measured storage gain only (no evapotranspiration term)."""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar, minimize
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
out = sys.argv[1]
e = pd.read_csv(f'{out}/events_used.csv', parse_dates=['start'])
def curve(P, C, n):
    C = np.maximum(C, 1e-6); x = P / C
    return C * x / (1 + x ** n) ** (1 / n)
def met(o, p):
    o, p = np.asarray(o), np.asarray(p)
    return dict(rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 2), bias=round(float(np.mean(p - o)), 2),
                r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 3))
P, D, ET, R = e.P.to_numpy(), e.D.to_numpy(), e.ET.to_numpy(), e.Rs.to_numpy()
feat = ['P', 'D', 'ET', 'ndays', 'Pmax', 'range', 'T', 'doy']
pr = {k: np.full(len(e), np.nan) for k in ['fixed', 'bucket', 'curve1', 'curve2', 'gbm']}
par = []
for tr, te in GroupKFold(n_splits=5).split(e, groups=e.station):
    a = np.sum(P[tr] * R[tr]) / np.sum(P[tr] ** 2)
    n1 = minimize_scalar(lambda n: np.mean((curve(P[tr], D[tr], n) - R[tr]) ** 2), bounds=(0.3, 15), method='bounded').x
    f2 = lambda q: np.mean((curve(np.maximum(P[tr] - q[1] * ET[tr], 0), D[tr], q[0]) - R[tr]) ** 2)
    q = minimize(f2, [1.5, 0.3], method='Nelder-Mead').x
    par.append([float(n1), float(q[0]), float(q[1])])
    pr['fixed'][te] = a * P[te]; pr['bucket'][te] = np.minimum(P[te], D[te])
    pr['curve1'][te] = curve(P[te], D[te], n1)
    pr['curve2'][te] = curve(np.maximum(P[te] - q[1] * ET[te], 0), D[te], q[0])
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=1).fit(e[feat].iloc[tr], R[tr])
    pr['gbm'][te] = np.clip(m.predict(e[feat].iloc[te]), 0, P[te])
res = dict(params_per_fold_n1_n2_k=par, event_all={k: met(R, v) for k, v in pr.items()},
           event_P10={k: met(R[P >= 10], v[P >= 10]) for k, v in pr.items()},
           share_dS_gt_P=round(float((e.dS > 1.1 * e.P).mean()), 3), share_dS_gt_P_P10=round(float((e.dS[P >= 10] > 1.1 * P[P >= 10]).mean()), 3),
           share_dS_neg=round(float((e.dS < 0).mean()), 3))
for k, v in pr.items(): e['s_' + k] = v
# binned curve for the figure: storage gain / room against rain / room
ok = (e.D >= 10) & (e.P >= 2)
x = (e.P / e.D)[ok]; y = (e.Rs / e.D)[ok]
bins = np.r_[0, np.logspace(-1.3, 1.0, 17)]
b = pd.DataFrame(dict(x=x, y=y, b=pd.cut(x, bins))).groupby('b', observed=True).agg(x=('x', 'median'), y50=('y', 'median'), y25=('y', lambda s: s.quantile(.25)), y75=('y', lambda s: s.quantile(.75)), n=('y', 'size'))
b[b.n >= 30].to_csv(f'{out}/binned_storage_curve.csv', index=False)
x = (e.P / e.C)[e.C >= 10]; y = (e.R / e.C)[e.C >= 10]
b = pd.DataFrame(dict(x=x, y=y, b=pd.cut(x, bins))).groupby('b', observed=True).agg(x=('x', 'median'), y50=('y', 'median'), y25=('y', lambda s: s.quantile(.25)), y75=('y', lambda s: s.quantile(.75)), n=('y', 'size'))
b[b.n >= 30].to_csv(f'{out}/binned_fao25_curve.csv', index=False)
# regional hold-out: fit west of 100 W, test east, and the reverse (FAO-25 target and storage-only target)
st = pd.read_csv(f'{out}/stations_used.csv').set_index('station'); e = e.join(st[['lon', 'lat']], on='station')
west = (e.lon < -100).to_numpy(); reg = {}
for name, tr, te in [('fit_west_test_east', west, ~west), ('fit_east_test_west', ~west, west)]:
    n = minimize_scalar(lambda n: np.mean((curve(e.P[tr], e.C[tr], n) - e.R[tr]) ** 2), bounds=(0.3, 15), method='bounded').x
    n1 = minimize_scalar(lambda n: np.mean((curve(P[tr], D[tr], n) - R[tr]) ** 2), bounds=(0.3, 15), method='bounded').x
    reg[name] = dict(stations_fit=int(e.station[tr].nunique()), stations_test=int(e.station[te].nunique()), n_fao25=round(float(n), 2),
                     fao25=met(e.R[te], curve(e.P[te], e.C[te], n)), n_storage=round(float(n1), 2), storage=met(R[te], curve(P[te], D[te], n1)))
res['regional_holdout'] = reg
e.to_csv(f'{out}/events_used.csv', index=False)
json.dump(res, open(f'{out}/results_storage_only.json', 'w'), indent=1); print(json.dumps(res, indent=1))
