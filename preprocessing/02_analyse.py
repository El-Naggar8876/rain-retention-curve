"""Quick test, step 2: rain-capture curve, station-wise cross-validation, and textbook formulas."""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
out = sys.argv[1]
ev = pd.read_csv(f'{out}/events_all.csv', parse_dates=['start', 'end'])
mw = pd.read_csv(f'{out}/monthly_weather.csv'); st = pd.read_csv(f'{out}/stations_all.csv')
e = ev[ev.ok].copy()
keep = e.groupby('station').size(); keep = keep[keep >= 100].index
e = e[e.station.isin(keep)].copy()
g = e.groupby('station')
e['Sfc'] = g['S1'].transform(lambda s: s.quantile(0.95))     # drained upper limit seen at the station
e['Smin'] = g['S0'].transform(lambda s: s.quantile(0.02))
e['range'] = e.Sfc - e.Smin
e['D'] = (e.Sfc - e.S0).clip(lower=0)                        # room in 0-100 cm before the rain
e['C'] = e.D + e.ET                                          # room plus evaporative demand during the window
e['dS'] = e.S1 - e.S0
e['Rraw'] = e.dS + e.ET                                      # FAO-25: storage gain + ET in the interval
e['R'] = e.Rraw.clip(lower=0).clip(upper=e.P)
e['Rs'] = e.dS.clip(lower=0).clip(upper=e.P)                 # storage gain only (no ET term)
e['dep'] = (e.D / e.range).clip(0, 1.2)
e['doy'] = e.start.dt.dayofyear
def curve(P, C, n):
    x = P / np.maximum(C, 1e-6)
    return C * x / (1 + x ** n) ** (1 / n)
def fit_n(P, C, R):
    f = lambda n: np.mean((curve(P, C, n) - R) ** 2)
    return minimize_scalar(f, bounds=(0.3, 15), method='bounded').x
def met(o, p):
    o, p = np.asarray(o), np.asarray(p)
    return dict(rmse=float(np.sqrt(np.mean((p - o) ** 2))), bias=float(np.mean(p - o)),
                r2=float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)))
feat = ['P', 'C', 'D', 'ET', 'ndays', 'Pmax', 'range', 'T', 'doy']
pred = {k: np.full(len(e), np.nan) for k in ['fixed', 'bucket', 'curve', 'cn', 'gbm']}
ns = []
P, C, R = e.P.to_numpy(), e.C.to_numpy(), e.R.to_numpy()
for tr, te in GroupKFold(n_splits=5).split(e, groups=e.station):
    a = np.sum(P[tr] * R[tr]) / np.sum(P[tr] ** 2)
    n = fit_n(P[tr], C[tr], R[tr]); ns.append(n)
    pred['fixed'][te] = a * P[te]
    pred['bucket'][te] = np.minimum(P[te], C[te])
    pred['curve'][te] = curve(P[te], C[te], n)
    pred['cn'][te] = curve(P[te], C[te], 1.0)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=1).fit(e[feat].iloc[tr], R[tr])
    pred['gbm'][te] = np.clip(m.predict(e[feat].iloc[te]), 0, P[te])
for k, v in pred.items(): e['p_' + k] = v
res = dict(n_events=int(len(e)), n_stations=int(e.station.nunique()), n_folds=ns, n_all=float(fit_n(P, C, R)),
           share_Rraw_gt_P=float((e.Rraw > e.P * 1.1).mean()), share_Rraw_lt_0=float((e.Rraw < 0).mean()),
           total_capture=float(e.R.sum() / e.P.sum()), total_capture_storage_only=float(e.Rs.sum() / e.P.sum()))
big = e.P >= 5
res['event_all'] = {k: met(e.R, e['p_' + k]) for k in pred}
res['event_P5'] = {k: met(e.R[big], e['p_' + k][big]) for k in pred}
# per-station n and its spread
pn = e.groupby('station').apply(lambda s: fit_n(s.P.to_numpy(), s.C.to_numpy(), s.R.to_numpy()), include_groups=False)
res['n_station'] = dict(median=float(pn.median()), q10=float(pn.quantile(.1)), q90=float(pn.quantile(.9)))
# capture by depletion class (how dry the root zone was before the rain), rains of 10 mm or more
e['depcls'] = pd.cut(e.dep, [-0.01, 0.25, 0.5, 0.75, 1.3], labels=['0-25', '25-50', '50-75', '75-100'])
b = e[e.P >= 10].groupby('depcls', observed=True).agg(n=('P', 'size'), P=('P', 'sum'), R=('R', 'sum'), Rs=('Rs', 'sum'))
b['capture'] = b.R / b.P; b['capture_storage_only'] = b.Rs / b.P
res['by_depletion_P10'] = b[['n', 'capture', 'capture_storage_only']].round(3).reset_index().to_dict('records')
# monthly: observed effective rainfall against the textbook formulas
ev['ym'] = ev.start.dt.to_period('M').astype(str); e['ym'] = e.start.dt.to_period('M').astype(str)
tot = ev.groupby(['station', 'ym']).agg(n_all=('P', 'size'), n_ok=('ok', 'sum'), Pev=('P', 'sum'))
mo = e.groupby(['station', 'ym']).agg(Pe=('R', 'sum'), Pe_curve=('p_curve', 'sum'), Pe_gbm=('p_gbm', 'sum'), n_used=('P', 'size')).join(tot)
mw['ym'] = mw.ym.astype(str)
mo = mo.join(mw.set_index(['station', 'ym'])[['P', 'ET', 'nP', 'nd']]).reset_index()
mo = mo[(mo.n_all == mo.n_used) & (mo.nP == mo.nd) & (mo.Pev >= 0.8 * mo.P) & (mo.Pev <= 1.2 * mo.P)].copy()
Pm = mo.P.to_numpy(); ETm = mo.ET.to_numpy()
mo['f_fixed80'] = 0.8 * Pm
mo['f_cropwat_scs'] = np.where(Pm <= 250, Pm * (125 - 0.2 * Pm) / 125, 125 + 0.1 * Pm)
mo['f_fao_aglw'] = np.clip(np.where(Pm <= 70, 0.6 * Pm - 10, 0.8 * Pm - 24), 0, None)
Pi, Ei = Pm / 25.4, ETm / 25.4
tr21 = (0.70917 * Pi ** 0.82416 - 0.11556) * 10 ** (0.02426 * Ei) * 25.4
mo['f_tr21'] = np.clip(np.minimum(tr21, np.minimum(Pm, ETm)), 0, None)
cols = ['f_fixed80', 'f_cropwat_scs', 'f_fao_aglw', 'f_tr21', 'Pe_curve', 'Pe_gbm']
res['monthly_n'] = int(len(mo)); res['monthly_stations'] = int(mo.station.nunique())
res['monthly_obs_mean'] = float(mo.Pe.mean()); res['monthly_P_mean'] = float(mo.P.mean())
res['monthly'] = {c: met(mo.Pe, mo[c]) for c in cols}
# aridity of each station (annual P over Makkink reference ET)
ai = mw[mw.nP == mw.nd].groupby('station').agg(P=('P', 'sum'), ET=('ET', 'sum')); ai['AI'] = ai.P / ai.ET
mo = mo.join(ai['AI'], on='station'); e = e.join(ai['AI'], on='station')
mo['clim'] = pd.cut(mo.AI, [0, 0.5, 1.0, 9], labels=['dry (P/ET0 < 0.5)', 'middle (0.5-1.0)', 'wet (P/ET0 > 1.0)'])
res['monthly_by_climate'] = {str(k): dict(n=int(len(s)), stations=int(s.station.nunique()), obs_fraction=float(s.Pe.sum() / s.P.sum()),
        **{c: dict(bias_pct=float(100 * (s[c].sum() - s.Pe.sum()) / s.Pe.sum()), rmse=met(s.Pe, s[c])['rmse']) for c in cols})
        for k, s in mo.groupby('clim', observed=True)}
# wet months only (where the formulas matter most): months with P >= 50 mm
w = mo[mo.P >= 50]
res['monthly_P50'] = dict(n=int(len(w)), obs_fraction=float(w.Pe.sum() / w.P.sum()), **{c: met(w.Pe, w[c]) for c in cols})
e.to_csv(f'{out}/events_used.csv', index=False); mo.to_csv(f'{out}/monthly_used.csv', index=False)
pn.rename('n').to_frame().join(ai).join(st.set_index('station')).to_csv(f'{out}/stations_used.csv')
json.dump(res, open(f'{out}/results.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
