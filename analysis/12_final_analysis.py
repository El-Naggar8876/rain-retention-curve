"""Step 12: final analysis for the paper (plan: 12_ANALYSIS_PLAN_frozen_2026-12-21.md).
Usage: python 12_final_analysis.py <out dir of steps 9/2/3/6> <ismn_static.csv> <result dir>"""
import sys, json, os, numpy as np, pandas as pd
from scipy.optimize import minimize_scalar, minimize
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
src, static, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); rng = np.random.default_rng(20261221)
e = pd.read_csv(f'{src}/events_used.csv', parse_dates=['start']); cand = pd.read_parquet(f'{src}/sf_candidates.parquet')
assert (cand.station.values == e.station.values).all() and (cand.start.values == e.start.values).all()
CANDS = [c for c in cand if c.startswith('Dm_')]
for c in CANDS: e[c] = cand[c].to_numpy(float)
e['net'] = e.station.str.split(':').str[0]
PMAX_DAY = 300.0   # gauge plausibility limit (mm in one day); added 21 Dec 2026 after spikes of up to 47 000 mm were found in three networks
dd = pd.read_parquet(f'{src}/daily_all.parquet', columns=['station_name', 'date', 'P_CALC']); gy = dd.groupby(['station_name', dd.date.dt.year]).P_CALC.agg(lambda s: (s > 100).sum()); del dd
badyear = set(gy[gy > 10].index)   # station-years with more than 10 days above 100 mm: faulty gauge
bad = (e.Pmax > PMAX_DAY) | pd.Series(list(zip(e.station, e.start.dt.year))).isin(badyear).to_numpy()
n_spike = int(bad.sum()); e = e[~bad].reset_index(drop=True)
d = pd.read_parquet(f'{src}/daily_all.parquet', columns=['station_name', 'date', 'S100', 'P_CALC'])
d['key'] = d.station_name + '|' + d.date.dt.strftime('%Y-%m-%d'); look = d.set_index('key').S100
e['S0b'] = look.reindex(e.station + '|' + (e.start - pd.Timedelta(days=2)).dt.strftime('%Y-%m-%d')).to_numpy(); del d, look
e['Db'] = (e.Sfc - e.S0b).clip(lower=0)
def curve(P, C, n=1.0):
    C = np.maximum(C, 1e-6); x = np.maximum(P, 0) / C; return C * x / (1 + x ** n) ** (1 / n)
def met(o, p):
    o, p = np.asarray(o, float), np.asarray(p, float)
    return dict(n=int(len(o)), r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 6), rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 6), bias=round(float(np.mean(p - o)), 6))
P, D, ET, R = (e[c].to_numpy(float) for c in ['P', 'D', 'ET', 'Rs'])
fitn = lambda P_, D_, R_: minimize_scalar(lambda n: np.mean((curve(P_, D_, n) - R_) ** 2), bounds=(0.3, 15), method='bounded').x
fit2 = lambda P_, E_, D_, R_: minimize(lambda q: np.mean((curve(P_ - q[1] * E_, D_, max(q[0], 0.2)) - R_) ** 2), [1.5, 0.5], method='Nelder-Mead').x
featS = ['P', 'D', 'ET', 'ndays', 'Pmax', 'range', 'T', 'doy']; featF = ['P', 'Dm', 'ET', 'ndays', 'Pmax', 'T', 'doy']
names = ['fixed', 'bucket', 'rule', 'curve_n', 'curve_nk', 'sf_rule', 'sf_curve_nk', 'gbm', 'sf_gbm']
pr = {k: np.full(len(e), np.nan) for k in names}; e['fold'] = -1; pars = []; splits = list(GroupKFold(n_splits=5).split(e, groups=e.station))
# water-balance deficit: capacity W and factor ke chosen on the training stations of each fold (with n and k of the curve)
Dm = np.full(len(e), np.nan); sf_choice = []
for f, (tr, te) in enumerate(splits):
    best = None
    for c in CANDS:
        x = e[c].to_numpy(float); q_ = minimize(lambda q: np.mean((curve(P[tr] - q[1] * ET[tr], x[tr], max(q[0], 0.2)) - R[tr]) ** 2), [1.5, 0.5], method='Nelder-Mead')
        if best is None or q_.fun < best[0]: best = (q_.fun, c)
    Dm[te] = e[best[1]].to_numpy(float)[te]; sf_choice.append(best[1])
e['Dm'] = Dm; e = e.drop(columns=CANDS)
for f, (tr, te) in enumerate(splits):
    e.iloc[te, e.columns.get_loc('fold')] = f
    a = np.sum(P[tr] * R[tr]) / np.sum(P[tr] ** 2); n1 = fitn(P[tr], D[tr], R[tr]); q = fit2(P[tr], ET[tr], D[tr], R[tr]); qm = fit2(P[tr], ET[tr], Dm[tr], R[tr])
    pars.append(dict(share=round(float(a), 3), n=round(float(n1), 2), n2=round(float(q[0]), 2), k=round(float(q[1]), 2), sf_n=round(float(qm[0]), 2), sf_k=round(float(qm[1]), 2)))
    pr['fixed'][te] = a * P[te]; pr['bucket'][te] = np.minimum(P[te], D[te]); pr['rule'][te] = curve(P[te], D[te]); pr['curve_n'][te] = curve(P[te], D[te], n1)
    pr['curve_nk'][te] = curve(P[te] - q[1] * ET[te], D[te], q[0]); pr['sf_rule'][te] = curve(P[te], Dm[te]); pr['sf_curve_nk'][te] = curve(P[te] - qm[1] * ET[te], Dm[te], qm[0])
    for nm, ft in [('gbm', featS), ('sf_gbm', featF)]:
        pr[nm][te] = np.clip(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=1).fit(e[ft].iloc[tr], R[tr]).predict(e[ft].iloc[te]), 0, P[te])
for k in names: e['f_' + k] = pr[k]
big = P >= 10
res = dict(n_dropped_gauge_spike=n_spike, faulty_station_years=sorted(f'{a} {b}' for a, b in badyear), n_events=int(len(e)), n_stations=int(e.station.nunique()), n_networks=int(e.net.nunique()), years=[int(e.start.dt.year.min()), int(e.start.dt.year.max())],
           P_mean=round(float(P.mean()), 2), Rs_mean=round(float(R.mean()), 2), share_kept_total=round(float(R.sum() / P.sum()), 3), params_per_fold=pars, sf_W_ke_per_fold=sf_choice,
           event_all={k: met(R, pr[k]) for k in names}, event_P10={k: met(R[big], pr[k][big]) for k in names})
# station bootstrap
st_codes, st_idx = np.unique(e.station, return_inverse=True); ns = len(st_codes)
agg = lambda v: np.bincount(st_idx, weights=v, minlength=ns)
cnt, so, soo = agg(np.ones(len(e))), agg(R), agg(R * R); sse = {k: agg((pr[k] - R) ** 2) for k in names}
B = rng.integers(0, ns, (2000, ns)); N, SO, SOO = cnt[B].sum(1), so[B].sum(1), soo[B].sum(1); SST = SOO - SO ** 2 / N
r2b = {k: 1 - sse[k][B].sum(1) / SST for k in names}; rmb = {k: np.sqrt(sse[k][B].sum(1) / N) for k in names}
ci = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
res['bootstrap_ci95'] = {k: dict(r2=ci(r2b[k]), rmse=ci(rmb[k])) for k in names}
res['bootstrap_diff_r2'] = {f'{a}-{b}': dict(ci=ci(r2b[a] - r2b[b]), share_positive=round(float((r2b[a] > r2b[b]).mean()), 3)) for a, b in [('rule', 'fixed'), ('rule', 'bucket'), ('curve_nk', 'rule'), ('gbm', 'curve_nk'), ('gbm', 'rule'), ('sf_rule', 'fixed'), ('sf_gbm', 'sf_curve_nk'), ('rule', 'sf_rule')]}
# shared-sensor checks
okb = np.isfinite(e.Db.to_numpy()); Dsh = e.groupby('station').D.transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
res['shared_sensor'] = dict(rule_same_day=met(R[okb], curve(P[okb], D[okb])), rule_room_one_day_earlier=met(R[okb], curve(P[okb], e.Db.to_numpy()[okb])),
                            rule_room_shuffled_within_station=met(R, curve(P, Dsh)), rule_water_balance_room=met(R, curve(P, Dm)),
                            corr_D_Db=round(float(np.corrcoef(D[okb], e.Db[okb])[0, 1]), 3))
# upper limit from first half of the record, scored on the second half
h = e.sort_values(['station', 'start']).copy(); h['half'] = h.groupby('station').cumcount() / h.groupby('station').P.transform('size') >= 0.5
sfc1 = h[~h.half].groupby('station').S1.quantile(0.95); h2 = h[h.half].copy(); h2['D1'] = (h2.station.map(sfc1) - h2.S0).clip(lower=0)
res['upper_limit_first_half'] = dict(second_half_own_limit=met(h2.Rs, curve(h2.P, h2.D)), second_half_first_half_limit=met(h2.Rs, curve(h2.P, h2.D1)))
# per-station shape
rows = []
for s, g in e.groupby('station'):
    p_, d_, r_ = g.P.to_numpy(), g.D.to_numpy(), g.Rs.to_numpy(); n = fitn(p_, d_, r_); sst = np.sum((r_ - r_.mean()) ** 2)
    rows.append(dict(station=s, net=g.net.iloc[0], lat=g.lat.iloc[0], lon=g.lon.iloc[0], events=len(g), n=n, r2_rule=1 - np.sum((curve(p_, d_) - r_) ** 2) / sst, r2_best_n=1 - np.sum((curve(p_, d_, n) - r_) ** 2) / sst,
                     r2_sf=1 - np.sum((curve(p_, g.Dm.to_numpy()) - r_) ** 2) / sst, r2_fixed=1 - np.sum((g.f_fixed - r_) ** 2) / sst, rmse_rule=np.sqrt(np.mean((curve(p_, d_) - r_) ** 2)), bias_rule=np.mean(curve(p_, d_) - r_),
                     range=g['range'].iloc[0], AI=g.AI.iloc[0], kept=r_.sum() / p_.sum(), P_event=p_.mean()))
ps = pd.DataFrame(rows); ps.to_csv(f'{out}/per_station.csv', index=False)
q = lambda s: [round(float(x), 3) for x in s.quantile([.1, .25, .5, .75, .9])]
res['per_station'] = dict(n_q10_25_50_75_90=q(ps.n), r2_rule_q=q(ps.r2_rule), r2_best_n_q=q(ps.r2_best_n), loss_r2_when_n_is_1_q=q(ps.r2_best_n - ps.r2_rule), r2_sf_q=q(ps.r2_sf), r2_fixed_q=q(ps.r2_fixed),
                          share_rule_beats_fixed=round(float((ps.r2_rule > ps.r2_fixed).mean()), 3), share_sf_beats_fixed=round(float((ps.r2_sf > ps.r2_fixed).mean()), 3),
                          share_r2_rule_above_0_5=round(float((ps.r2_rule > 0.5).mean()), 3), share_r2_rule_below_0=round(float((ps.r2_rule < 0).mean()), 3),
                          spearman_n_vs=dict(range=round(float(ps[['n', 'range']].corr('spearman').iloc[0, 1]), 2), AI=round(float(ps[['n', 'AI']].corr('spearman').iloc[0, 1]), 2), P_event=round(float(ps[['n', 'P_event']].corr('spearman').iloc[0, 1]), 2)))
# networks: rule has nothing to fit; leave-one-network-out for the fitted models; fit on USCRN only
bn = {}
for k, g in e.groupby('net'):
    i = (e.net == k).to_numpy(); tr = ~i; a = np.sum(P[tr] * R[tr]) / np.sum(P[tr] ** 2); qq = fit2(P[tr], ET[tr], D[tr], R[tr])
    bn[k] = dict(stations=int(g.station.nunique()), events=int(len(g)), rule=met(R[i], curve(P[i], D[i])), sf_rule=met(R[i], curve(P[i], Dm[i])), lono_fixed=met(R[i], a * P[i]), lono_curve_nk=met(R[i], curve(P[i] - qq[1] * ET[i], D[i], qq[0])),
                 kept_P10=round(float(R[i & big].sum() / P[i & big].sum()), 3) if (i & big).any() else None, median_room=round(float(np.median(D[i])), 1), median_range=round(float(g['range'].median()), 1))
res['by_network'] = bn
u = (e.net == 'USCRN').to_numpy(); a = np.sum(P[u] * R[u]) / np.sum(P[u] ** 2)
res['fit_USCRN_test_others'] = dict(stations=int(e.station[~u].nunique()), networks=int(e.net[~u].nunique()), rule=met(R[~u], curve(P[~u], D[~u])), sf_rule=met(R[~u], curve(P[~u], Dm[~u])), fixed=met(R[~u], a * P[~u]), bucket=met(R[~u], np.minimum(P[~u], D[~u])))
res['continent'] = {k: dict(stations=int(e.station[i].nunique()), rule=met(R[i], curve(P[i], D[i])), sf_rule=met(R[i], curve(P[i], Dm[i]))) for k, i in [('North America', (e.lon < -30).to_numpy()), ('Europe', (e.lon >= -30).to_numpy())]}
# land cover
stt = pd.read_csv(static); stt['station'] = stt.network + ':' + stt.station.astype(str).str.replace('/', '_'); e['lc'] = e.station.map(stt.drop_duplicates('station').set_index('station')['lc_2008-2012'])
e['cover'] = np.where(e.net == 'USCRN', 'grass (USCRN)', np.where(e.lc.isin([10, 11, 12, 20, 30, 40]), 'cropland', np.where(e.lc.isin([130, 110, 120, 150, 180]), 'grass / shrub', np.where(e.lc.notna(), 'forest / other', 'unknown'))))
e['depcls'] = pd.cut(e.dep, [-0.01, 0.25, 0.5, 0.75, 1.3], labels=['0-25', '25-50', '50-75', '75-100'])
def kept(g):
    b = g[g.P >= 10].groupby('depcls', observed=True).agg(n=('P', 'size'), P=('P', 'sum'), Rs=('Rs', 'sum'), R=('R', 'sum'), rule=('f_rule', 'sum'))
    return {str(k): dict(n=int(v.n), kept=round(float(v.Rs / v.P), 3), kept_fao25=round(float(v.R / v.P), 3), rule=round(float(v['rule'] / v.P), 3)) for k, v in b.iterrows()}
res['kept_by_depletion_P10'] = kept(e)
res['by_cover'] = {k: dict(stations=int(g.station.nunique()), events=int(len(g)), rule=met(g.Rs, g.f_rule), sf_rule=met(g.Rs, g.f_sf_rule), fixed=met(g.Rs, g.f_fixed), kept=kept(g)) for k, g in e.groupby('cover')}
# event size classes
res['by_rain_class'] = {str(k): dict(n=int(len(g)), kept=round(float(g.Rs.sum() / g.P.sum()), 3), rule=round(float(g.f_rule.sum() / g.P.sum()), 3), sf=round(float(g.f_sf_rule.sum() / g.P.sum()), 3), fixed=round(float(g.f_fixed.sum() / g.P.sum()), 3)) for k, g in e.groupby(pd.cut(e.P, [0, 5, 10, 20, 40, 80, 1000]), observed=True)}
# secondary target (FAO-25 form)
Rf, C = e.R.to_numpy(float), e.C.to_numpy(float)
res['fao25_target'] = dict(rule=met(Rf, curve(P, C)), bucket=met(Rf, np.minimum(P, C)), fixed=met(Rf, np.sum(P * Rf) / np.sum(P ** 2) * P), share_target_equals_P=round(float((Rf >= 0.999 * P).mean()), 3))
# monthly totals against the irrigation formulas
ev = pd.read_csv(f'{src}/events_all.csv', parse_dates=['start']); mw = pd.read_csv(f'{src}/monthly_weather.csv'); mw['ym'] = mw.ym.astype(str)
ev = ev[(ev.Pmax <= PMAX_DAY) & ~pd.Series(list(zip(ev.station, ev.start.dt.year)), index=ev.index).isin(badyear)].copy(); ev['ym'] = ev.start.dt.to_period('M').astype(str); e['ym'] = e.start.dt.to_period('M').astype(str); e['f_rule_fao'] = curve(P, C)
tot = ev.groupby(['station', 'ym']).agg(n_all=('P', 'size'), Pev=('P', 'sum'))
mo = e.groupby(['station', 'ym']).agg(Pe_s=('Rs', 'sum'), Pe_f=('R', 'sum'), rule_s=('f_rule', 'sum'), sf_s=('f_sf_rule', 'sum'), rule_f=('f_rule_fao', 'sum'), n_used=('P', 'size')).join(tot).join(mw.set_index(['station', 'ym'])[['P', 'ET', 'nP', 'nd']]).reset_index()
mo = mo[(mo.n_all == mo.n_used) & (mo.nP == mo.nd) & (mo.Pev >= 0.8 * mo.P) & (mo.Pev <= 1.2 * mo.P)].copy(); Pm, Em = mo.P.to_numpy(), mo.ET.to_numpy()
mo['fixed80'] = 0.8 * Pm; mo['cropwat'] = np.where(Pm <= 250, Pm * (125 - 0.2 * Pm) / 125, 125 + 0.1 * Pm); mo['fao_aglw'] = np.clip(np.where(Pm <= 70, 0.6 * Pm - 10, 0.8 * Pm - 24), 0, None)
mo['tr21'] = np.clip(np.minimum((0.70917 * (Pm / 25.4) ** 0.82416 - 0.11556) * 10 ** (0.02426 * Em / 25.4) * 25.4, np.minimum(Pm, Em)), 0, None)
mo.to_csv(f'{out}/monthly.csv', index=False); w = mo.P >= 50
res['monthly'] = dict(n=int(len(mo)), stations=int(mo.station.nunique()), P_mean=round(float(Pm.mean()), 1), obs_storage_mean=round(float(mo.Pe_s.mean()), 1), obs_fao25_mean=round(float(mo.Pe_f.mean()), 1),
                      vs_fao25={c: met(mo.Pe_f, mo[c]) for c in ['fixed80', 'cropwat', 'fao_aglw', 'tr21', 'rule_f']}, vs_fao25_P50={c: met(mo.Pe_f[w], mo[c][w]) for c in ['fixed80', 'cropwat', 'fao_aglw', 'tr21', 'rule_f']},
                      vs_storage={c: met(mo.Pe_s, mo[c]) for c in ['fixed80', 'cropwat', 'fao_aglw', 'tr21', 'rule_s', 'sf_s']})
e.to_csv(f'{out}/events_final.csv.gz', index=False); json.dump(res, open(f'{out}/results_final.json', 'w'), indent=1)
for k in ['sf_W_ke_per_fold', 'n_dropped_gauge_spike', 'n_events', 'n_stations', 'n_networks', 'years', 'share_kept_total', 'params_per_fold', 'event_all', 'event_P10', 'bootstrap_ci95', 'bootstrap_diff_r2', 'shared_sensor', 'upper_limit_first_half', 'per_station', 'fit_USCRN_test_others', 'continent', 'kept_by_depletion_P10', 'by_rain_class', 'fao25_target', 'monthly']: print(k, json.dumps(res[k]))
for k, v in sorted(bn.items(), key=lambda kv: -kv[1]['events']): print(f"{k:18s} st {v['stations']:3d} n {v['events']:6d} rule {v['rule']['r2']:6.2f} sf {v['sf_rule']['r2']:6.2f} fixed {v['lono_fixed']['r2']:6.2f} nk {v['lono_curve_nk']['r2']:6.2f} kept {v['kept_P10']} room {v['median_room']} range {v['median_range']}")
for k, v in res['by_cover'].items(): print(k, v['stations'], v['events'], v['rule']['r2'], v['sf_rule']['r2'], v['fixed']['r2'], {a: b['kept'] for a, b in v['kept'].items()})
