"""Step 15: monthly totals. Observed rain kept (two definitions) against the irrigation formulas and the curve.
Curve predictions are the cross-validated ones of step 13 (n and loss k*ET). FAO-25 form of the curve: predicted storage gain plus
reference ET in the window, limited to P (nothing is fitted to the FAO-25 target).
Usage: python 15_monthly_formulas.py <src dir> <res dir>"""
import sys, json, numpy as np, pandas as pd
src, out = sys.argv[1:3]
e = pd.read_csv(f'{out}/events_final.csv.gz', parse_dates=['start']); r = json.load(open(f'{out}/results_final.json')); bad = set(tuple(s.rsplit(' ', 1)) for s in r['faulty_station_years'])
e['c_s'] = e['L_me_n and loss k*ET (2)']; e['c_sf'] = e['L_wa_n and loss k*ET (2)']; e['fx_f'] = np.minimum(e.P, e.f_fixed + e.ET); e['c_f'] = np.minimum(e.P, e.c_s + e.ET); e['c_sf_f'] = np.minimum(e.P, e.c_sf + e.ET)
def met(o, p): return dict(n=int(len(o)), r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 6), rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 6), bias=round(float(np.mean(p - o)), 6))
res = dict(event_fao25={k: met(e.R, e[c]) for k, c in [('curve', 'c_f'), ('curve_sensor_free', 'c_sf_f')]}); res['event_fao25']['bucket'] = met(e.R, np.minimum(e.P, e.C))
ev = pd.read_csv(f'{src}/events_all.csv', parse_dates=['start']); ev = ev[(ev.Pmax <= 300) & ~pd.Series([(s, str(y)) in bad for s, y in zip(ev.station, ev.start.dt.year)], index=ev.index)].copy()
mw = pd.read_csv(f'{src}/monthly_weather.csv'); mw['ym'] = mw.ym.astype(str); ev['ym'] = ev.start.dt.to_period('M').astype(str); e['ym'] = e.start.dt.to_period('M').astype(str)
tot = ev.groupby(['station', 'ym']).agg(n_all=('P', 'size'), Pev=('P', 'sum'))
mo = e.groupby(['station', 'ym']).agg(obs_s=('Rs', 'sum'), obs_f=('R', 'sum'), c_s=('c_s', 'sum'), c_sf=('c_sf', 'sum'), c_f=('c_f', 'sum'), c_sf_f=('c_sf_f', 'sum'), fx_f=('fx_f', 'sum'), fx_s=('f_fixed', 'sum'), n_used=('P', 'size'), dep=('dep', 'mean')).join(tot).join(mw.set_index(['station', 'ym'])[['P', 'ET', 'nP', 'nd']]).reset_index()
mo = mo[(mo.n_all == mo.n_used) & (mo.nP == mo.nd) & (mo.Pev >= 0.8 * mo.P) & (mo.Pev <= 1.2 * mo.P)].copy(); Pm, Em = mo.P.to_numpy(), mo.ET.to_numpy()
mo['fixed80'] = 0.8 * Pm; mo['cropwat'] = np.where(Pm <= 250, Pm * (125 - 0.2 * Pm) / 125, 125 + 0.1 * Pm); mo['fao_aglw'] = np.clip(np.where(Pm <= 70, 0.6 * Pm - 10, 0.8 * Pm - 24), 0, None)
mo['tr21'] = np.clip(np.minimum((0.70917 * (Pm / 25.4) ** 0.82416 - 0.11556) * 10 ** (0.02426 * Em / 25.4) * 25.4, np.minimum(Pm, Em)), 0, None)
F = ['fixed80', 'cropwat', 'fao_aglw', 'tr21']; w = mo.P >= 50
res.update(n=int(len(mo)), stations=int(mo.station.nunique()), P_mean=round(float(Pm.mean()), 1), obs_storage_mean=round(float(mo.obs_s.mean()), 1), obs_fao25_mean=round(float(mo.obs_f.mean()), 1), n_P50=int(w.sum()),
           vs_fao25={c: met(mo.obs_f, mo[c]) for c in F + ['c_f', 'c_sf_f', 'fx_f']}, vs_fao25_P50={c: met(mo.obs_f[w], mo[c][w]) for c in F + ['c_f', 'c_sf_f', 'fx_f']},
           vs_storage={c: met(mo.obs_s, mo[c]) for c in F + ['c_s', 'c_sf', 'fx_s']}, vs_storage_P50={c: met(mo.obs_s[w], mo[c][w]) for c in F + ['c_s', 'c_sf', 'fx_s']})
# does the formula error depend on how wet the soil was? months of 50 mm rain or more, split by mean depletion before the rains
mo['wet'] = np.where(mo.dep < 0.5, 'wet half', 'dry half')
res['P50_by_soil_state'] = {k: dict(n=int(len(g)), P=round(float(g.P.mean()), 1), obs_fao25=round(float(g.obs_f.mean()), 1), obs_storage=round(float(g.obs_s.mean()), 1), **{c: round(float(g[c].mean()), 1) for c in F + ['c_f', 'c_s']}) for k, g in mo[w].groupby('wet')}
mo.to_csv(f'{out}/monthly.csv', index=False); json.dump(res, open(f'{out}/results_monthly.json', 'w'), indent=1)
for k, v in res.items(): print(k, json.dumps(v))
