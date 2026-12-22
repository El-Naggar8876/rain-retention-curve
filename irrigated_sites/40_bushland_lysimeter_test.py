"""Step 40 (plan step B): the retention curve on the Bushland, Texas, weighing lysimeters (USDA-ARS). Nothing is fitted here.
Storage of each lysimeter (relative) = running sum of precipitation + irrigation + dew - ET, all from lysimeter mass (daily sheets).
Events as in the paper, with water input W = precipitation + irrigation: wet days of 1 mm or more, one dry day bridged,
storage read at the end of the day before and of the second dry day after. Target = storage gain limited to 0..W.
Upper limit = 95th percentile of storage after events of the same lysimeter and year; deficit D = upper limit - storage before.
Curve: R = D*x/(1+x^n)^(1/n), x = max(W - k*ET0, 0)/D, with n and k of the network analysis (0-100 cm; second run 0-50 cm).
ET0: Hargreaves-Samani of the SCAN station Bushland #1 (2.7 km away); day-of-year mean of that station when the date is not covered.
Differences from the network analysis (stated in the paper): no frost screen, water input summed over the wet days, at least 5 events per lysimeter-year.
Usage: python 40_bushland_lysimeter_test.py <csv dir> <daily_all.parquet> <events_final.csv.gz> <out dir>"""
import sys, glob, os, json, numpy as np, pandas as pd
src, daily, evf, out = sys.argv[1:5]
N100, K100, N50, K50 = 1.571, 0.586, 1.251, 0.533
e0 = pd.read_csv(evf, usecols=['P', 'Rs']); AFIX = float((e0.P * e0.Rs).sum() / (e0.P ** 2).sum())
b = pd.read_parquet(daily, columns=['station_name', 'date', 'ETref']); b = b[b.station_name == 'SCAN:Bushland#1'].set_index('date').ETref
clim = b.groupby(b.index.dayofyear).mean(); clim = clim.reindex(range(1, 367)).interpolate().bfill().ffill()
def curve(Pe, C, n): C = np.maximum(C, 1e-6); x = np.maximum(Pe, 0) / C; return C * x / (1 + x ** n) ** (1 / n)
rows = []
for f in sorted(glob.glob(f'{src}/*__daily.csv')):
    crop = os.path.basename(f).split('__')[0]; d = pd.read_csv(f, na_values=['#N/A']); d = d[[c for c in d.columns if not c.startswith('Unnamed')]]
    d.columns = [c.lower().replace('irrig. in', 'irrig in') for c in d.columns]; d = d.dropna(subset=['year', 'day of year']); yr = int(d.year.iloc[0])
    date = pd.to_datetime(d.year.astype(int).astype(str), format='%Y') + pd.to_timedelta(d['day of year'].astype(int) - 1, unit='D')
    et0 = np.array([b.get(t, np.nan) for t in date]); isclim = np.isnan(et0); et0 = np.where(isclim, clim.reindex(date.dt.dayofyear).to_numpy(), et0)
    for lys in ['ne', 'se', 'nw', 'sw']:
        if f'{lys} et in mm' not in d.columns: continue
        ET, dew, P, I = (pd.to_numeric(d[f'{lys} {v} in mm'], errors='coerce').to_numpy(float) for v in ['et', 'dew', 'precip', 'irrig'])
        bad = np.isnan(ET) | np.isnan(P); P0, I0 = np.nan_to_num(P), np.nan_to_num(I); W = P0 + I0; S = np.cumsum(W + np.nan_to_num(dew) - np.nan_to_num(ET)); n = len(W); wet = W >= 1.0; i = 0; ev = []
        while i < n:
            if not wet[i]: i += 1; continue
            j = i
            while True:
                if j + 1 < n and wet[j + 1]: j += 1
                elif j + 2 < n and wet[j + 2]: j += 2
                else: break
            if i >= 1 and j + 2 < n and not bad[i - 1:j + 3].any():
                ev.append(dict(crop=crop, year=yr, lys=lys.upper(), start=date.iloc[i], doy=int(date.iloc[i].dayofyear), ndays=j - i + 1, P=P0[i:j + 1].sum(), I=I0[i:j + 1].sum(), W=W[i:j + 1].sum(), ET0=et0[i:j + 3].sum(), ETa=np.nansum(ET[i:j + 3]), S0=S[i - 1], S1=S[j + 2], clim=bool(isclim[i:j + 3].any()), dew=float(np.nansum(dew[i:j + 3])), small=float(W[j + 1:j + 3].sum())))
            i = j + 1
        if len(ev) < 5: continue
        ev = pd.DataFrame(ev); ev['Sul'] = np.percentile(ev.S1, 95); ev['Smax'] = ev.S1.max(); ev['irr_season'] = I0.sum(); ev['miss_days'] = int(bad.sum()); rows.append(ev)
e = pd.concat(rows, ignore_index=True); e['pref'] = (e.crop == 'maize').astype(int); e = e.sort_values(['pref']).drop_duplicates(['year', 'lys', 'start']).sort_values(['year', 'lys', 'start']).drop(columns='pref').reset_index(drop=True); e['R'] = np.clip(e.S1 - e.S0, 0, e.W); e['D'] = np.maximum(e.Sul - e.S0, 0); e['Dmax'] = np.maximum(e.Smax - e.S0, 0)
e['curve100'] = curve(e.W - K100 * e.ET0, e.D, N100); e['curve50'] = curve(e.W - K50 * e.ET0, e.D, N50); e['rule'] = curve(e.W, e.D, 1.0); e['fixed'] = AFIX * e.W; e['loss_only'] = np.maximum(e.W - K100 * e.ET0, 0); e['bucket'] = np.minimum(e.W, e.D); e['curve100_Dmax'] = curve(e.W - K100 * e.ET0, e.Dmax, N100)
e['R_f'] = np.clip(e.S1 - e.S0 + e.ETa, 0, e.W); e['curve_f'] = np.minimum(e.W, e.curve100 + e.ET0); e['closure'] = e.W - e.ETa - (e.S1 - e.S0)
e['kind'] = np.where(e.I < 1, 'rain only', np.where(e.P < 1, 'irrigation only', 'rain and irrigation')); e['warm'] = e.doy.between(91, 304)
def met(g, c): o, p = g.R.to_numpy(), g[c].to_numpy(); return dict(r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 3), rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 2), bias=round(float(np.mean(p - o)), 2))
M = ['curve100', 'curve50', 'rule', 'bucket', 'fixed', 'curve100_Dmax', 'loss_only']; ly = e.groupby(['year', 'lys']).agg(irr=('irr_season', 'first'), miss=('miss_days', 'first'))
res = dict(fixed_share=round(AFIX, 3), lysimeter_years=int(len(ly)), irrigated_lysimeter_years=int((ly.irr > 20).sum()), lysimeter_years_irr_gt100=int((ly.irr > 100).sum()), events_with_climatological_ET0=int(e.clim.sum()), share_climatological_ET0=round(float(e.clim.mean()), 3))
sub = {'all events': e, 'April to October': e[e.warm], 'events with irrigation': e[e.I >= 1], 'irrigation only': e[e.kind == 'irrigation only'], 'rain and irrigation': e[e.kind == 'rain and irrigation'], 'rain only': e[e.kind == 'rain only'], 'rain only, irrigated lysimeter-years': e[(e.kind == 'rain only') & (e.irr_season > 20)], 'input of 10 mm or more': e[e.W >= 10], 'rain only, April to October': e[(e.kind == 'rain only') & e.warm], 'rain only, station ET0': e[(e.kind == 'rain only') & ~e.clim], 'irrigation only, station ET0': e[(e.kind == 'irrigation only') & ~e.clim], 'rain only, at most 10 missing days': e[(e.kind == 'rain only') & (e.miss_days <= 10)]}
for k, g in sub.items(): res[k] = dict(n=len(g), W_mean=round(float(g.W.mean()), 1), kept_obs=round(float(g.R.sum() / g.W.sum()), 4), kept_curve=round(float(g.curve100.sum() / g.W.sum()), 4), kept_loss_only=round(float(g.loss_only.sum() / g.W.sum()), 4), **{m: met(g, m) for m in M}); print(k, json.dumps(res[k]))
res['fao25_form'] = {k: dict(n=len(g), share_obs=round(float(g.R_f.sum() / g.W.sum()), 3), share_curve=round(float(g.curve_f.sum() / g.W.sum()), 3), rmse=round(float(np.sqrt(np.mean((g.curve_f - g.R_f) ** 2))), 2)) for k, g in sub.items()}; print(json.dumps(res['fao25_form']))
res['ET_ratio'] = {k: round(float(g.ETa.sum() / g.ET0.sum()), 2) for k, g in sub.items()}; res['closure_mm'] = dict(mean=round(float(e.closure.mean()), 2), p5=round(float(e.closure.quantile(.05)), 2), dew=round(float(e.dew.mean()), 2), small_inputs=round(float(e.small.mean()), 2)); print(res['ET_ratio'], res['closure_mm'])
res['by_crop'] = {k: dict(n=len(g), kept_obs=round(float(g.R.sum() / g.W.sum()), 3), curve100=met(g, 'curve100'), fixed=met(g, 'fixed')) for k, g in e.groupby('crop')}; print(json.dumps(res['by_crop']))
g = e[e.I >= 1].copy(); g['dep'] = pd.qcut(g.D, 4, labels=['wettest', 'q2', 'q3', 'driest']); res['irrigation_by_deficit_quarter'] = {str(k): dict(n=len(h), D=round(float(h.D.mean()), 1), W=round(float(h.W.mean()), 1), kept_obs=round(float(h.R.sum() / h.W.sum()), 3), kept_curve=round(float(h.curve100.sum() / h.W.sum()), 3)) for k, h in g.groupby('dep', observed=True)}; print(json.dumps(res['irrigation_by_deficit_quarter']))
e.to_csv(f'{out}/bushland_events.csv', index=False); json.dump(res, open(f'{out}/results_bushland.json', 'w'), indent=1); print(res['lysimeter_years'], res['irrigated_lysimeter_years'], len(e))
