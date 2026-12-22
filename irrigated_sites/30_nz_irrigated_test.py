"""Step 30: test of the retention curve on the irrigated NZ pivot trials (Massey No. 1 Farm), 0-40 cm, daily capacitance sensors.
Water input = rain + irrigation of the plot's zone and treatment. No parameter is fitted here: n and k are those of the 0-50 cm layer
from the open networks (results_ladder.json of res50). Deficit: season upper limit (95th percentile of daily storage) minus storage before the input.
Usage: python 30_nz_irrigated_test.py <dir with NZ csv files> <res50/results_ladder.json> <out dir>"""
import sys, json, os, numpy as np, pandas as pd
src, lad, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
n_, k_ = json.load(open(lad))['params_all']['measured']; LAT = -40.38
c = pd.read_csv(f'{src}/soilwater_capacitance_daily.csv', parse_dates=['date']); c = c[c.qc_flag.isna()]
# Plot 4 of the 2018 bean crop is in soil zone 1 for the whole season (confirmed by the author); the archived file lists it under zone 2 from 11 March 2018.
c.loc[(c.trial_id == 'BEAN18') & (c.plot_id == 4), 'zone'] = 1
cl = pd.read_csv(f'{src}/nz_clima_sheets_raw.csv', parse_dates=['Date']); tr = pd.read_csv(f'{src}/trials.csv', parse_dates=['sowing_date']).set_index('trial_id')
cl['date'] = cl.apply(lambda r: tr.sowing_date[r.trial_id] + pd.Timedelta(days=int(r.DAP) - 1), axis=1)      # workbook dates carry year typos; day after planting is reliable
cl = cl.rename(columns={'Rain': 'rain', 'Min T': 'tmin', 'Max T': 'tmax'})[['trial_id', 'date', 'rain', 'tmin', 'tmax']]
for v in ['rain', 'tmin', 'tmax']: cl[v] = pd.to_numeric(cl[v], errors='coerce')
doy = cl.date.dt.dayofyear; phi = np.radians(LAT); dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365); dl = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39); ws = np.arccos(-np.tan(phi) * np.tan(dl))
Ra = 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dl) + np.cos(phi) * np.cos(dl) * np.sin(ws)); cl['et0'] = 0.0023 * ((cl.tmax + cl.tmin) / 2 + 17.8) * np.sqrt((cl.tmax - cl.tmin).clip(lower=0)) * Ra * 0.408
ie = pd.read_csv(f'{src}/irrigation_events.csv', parse_dates=['date']); pri = {'field diary (Amendments workbook, sheet Peas)': 0, 'irrigation.xlsx (compiled file, modified 9 April 2026)': 1}
ie['pri'] = ie.source.map(pri).fillna(2); ie = ie[ie.trial_id.isin(['PEA17', 'BEAN18'])]
best = ie.groupby(['trial_id', 'zone', 'treatment']).pri.transform('min'); ie = ie[ie.pri == best]          # one source per trial, zone and treatment (field diary first)
sw = pd.read_csv(f'{src}/nz_swb_sheets_rain_irrigation_pea16_bean17.csv', parse_dates=['Date']); sw['Irrigation'] = pd.to_numeric(sw.Irrigation, errors='coerce').fillna(0)
# rows of a sheet are consecutive days after sowing; only the first cell of the Date column holds a full date (corrected 22 Dec 2026: the two
# irrigations of 10 mm of the 2017 bean crop in zone 2 were lost before, because their Date cells are day-of-month numbers)
sw['dap'] = sw.groupby(['trial_id', 'sheet']).cumcount() + 1; sw = sw[sw.sheet.isin(['SWB(Z1)', 'SWB(Z2)']) & (sw.Irrigation > 0)].copy(); sw['zone'] = sw.sheet.str[5].astype(int)
sw['date'] = [tr.sowing_date[t] + pd.Timedelta(days=int(d) - 1) for t, d in zip(sw.trial_id, sw.dap)]; placed = 0
# Treatment of the six sensor plots (release plot_id 1-6). The release labels plots 1, 3, 4, 6 'swb' and 2, 5 'sss'.
# The wetting dates of the sensors match the field diary only the other way round (plots 2 and 5 follow the SWB schedule,
# plots 1, 3, 4, 6 the sensor-based schedule). MODE 'as_labelled' or 'by_wetting_dates' (to be confirmed by Ahmed).
MODE = sys.argv[4] if len(sys.argv) > 4 else 'by_wetting_dates'
TREAT = {1: 'SWB', 3: 'SWB', 4: 'SWB', 6: 'SWB', 2: 'Sensor', 5: 'Sensor'} if MODE == 'as_labelled' else {1: 'Sensor', 3: 'Sensor', 4: 'Sensor', 6: 'Sensor', 2: 'SWB', 5: 'SWB'}
def curve(P, E, D): D = np.maximum(D, 1e-6); x = np.maximum(P - k_ * E, 0) / D; return D * x / (1 + x ** n_) ** (1 / n_)
ev = []
for (t, z, p), g in c.groupby(['trial_id', 'zone', 'plot_id']):
    w = g.pivot_table(index='date', columns='depth_cm', values='theta_v_pct'); keep = [d for d in w if w[d].notna().mean() >= 0.8]
    if len(keep) < 3: continue
    w = w[keep].dropna(); d_ = np.array(sorted(keep), float); b = np.r_[0, (d_[:-1] + d_[1:]) / 2, 45.0]; S = (w[sorted(keep)] * (b[1:] - b[:-1]) * 10 / 100).sum(axis=1)   # mm in 0-45 cm (sensors at 10-40 cm)
    m = cl[cl.trial_id == t].set_index('date').join(S.rename('S')); m['irr'] = 0.0
    if t in ('PEA17', 'BEAN18'):
        q = ie[(ie.trial_id == t) & (ie.zone == z) & (ie.treatment == TREAT[p])]
        for _, r in q.iterrows():
            if r.date in m.index: m.loc[r.date, 'irr'] += r.irrigation_mm
    else:
        q = sw[(sw.trial_id == t) & (sw.zone == z)]
        for _, r in q.iterrows():
            assert r.date in m.index, (t, r.date); m.loc[r.date, 'irr'] += r.Irrigation; placed += 1
    m['W'] = m.rain.fillna(0) + m.irr; Sul = m.S.quantile(0.95); Smin = m.S.quantile(0.02); W = m.W.to_numpy(); Sv = m.S.to_numpy(); E = m.et0.to_numpy(); n = len(m); i = 0
    while i < n:
        if W[i] < 1: i += 1; continue
        a = b_ = i; j = i + 1
        while j < n:
            if W[j] >= 1: b_ = j; j += 1
            elif j - b_ <= 1: j += 1
            else: break
        pre, post = a - 1, b_ + 2; i = b_ + 1
        if pre < 0 or post >= n or not np.isfinite([Sv[pre], Sv[post]]).all(): continue
        P = W[a:post + 1].sum(); irr = m.irr.to_numpy()[a:post + 1].sum(); D = max(Sul - Sv[pre], 0); R = min(max(Sv[post] - Sv[pre], 0), P)
        ev.append(dict(trial=t, zone=z, plot=p, n_depths=len(keep), deepest=int(max(keep)), start=m.index[a], days=b_ - a + 1, P=P, rain=P - irr, irr=irr, ET=E[a:post + 1].sum(), S0=Sv[pre], S1=Sv[post], D=D, dep=D / max(Sul - Smin, 1e-6), R=R, pred=curve(P, E[a:post + 1].sum(), D), loss_only=max(P - k_ * E[a:post + 1].sum(), 0.0)))
e = pd.DataFrame(ev); e['kind'] = np.where(e.irr <= 0, 'rain only', np.where(e.rain < 1, 'irrigation only', 'rain and irrigation')); e.to_csv(f'{out}/nz_events_{MODE}.csv', index=False)
def met(g, col='pred'):
    o, p = g.R.to_numpy(), g[col].to_numpy(); return dict(n=int(len(g)), plots=int(g.groupby(['trial', 'plot']).ngroups), r2=round(float(1 - ((p - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()), 3), rmse=round(float(np.sqrt(((p - o) ** 2).mean())), 2), bias=round(float((p - o).mean()), 2), kept_obs_pct=round(float(100 * o.sum() / g.P.sum()), 1), kept_pred_pct=round(float(100 * p.sum() / g.P.sum()), 1))
e['fixed50'] = 0.342 * e.P     # fixed share fitted on the open networks, 0-50 cm (placeholder value replaced below)
F5 = json.load(open(os.path.join(os.path.dirname(lad), 'results_final.json'))); a50 = np.mean([q['share'] for q in F5['params_per_fold']]); e['fixed50'] = a50 * e.P
res = dict(plot_treatment_mode=MODE, params_from_open_networks_0_50cm=dict(n=n_, k=k_, fixed_share=round(float(a50), 3)), all=met(e), all_fixed_share=met(e, 'fixed50'), by_kind={k: met(g) for k, g in e.groupby('kind')}, by_trial={k: met(g) for k, g in e.groupby('trial')},
           with_irrigation=met(e[e.irr > 0]), with_irrigation_fixed=met(e[e.irr > 0], 'fixed50'), wet_half=met(e[e.dep < 0.5]), dry_half=met(e[e.dep >= 0.5]), P10_wet_half=met(e[(e.P >= 10) & (e.dep < 0.5)]), P10_dry_half=met(e[(e.P >= 10) & (e.dep >= 0.5)]))
sp = e.groupby(['trial', 'start']).agg(R=('R', 'mean'), pred=('pred', 'mean'), P=('P', 'mean'), irr=('irr', 'max'), plot=('plot', 'first')).reset_index()
rec = e.groupby(['trial', 'zone', 'plot']).agg(deepest=('deepest', 'first'), n_depths=('n_depths', 'first'), irrigated=('irr', lambda s: (s > 0).any()))
res.update(rain_only_fixed=met(e[e.kind == 'rain only'], 'fixed50'), irrigation_only_fixed=met(e[e.kind == 'irrigation only'], 'fixed50'), loss_only_all=met(e, 'loss_only'), loss_only_rain=met(e[e.kind == 'rain only'], 'loss_only'),
           loss_only_with_irrigation=met(e[e.irr > 0], 'loss_only'), loss_only_irrigation_only=met(e[e.kind == 'irrigation only'], 'loss_only'), rain_only_2017_18=met(e[(e.kind == 'rain only') & e.trial.isin(['PEA17', 'BEAN18'])]), wet_spells=int(len(sp)), wet_spells_rain_only=int((sp.irr <= 0).sum()), per_spell=met(sp),
           plot_records=int(len(rec)), records_deepest_30cm=int((rec.deepest <= 30).sum()), records_with_irrigation=int(rec.irrigated.sum()), irrigation_dates=int(e[e.irr > 0].groupby(['trial', 'start']).ngroups), irrigations_2016_17_placed=int(placed))
json.dump(res, open(f'{out}/results_nz_{MODE}.json', 'w'), indent=1)
for k, v in res.items(): print(k, json.dumps(v))
print(e.groupby(['trial', 'plot']).agg(n=('P', 'size'), irr_ev=('irr', lambda s: (s > 0).sum()), depths=('n_depths', 'first')).T.to_string())
