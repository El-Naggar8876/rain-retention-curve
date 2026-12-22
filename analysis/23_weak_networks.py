"""Step 23 (plan step C, 21 Dec 2026): why does the curve fail at some stations and networks?
Station table: skill of the cross-validated two-parameter curve (measured and water-balance deficit), observed share kept,
storage range, share of 'no-response' events (rain of 10 mm or more with room for all of it, but less than 20 % arrived in storage),
soil texture of the ISMN static file (HWSD). Usage: python 23_weak_networks.py <res dir> <ismn_static.csv> <out dir>"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
res, stat, out = sys.argv[1:4]; e = pd.read_csv(f'{res}/events_final.csv.gz'); e['c'] = e['L_me_n and loss k*ET (2)']; e['w'] = e['L_wa_n and loss k*ET (2)']
def r2(o, p): return float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2))
rows = []
for s, g in e.groupby('station'):
    big = g[(g.P >= 10) & (g.D >= g.P)]
    rows.append(dict(station=s, net=g.net.iloc[0], events=len(g), r2_curve=r2(g.Rs, g.c), r2_sf=r2(g.Rs, g.w), r2_fixed=r2(g.Rs, g.f_fixed), bias=float((g.c - g.Rs).mean()), bias_sf=float((g.w - g.Rs).mean()),
                     kept=float(g.Rs.sum() / g.P.sum()), range=float(g['range'].iloc[0]), D_mean=float(g.D.mean()), Dm_mean=float(g.Dm.mean()), n_room=len(big), no_response=float((big.Rs < 0.2 * big.P).mean()) if len(big) >= 10 else np.nan, sd_R=float(g.Rs.std()), P_mean=float(g.P.mean()), AI=float(g.AI.iloc[0])))
t = pd.DataFrame(rows); s = pd.read_csv(stat); s['key'] = s.network + ':' + s.station
for c in ['clay fraction_0.00', 'sand fraction_0.00', 'clay fraction_0.30', 'sand fraction_0.30']: s[c] = np.where(s[c] < 1, s[c] * 100, s[c])  # some rows are fractions, most are per cent
s['clay'] = s[['clay fraction_0.00', 'clay fraction_0.30']].mean(axis=1); s['sand'] = s[['sand fraction_0.00', 'sand fraction_0.30']].mean(axis=1)
t = t.merge(s[['key', 'clay', 'sand', 'climate classification']].rename(columns={'key': 'station'}), on='station', how='left'); t.to_csv(f'{out}/station_diagnosis.csv', index=False)
R = dict(stations=len(t), with_soil=int(t.clay.notna().sum()), weak_curve=int((t.r2_curve < 0.5).sum()), weak_sf=int((t.r2_sf < 0.5).sum()))
R['spearman'] = {f'{a} ~ {b}': [round(float(v), 3) for v in spearmanr(t[a], t[b], nan_policy='omit')] for a in ['r2_curve', 'r2_sf', 'bias'] for b in ['no_response', 'range', 'kept', 'clay', 'sd_R', 'AI']}
t['weak'] = t.r2_curve < 0.5; R['weak_vs_rest'] = {str(k): g[['r2_curve', 'r2_sf', 'kept', 'range', 'no_response', 'clay', 'bias', 'sd_R', 'P_mean']].median().round(3).to_dict() | dict(n=len(g)) for k, g in t.groupby('weak')}
R['by_network'] = {k: g[['r2_curve', 'r2_sf', 'kept', 'range', 'no_response', 'clay', 'bias']].median().round(3).to_dict() | dict(n=len(g), weak=int(g.weak.sum())) for k, g in t.groupby('net')}
# skill when the stations with many no-response events are set apart (threshold on a measure that does not use the curve)
for thr in [0.3, 0.4, 0.5]:
    bad = set(t.station[t.no_response > thr]); i = e.station.isin(bad).to_numpy(); R[f'no_response>{thr}'] = dict(stations=len(bad), events=int(i.sum()), nets=t[t.station.isin(bad)].net.value_counts().to_dict(), rest_curve=round(r2(e.Rs[~i], e.c[~i]), 4), rest_sf=round(r2(e.Rs[~i], e.w[~i]), 4), these_curve=round(r2(e.Rs[i], e.c[i]), 4) if i.sum() else None, these_fixed=round(r2(e.Rs[i], e.f_fixed[i]), 4) if i.sum() else None)
for q in [50, 75, 100]:
    small = set(t.station[t.range < q]); i = e.station.isin(small).to_numpy(); R[f'range<{q}mm'] = dict(stations=len(small), nets=t[t.station.isin(small)].net.value_counts().to_dict(), these_curve=round(r2(e.Rs[i], e.c[i]), 4), these_sf=round(r2(e.Rs[i], e.w[i]), 4), rest_sf=round(r2(e.Rs[~i], e.w[~i]), 4))
json.dump(R, open(f'{out}/results_weak_networks.json', 'w'), indent=1); print(json.dumps(R, indent=1))
print(t.sort_values('r2_curve').head(25).round(2).to_string())
