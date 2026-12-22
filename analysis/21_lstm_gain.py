"""Step 21: where does the LSTM gain over the retention curve? Squared-error reduction by class (0-100 cm, left-out stations)."""
import json, numpy as np, pandas as pd
e = pd.read_csv('res100/events_final.csv.gz', parse_dates=['start']); c = 'L_me_n and loss k*ET (2)'; w = 'L_wa_n and loss k*ET (2)'
out = {}
for tag, a, b in [('sensor', c, 'lstm_sensor'), ('sensor_free', w, 'lstm_sf')]:
    e['se_c'] = (e[a] - e.Rs) ** 2; e['se_l'] = (e[b] - e.Rs) ** 2; tot = e.se_c.sum() - e.se_l.sum(); o = dict(rmse_curve=round(float(np.sqrt(e.se_c.mean())), 2), rmse_lstm=round(float(np.sqrt(e.se_l.mean())), 2))
    def tab(key): 
        g = e.groupby(key, observed=True).agg(n=('P', 'size'), c=('se_c', 'sum'), l=('se_l', 'sum'), cm=('se_c', 'mean'), lm=('se_l', 'mean'))
        return {str(k): dict(n=int(v.n), rmse_curve=round(float(np.sqrt(v.cm)), 2), rmse_lstm=round(float(np.sqrt(v.lm)), 2), share_of_gain_pct=round(float(100 * (v.c - v.l) / tot), 1)) for k, v in g.iterrows()}
    o['by_rain'] = tab(pd.cut(e.P, [0, 10, 20, 40, 80, 1000])); o['by_duration'] = tab(pd.cut(e.ndays, [0, 1, 2, 4, 100])); o['by_season'] = tab(e.start.dt.month.map(lambda m: 'Apr-Sep' if 4 <= m <= 9 else 'Oct-Mar')); o['by_depletion'] = tab('depcls')
    o['by_network_r2'] = {k: dict(curve=round(float(1 - g.se_c.sum() / ((g.Rs - g.Rs.mean()) ** 2).sum()), 2), lstm=round(float(1 - g.se_l.sum() / ((g.Rs - g.Rs.mean()) ** 2).sum()), 2)) for k, g in e.groupby('net')}
    out[tag] = o
json.dump(out, open('res100/results_lstm_gain.json', 'w'), indent=1); print(json.dumps(out)[:5000])
