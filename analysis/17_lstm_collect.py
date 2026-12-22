"""Step 17: collect the LSTM runs (3 seeds averaged), score with the same metrics and station bootstrap, draw Fig. 4."""
import os, sys, json, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '../figures/style'); from fig_helpers import new_figure, panel_labels, save_for_journal, OKABE_ITO as C
plt.style.use('../figures/style/ahmed_pub.mplstyle')
res = '../results/0-100cm'; e = pd.read_csv(f'{res}/events_final.csv.gz'); R = e.Rs.to_numpy(float); P = e.P.to_numpy(float)
cfg = {v: json.load(open(f'{res}/lstm/grid_{v}.json'))['chosen'] for v in ['sf', 'sensor']}; out = dict(config={v: dict(L=c['L'], H=c['H']) for v, c in cfg.items()}, grid={v: json.load(open(f'{res}/lstm/grid_{v}.json'))['grid'] for v in cfg})
def met(o, p): return dict(n=int(len(o)), r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 6), rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 6), bias=round(float(np.mean(p - o)), 6))
for v, c in cfg.items():
    seeds = {}
    for f in sorted(glob.glob(f"{res}/lstm/pred_{v}_L{c['L']}_H{c['H']}_f*_s*.npy")):
        s = int(f.split('_s')[-1][:-4]); a = np.load(f); seeds.setdefault(s, np.full(len(e), np.nan))[a[0].astype(int)] = a[1]
    if os.environ.get('LSTM_TEST') == '1':      # pipeline test only, never for reported numbers
        for s_ in (1, 2, 3): seeds[s_] = np.where(np.isfinite(seeds.get(s_, np.full(len(e), np.nan))), seeds.get(s_, np.full(len(e), np.nan)), e['f_gbm'])
    assert len(seeds) == 3 and all(np.isfinite(x).all() for x in seeds.values()), (v, {s: int(np.isnan(x).sum()) for s, x in seeds.items()})
    e[f'lstm_{v}'] = np.mean(list(seeds.values()), 0); out[v] = dict(ensemble=met(R, e[f'lstm_{v}']), ensemble_P10=met(R[P >= 10], e[f'lstm_{v}'][P >= 10]), single_seeds={s: met(R, x) for s, x in seeds.items()})
    logs = [x for g in glob.glob(f'{res}/lstm/log_full_{v}*.json') for x in json.load(open(g))]; out[v]['epochs_median'] = float(np.median([x['epochs'] for x in logs])) if logs else None
cols = {'fixed': 'f_fixed', 'bucket': 'f_bucket', 'cn02': 'L_me_CN classic Ia=0.2S, S=D', 'rule': 'f_rule', 'curve': 'L_me_n and loss k*ET (2)', 'gbm': 'f_gbm', 'lstm': 'lstm_sensor', 'sf_curve': 'L_wa_n and loss k*ET (2)', 'sf_gbm': 'f_sf_gbm', 'sf_lstm': 'lstm_sf'}
rng = np.random.default_rng(20261221); st, idx = np.unique(e.station, return_inverse=True); ns = len(st); agg = lambda x: np.bincount(idx, weights=x, minlength=ns)
cnt, so, soo = agg(np.ones(len(e))), agg(R), agg(R * R); B = rng.integers(0, ns, (2000, ns)); N, SO, SOO = cnt[B].sum(1), so[B].sum(1), soo[B].sum(1); SST = SOO - SO ** 2 / N
r2b = {k: 1 - agg((e[c].to_numpy() - R) ** 2)[B].sum(1) / SST for k, c in cols.items()}; ci = lambda x: [round(float(q), 3) for q in np.percentile(x, [2.5, 97.5])]
out['table'] = {k: dict(**met(R, e[c].to_numpy()), ci=ci(r2b[k]), P10=met(R[P >= 10], e[c].to_numpy()[P >= 10])) for k, c in cols.items()}
out['diff_r2'] = {f'{a}-{b}': dict(mean=round(float(np.mean(r2b[a] - r2b[b])), 3), ci=ci(r2b[a] - r2b[b])) for a, b in [('lstm', 'curve'), ('gbm', 'curve'), ('lstm', 'gbm'), ('sf_lstm', 'sf_curve'), ('sf_gbm', 'sf_curve'), ('curve', 'rule'), ('curve', 'sf_curve'), ('rule', 'cn02')]}
# per-network skill of the three sensor models and three sensor-free models
out['by_network'] = {k: {m: met(g.Rs.to_numpy(), g[c].to_numpy())['r2'] for m, c in cols.items()} for k, g in e.groupby('net')}
ps = e.groupby('station').apply(lambda g: pd.Series({m: 1 - np.sum((g[c] - g.Rs) ** 2) / np.sum((g.Rs - g.Rs.mean()) ** 2) for m, c in cols.items()}), include_groups=False)
out['per_station_median_r2'] = ps.median().round(3).to_dict(); out['share_stations_curve_ge_lstm'] = round(float((ps.curve >= ps.lstm).mean()), 3); out['share_stations_sfcurve_ge_sflstm'] = round(float((ps.sf_curve >= ps.sf_lstm).mean()), 3)
out['TEST_ONLY'] = os.environ.get('LSTM_TEST') == '1'; json.dump(out, open(f'{res}/results_lstm.json', 'w'), indent=1)
if not out['TEST_ONLY']: e.to_csv(f'{res}/events_final.csv.gz', index=False)
for k in ['config', 'sf', 'sensor', 'table', 'diff_r2', 'per_station_median_r2', 'share_stations_curve_ge_lstm', 'share_stations_sfcurve_ge_sflstm']: print(k, json.dumps(out[k]))
lab = {'fixed': 'Fixed\nshare', 'bucket': 'Bucket', 'cn02': 'CN,\n$I_a$ = 0.2$S$', 'rule': 'CN,\n$I_a$ = 0', 'curve': 'Retention\ncurve', 'gbm': 'Gradient\nboosting', 'lstm': 'LSTM', 'sf_curve': 'Retention\ncurve', 'sf_gbm': 'Gradient\nboosting', 'sf_lstm': 'LSTM'}
fig, axs = new_figure('elsevier', 'double', height_mm=70, ncols=2, gridspec_kw=dict(width_ratios=[7.6, 3.6], wspace=0.08)); T = out['table']
for ax, keys, ttl in [(axs[0], ['fixed', 'bucket', 'cn02', 'rule', 'curve', 'gbm', 'lstm'], 'With soil moisture sensors'), (axs[1], ['sf_curve', 'sf_gbm', 'sf_lstm'], 'Without soil moisture sensors')]:
    x = np.arange(len(keys)); v = np.array([T[k]['r2'] for k in keys]); lo = v - np.array([T[k]['ci'][0] for k in keys]); hi = np.array([T[k]['ci'][1] for k in keys]) - v
    colr = [C[3] if 'curve' in k else ('#9a9a9a' if k in ('fixed', 'bucket', 'cn02', 'rule') else C[0]) for k in keys]
    ax.bar(x, v, 0.62, color=colr, yerr=[lo, hi], error_kw=dict(lw=0.8, capsize=2, ecolor='k'))
    for xi, vi, h in zip(x, v, hi): ax.text(xi, vi + h + 0.012, f'{vi:.2f}', ha='center', va='bottom', fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([lab[k] for k in keys], fontsize=7); ax.set_ylim(0, 0.95); ax.set_title(ttl, fontsize=7.5, pad=3)
axs[0].set_ylabel('$R^2$ on left-out stations'); axs[1].set_yticklabels([]); axs[1].spines['left'].set_visible(False); axs[1].tick_params(left=False)
panel_labels(axs, x=-0.02, y=1.04); axs[0].texts[-1].set_x(-0.09); save_for_journal(fig, 'figs/Fig4_models'); plt.close(fig)
