"""Step 16a: Figures 1-3 (stations, definitions, retention curve)."""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.makedirs('out', exist_ok=True)
sys.path.insert(0, 'style'); from fig_helpers import new_figure, panel_labels, save_for_journal, OKABE_ITO as C
plt.style.use('style/ahmed_pub.mplstyle')
p100 = pd.read_csv('../results/0-100cm/per_station.csv'); p50 = pd.read_csv('../results/0-50cm/per_station.csv'); p50['deep'] = p50.station.isin(p100.station)
L = json.load(open('../results/0-100cm/results_ladder.json')); n_, k_ = L['params_all']['measured']
def curve(x, n): return x / (1 + x ** n) ** (1 / n)
# ---------- Fig 1: map
land = json.load(open('ext/ne_50m_land.geojson'))
def draw_land(ax):
    for f in land['features']:
        g = f['geometry']; polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        for poly in polys:
            xy = np.array(poly[0]); ax.fill(xy[:, 0], xy[:, 1], fc='#ececec', ec='#9a9a9a', lw=0.3, zorder=0)
grp = lambda s: np.where(s == 'USCRN', 'USCRN', np.where(s == 'SCAN', 'SCAN', 'other networks'))
col = {'USCRN': C[0], 'SCAN': C[1], 'other networks': C[3]}
fig = plt.figure(figsize=(190 / 25.4, 88 / 25.4))
axs = [fig.add_axes([0.055, 0.10, 0.60, 0.84]), fig.add_axes([0.715, 0.10, 0.275, 0.84])]
for ax, (x0, x1, y0, y1) in zip(axs, [(-170, -64, 17, 72), (-11, 22, 36, 62)]):
    draw_land(ax); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)), adjustable='box', anchor='C')
    for g_, c_ in col.items():
        s = p50[grp(p50.net) == g_]; a = s[s.deep]; b = s[~s.deep]
        ax.scatter(a.lon, a.lat, s=9, c=c_, ec='k', lw=0.25, zorder=3); ax.scatter(b.lon, b.lat, s=9, fc='none', ec=c_, lw=0.7, zorder=2)
    ax.set_xlabel('Longitude (°)'); ax.grid(lw=0.25, color='#bbbbbb'); ax.set_axisbelow(False)
    for sp in ax.spines.values(): sp.set_visible(True)
axs[0].set_ylabel('Latitude (°)')
h = [plt.Line2D([], [], ls='', marker='o', ms=4, mfc=c_, mec='k', mew=0.25, label=g_) for g_, c_ in col.items()] + [plt.Line2D([], [], ls='', marker='o', ms=4, mfc='none', mec='#555555', mew=0.7, label='0–50 cm run only')]
axs[0].legend(handles=h, loc='upper right', frameon=True, framealpha=1, edgecolor='#999999', fontsize=7)
panel_labels(axs); save_for_journal(fig, 'out/Fig1_stations'); plt.close(fig)
# ---------- Fig 2: definitions on a real record + the curve family
e = pd.read_csv('../results/0-100cm/events_final.csv.gz', parse_dates=['start', 'end']); d = pd.read_parquet('../daily/daily_all.parquet', columns=['station_name', 'date', 'P_CALC', 'S100'])
c = e[(e.net == 'USCRN') & e.P.between(30, 55) & e.D.between(60, 110) & e.Rs.between(18, 40) & (e.ndays <= 2)].copy()
best = None
for _, r in c.iterrows():
    g = d[(d.station_name == r.station) & d.date.between(r.start - pd.Timedelta(days=24), r.end + pd.Timedelta(days=14))]
    if g.S100.notna().all() and len(g) >= 38:
        pre = g[g.date < r.start]; quiet = pre.P_CALC.fillna(0).tail(12).sum()
        if best is None or quiet < best[0]: best = (quiet, r, g)
_, r, g = best; print('example:', r.station, r.start.date(), round(r.P, 1), round(r.D, 1), round(r.Rs, 1), round(r.Sfc, 1))
fig, axs = new_figure('elsevier', 'double', height_mm=72, ncols=2, gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.28)); ax = axs[0]
ax.plot(g.date, g.S100, color=C[0], lw=1.2, zorder=3); ax.axhline(r.Sfc, color='#444444', ls='--', lw=0.8)
t0, t1 = r.start - pd.Timedelta(days=1), r.end + pd.Timedelta(days=2)
ax.plot([t0, t1], [r.S0, r.S1], 'o', ms=4, mfc='w', mec='k', mew=0.9, zorder=4)
lo = g.S100.min() - 0.20 * (r.Sfc - g.S100.min()); ax.set_ylim(lo, r.Sfc + 0.42 * (r.Sfc - g.S100.min())); ax.set_ylabel('Water stored in 0–100 cm (mm)')
xa = t0 - pd.Timedelta(days=5); ax.annotate('', (xa, r.Sfc), (xa, r.S0), arrowprops=dict(arrowstyle='<->', lw=0.8, color=C[3])); ax.text(xa - pd.Timedelta(days=0.7), (r.Sfc + r.S0) / 2, 'deficit $D$', color=C[3], ha='right', va='center')
ax.plot([xa - pd.Timedelta(days=1), t0], [r.S0, r.S0], color=C[3], lw=0.5, ls=':')
xb = t1 + pd.Timedelta(days=4); ax.annotate('', (xb, r.S1), (xb, r.S0), arrowprops=dict(arrowstyle='<->', lw=0.8, color=C[2])); ax.text(xb + pd.Timedelta(days=0.7), (r.S1 + r.S0) / 2, 'retained $R$', color=C[2], ha='left', va='center')
ax.plot([t0, xb + pd.Timedelta(days=1)], [r.S0, r.S0], color=C[2], lw=0.5, ls=':'); ax.plot([t1, xb + pd.Timedelta(days=1)], [r.S1, r.S1], color=C[2], lw=0.5, ls=':')
ax.text(g.date.iloc[-1], r.Sfc - 0.03 * (r.Sfc - lo), 'upper storage limit', va='top', ha='right', color='#444444')
ax.text(t0 - pd.Timedelta(days=0.6), r.S0 - 0.035 * (r.Sfc - lo), 'before', ha='right', va='top', fontsize=7); ax.text(t1 + pd.Timedelta(days=0.4), r.S1 + 0.03 * (r.Sfc - lo), 'two dry days after', ha='left', va='bottom', fontsize=7)
ax2 = ax.twinx(); ax2.bar(g.date, g.P_CALC.fillna(0), width=0.8, color='#7fb2d9', zorder=1); ax2.set_ylim(r.Pmax * 7.5, 0); ax2.set_ylabel('Rain (mm d$^{-1}$)'); ax2.spines['right'].set_visible(True); ax2.set_yticks([0, 40])
ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
import matplotlib.dates as mdates; ax.xaxis.set_major_locator(mdates.DayLocator(interval=7)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b')); ax.set_xlabel(f'Date ({r.start.year})')
ax = axs[1]; x = np.linspace(0, 3, 300)
ax.plot(x, np.minimum(x, 1), color='#888888', ls=':', lw=1.0, label='bucket ($n \\to \\infty$)')
for n, cc, ls in [(4, C[5], '-'), (n_, C[3], '-'), (1, C[0], '--')]:
    ax.plot(x, curve(x, n), color=cc, ls=ls, lw=1.3 if n == n_ else 1.0, label=f'$n$ = {n:.2f}' + (' (fitted)' if n == n_ else '') if n != 1 and n != 4 else ('$n$ = 1 (curve number form)' if n == 1 else '$n$ = 4'))
ax.set_xlabel('Net rainfall / deficit,  $P_e/D$'); ax.set_ylabel('Rainfall retained / deficit,  $R/D$'); ax.set_xlim(0, 3); ax.set_ylim(0, 1.08); ax.legend(loc='lower right', fontsize=7)
panel_labels(axs, x=-0.14, y=1.03); save_for_journal(fig, 'out/Fig2_definitions'); plt.close(fig)
# ---------- Fig 3: observed retention curve, depletion classes, rain classes
e['Pe'] = (e.P - k_ * e.ET).clip(lower=0); e['cv'] = e['L_me_n and loss k*ET (2)']
fig, axs = new_figure('elsevier', 'double', height_mm=68, ncols=3, gridspec_kw=dict(wspace=0.36)); ax = axs[2]
ok = (e.D >= 10) & (e.Pe > 0.5); x = (e.Pe / e.D)[ok]; y = (e.Rs / e.D)[ok]; bins = np.logspace(-1.6, 1.0, 19)
b = pd.DataFrame(dict(x=x, y=y, b=pd.cut(x, bins))).groupby('b', observed=True).agg(x=('x', 'median'), y50=('y', 'mean'), y25=('y', lambda s: s.quantile(.25)), y75=('y', lambda s: s.quantile(.75)), n=('y', 'size')); b = b[b.n >= 50]
xx = np.logspace(-1.6, 1.0, 200); ax.fill_between(b.x, b.y25, b.y75, color=C[0], alpha=0.18, lw=0, label='obs., 25–75 %')
ax.plot(b.x, b.y50, 'o', ms=3.2, color=C[0], label='obs., mean'); ax.plot(xx, curve(xx, n_), color=C[3], lw=1.2, label=f'curve, $n$ = {n_:.2f}'); ax.plot(xx, curve(xx, 1), color='k', ls='--', lw=0.8, label='$n$ = 1'); ax.plot(xx, np.minimum(xx, 1), color='#888888', ls=':', lw=0.9, label='bucket')
ax.set_xscale('log'); ax.set_xlabel('Net rainfall / deficit,  $P_e/D$'); ax.set_ylabel('Rainfall retained / deficit,  $R/D$'); ax.set_ylim(0, 1.1); ax.set_xlim(0.025, 10); ax.legend(loc='upper left', fontsize=6, handlelength=1.3, labelspacing=0.22, borderaxespad=0.15, handletextpad=0.4)
ax = axs[1]; g = e[e.P >= 10].groupby('depcls', observed=True).agg(P=('P', 'sum'), o=('Rs', 'sum'), c=('cv', 'sum'), f=('f_fixed', 'sum')).reindex(['0-25', '25-50', '50-75', '75-100']); w = 0.38; xi = np.arange(4)
ax.bar(xi - w / 2, 100 * g.o / g.P, w, color=C[0], label='observed'); ax.bar(xi + w / 2, 100 * g.c / g.P, w, color=C[3], label='curve'); ax.plot([-0.5, 3.5], [100 * g.f.sum() / g.P.sum()] * 2, color='k', ls='--', lw=0.8, label='fixed share')
ax.set_xticks(xi); ax.set_xticklabels(['0–25', '25–50', '50–75', '75–100'], fontsize=6.5, rotation=30); ax.set_xlabel('Root zone depletion before rain (%)'); ax.set_ylabel('Rainfall retained (%)'); ax.set_ylim(0, 80); ax.legend(loc='upper left', fontsize=6.5)
ax = axs[0]; e['pc'] = pd.cut(e.P, [0, 5, 10, 20, 40, 80, 1000]); g = e.groupby('pc', observed=True).agg(P=('P', 'sum'), o=('Rs', 'sum'), c=('cv', 'sum'), r=('f_rule', 'sum')); xi = np.arange(6)
ax.bar(xi - w / 2, 100 * g.o / g.P, w, color=C[0], label='observed'); ax.bar(xi + w / 2, 100 * g.c / g.P, w, color=C[3], label='curve'); ax.plot(xi, 100 * g.r / g.P, 's--', ms=3, color='k', lw=0.8, label='$n$ = 1, no loss term')
ax.set_xticks(xi); ax.set_xticklabels(['1–5', '5–10', '10–20', '20–40', '40–80', '>80'], fontsize=6.5, rotation=35); ax.set_xlabel('Event rain (mm)'); ax.set_ylabel('Rainfall retained (%)'); ax.set_ylim(0, 118); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.legend(loc='upper right', fontsize=6.5)
panel_labels(axs, x=-0.2, y=1.03); save_for_journal(fig, 'out/Fig3_curve'); plt.close(fig)
