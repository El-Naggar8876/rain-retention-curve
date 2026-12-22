"""Step 25: Figure 7, irrigated sites (New Zealand pivot plots and Bushland weighing lysimeters). Curve not refitted."""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.makedirs('out', exist_ok=True)
sys.path.insert(0, 'style'); from fig_helpers import new_figure, panel_labels, save_for_journal, OKABE_ITO as C
plt.style.use('style/ahmed_pub.mplstyle')
nz = pd.read_csv('../results/irrigated/nz_events.csv'); bu = pd.read_csv('../results/irrigated/bushland_events.csv'); B = json.load(open('../results/irrigated/results_bushland.json'))
fig = plt.figure(figsize=(190 / 25.4, 74 / 25.4)); W_, H_ = 190.0, 74.0; side = 46.0; axs = [fig.add_axes([x0 / W_, 13.0 / H_, side / W_, side / H_]) for x0 in (14.0, 77.0, 140.0)]
grey, red, blue = '#8a8a8a', C[5], C[4]
ax = axs[0]; r, i = nz[nz.irr <= 0], nz[nz.irr > 0]
ax.plot(r.pred, r.R, 'o', ms=2.6, mfc='none', mec=grey, mew=0.5, label=f'rain only (n = {len(r)})'); ax.plot(i.pred, i.R, 'o', ms=3.0, color=red, mew=0, label=f'with irrigation (n = {len(i)})')
m = 62; ax.plot([0, m], [0, m], color='k', lw=0.6); ax.set_xlim(0, m); ax.set_ylim(0, m); ax.set_xlabel('Predicted storage gain (mm)'); ax.set_ylabel('Measured storage gain (mm)'); ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0, labelspacing=0.25)
ax = axs[1]; r, i = bu[bu.kind == 'rain only'], bu[bu.kind == 'irrigation only']
ax.plot(r.curve100, r.R, 'o', ms=2.2, mfc='none', mec=grey, mew=0.4, label=f'rain only (n = {len(r):,})', rasterized=True); ax.plot(i.curve100, i.R, 'o', ms=2.2, color=red, mew=0, alpha=0.75, label=f'irrigation only (n = {len(i)})', rasterized=True)
m = 125; ax.plot([0, m], [0, m], color='k', lw=0.6); ax.set_xlim(0, m); ax.set_ylim(0, m); ax.set_xlabel('Predicted storage gain (mm)'); ax.set_ylabel('Measured storage gain (mm)'); ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=6.5, handletextpad=0.2, borderaxespad=0, labelspacing=0.25)
ax = axs[2]; ks = ['rain only', 'rain and irrigation', 'irrigation only']; x = np.arange(3); w = 0.36
ax.bar(x - w / 2, [100 * B[k]['kept_obs'] for k in ks], w, color=blue, label='measured'); ax.bar(x + w / 2, [100 * B[k]['kept_curve'] for k in ks], w, color='#d9d9d9', edgecolor='#555555', lw=0.5, label='retention curve')
ax.set_xticks(x); ax.set_xticklabels(['rain\nonly', 'rain +\nirrigation', 'irrigation\nonly'], fontsize=6.5); ax.set_xlim(-0.7, 2.7); ax.set_ylabel('Water input found in storage (%)'); ax.set_ylim(0, 80); ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.01), frameon=False, fontsize=6.5, ncol=1, borderaxespad=0, labelspacing=0.25)
for xi, k in zip(x, ks): ax.text(xi, max(100 * B[k]['kept_obs'], 100 * B[k]['kept_curve']) + 1.5, f"{B['ET_ratio'][k]:.2f}", ha='center', va='bottom', fontsize=6.3, color='k')
panel_labels(axs, x=-0.26, y=1.2); save_for_journal(fig, 'out/Fig7_irrigated'); print('ok')
