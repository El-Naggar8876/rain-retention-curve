"""Step 16b: Figures 5 (networks) and 6 (monthly formulas)."""
import sys, json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.makedirs('out', exist_ok=True)
sys.path.insert(0, 'style'); from fig_helpers import new_figure, panel_labels, save_for_journal, OKABE_ITO as C
plt.style.use('style/ahmed_pub.mplstyle')
fig, axs = new_figure('elsevier', 'double', height_mm=92, ncols=2, gridspec_kw=dict(wspace=0.46))
for ax, z in zip(axs, [100, 50]):
    L = json.load(open(f'../results/0-{z}cm/results_ladder.json'))['leave_one_network_out']; R = json.load(open(f'../results/0-{z}cm/results_final.json'))['by_network']
    ks = sorted(L, key=lambda k: L[k]['events']); y = np.arange(len(ks)); lim = -0.5
    for key, mk, kw, lab in [('fixed', 'x', dict(color='#777777', ms=4, mew=0.9), 'fixed share of rainfall'), ('balance', 'o', dict(mfc='w', mec=C[0], ms=4.2, mew=0.9), 'curve, simulated deficit'), ('measured', 'o', dict(color=C[3], ms=4.2), 'curve, measured deficit')]:
        v = np.array([L[k][key]['r2'] for k in ks]); ax.plot(np.maximum(v, lim), y, mk, ls='', label=lab, **kw, zorder=3)
        for vi, yi in zip(v, y):
            if vi < lim: ax.annotate('', (lim - 0.07, yi), (lim, yi), arrowprops=dict(arrowstyle='->', lw=0.6, color='#555555'))
    ax.set_yticks(y); ax.set_yticklabels([f"{k}  ({R[k]['stations']}; {L[k]['events']:,})" for k in ks], fontsize=6.5); ax.set_xlim(lim - 0.1, 1); ax.axvline(0, color='#aaaaaa', lw=0.5); ax.grid(axis='y', lw=0.25, color='#dddddd')
    ax.set_xlabel('$R^2$ on the left-out network'); ax.set_title(f'0–{z} cm', fontsize=8, loc='right', pad=2)
h, l = axs[1].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.045), frameon=False)
panel_labels(axs, x=-0.42, y=1.02); save_for_journal(fig, 'out/Fig5_networks'); plt.close(fig)
M = json.load(open('../results/0-100cm/results_monthly.json'))
fig, axs = new_figure('elsevier', 'double', height_mm=70, ncols=2, gridspec_kw=dict(wspace=0.30, width_ratios=[1.15, 1]))
ax = axs[0]; names = [('fixed80', 'Fixed\n80 %'), ('fao_aglw', 'FAO/\nAGLW'), ('tr21', 'USDA\nTR-21'), ('cropwat', 'CROPWAT'), ('c', 'Curve,\nsensor'), ('c_sf', 'Curve,\nwater\nbalance')]
xi = np.arange(len(names)); w = 0.38
a = [M['vs_fao25'][k if k not in ('c', 'c_sf') else {'c': 'c_f', 'c_sf': 'c_sf_f'}[k]]['rmse'] for k, _ in names]; b = [M['vs_storage'][k if k not in ('c', 'c_sf') else {'c': 'c_s', 'c_sf': 'c_sf'}[k]]['rmse'] for k, _ in names]
ax.bar(xi - w / 2, a, w, color=C[0], label='storage gain plus ET (FAO-25 form)'); ax.bar(xi + w / 2, b, w, color=C[1], label='storage gain only')
for x_, v in zip(np.r_[xi - w / 2, xi + w / 2], a + b): ax.text(x_, v + 0.6, f'{v:.0f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(xi); ax.set_xticklabels([n for _, n in names], fontsize=6.3); ax.set_ylabel('RMSE of monthly retention (mm)'); ax.set_ylim(0, 56); ax.legend(loc='upper right', fontsize=6.5, title='Observed quantity', title_fontsize=6.5)
ax = axs[1]; S = M['P50_by_soil_state']; ser = [('obs_fao25', 'observed', C[0]), ('cropwat', 'CROPWAT', '#999999'), ('tr21', 'TR-21', '#cccccc'), ('c_f', 'curve', C[3])]; w = 0.2
for i, (k, lab, cc) in enumerate(ser):
    v = [100 * S[h][k] / S[h]['P'] for h in ['dry half', 'wet half']]; ax.bar(np.arange(2) + (i - 1.5) * w, v, w, color=cc, label=lab, ec='k' if cc in ('#cccccc',) else 'none', lw=0.3)
    for x_, vv in zip(np.arange(2) + (i - 1.5) * w, v): ax.text(x_, vv + 1, f'{vv:.0f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"drier half\n(mean rain {S['dry half']['P']:.0f} mm)", f"wetter half\n(mean rain {S['wet half']['P']:.0f} mm)"]); ax.set_ylabel('Monthly rainfall retained (%)'); ax.set_ylim(0, 118); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_xlabel('Root zone before the rains of the month')
ax.legend(loc='upper center', ncol=4, fontsize=6.5, columnspacing=0.9, handlelength=1.2)
panel_labels(axs, x=-0.14, y=1.03); save_for_journal(fig, 'out/Fig6_monthly'); plt.close(fig)
