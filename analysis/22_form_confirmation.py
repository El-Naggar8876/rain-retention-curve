"""Step 22 (plan step D, 21 Dec 2026): is the form of the curve confirmed on stations that took no part in choosing it?
(a) Nested test: for each of the 5 station folds, the form is chosen on the training stations only (inner 5 station folds),
    fitted on them, and scored on the left-out stations. Rule fixed before the run: lowest inner RMSE; a form with fewer
    fitted numbers is taken when its inner RMSE is within 1 % of the best.
(b) Network test: form chosen and fitted on USCRN stations only, scored on all other networks.
(c) Monthly FAO-25 construction chosen on training stations only (two candidates), scored on left-out stations.
Usage: python 22_form_confirmation.py <result dir of step 12/13>"""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
out = sys.argv[1]; e = pd.read_csv(f'{out}/events_final.csv.gz', parse_dates=['start'])
P, D, ET, R, Dm, fold, Rf = (e[c].to_numpy(float) for c in ['P', 'D', 'ET', 'Rs', 'Dm', 'fold', 'R']); net = e.net.to_numpy(); st = e.station.to_numpy()
def curve(Pe, C, n=1.0):
    C = np.maximum(C, 1e-6); x = np.maximum(Pe, 0) / C; return C * x / (1 + x ** n) ** (1 / n)
def met(o, p): return dict(n=int(len(o)), r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 6), rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 6), bias=round(float(np.mean(p - o)), 6))
forms = {
 'rule (no fitted number)':      (lambda q, P, E, D: curve(P, D), []),
 'CN classic Ia=0.2S, S=D':      (lambda q, P, E, D: curve(P - 0.2 * D, D), []),
 'CN Ia=0.05S, S=D':             (lambda q, P, E, D: curve(P - 0.05 * D, D), []),
 'CN Ia=lambda*S (1 number)':    (lambda q, P, E, D: curve(P - abs(q[0]) * D, D), [0.1]),
 'n=1, constant loss a mm (1)':  (lambda q, P, E, D: curve(P - abs(q[0]), D), [3.0]),
 'n=1, loss k*ET (1)':           (lambda q, P, E, D: curve(P - abs(q[0]) * E, D), [0.5]),
 'shape n only (1)':             (lambda q, P, E, D: curve(P, D, max(q[0], 0.2)), [1.0]),
 'n and constant loss a (2)':    (lambda q, P, E, D: curve(P - abs(q[1]), D, max(q[0], 0.2)), [1.5, 3.0]),
 'n and loss k*ET (2)':          (lambda q, P, E, D: curve(P - abs(q[1]) * E, D, max(q[0], 0.2)), [1.5, 0.5]),
 'n, k*ET and room scale s (3)': (lambda q, P, E, D: curve(P - abs(q[1]) * E, abs(q[2]) * D, max(q[0], 0.2)), [1.5, 0.5, 1.0]),
 'bucket with loss k*ET (1)':    (lambda q, P, E, D: np.minimum(np.maximum(P - abs(q[0]) * E, 0), D), [0.5]),
}
def fit(name, i, Dx):
    f, x0 = forms[name]
    return minimize(lambda q: np.mean((f(q, P[i], ET[i], Dx[i]) - R[i]) ** 2), x0, method='Nelder-Mead').x if x0 else []
def choose(i, Dx):
    """inner station folds on the events i; returns chosen form and the table of inner RMSE"""
    idx = np.flatnonzero(i); sse = {k: 0.0 for k in forms}
    for tr, te in GroupKFold(5).split(idx, groups=st[idx]):
        a, b = idx[tr], idx[te]
        for name, (f, x0) in forms.items():
            sse[name] += float(np.sum((f(fit(name, a, Dx), P[b], ET[b], Dx[b]) - R[b]) ** 2))
    rm = {k: (v / len(idx)) ** 0.5 for k, v in sse.items()}; best = min(rm.values())
    ok = [k for k in forms if rm[k] <= 1.01 * best]; pick = min(ok, key=lambda k: (len(forms[k][1]), rm[k]))
    return pick, {k: round(v, 4) for k, v in rm.items()}
res = {}
for room, Dx in [('measured deficit', D), ('water-balance deficit', Dm)]:
    p = np.full(len(e), np.nan); picks = []; tabs = []
    for k in range(5):
        tr, te = fold != k, fold == k; name, tab = choose(tr, Dx); q = fit(name, np.flatnonzero(tr), Dx)
        p[te] = forms[name][0](q, P[te], ET[te], Dx[te]); picks.append(dict(fold=k, chosen=name, params=[round(abs(float(v)), 3) for v in q])); tabs.append(tab); print(room, k, name, picks[-1]['params'], flush=True)
    u = net == 'USCRN'; name_u, tab_u = choose(u, Dx); qu = fit(name_u, np.flatnonzero(u), Dx)
    res[room] = dict(nested=met(R, p), nested_P10=met(R[P >= 10], p[P >= 10]), chosen=picks, inner_rmse=tabs,
                     uscrn=dict(chosen=name_u, params=[round(abs(float(v)), 3) for v in qu], inner_rmse=tab_u, other_networks=met(R[~u], forms[name_u][0](qu, P[~u], ET[~u], Dx[~u]))))
    e[f'nested_{room[:5]}'] = p; print(room, res[room]['nested'], res[room]['uscrn']['chosen'], res[room]['uscrn']['other_networks'], flush=True)
# (c) monthly FAO-25 construction, chosen on training stations
mo = pd.read_csv(f'{out}/monthly.csv'); mo['ym'] = mo.ym.astype(str); e['ym'] = e.start.dt.to_period('M').astype(str); keep = set(zip(mo.station, mo.ym)); inm = np.array([(s, y) in keep for s, y in zip(e.station, e.ym)])
A = np.full(len(e), np.nan); B = np.full(len(e), np.nan); name2 = 'n and loss k*ET (2)'
for k in range(5):
    tr, te = np.flatnonzero(fold != k), fold == k; q = fit(name2, tr, D); A[te] = np.minimum(P[te], forms[name2][0](q, P[te], ET[te], D[te]) + ET[te]); B[te] = np.minimum(P[te], curve(P[te], D[te] + ET[te]))
e['A'], e['B'] = A, B; g = e[inm].groupby(['station', 'ym']).agg(obs=('R', 'sum'), A=('A', 'sum'), B=('B', 'sum'), fold=('fold', 'first')).reset_index(); pm = np.full(len(g), np.nan); ch = []
# the choice between A and B for a left-out fold uses station-months of the other folds (their predictions come from curves not fitted on them)
for k in range(5):
    tr, te = (g.fold != k).to_numpy(), (g.fold == k).to_numpy(); ra, rb = (np.sqrt(np.mean((g[c][tr] - g.obs[tr]) ** 2)) for c in 'AB'); c = 'A' if ra <= rb else 'B'; ch.append(dict(fold=k, chosen='storage gain + ET0' if c == 'A' else 'curve on deficit + ET0', rmse_A=round(float(ra), 3), rmse_B=round(float(rb), 3))); pm[te] = g[c][te]
res['monthly_fao25'] = dict(nested=met(g.obs.to_numpy(), pm), A=met(g.obs.to_numpy(), g.A.to_numpy()), B=met(g.obs.to_numpy(), g.B.to_numpy()), chosen=ch)
print(res['monthly_fao25']); json.dump(res, open(f'{out}/results_form_confirmation.json', 'w'), indent=1)
