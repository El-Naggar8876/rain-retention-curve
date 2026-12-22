"""Step 13: which form of the retention curve? All fitted on training stations, scored on left-out stations (same 5 folds).
Forms: R = D*x/(1+x^n)^(1/n) with x = Pe/D and Pe = rain after an initial loss.
Usage: python 13_model_ladder.py <result dir of step 12>"""
import sys, json, numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar
out = sys.argv[1]; e = pd.read_csv(f'{out}/events_final.csv.gz', parse_dates=['start'])
P, D, ET, R, Dm, fold = (e[c].to_numpy(float) for c in ['P', 'D', 'ET', 'Rs', 'Dm', 'fold']); net = e.net.to_numpy()
def curve(Pe, C, n=1.0):
    C = np.maximum(C, 1e-6); x = np.maximum(Pe, 0) / C; return C * x / (1 + x ** n) ** (1 / n)
def met(o, p):
    return dict(r2=round(float(1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)), 6), rmse=round(float(np.sqrt(np.mean((p - o) ** 2))), 6), bias=round(float(np.mean(p - o)), 6))
forms = {  # name: (function of (q, P, ET, D), start values)
 'rule (no fitted number)':            (lambda q, P, E, D: curve(P, D), []),
 'CN classic Ia=0.2S, S=D':            (lambda q, P, E, D: curve(P - 0.2 * D, D), []),
 'CN Ia=0.05S, S=D':                   (lambda q, P, E, D: curve(P - 0.05 * D, D), []),
 'CN Ia=lambda*S (1 number)':          (lambda q, P, E, D: curve(P - abs(q[0]) * D, D), [0.1]),
 'n=1, constant loss a mm (1)':        (lambda q, P, E, D: curve(P - abs(q[0]), D), [3.0]),
 'n=1, loss k*ET (1)':                 (lambda q, P, E, D: curve(P - abs(q[0]) * E, D), [0.5]),
 'shape n only (1)':                   (lambda q, P, E, D: curve(P, D, max(q[0], 0.2)), [1.0]),
 'n and constant loss a (2)':          (lambda q, P, E, D: curve(P - abs(q[1]), D, max(q[0], 0.2)), [1.5, 3.0]),
 'n and loss k*ET (2)':                (lambda q, P, E, D: curve(P - abs(q[1]) * E, D, max(q[0], 0.2)), [1.5, 0.5]),
 'n, k*ET and room scale s (3)':       (lambda q, P, E, D: curve(P - abs(q[1]) * E, abs(q[2]) * D, max(q[0], 0.2)), [1.5, 0.5, 1.0]),
 'bucket with loss k*ET (1)':          (lambda q, P, E, D: np.minimum(np.maximum(P - abs(q[0]) * E, 0), D), [0.5]),
}
res = {}
for room, Dx in [('measured room', D), ('water-balance room', Dm)]:
    res[room] = {}
    for name, (f, x0) in forms.items():
        p = np.full(len(e), np.nan); qs = []
        for k in range(5):
            tr, te = fold != k, fold == k
            if x0:
                q = minimize(lambda q: np.mean((f(q, P[tr], ET[tr], Dx[tr]) - R[tr]) ** 2), x0, method='Nelder-Mead').x; qs.append([round(abs(float(v)), 4) for v in q])
            else: q = []
            p[te] = f(q, P[te], ET[te], Dx[te])
        res[room][name] = dict(**met(R, p), **{'P10': met(R[P >= 10], p[P >= 10])}, params=qs); e[f'L_{room[:2]}_{name}'] = p
        print(f"{room:18s} {name:32s} R2 {res[room][name]['r2']:.3f} RMSE {res[room][name]['rmse']:5.2f} bias {res[room][name]['bias']:5.2f} | P>=10: {res[room][name]['P10']['r2']:.3f} | {qs}")
# final curve: parameters fitted on all stations, on USCRN only, and with each network left out
f2 = lambda Pt, Et, Dt, Rt: [abs(float(v)) for v in minimize(lambda q: np.mean((curve(Pt - abs(q[1]) * Et, Dt, max(q[0], 0.2)) - Rt) ** 2), [1.5, 0.5], method='Nelder-Mead').x]
res['params_all'] = dict(measured=[round(v, 3) for v in f2(P, ET, D, R)], balance=[round(v, 3) for v in f2(P, ET, Dm, R)])
u = net == 'USCRN'; qu, qum = f2(P[u], ET[u], D[u], R[u]), f2(P[u], ET[u], Dm[u], R[u])
res['fit_USCRN_test_others'] = dict(params_measured=[round(v, 3) for v in qu], params_balance=[round(v, 3) for v in qum], measured=met(R[~u], curve(P[~u] - qu[1] * ET[~u], D[~u], qu[0])), balance=met(R[~u], curve(P[~u] - qum[1] * ET[~u], Dm[~u], qum[0])))
lo = {}
for k in pd.unique(net):
    i = net == k; q, qm = f2(P[~i], ET[~i], D[~i], R[~i]), f2(P[~i], ET[~i], Dm[~i], R[~i]); a = np.sum(P[~i] * R[~i]) / np.sum(P[~i] ** 2)
    lo[k] = dict(events=int(i.sum()), params=[round(v, 2) for v in q], measured=met(R[i], curve(P[i] - q[1] * ET[i], D[i], q[0])), balance=met(R[i], curve(P[i] - qm[1] * ET[i], Dm[i], qm[0])), fixed=met(R[i], a * P[i]), rule=met(R[i], curve(P[i], D[i])),
                 own=[round(v, 2) for v in f2(P[i], ET[i], D[i], R[i])])
    print(f"{k:10s} n {i.sum():6d} LONO params {lo[k]['params']} own {lo[k]['own']} measured {lo[k]['measured']} balance {lo[k]['balance']['r2']} fixed {lo[k]['fixed']['r2']}")
res['leave_one_network_out'] = lo
# bootstrap of the parameters by station
rng = np.random.default_rng(1); sts = e.station.to_numpy(); us = np.unique(sts); idx = {s: np.flatnonzero(sts == s) for s in us}; bs = []
for b in range(1000):
    ii = np.concatenate([idx[s] for s in rng.choice(us, len(us))]); bs.append(f2(P[ii], ET[ii], D[ii], R[ii]))
bs = np.array(bs); res['params_bootstrap_ci95'] = dict(n=[round(float(v), 2) for v in np.percentile(bs[:, 0], [2.5, 97.5])], k=[round(float(v), 2) for v in np.percentile(bs[:, 1], [2.5, 97.5])])
print(res['params_all'], res['fit_USCRN_test_others'], res['params_bootstrap_ci95'])
# kept by rain class with the final curve (cross-validated)
e['f2'] = e['L_me_n and loss k*ET (2)']; print(e.groupby(pd.cut(e.P, [0, 5, 10, 20, 40, 80, 1000]), observed=True).apply(lambda g: pd.Series(dict(obs=g.Rs.sum() / g.P.sum(), curve=g.f2.sum() / g.P.sum(), rule=g.f_rule.sum() / g.P.sum())), include_groups=False).round(3).T.to_string())
json.dump(res, open(f'{out}/results_ladder.json', 'w'), indent=1); e.to_csv(f'{out}/events_final.csv.gz', index=False)
