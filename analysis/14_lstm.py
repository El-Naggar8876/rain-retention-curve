"""Step 14: LSTM benchmark (plan section 8). One run = one variant, one lookback, one hidden size, given folds and seeds.
Inputs per day: rain, reference ET, air temperature, flag 'day belongs to the event'. Window ends on the last rain day.
Sensor variant: the measured room before the rain and the station storage range are added as static inputs.
Output: share of the event rain kept (sigmoid), times P, so predictions stay within 0..P like all other models.
Usage: python 14_lstm.py <res dir> <daily parquet> <variant sf|sensor> <L> <H> <folds e.g. 0,1> <seeds e.g. 1,2,3> <tag>"""
import sys, os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
res, daily, variant, L, H, folds, seeds, tag = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), [int(x) for x in sys.argv[6].split(',')], [int(x) for x in sys.argv[7].split(',')], sys.argv[8]
torch.set_num_threads(1); os.makedirs(f'{res}/lstm', exist_ok=True)
e = pd.read_csv(f'{res}/events_final.csv.gz', parse_dates=['start', 'end'], usecols=['station', 'start', 'end', 'P', 'Rs', 'D', 'range', 'fold'])
cache = f'{res}/lstm/windows_{L}.npz'
if os.path.exists(cache): X = np.load(cache)['X']
else:
    d = pd.read_parquet(daily, columns=['station_name', 'date', 'P_CALC', 'ETref', 'T_HR_AVG']).sort_values(['station_name', 'date'])
    X = np.zeros((len(e), L, 4), np.float32)
    for name, g in d.groupby('station_name', sort=False):
        ev = e[e.station == name]
        if ev.empty: continue
        P = np.clip(g.P_CALC.fillna(0).to_numpy(np.float32), 0, 300); ET = g.ETref.fillna(g.ETref.mean()).to_numpy(np.float32); T = g.T_HR_AVG.fillna(g.T_HR_AVG.mean()).to_numpy(np.float32)
        A = np.stack([np.log1p(P) / 3, ET / 5, T / 20], 1); A = np.vstack([np.zeros((L, 3), np.float32), A])        # padding before the record starts
        pos = pd.Series(np.arange(len(g)), index=g.date.to_numpy()); iend = pos.reindex(ev.end.to_numpy()).to_numpy() + L; ist = pos.reindex(ev.start.to_numpy()).to_numpy() + L
        for row, a, b in zip(ev.index.to_numpy(), ist, iend):
            X[row, :, :3] = A[b - L + 1:b + 1]; X[row, L - (b - a) - 1:, 3] = 1.0
    np.savez_compressed(cache, X=X)
P = e.P.to_numpy(np.float32); y = e.Rs.to_numpy(np.float32); fold = e.fold.to_numpy(); st = e.station.to_numpy()
S = np.stack([e.D.to_numpy(np.float32) / 100, e['range'].to_numpy(np.float32) / 150], 1) if variant == 'sensor' else np.zeros((len(e), 0), np.float32)
class Net(nn.Module):
    def __init__(s, ns):
        super().__init__(); s.l = nn.LSTM(4 + ns, H, batch_first=True); s.h = nn.Sequential(nn.Linear(H + ns + 1, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, st_, p):
        if st_.shape[1]: x = torch.cat([x, st_[:, None, :].expand(-1, x.shape[1], -1)], 2)
        o, _ = s.l(x); return torch.sigmoid(s.h(torch.cat([o[:, -1], st_, torch.log1p(p)[:, None] / 3], 1))[:, 0]) * p
Xt, St, Pt, yt = torch.from_numpy(X), torch.from_numpy(S), torch.from_numpy(P), torch.from_numpy(y)
def predict(m, idx):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 4096): j = idx[i:i + 4096]; out.append(m(Xt[j], St[j], Pt[j]))
    return torch.cat(out).numpy()
log = []
for f in folds:
    te = np.flatnonzero(fold == f); trs = np.unique(st[fold != f]); rng = np.random.default_rng(100 + f); val_st = set(rng.choice(trs, int(0.15 * len(trs)), replace=False))
    isval = np.array([s in val_st for s in st]); va = np.flatnonzero((fold != f) & isval); tr = np.flatnonzero((fold != f) & ~isval)
    for seed in seeds:
        dest = f'{res}/lstm/pred_{variant}_L{L}_H{H}_f{f}_s{seed}.npy'
        if os.path.exists(dest): continue
        torch.manual_seed(seed); m = Net(S.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=2e-3); best, bad, t0 = (1e9, None), 0, time.time(); g = torch.Generator().manual_seed(seed)
        for ep in range(40):
            m.train(); perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=g)]
            for i in range(0, len(perm), 512):
                j = perm[i:i + 512]; opt.zero_grad(); loss = ((m(Xt[j], St[j], Pt[j]) - yt[j]) ** 2).mean(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            v = float(np.mean((predict(m, va) - y[va]) ** 2))
            if v < best[0] - 1e-3: best, bad = (v, {k: t.clone() for k, t in m.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= 4: break
        m.load_state_dict(best[1]); p = predict(m, te); np.save(dest, np.stack([te, p]))
        r = dict(variant=variant, L=L, H=H, fold=f, seed=seed, epochs=ep + 1, val_rmse=round(best[0] ** 0.5, 3), test_rmse=round(float(np.sqrt(np.mean((p - y[te]) ** 2))), 3), minutes=round((time.time() - t0) / 60, 1)); log.append(r); print(r, flush=True)
        json.dump(log, open(f'{res}/lstm/log_{tag}.json', 'w'))
