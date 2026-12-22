"""Step 8: daily tables from the ISMN archive, read straight from the zip (nothing is unzipped).
One csv per station in <out>/<network>/. Only values with ISMN quality flag G are used. Days are local standard time
(UTC shifted by longitude / 15 h). Soil moisture: daily mean per depth (sensors at the same depth averaged);
rain: daily sum; air temperature: daily mean, max, min; soil temperature at the shallowest depth: daily mean.
Stations already done are skipped, so the script can be run again until a network is complete.
Usage: python 08_ismn_daily.py <zip> <inventory.csv> <out dir> <network> [seconds]"""
import sys, os, io, time, zipfile, collections, datetime as dt
import numpy as np, pandas as pd
from multiprocessing import Pool
ZIP, INV, OUT, NET = sys.argv[1:5]; BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 140
T0 = time.time(); VARS = ('sm', 'ts', 'ta', 'p')
def daily(z, name, off, how):
    d = pd.read_csv(io.BytesIO(z.read(name)), sep=' ', skiprows=1, header=None, usecols=[0, 1, 2, 3], dtype={0: str, 1: str, 2: float, 3: str}, engine='c')
    if d.empty: return None
    codes, uniq = pd.factorize(d[0])
    ordn = np.array([dt.date(int(u[:4]), int(u[5:7]), int(u[8:10])).toordinal() for u in uniq])
    hour = d[1].str.slice(0, 2).astype(int).to_numpy()
    day = ordn[codes] + (hour + off) // 24
    good = d[3].str.startswith('G').to_numpy() & np.isfinite(d[2].to_numpy())
    if not good.any(): return None
    d0 = day.min(); n_all = np.bincount(day - d0); k = (day - d0)[good]; v = d[2].to_numpy()[good]
    n = np.bincount(k, minlength=len(n_all)); s = np.bincount(k, weights=v, minlength=len(n_all))
    full = np.bincount(n_all[n_all > 0]).argmax()                    # usual number of records per day
    idx = np.arange(len(n_all)) + d0
    if how == 'sum':
        ok = n >= 0.8 * full; out = pd.DataFrame({'v': np.where(ok, s, np.nan)}, index=idx)
    else:
        ok = n >= 0.5 * full; out = pd.DataFrame({'v': np.where(ok, s / np.maximum(n, 1), np.nan)}, index=idx)
        if how == 'temp':
            mx = pd.Series(v).groupby(k).max().reindex(range(len(n_all))); mn = pd.Series(v).groupby(k).min().reindex(range(len(n_all)))
            out['mx'] = np.where(ok, mx.to_numpy(), np.nan); out['mn'] = np.where(ok, mn.to_numpy(), np.nan)
    return out.dropna(how='all')
def station(job):
    stn, files = job
    dest = os.path.join(OUT, NET, stn.replace('/', '_') + '.csv')
    if os.path.exists(dest): return stn, 'skip'
    z = zipfile.ZipFile(ZIP); cols = collections.defaultdict(list); lat = lon = None
    for name in files:
        p = name.split('/')[-1][:-4].split('_'); k = next(j for j, t in enumerate(p) if t in VARS); var = p[k]; d1 = float(p[k + 1]); d2 = float(p[k + 2])
        if lat is None:
            with z.open(name) as fh: h = fh.readline().decode().split()
            lat, lon = float(h[-6]), float(h[-5])
        off = int(round(lon / 15.0))
        x = daily(z, name, off, 'sum' if var == 'p' else ('temp' if var == 'ta' else 'mean'))
        if x is None: continue
        if var == 'sm': cols[f'sm_{50 * (d1 + d2):.1f}'].append(x['v'])
        elif var == 'p': cols['P'].append(x['v'])
        elif var == 'ta': cols['T'].append(x['v']); cols['Tmax'].append(x['mx']); cols['Tmin'].append(x['mn'])
        else: cols[f'ts_{50 * (d1 + d2):.1f}'].append(x['v'])
    if 'P' not in cols or not any(c.startswith('sm_') for c in cols): return stn, 'empty'
    df = pd.DataFrame({c: pd.concat(v, axis=1).mean(axis=1) for c, v in cols.items()}).sort_index()
    ts = sorted([c for c in df if c.startswith('ts_')], key=lambda c: float(c[3:]))
    keep = ['P'] + [c for c in ('T', 'Tmax', 'Tmin') if c in df] + sorted([c for c in df if c.startswith('sm_')], key=lambda c: float(c[3:]))
    o = df[keep].copy(); o['ts_top'] = df[ts[0]] if ts else np.nan
    o.insert(0, 'date', [dt.date.fromordinal(int(i)).isoformat() for i in o.index]); o.insert(1, 'lat', lat); o.insert(2, 'lon', lon)
    os.makedirs(os.path.dirname(dest), exist_ok=True); o.round(4).to_csv(dest + '.tmp', index=False); os.replace(dest + '.tmp', dest)
    return stn, len(o)
if __name__ == '__main__':
    inv = pd.read_csv(INV); want = set(inv[(inv.network == NET) & (inv.usable == 1)].station.astype(str))
    z = zipfile.ZipFile(ZIP); jobs = collections.defaultdict(list)
    for n in z.namelist():
        q = n.split('/')
        if q[0] == NET and len(q) == 3 and q[1] in want and n.endswith('.stm') and any(f'_{v}_' in q[2] for v in VARS): jobs[q[1]].append(n)
    todo = [(s, f) for s, f in sorted(jobs.items()) if not os.path.exists(os.path.join(OUT, NET, s.replace('/', '_') + '.csv'))]
    print(NET, len(jobs), 'stations wanted;', len(todo), 'to do'); done = 0
    with Pool(4) as pool:
        for stn, res in pool.imap_unordered(station, todo):
            done += 1
            if time.time() - T0 > BUDGET: pool.terminate(); print('time budget reached'); break
    print('done this run:', done, '| files now:', len(os.listdir(os.path.join(OUT, NET))) if os.path.isdir(os.path.join(OUT, NET)) else 0, '| seconds', round(time.time() - T0))
