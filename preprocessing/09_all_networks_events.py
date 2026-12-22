"""Step 9: rain events for all networks together (NOAA USCRN official files + ISMN daily tables of step 8).
Storage is integrated over 0-Z cm from whatever sensor depths a station has (layer limits half-way between sensors).
Reference ET: Hargreaves-Samani from daily max/min air temperature and latitude (ISMN has no radiation).
Writes the same files as step 1, so steps 2, 3 and 6 run unchanged.
Usage: python 09_all_networks_events.py <ismn daily dir> <noaa parquet> <out dir> <Z cm>"""
import sys, glob, os, numpy as np, pandas as pd
DAILY, NOAA, OUT, Z = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); os.makedirs(OUT, exist_ok=True)
WET, GAP, LAG = 1.0, 1, 2
def weights(depths, z):
    d = np.array(depths, float); b = np.r_[0, (d[:-1] + d[1:]) / 2, max(d[-1] + (d[-1] - d[-2]) / 2, z) if len(d) > 1 else z]
    lo, hi = np.clip(b[:-1], 0, z), np.clip(b[1:], 0, z); return (hi - lo) * 10.0            # mm of soil per sensor
def hargreaves(T, Tx, Tn, lat, doy):
    phi = np.radians(lat); dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365); dl = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dl), -1, 1))
    Ra = 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dl) + np.cos(phi) * np.cos(dl) * np.sin(ws))
    return (0.0023 * (T + 17.8) * np.sqrt(np.clip(Tx - Tn, 0, None)) * Ra * 0.408).clip(lower=0)
def prep(name, g, lat, lon, smcols, depths):
    """g: daily frame with date, P, T, Tmax, Tmin, ts_top and soil moisture columns."""
    if max(depths) < 0.8 * Z or len(depths) < 3: return None
    g = g.set_index('date').asfreq('D').reset_index()
    w = weights(depths, Z); use = [c for c, wi in zip(smcols, w) if wi > 0]; wu = w[w > 0]
    sm = g[use].where((g[use] > 0) & (g[use] <= 0.7))
    w35 = weights(depths, 35.0); u35 = [c for c, wi in zip(smcols, w35) if wi > 0]
    o = pd.DataFrame(dict(station_name=name, date=g['date'], P_CALC=g['P'], S100=(sm * wu).sum(axis=1, skipna=False),
                          S35=(g[u35].where((g[u35] > 0) & (g[u35] <= 0.7)) * w35[w35 > 0]).sum(axis=1, skipna=False),
                          T_HR_AVG=g['T'], LATITUDE=lat, LONGITUDE=lon))
    o['ETref'] = hargreaves(g['T'], g['Tmax'], g['Tmin'], lat, g['date'].dt.dayofyear)
    o['frozen'] = (g['ts_top'] < 2) | (g['T'] < 1)
    return o
parts = []
for f in sorted(glob.glob(f'{DAILY}/*/*.csv')):
    net = f.split('/')[-2]; g = pd.read_csv(f, parse_dates=['date'])
    if 'Tmax' not in g: continue
    smc = sorted([c for c in g if c.startswith('sm_')], key=lambda c: float(c[3:]))
    o = prep(f'{net}:{os.path.basename(f)[:-4]}', g, g.lat.iloc[0], g.lon.iloc[0], smc, [float(c[3:]) for c in smc])
    if o is not None: parts.append(o)
n = pd.read_parquet(NOAA)
for name, g in n.groupby('station_name', sort=False):
    g = g.rename(columns={'P_CALC': 'P', 'T_HR_AVG': 'T', 'T_MAX': 'Tmax', 'T_MIN': 'Tmin', 'SOIL_TEMP_5': 'ts_top'})
    smc = [f'SOIL_MOISTURE_{k}' for k in (5, 10, 20, 50, 100)]
    if g[smc].notna().all(axis=1).sum() < 200: continue
    o = prep(f'USCRN:{name}', g, g.LATITUDE.iloc[0], g.LONGITUDE.iloc[0], smc, [5, 10, 20, 50, 100])
    if o is not None: parts.append(o)
d = pd.concat(parts, ignore_index=True); d.to_parquet(f'{OUT}/daily_all.parquet', index=False)
ev, mon = [], []
for name, g in d.groupby('station_name', sort=False):
    g = g.reset_index(drop=True); n_ = len(g)
    P = g['P_CALC'].to_numpy(float); S = g['S100'].to_numpy(float); S35 = g['S35'].to_numpy(float)
    ET = g['ETref'].to_numpy(float); fr = g['frozen'].fillna(False).to_numpy(bool); dates = g['date'].to_numpy(); T = g['T_HR_AVG'].to_numpy(float)
    wet = np.nan_to_num(P, nan=0.0) >= WET; i = 0
    while i < n_:
        if not wet[i]: i += 1; continue
        a = b = i; j = i + 1
        while j < n_:
            if wet[j]: b = j; j += 1
            elif j - b <= GAP: j += 1
            else: break
        pre, post = a - 1, b + LAG; i = b + 1
        if pre < 0 or post >= n_ or wet[b + 1:post + 1].any(): continue
        win = slice(a, post + 1)
        ok = np.isfinite([S[pre], S[post], S35[pre], S35[post]]).all() and np.isfinite(P[win]).all() and np.isfinite(ET[win]).all() and not fr[pre:post + 1].any()
        ev.append(dict(station=name, start=dates[a], end=dates[b], ndays=b - a + 1, ok=bool(ok), P=np.nansum(P[win]), Pmax=np.nanmax(P[a:b + 1]),
                       ET=np.nansum(ET[win]), S0=S[pre], S1=S[post], S0_35=S35[pre], S1_35=S35[post], T=np.nanmean(T[win]) if np.isfinite(T[win]).any() else np.nan))
    g['ym'] = g['date'].dt.to_period('M')
    m = g.groupby('ym').agg(P=('P_CALC', 'sum'), ET=('ETref', 'sum'), nP=('P_CALC', 'count'), nd=('date', 'size')).reset_index(); m['station'] = name; mon.append(m)
ev = pd.DataFrame(ev); ev.to_csv(f'{OUT}/events_all.csv', index=False); pd.concat(mon).to_csv(f'{OUT}/monthly_weather.csv', index=False)
st = d.groupby('station_name').agg(lat=('LATITUDE', 'first'), lon=('LONGITUDE', 'first')).reset_index().rename(columns={'station_name': 'station'}); st['network'] = st.station.str.split(':').str[0]
st.to_csv(f'{OUT}/stations_all.csv', index=False)
u = ev[ev.ok]; print(d.station_name.nunique(), 'stations with a profile to', Z, 'cm;', len(ev), 'events;', len(u), 'usable at', u.station.nunique(), 'stations')
print(u.assign(net=u.station.str.split(':').str[0]).groupby('net').agg(stations=('station', 'nunique'), events=('P', 'size')).sort_values('events', ascending=False).to_string())
