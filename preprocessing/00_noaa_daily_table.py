"""Step 0: one daily table from the official NOAA USCRN daily01 snapshot (zip of station-year text files).
Columns are named as in the first test so that steps 1 to 6 run unchanged. Days are local standard time days."""
import sys, io, zipfile, numpy as np, pandas as pd
zpath, outp = sys.argv[1], sys.argv[2]
cols = ['WBANNO', 'LST_DATE', 'CRX_VN', 'LONGITUDE', 'LATITUDE', 'T_DAILY_MAX', 'T_DAILY_MIN', 'T_DAILY_MEAN', 'T_DAILY_AVG', 'P_DAILY_CALC',
        'SOLARAD_DAILY', 'SUR_TEMP_DAILY_TYPE', 'SUR_TEMP_DAILY_MAX', 'SUR_TEMP_DAILY_MIN', 'SUR_TEMP_DAILY_AVG', 'RH_DAILY_MAX', 'RH_DAILY_MIN',
        'RH_DAILY_AVG', 'SOIL_MOISTURE_5_DAILY', 'SOIL_MOISTURE_10_DAILY', 'SOIL_MOISTURE_20_DAILY', 'SOIL_MOISTURE_50_DAILY', 'SOIL_MOISTURE_100_DAILY',
        'SOIL_TEMP_5_DAILY', 'SOIL_TEMP_10_DAILY', 'SOIL_TEMP_20_DAILY', 'SOIL_TEMP_50_DAILY', 'SOIL_TEMP_100_DAILY']
z = zipfile.ZipFile(zpath); parts = []
for n in z.namelist():
    if not n.endswith('.txt') or 'CRND0103-' not in n: continue
    st = n.split('/')[-1][len('CRND0103-2000-'):-4].replace('_', ' ')
    t = pd.read_csv(io.BytesIO(z.read(n)), sep=r'\s+', names=cols, header=None, dtype={'LST_DATE': str}, na_values=[-9999, -9999.0, -99, -99.0, -99.000])
    t['station_name'] = st; parts.append(t)
d = pd.concat(parts, ignore_index=True)
d['date'] = pd.to_datetime(d.LST_DATE, format='%Y%m%d')
o = pd.DataFrame(dict(station_name=d.station_name, date=d.date, T_HR_AVG=d.T_DAILY_AVG.fillna(d.T_DAILY_MEAN), T_MAX=d.T_DAILY_MAX, T_MIN=d.T_DAILY_MIN,
                      RH_HR_AVG=d.RH_DAILY_AVG, SOLARAD=d.SOLARAD_DAILY / 0.0864, P_CALC=d.P_DAILY_CALC, SOIL_TEMP_5=d.SOIL_TEMP_5_DAILY,
                      LATITUDE=d.LATITUDE, LONGITUDE=d.LONGITUDE))
for k in (5, 10, 20, 50, 100): o[f'SOIL_MOISTURE_{k}'] = d[f'SOIL_MOISTURE_{k}_DAILY']
for c in o.columns:
    if o[c].dtype.kind == 'f' and c not in ('LATITUDE', 'LONGITUDE'): o.loc[o[c] <= -99, c] = np.nan
o = o.sort_values(['station_name', 'date']).reset_index(drop=True)
o.to_parquet(outp, index=False)
sm = o[[f'SOIL_MOISTURE_{k}' for k in (5, 10, 20, 50, 100)]].notna().all(axis=1)
print(len(parts), 'files;', o.station_name.nunique(), 'stations;', len(o), 'station-days;', o.date.min().date(), 'to', o.date.max().date(), ';', int(sm.sum()), 'days with a full profile at', o.station_name[sm].nunique(), 'stations')
