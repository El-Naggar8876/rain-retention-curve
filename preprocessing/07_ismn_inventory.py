"""Step 7: inventory of the ISMN archive from file names only (nothing is unzipped).
One row per station: network, variables, soil moisture depths, period. Marks stations that can be used for rain capture:
rain measured at the station and soil moisture at three or more depths reaching 0.40 m or deeper."""
import sys, zipfile, collections, csv
z = zipfile.ZipFile(sys.argv[1]); out = sys.argv[2]
st = collections.defaultdict(lambda: dict(vars=set(), depths=set(), start='9', end='0', bytes=0))
for i in z.infolist():
    n = i.filename
    if not n.endswith('.stm'): continue
    net, station, base = n.split('/')[0], n.split('/')[1], n.split('/')[-1][:-4]
    p = base.split('_')
    # ..._<var>_<from>_<to>_<sensor...>_<yyyymmdd>_<yyyymmdd>
    k = next(j for j, t in enumerate(p) if t in ('sm', 'ts', 'ta', 'p', 'sd', 'sweq', 'tsf', 'su', 'tsfs'))
    s = st[(net, station)]; s['vars'].add(p[k]); s['bytes'] += i.file_size
    if p[k] == 'sm': s['depths'].add((float(p[k + 1]), float(p[k + 2])))
    s['start'] = min(s['start'], p[-2]); s['end'] = max(s['end'], p[-1])
rows = []
for (net, station), s in sorted(st.items()):
    d = sorted(s['depths']); deep = max([b for a, b in d], default=0)
    ok = ('p' in s['vars']) and len(d) >= 3 and deep >= 0.40
    rows.append([net, station, ' '.join(sorted(s['vars'])), len(d), deep, ';'.join(f'{a:g}-{b:g}' for a, b in d), s['start'], s['end'], round(s['bytes'] / 1e6, 1), int(ok)])
with open(out, 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['network', 'station', 'variables', 'n_sm_depths', 'deepest_m', 'sm_depths_m', 'start', 'end', 'MB', 'usable']); w.writerows(rows)
by = collections.defaultdict(lambda: [0, 0, 0, 0.0])
for r in rows:
    b = by[r[0]]; b[0] += 1; b[1] += ('p' in r[2].split()); b[2] += r[9]; b[3] += r[8] * r[9]
print(len(rows), 'stations;', sum(r[9] for r in rows), 'usable;', round(sum(r[8] * r[9] for r in rows) / 1e3, 1), 'GB to read')
for net, b in sorted(by.items(), key=lambda kv: -kv[1][2]):
    if b[2]: print(f'{net:20s} stations {b[0]:4d}  with rain {b[1]:4d}  usable {b[2]:4d}  {b[3] / 1e3:5.1f} GB')
print('networks with rain but no usable profile:', [n for n, b in by.items() if b[1] and not b[2]])
