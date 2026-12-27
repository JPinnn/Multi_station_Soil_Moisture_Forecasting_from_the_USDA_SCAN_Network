"""Convert the original SCAN download (data/raw/SCAN_hourly_2019-2025_wide_filled.csv) to a long table of the 22
selected stations with the variables needed by exp_c2_replay_raw.py, in the units of scan_clean.parquet
(degC, mm). python -I raw_to_long.py <wide_csv> <stations_meta_csv> <out.parquet>"""
import sys, re
import numpy as np, pandas as pd
src, meta, out = sys.argv[1:4]
sel = sorted(pd.read_csv(meta).station)
VAR = {'Soil Moisture Percent -2in (pct)': 'sm2', 'Soil Moisture Percent -4in (pct)': 'sm4',
       'Soil Moisture Percent -8in (pct)': 'sm8', 'Soil Moisture Percent -20in (pct)': 'sm20',
       'Soil Temperature Observed -2in (degF)': 'st2', 'Soil Temperature Observed -8in (degF)': 'st8',
       'Precipitation Increment (in)': 'prcp', 'Air Temperature Observed (degF)': 'tair', 'Relative Humidity (pct)': 'rh'}
mp = {}
for c in pd.read_csv(src, nrows=0).columns[1:]:
    m = re.match(r'(.+?) \((\d+)\) (.+)$', c)
    if m and int(m.group(2)) in sel and m.group(3) in VAR:
        mp[c] = (int(m.group(2)), VAR[m.group(3)])
w = pd.read_csv(src, usecols=['Date'] + list(mp), low_memory=False)
w['ts'] = pd.to_datetime(w.Date)
parts = []
for st in sel:
    cols = {c: v for c, (s, v) in mp.items() if s == st}
    d = w[['ts'] + list(cols)].rename(columns=cols).copy()
    for v in VAR.values():
        d[v] = pd.to_numeric(d[v], errors='coerce') if v in d else np.nan
    d['station'] = st
    parts.append(d[['station', 'ts'] + list(VAR.values())])
L = pd.concat(parts, ignore_index=True)
for c in ['st2', 'st8', 'tair']:
    L[c] = (L[c] - 32) * 5 / 9
L['prcp'] = L.prcp * 25.4
L.to_parquet(out)
print(L.shape)
