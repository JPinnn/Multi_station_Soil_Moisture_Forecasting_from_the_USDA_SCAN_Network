"""TAIMMA 2027 revision, part C: causal (past-only) replay of the issue-time inputs for the 2024 and 2025 samples.
The archived cleaning used three rules that look past the issue time t:
  (1) linear interpolation of gaps <= 6 h uses the next valid value, which may come after t;
  (2) the rain-gauge check flags an hour of >= 25 mm by the surface response in the following 24 h;
  (3) a flat line (stuck sensor) is removed only once it has lasted 10 days (30 days at 50 cm).
The replay rebuilds every input at t as an operational system would have seen it at t:
  (1) a gap still open at t is not interpolated; point values use the last observation (carried forward) and
      window means skip the missing hours;
  (2) a flagged rain hour less than 23 h before t is still in the record (restored as 25 mm, the lower bound);
  (3) during the first 10 (30) days of a candidate flat line the stuck value is still in the record
      (conservative: every long non-frozen gap that follows a valid value is treated as a flat line).
Training data and targets keep the archived (retrospective) cleaning, as they would in practice.
This version (raw) uses the original SCAN download (SCAN_hourly_2019-2025_wide_filled.csv, converted by raw_to_long.py)
to identify exactly which hours were interpolated, which rain hours were flagged by the gauge check and which values
were removed as flat lines, and restores the raw values that were visible at the issue time.
python -I <this file> <repo_root> <out_dir> raw <raw22.parquet>"""
import sys, json, pathlib, os
REPO, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO / 'src')); os.chdir(REPO)
from stage2 import *

feat, ho, X, H, PARAMS = load_base()
SEL = {int(h): v['features'] for h, v in json.load(open(REPORT / 's2_final_features.json')).items()}
gfs = pd.read_csv(PROCESSED / 'gfs_rain_forecast.csv', dtype={'date': str})
extra = pd.read_csv(PROCESSED / 'scan_extra_features.csv', dtype={'date': str})
f = add_columns(feat, gfs, cols=[c for c in gfs.columns if c.startswith('gfs_')])
f = add_columns(f, extra, cols=[c for c in extra.columns if c not in ('station', 'date')])
sel = sorted(f.station.unique())
scan = pd.read_parquet(PROCESSED / 'scan_clean.parquet')
scan = scan[scan.station.isin(sel)].sort_values(['station', 'ts']).reset_index(drop=True)
RAW = pd.read_parquet(sys.argv[4]).sort_values(['station', 'ts']).reset_index(drop=True)
assert (RAW.station.to_numpy() == scan.station.to_numpy()).all() and (RAW.ts.to_numpy() == scan.ts.to_numpy()).all()
psy = pd.read_csv(REPORT / 'table_prcp_station_year.csv'); BADY = set(zip(psy.station[psy.removed_year], psy.year[psy.removed_year]))
WF = ['sm2_d6', 'sm2_d24', 'sm4_d6', 'sm4_d24', 'grad_2_8', 'grad_4_8']
CHK = ['sm2', 'sm4', 'sm8', 'sm20', 'sm8_lag24', 'sm8_lag168', 'sm8_d24', 'sm8_mean7d', 'prcp_24h', 'prcp_7d',
       'hours_since_rain', 'tair_mean72h', 'rh_mean24h', 'srad_24h', 'wind_mean24h', 'hours_since_frozen'] + WF
FILL = ['sm2', 'sm4', 'sm8', 'sm20', 'st2', 'st8', 'tair', 'rh']


def win(a, i, n, need, how):
    v = a[i - n + 1:i + 1]; k = np.isfinite(v).sum()
    if k < need: return np.nan
    return np.nansum(v) if how == 'sum' else np.nanmean(v)


def since(flag, i, row_no):
    lo = max(0, i - 720); j = np.flatnonzero(flag[lo:i + 1])
    if len(j): return min(i - (lo + j[-1]), 720)
    return 720 if row_no > 720 else np.nan


def features_at(a, i):
    """All model inputs at hour index i of one station's hourly arrays a (dict of numpy arrays)."""
    sm2, sm4, sm8, sm20 = a['sm2'], a['sm4'], a['sm8'], a['sm20']
    o = {'sm2': sm2[i], 'sm4': sm4[i], 'sm8': sm8[i], 'sm20': sm20[i], 'sm8_lag24': sm8[i - 24], 'sm8_lag168': sm8[i - 168],
         'sm8_d24': sm8[i] - sm8[i - 24], 'sm8_mean7d': win(sm8, i, 168, 126, 'mean'),
         'prcp_24h': win(a['prcp'], i, 24, 22, 'sum'), 'prcp_7d': win(a['prcp'], i, 168, 152, 'sum'),
         'hours_since_rain': since(np.nan_to_num(a['prcp'], nan=0) >= 1.0, i, i + 1),
         'tair_mean72h': win(a['tair'], i, 72, 54, 'mean'), 'rh_mean24h': win(a['rh'], i, 24, 18, 'mean'),
         'wind_mean24h': win(a['wind'], i, 24, 18, 'mean'), 'hours_since_frozen': since(a['frozen'], i, i + 1),
         'sm2_d6': sm2[i] - sm2[i - 6], 'sm2_d24': sm2[i] - sm2[i - 24], 'sm4_d6': sm4[i] - sm4[i - 6],
         'sm4_d24': sm4[i] - sm4[i - 24], 'grad_2_8': sm2[i] - sm8[i], 'grad_4_8': sm4[i] - sm8[i]}
    s = win(a['srad_q'], i, 24, 18, 'mean')
    s = s * 0.0864 if np.isfinite(s) else np.nan
    o['srad_24h'] = np.nan if (np.isfinite(s) and s > 36.0) else s
    return o


MODE = sys.argv[3] if len(sys.argv) > 3 else 'exact'
GRID = {'sm2': lambda x: x * 10, 'sm4': lambda x: x * 10, 'sm8': lambda x: x * 10, 'sm20': lambda x: x * 10,
        'st2': lambda x: (x * 9 / 5 + 32) * 10, 'st8': lambda x: (x * 9 / 5 + 32) * 10, 'tair': lambda x: (x * 9 / 5 + 32) * 10,
        'rh': lambda x: x}


def linear_gap_detect(v, i, c='sm8'):
    """Interpolated hours inside a gap that is still open at hour i (needs a value after i). Returns (start, anchor).
    exact: original SCAN values lie on the reporting grid (0.1 % or 0.1 F), interpolated ones off it, so a linear run
    is accepted only if one of its inner values is off the grid; conservative: every linear run is accepted."""
    for L in range(1, 7):                   # gap length
        for g0 in range(i - L + 1, i + 1):  # gap start; gap = g0..g0+L-1 contains i, right anchor g0+L > i
            a0, b0 = g0 - 1, g0 + L
            if a0 < 0 or b0 >= len(v): continue
            seg = v[a0:b0 + 1]
            if not np.isfinite(seg).all() or seg[0] == seg[-1]: continue   # constant gap: carry-forward = same value
            lin = seg[0] + (seg[-1] - seg[0]) * np.arange(L + 2) / (L + 1)
            if np.allclose(seg, lin, atol=1e-6, rtol=0):
                if MODE == 'conservative': return g0, a0
                y = GRID[c](seg[1:-1])
                if (np.abs(y - np.round(y)) > 1e-4).any(): return g0, a0
    return None


ROWS = f[f.split.isin(['test', 'extra'])].copy()
ROWS['ts_issue'] = pd.to_datetime(ROWS.ts_issue)
out, log = [], {'interp_changed': 0, 'rain_changed': 0, 'flat_changed': 0, 'any_changed': 0, 'n': len(ROWS)}
val = {'sm8_flag_detected': 0, 'sm8_flag_total': 0, 'sm8_detect_false': 0}
for st, g in scan.groupby('station', sort=True):
    a0 = {c: g[c].to_numpy(float) for c in ['sm2', 'sm4', 'sm8', 'sm20', 'st2', 'st8', 'tair', 'rh', 'wind_ms']}
    a0['wind'] = a0.pop('wind_ms'); a0['prcp'] = g.prcp_mm.to_numpy(float); a0['frozen'] = g.frozen8.to_numpy(bool)
    srad = g.srad.to_numpy(float); day = g.ts.dt.floor('D').to_numpy(); hr = g.ts.dt.hour.to_numpy()
    night = pd.Series(np.where(hr <= 4, srad, np.nan)).groupby(day).transform('mean').to_numpy()
    a0['srad_q'] = np.where(night > 20.0, np.nan, srad)
    filled8 = g.sm8_filled.to_numpy(bool)
    pos = pd.Series(np.arange(len(g)), index=g.ts.to_numpy())
    yr = g.ts.dt.year.to_numpy()
    rw = RAW[RAW.station == st]
    rv = {c: rw[c].to_numpy(float) for c in ['sm2', 'sm4', 'sm8', 'sm20', 'st2', 'st8', 'tair', 'rh', 'prcp']}
    # exact masks from the raw record
    filled = {}
    for c in FILL:
        cl, r = a0[c], rv[c]
        diff = np.isnan(r) | ~np.isclose(r, cl, atol=0.02)
        if c == 'rh': diff &= ~((r > 100) & (cl == 100))
        filled[c] = np.isfinite(cl) & diff
    val['sm8_mask_vs_flag_agree'] = val.get('sm8_mask_vs_flag_agree', 0) + int((filled['sm8'] == filled8).sum())
    val['sm8_mask_n'] = val.get('sm8_mask_n', 0) + len(filled8)
    gauge = np.isnan(a0['prcp']) & (rv['prcp'] >= 25.0) & (rv['prcp'] <= 100.0) & np.array([(st, y) not in BADY for y in yr])
    val['gauge_flagged_hours'] = val.get('gauge_flagged_hours', 0) + int(gauge.sum())
    flat = {}
    for c, wlen in [('sm2', 240), ('sm4', 240), ('sm8', 240), ('sm20', 720)]:
        r = rv[c]; same = np.r_[False, (r[1:] == r[:-1]) & np.isfinite(r[1:])]
        starts = np.flatnonzero(~same); ends = np.r_[starts[1:] - 1, len(r) - 1]; runs = []
        for s0, s1 in zip(starts, ends):
            if s1 - s0 + 1 >= wlen and np.isfinite(r[s0]) and np.isnan(a0[c][s0:s1 + 1]).mean() > 0.5:
                runs.append((s0, s1, r[s0], wlen))
        flat[c] = runs
        val[f'flat_runs_{c}'] = val.get(f'flat_runs_{c}', 0) + len(runs)
    for _, r in ROWS[ROWS.station == st].iterrows():
        i = int(pos[r.ts_issue])
        base = features_at(a0, i)
        a = {k: v.copy() for k, v in a0.items()}
        ch = {'interp': False, 'rain': False, 'flat': False}
        for c in FILL:                                  # (1) gaps still open at i
            if filled[c][i]:
                j = i
                while j >= 0 and filled[c][j]: j -= 1
                k = i
                while k + 1 < len(filled[c]) and filled[c][k + 1]: k += 1
                a[c][j + 1:i + 1] = np.nan
                if c in ('sm2', 'sm4', 'sm8', 'sm20') and j >= 0: a[c][i] = a0[c][j]
                ch['interp'] = True
        lo = max(0, i - 22); m = gauge[lo:i + 1]       # (2) gauge hours not yet checkable at i
        if m.any():
            a['prcp'][lo:i + 1][m] = rv['prcp'][lo:i + 1][m]; ch['rain'] = True
        for c, runs in flat.items():                    # (3) flat lines not yet detectable at i
            for s0, s1, stuck, wlen in runs:
                if s0 <= i <= s1 and i - s0 + 1 < wlen:
                    seg = slice(s0, i + 1); keep = ~a0['frozen'][seg]
                    a[c][seg] = np.where(keep, stuck, a[c][seg]); ch['flat'] = True
        new = features_at(a, i)
        changed = {k: not (np.isclose(base[k], new[k], equal_nan=True)) for k in CHK}
        rec = {'row_id': r.row_id, 'station': st, 'split': r.split, **{f'orig_{k}': base[k] for k in CHK}, **{f'po_{k}': new[k] for k in CHK},
               **{f'ch_{k}': v for k, v in ch.items()}, 'any_input_changed': any(changed.values())}
        out.append(rec)
O = pd.DataFrame(out).sort_values('row_id').reset_index(drop=True)

# validation: rebuilt archived inputs must equal the stored feature table
chk = f.set_index('row_id').loc[O.row_id]
match = {k: float(np.isclose(O[f'orig_{k}'].to_numpy(float), chk[k].to_numpy(float), equal_nan=True, atol=1e-6).mean()) for k in CHK}
print('rebuild match (share of rows):', {k: round(v, 5) for k, v in match.items()})
assert min(match.values()) > 0.999, 'rebuilt features differ from the stored table'
print('sm8 interpolation detector check:', val)

# models: archived training data (train + val), five seeds; score archived vs past-only inputs
S = splits(f, ho); FIT = pd.concat([S['train'], S['val']], ignore_index=True)
PO = O.set_index('row_id')
res, R = [], {'n_rows': len(O), 'changed_any_%': round(100 * O.any_input_changed.mean(), 3)}
for sp in ['test', 'extra']:
    oo = O[O.split == sp]
    R[f'{sp}_changed_any_%'] = round(100 * oo.any_input_changed.mean(), 3)
    for k in ['interp', 'rain', 'flat']:
        R[f'{sp}_changed_{k}_n'] = int((oo[f'ch_{k}'] & oo.any_input_changed).sum())
    R[f'{sp}_changed_n'] = int(oo.any_input_changed.sum())
for h in H:
    for name, cols in [('A. base', X), ('F. final', SEL[h])]:
        for sp, lab in [('test', 'test 2024'), ('extra', 'extra 2025')]:
            ev = S[sp][S[sp].win_ok].reset_index(drop=True)
            evp = ev.copy()
            for k in CHK:
                if k in evp: evp[k] = PO.loc[ev.row_id, f'po_{k}'].to_numpy()
            # forecast level = issue-time moisture as seen at t + predicted change; scored against the archived observation
            theta_arch, theta_po = ev.sm8.to_numpy(), evp.sm8.to_numpy()
            y_level = theta_arch + ev[H[h]].to_numpy()
            for s in SEEDS:
                m = make_lgbm(PARAMS[h], s).fit(FIT[cols], FIT[H[h]])
                pa, pp = m.predict(ev[cols]), m.predict(evp[cols])
                res.append({'horizon_h': h, 'setting': name, 'eval': lab, 'seed': s,
                            'MAE_arch': np.abs(theta_arch + pa - y_level).mean(), 'MAE_po': np.abs(theta_po + pp - y_level).mean(),
                            'MAE_pers_arch': np.abs(theta_arch - y_level).mean(), 'MAE_pers_po': np.abs(theta_po - y_level).mean()})
        print(h, name, 'done', flush=True)
Rz = pd.DataFrame(res).groupby(['horizon_h', 'setting', 'eval']).mean(numeric_only=True).reset_index()
Rz['skill_arch'] = 100 * (1 - Rz.MAE_arch / Rz.MAE_pers_arch)
Rz['skill_po'] = 100 * (1 - Rz.MAE_po / Rz.MAE_pers_arch)
Rz['skill_po_vs_po_pers'] = 100 * (1 - Rz.MAE_po / Rz.MAE_pers_po)
Rz.round(4).to_csv(OUT / f'c_replay_{MODE}.csv', index=False)
print(Rz.round(3).to_string(index=False))
json.dump({**R, 'detector_check': val}, open(OUT / f'c_numbers_{MODE}.json', 'w'), indent=1)
print(json.dumps(R, indent=1))
