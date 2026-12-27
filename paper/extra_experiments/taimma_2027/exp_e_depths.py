"""TAIMMA 2027 revision, part E: the same forecasting set-up at 10 cm and 50 cm.
Base model A_d: the 16 base features plus the target depth's own history (24-h and 7-day lags, 24-h change, 7-day mean).
Final model F_d: A_d plus the feature groups selected at 20 cm (24 h: nearest-cell GFS and wetting front; 72 h: 3x3 GFS),
without re-selection. Oracle C_d: A_d plus the observed rainfall of the forecast window. Same samples (issue times),
splits, LightGBM configuration and five seeds as at 20 cm; scored on 2024.  python -I <this file> <repo_root> <out_dir>"""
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
f['ts_issue'] = pd.to_datetime(f.ts_issue)
scan = pd.read_parquet(PROCESSED / 'scan_clean.parquet')
scan = scan[scan.station.isin(f.station.unique())].sort_values(['station', 'ts'])
DEPTH = {'10 cm': 'sm4', '50 cm': 'sm20'}
add = []
for st, g in scan.groupby('station'):
    g = g.set_index('ts')
    d = pd.DataFrame(index=g.index)
    for lab, c in DEPTH.items():
        v = g[c]
        d[f'{c}_lag24'], d[f'{c}_lag168'] = v.shift(24), v.shift(168)
        d[f'{c}_d24t'] = v - v.shift(24)
        d[f'{c}_mean7d'] = v.rolling(168, min_periods=126).mean()
        for h in H:
            d[f'y_{c}_d{h}'] = v.shift(-h) - v
    d['station'] = st
    add.append(d.reset_index().rename(columns={'ts': 'ts_issue'}))
A = pd.concat(add, ignore_index=True)
f = f.merge(A, on=['station', 'ts_issue'], how='left')
assert (f.row_id.to_numpy() == np.arange(len(f))).all()
S = {s: f[f.split == s] for s in ho['split_order']}
FIT = pd.concat([S['train'], S['val']], ignore_index=True)
TE = S['test'][S['test'].win_ok]
rows, per = [], []
for lab, c in DEPTH.items():
    hist = [f'{c}_lag24', f'{c}_lag168', f'{c}_d24t', f'{c}_mean7d']
    for h in H:
        y = f'y_{c}_d{h}'
        fit, te = FIT[FIT[c].notna() & FIT[y].notna()], TE[TE[c].notna() & TE[y].notna()]
        cfg = {'A': list(X) + hist, 'F': list(X) + hist + [x for x in SEL[h] if x not in X], 'C': list(X) + hist + ORACLE_COLS[h]}
        ae0 = np.abs(te[y].to_numpy())
        res = {}
        for name, cols in cfg.items():
            if name != 'C': check_no_leak(cols)
            ps = np.mean([make_lgbm(PARAMS[h], s).fit(fit[cols], fit[y]).predict(te[cols]) for s in SEEDS], axis=0)
            res[name] = np.abs(te[y].to_numpy() - ps)
        d = pd.DataFrame({'station': te.station.to_numpy(), 'ae0': ae0, **res})
        st = d.groupby('station').sum()
        rs = np.random.RandomState(0); idx = st.index.to_numpy(); bs = []
        for _ in range(1000):
            p = rs.choice(idx, len(idx)); ss = st.loc[p].sum()
            bs.append(100 * (ss['A'] - ss['F']) / ss['ae0'])
        n = d.groupby('station').size()
        pv = stats.wilcoxon(st['F'] / n, st['A'] / n).pvalue
        tot = d[['ae0', 'A', 'F', 'C']].sum()
        r = {'depth': lab, 'horizon_h': h, 'n': len(d), 'n_stations': len(st), 'MAE_persistence': tot.ae0 / len(d),
             **{f'skill_{k}_%': 100 * (1 - tot[k] / tot.ae0) for k in 'AFC'},
             'gain_F_minus_A': 100 * (tot.A - tot.F) / tot.ae0, 'gain_lo': np.percentile(bs, 2.5), 'gain_hi': np.percentile(bs, 97.5),
             'p_wilcoxon_F_vs_A': pv, 'stations_F_better_A': int((st.F < st.A).sum()),
             'gap_closed_%': 100 * (tot.A - tot.F) / (tot.A - tot.C)}
        rows.append(r); print(r, flush=True)
R = pd.DataFrame(rows).round(4); R.to_csv(OUT / 'e_depths.csv', index=False); print(R.to_string(index=False))
