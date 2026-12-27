"""TAIMMA 2027 revision, part B: 10-90 % intervals (quantile LightGBM) and their conformal (CQR) calibration,
broken down by station, season and observed rainfall. Quantile models are trained on 2019-2022 only, so the
2023 calibration scores come from data the models never saw.  python -I <this file> <repo_root> <out_dir>"""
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
S = splits(f, ho)
TR, VA, TE = S['train'], S['val'][S['val'].win_ok], S['test'][S['test'].win_ok]
rows, R = [], {}
for h in H:
    cols = SEL[h]; check_no_leak(cols)
    q = {a: make_lgbm({**PARAMS[h], 'objective': 'quantile', 'alpha': a}, 0).fit(TR[cols], TR[H[h]]) for a in (0.1, 0.9)}
    def band(d):
        a, b = q[0.1].predict(d[cols]), q[0.9].predict(d[cols]); return np.minimum(a, b), np.maximum(a, b)
    lo, hi = band(VA); yv = VA[H[h]].to_numpy()
    sc = np.maximum(lo - yv, yv - hi); n = len(sc)
    qhat = np.quantile(sc, min(1, np.ceil((n + 1) * 0.8) / n), method='higher')
    lo, hi = band(TE); y = TE[H[h]].to_numpy()
    d = pd.DataFrame({'station': TE.station.to_numpy(), 'month': pd.to_datetime(TE.date).dt.month.to_numpy(),
                      'rain': pd.cut(TE[f'fut_prcp_{h}h'].to_numpy(), [0, 1, 10, np.inf], labels=['dry', 'light', 'heavy'], right=False).astype(str),
                      'y': y, 'lo': lo, 'hi': hi})
    d['season'] = np.select([d.month.isin([12, 1, 2]), d.month.isin([3, 4, 5]), d.month.isin([6, 7, 8])], ['DJF', 'MAM', 'JJA'], 'SON')
    R[f'qhat_{h}'] = round(float(qhat), 3)
    for kind, l, u in [('raw', d.lo, d.hi), ('CQR', d.lo - qhat, d.hi + qhat)]:
        d['in'] = (d.y >= l) & (d.y <= u); d['w'] = u - l
        rows.append({'horizon_h': h, 'kind': kind, 'group': 'all', 'level': 'all', 'n': len(d), 'coverage': 100 * d['in'].mean(), 'width_pts': d.w.mean()})
        for key in ['season', 'rain', 'station']:
            for lev, g in d.groupby(key):
                rows.append({'horizon_h': h, 'kind': kind, 'group': key, 'level': lev, 'n': len(g), 'coverage': 100 * g['in'].mean(), 'width_pts': g.w.mean()})
T = pd.DataFrame(rows).round(2); T.to_csv(OUT / 'b_intervals.csv', index=False)
print(T[T.group != 'station'].to_string(index=False))
st = T[T.group == 'station']
summ = st.groupby(['horizon_h', 'kind']).agg(cov_min=('coverage', 'min'), cov_med=('coverage', 'median'), cov_max=('coverage', 'max'),
                                             n_70_90=('coverage', lambda c: int(((c >= 70) & (c <= 90)).sum())),
                                             w_min=('width_pts', 'min'), w_max=('width_pts', 'max'))
print(summ.to_string()); summ.to_csv(OUT / 'b_intervals_station_summary.csv')
json.dump(R, open(OUT / 'b_numbers.json', 'w'), indent=1)
