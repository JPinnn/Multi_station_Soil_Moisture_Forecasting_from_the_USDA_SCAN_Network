"""TAIMMA 2027 revision, part F: share of the remaining gap between the +GFS model and the oracle (test 2024) by rain
occurrence, for several thresholds of a rainy window. The paper uses 5 mm at 24 h and 10 mm at 72 h.
python -I <this file> <repo_root> <out_dir>"""
import sys, pathlib, os
REPO, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO / 'src')); os.chdir(REPO)
from stage2 import *
feat, ho, X, H, PARAMS = load_base()
gfs = pd.read_csv(PROCESSED / 'gfs_rain_forecast.csv', dtype={'date': str})
fi = add_columns(feat, gfs, cols=['gfs_prcp_24h', 'gfs_prcp_72h']).set_index('row_id')
P = pd.read_parquet(PROCESSED / 'pred_step9.parquet'); P = P[P['eval'] == 'test 2024']
rows = []
for h in (24, 72):
    w = P[P.horizon_h == h].groupby(['row_id', 'setting']).ae.mean().unstack()
    gap = w['B. + GFS (nearest cell)'] - w['C. + future rain (oracle)']
    o, p = fi.loc[w.index, f'fut_prcp_{h}h'], fi.loc[w.index, f'gfs_prcp_{h}h']
    for th in (1, 2, 5, 10):
        a, b = o >= th, p >= th
        for k, m in [('hit', a & b), ('miss', a & ~b), ('false alarm', ~a & b), ('correct dry', ~a & ~b)]:
            rows.append({'horizon_h': h, 'threshold_mm': th, 'category': k, 'n': int(m.sum()), 'share_gap_%': round(100 * gap[m].sum() / gap.sum(), 1)})
R = pd.DataFrame(rows); R.to_csv(OUT / 'f_gap_split.csv', index=False)
print(R.pivot_table(index=['horizon_h', 'threshold_mm'], columns='category', values='share_gap_%'))
