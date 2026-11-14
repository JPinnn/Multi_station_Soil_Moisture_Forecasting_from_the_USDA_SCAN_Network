"""Nested LOSO: for each held-out station, forward selection of feature groups on 2023 uses ONLY the other 21 stations,
then the model is refitted on 2019-2023 (21 stations) and scored on the held-out station in 2024 (seed 0, as in Buoc 9)."""
import sys, json, time; sys.path.insert(0, 'src')
from stage2 import *
MIN_GAIN, SEL_SEEDS = 0.005, [0, 1]
feat, ho, X, H, PARAMS = load_base()
gfs = pd.read_csv(PROCESSED / 'gfs_rain_forecast.csv', dtype={'date': str})
feat = add_columns(feat, gfs, cols=[c for c in gfs.columns if c.startswith('gfs_')])
extra = pd.read_csv(PROCESSED / 'scan_extra_features.csv', dtype={'date': str})
feat = add_columns(feat, extra, cols=[c for c in extra.columns if c not in ('station', 'date')])
G  = {24: ['gfs_prcp_24h'], 72: ['gfs_prcp_24h', 'gfs_prcp_72h']}
NB = {h: [f'{c}_{k}' for c in G[h] for k in ('nbmean', 'nbmax')] for h in H}
GROUPS = {h: {'GFS rain (nearest cell)': G[h], 'GFS rain (3x3 area)': NB[h],
              'wetting front': ['sm2_d6', 'sm2_d24', 'sm4_d6', 'sm4_d24', 'grad_2_8', 'grad_4_8'],
              'rain intensity': ['prcp_max1h_24h', 'prcp_hours_24h', 'prcp_6h'],
              'API': ['api_09'], 'season': ['doy_sin', 'doy_cos']} for h in H}
FINAL = {int(h): v['features'] for h, v in json.load(open('/mnt/user-data/uploads/Soil moisture - Stage 2/report/s2_final_features.json')).items()}
S = splits(feat, ho)
TR, VA = S['train'], S['val'][S['val'].win_ok]
FIT = pd.concat([S['train'], S['val']], ignore_index=True)
EV = S['test'][S['test'].win_ok].reset_index(drop=True)
out_rows, sel_rows = [], []
done = set()
import os
if os.path.exists('nested_rows.csv'):
    prev = pd.read_csv('nested_rows.csv'); out_rows = prev.to_dict('records'); done = set(zip(prev.horizon_h, prev.station, prev.setting))
    sel_rows = pd.read_csv('nested_selection.csv').to_dict('records')
t0 = time.perf_counter()
def score(h, cols, st, name):
    tr, te = FIT[FIT.station != st], EV[EV.station == st]
    p = make_lgbm(PARAMS[h], 0).fit(tr[cols], tr[H[h]]).predict(te[cols]); y = te[H[h]].to_numpy()
    out_rows.append({'horizon_h': h, 'setting': name, 'station': st, 'n': len(te), 'sum_ae': np.abs(y - p).sum(), 'sum_ae0': np.abs(y).sum()})
for h in H:
    for st in sorted(EV.station.unique()):
        if (h, st, 'nested') in done: continue
        tr, va = TR[TR.station != st], VA[VA.station != st]
        def val_mae(cols):
            return np.mean([np.abs(va[H[h]] - make_lgbm(PARAMS[h], s).fit(tr[cols], tr[H[h]]).predict(va[cols])).mean() for s in SEL_SEEDS])
        cols, chosen, cur = list(X), [], val_mae(X); remaining = dict(GROUPS[h])
        while remaining:
            trials = {g: val_mae(cols + cs) for g, cs in remaining.items()}
            best = min(trials, key=trials.get); gain = (cur - trials[best]) / cur
            if gain < MIN_GAIN: break
            chosen.append(best); cols += remaining.pop(best); cur = trials[best]
        sel_rows.append({'horizon_h': h, 'station': st, 'groups': ' + '.join(chosen) if chosen else '(none)'})
        score(h, X, st, 'base'); score(h, FINAL[h], st, 'final_fixed'); score(h, cols, st, 'nested')
        pd.DataFrame(out_rows).to_csv('nested_rows.csv', index=False); pd.DataFrame(sel_rows).to_csv('nested_selection.csv', index=False)
        print(f'{h} h st {st}: {chosen} | {time.perf_counter()-t0:.0f} s', flush=True)
print('DONE', flush=True)
