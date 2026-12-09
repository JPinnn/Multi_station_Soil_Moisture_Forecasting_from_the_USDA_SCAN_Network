"""Exp 3: final model with GFS shifted by one day (both directions). Exp 4: conformalised quantile regression (CQR)."""
import sys, json; sys.path.insert(0, 'src')
from stage2 import *
feat, ho, X, H, PARAMS = load_base()
SEL = {int(h): v['features'] for h, v in json.load(open(REPORT / 's2_final_features.json')).items()}
gfs = pd.read_csv(PROCESSED / 'gfs_rain_forecast.csv', dtype={'date': str})
extra = pd.read_csv(PROCESSED / 'scan_extra_features.csv', dtype={'date': str})
GC = [c for c in gfs.columns if c.startswith('gfs_')]
f = add_columns(feat, gfs, cols=GC)
f = add_columns(f, extra, cols=[c for c in extra.columns if c not in ('station', 'date')])
for k, lab in [(1, 'next'), (-1, 'prev')]:
    g2 = gfs.copy(); g2['date'] = (pd.to_datetime(g2.date) - pd.Timedelta(days=k)).dt.strftime('%Y-%m-%d')
    g2 = g2.rename(columns={c: f'{c}_{lab}' for c in GC})
    f = add_columns(f, g2, cols=[f'{c}_{lab}' for c in GC])
cfg = {'F. final': SEL}
for lab in ['next', 'prev']:
    cfg[f'F, GFS shifted ({lab} day)'] = {h: [c if c not in GC else f'{c}_{lab}' for c in SEL[h]] for h in H}
cfg['A. base'] = {h: X for h in H}
P = run_configs(f, ho, H, PARAMS, cfg, verbose=True)
SUM, _ = summarize(P, base='A. base')
SUM.to_csv('paper/extra_experiments/revision_2026_12/exp3_summary.csv', index=False)
show(SUM, ['horizon_h', 'eval', 'setting', 'skill_%', 'CI_low_%', 'CI_high_%', 'p_vs_base_holm'])
# correlation of shifted GFS with gauge rain in 2024
t = f[f.split == 'test']
for lab in ['', '_next', '_prev']:
    print('corr 24h gfs', lab or 'aligned', round(t[f'gfs_prcp_24h{lab}'].corr(t.fut_prcp_24h), 3))

# ---- Exp 4: CQR
S = splits(f, ho)
TR, VA = S['train'], S['val'][S['val'].win_ok]
rows = []
for h in H:
    cols = SEL[h]
    q = {a: make_lgbm({**PARAMS[h], 'objective': 'quantile', 'alpha': a}, 0).fit(TR[cols], TR[H[h]]) for a in (0.1, 0.9)}
    def band(d):
        a, b = q[0.1].predict(d[cols]), q[0.9].predict(d[cols]); return np.minimum(a, b), np.maximum(a, b)
    lo, hi = band(VA); y = VA[H[h]].to_numpy(); E = np.maximum(lo - y, y - hi); n = len(E)
    qhat = np.quantile(E, min(1, 0.8 * (1 + 1 / n)))
    for ev, sp in [('val 2023', 'val'), ('test 2024', 'test'), ('extra 2025', 'extra')]:
        d = S[sp][S[sp].win_ok]; lo, hi = band(d); y = d[H[h]].to_numpy()
        for kind, l, u in [('uncalibrated', lo, hi), ('CQR', lo - qhat, hi + qhat)]:
            rows.append({'horizon_h': h, 'eval': ev, 'kind': kind, 'coverage_%': 100 * ((y >= l) & (y <= u)).mean(),
                         'width_pts': (u - l).mean(), 'width_mm': 2 * (u - l).mean(), 'qhat': qhat})
Q = pd.DataFrame(rows); Q.to_csv('paper/extra_experiments/revision_2026_12/exp4_cqr.csv', index=False); show(Q)
print('DONE')
