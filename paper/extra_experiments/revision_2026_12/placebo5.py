"""Placebo with FIVE uniform random constants per station (matches the 5 SSURGO properties), 10 draws."""
import sys, time, os; sys.path.insert(0, 'src')
from stage2 import *
OUT = 'paper/extra_experiments/revision_2026_12/placebo5_rows.csv'
feat, ho, X, H, PARAMS = load_base()
soil = pd.read_csv(PROCESSED / 'soil_stations.csv')
DRAWS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done = {(r['draw'], r['kind']) for r in rows}
t0 = time.perf_counter()
for d in DRAWS:
    rng = np.random.RandomState(d)
    pl = pd.DataFrame({'station': soil.station, **{f'placebo_{k}': rng.uniform(0, 1, len(soil)) for k in range(5)}})
    PLA = list(pl.columns[1:])
    f = add_columns(feat, pl, on=('station',), cols=PLA)
    cfg = {'placebo5': {h: X + PLA for h in H}}
    if (d, 'test') not in done:
        P = run_configs(f, ho, H, PARAMS, cfg, eval_on=(('test 2024', 'test'),), verbose=False)
        for h in H:
            g = P[P.horizon_h == h]; ps = g.groupby('seed')[['ae', 'ae0']].mean()
            rows.append({'draw': d, 'kind': 'test', 'horizon_h': h, 'skill_%': float((100 * (1 - ps.ae / ps.ae0)).mean())})
    if (d, 'loso') not in done:
        L = loso(f, ho, H, PARAMS, cfg, verbose=False)
        for h in H:
            g = L[L.horizon_h == h]
            rows.append({'draw': d, 'kind': 'loso', 'horizon_h': h, 'skill_%': float(100 * (1 - g.sum_ae.sum() / g.sum_ae0.sum()))})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f'draw {d} done | {time.perf_counter()-t0:.0f} s', flush=True)
print('DONE', flush=True)
