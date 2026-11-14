"""Placebo with 10 independent random draws (draw 42 = the one used in the paper). For each draw:
test 2024 skill (5 seeds, fitted on 2019-2023) and LOSO skill (seed 0)."""
import sys, time, os; sys.path.insert(0, 'src')
from stage2 import *
feat, ho, X, H, PARAMS = load_base()
soil = pd.read_csv(PROCESSED / 'soil_stations.csv')
S0 = splits(feat, ho)
DRAWS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
rows = pd.read_csv('placebo_rows.csv').to_dict('records') if os.path.exists('placebo_rows.csv') else []
done = {(r['draw'], r['kind']) for r in rows}
t0 = time.perf_counter()
for d in DRAWS:
    rng = np.random.RandomState(d)
    pl = pd.DataFrame({'station': soil.station, **{f'placebo_{k}': rng.uniform(0, 1, len(soil)) for k in range(3)}})
    PLA = list(pl.columns[1:])
    f = add_columns(feat.drop(columns=[c for c in PLA if c in feat]), pl, on=('station',), cols=PLA)
    cfg = {'placebo': {h: X + PLA for h in H}}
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
    pd.DataFrame(rows).to_csv('placebo_rows.csv', index=False)
    print(f'draw {d} done | {time.perf_counter()-t0:.0f} s', flush=True)
print('DONE', flush=True)
