"""TAIMMA 2027 revision, part D: hyperparameter search repeated inside every leave-one-station-out fold.
For each held-out station and lead time, the default LightGBM configuration and 15 random configurations drawn from the
original search space (Buoc 6, same random generator) are fitted on 2019-2022 of the other 21 stations and scored on
2023 of those stations, for the base model (16 features) and for the fold's own final model (feature groups chosen by the
nested forward selection). The original decision rule is applied: a new configuration is adopted only if it lowers the
validation MAE by at least 1 %. The chosen and the best configuration are refitted on 2019-2023 (21 stations) and scored
on the held-out station in 2024 (seed 0, as in the nested LOSO).  python -I <this file> <repo_root> <out_dir>"""
import sys, json, pathlib, os, time
REPO, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO / 'src')); os.chdir(REPO)
from stage2 import *

N_RANDOM, MIN_REL_GAIN = 15, 0.01
SPACE = {'learning_rate': ('log', 0.01, 0.1), 'num_leaves': ('int', 15, 63), 'n_estimators': ('int', 300, 1500),
         'min_child_samples': ('int', 10, 100), 'subsample': ('float', 0.6, 1.0), 'colsample_bytree': ('float', 0.6, 1.0),
         'reg_lambda': ('float', 0.0, 5.0), 'objective': ('choice', ['l1', 'huber'])}
def sample_params(rs):
    out = {}
    for k, spec in SPACE.items():
        if spec[0] == 'log': out[k] = float(np.exp(rs.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif spec[0] == 'int': out[k] = int(rs.randint(spec[1], spec[2] + 1))
        elif spec[0] == 'float': out[k] = float(rs.uniform(spec[1], spec[2]))
        else: out[k] = spec[1][rs.randint(len(spec[1]))]
    return out

feat, ho, X, H, PARAMS = load_base()
rs = np.random.RandomState(42)
CANDS = {h: [PARAMS[h]] + [sample_params(rs) for _ in range(N_RANDOM)] for h in H}   # same draws for both horizons, as in Buoc 6
rs = np.random.RandomState(42); _ = [sample_params(rs) for _ in range(N_RANDOM)]
gfs = pd.read_csv(PROCESSED / 'gfs_rain_forecast.csv', dtype={'date': str})
f = add_columns(feat, gfs, cols=[c for c in gfs.columns if c.startswith('gfs_')])
extra = pd.read_csv(PROCESSED / 'scan_extra_features.csv', dtype={'date': str})
f = add_columns(f, extra, cols=[c for c in extra.columns if c not in ('station', 'date')])
G = {24: ['gfs_prcp_24h'], 72: ['gfs_prcp_24h', 'gfs_prcp_72h']}
NB = {h: [f'{c}_{k}' for c in G[h] for k in ('nbmean', 'nbmax')] for h in H}
GROUPS = {h: {'GFS rain (nearest cell)': G[h], 'GFS rain (3x3 area)': NB[h],
              'wetting front': ['sm2_d6', 'sm2_d24', 'sm4_d6', 'sm4_d24', 'grad_2_8', 'grad_4_8'],
              'rain intensity': ['prcp_max1h_24h', 'prcp_hours_24h', 'prcp_6h'],
              'API': ['api_09'], 'season': ['doy_sin', 'doy_cos']} for h in H}
SEL = pd.read_csv(REPO / 'paper/extra_experiments/nested_selection.csv')
S = splits(f, ho)
TR, VA = S['train'], S['val'][S['val'].win_ok]
FIT = pd.concat([S['train'], S['val']], ignore_index=True)
EV = S['test'][S['test'].win_ok].reset_index(drop=True)
rows, t0 = [], time.perf_counter()
part = OUT / 'd_nested_tuning_rows.csv'
done = set()
if part.exists():
    prev = pd.read_csv(part); rows = prev.to_dict('records'); done = set(zip(prev.horizon_h, prev.station, prev.model))
for h in H:
    for st in sorted(EV.station.unique()):
        g = SEL[(SEL.horizon_h == h) & (SEL.station == st)].groups.iloc[0]
        colsF = list(X) + [c for grp in ([] if g == '(none)' else g.split(' + ')) for c in GROUPS[h][grp]]
        tr, va = TR[TR.station != st], VA[VA.station != st]
        fit, te = FIT[FIT.station != st], EV[EV.station == st]
        y = te[H[h]].to_numpy()
        for model, cols in [('base', list(X)), ('final', colsF)]:
            if (h, st, model) in done: continue
            vm = [np.abs(va[H[h]] - make_lgbm(c, 0).fit(tr[cols], tr[H[h]]).predict(va[cols])).mean() for c in CANDS[h]]
            best = int(np.argmin(vm)); rel = (vm[0] - vm[best]) / vm[0]
            chosen = best if (best != 0 and rel >= MIN_REL_GAIN) else 0
            r = {'horizon_h': h, 'station': st, 'model': model, 'n': len(te), 'sum_ae0': np.abs(y).sum(),
                 'best_trial': best, 'best_rel_gain_val_%': round(100 * rel, 3), 'chosen_trial': chosen}
            for lab, k in [('default', 0), ('chosen', chosen), ('best', best)]:
                if lab != 'default' and k == 0:
                    r[f'sum_ae_{lab}'] = r['sum_ae_default']; continue
                p = make_lgbm(CANDS[h][k], 0).fit(fit[cols], fit[H[h]]).predict(te[cols])
                r[f'sum_ae_{lab}'] = np.abs(y - p).sum()
            rows.append(r); pd.DataFrame(rows).to_csv(part, index=False)
            print(f'{h} h st {st} {model}: best {best} gain {100 * rel:.2f}% chosen {chosen} | {time.perf_counter() - t0:.0f} s', flush=True)
R = pd.DataFrame(rows)
summ = []
for (h, model), g in R.groupby(['horizon_h', 'model']):
    d = {'horizon_h': h, 'model': model, 'folds_tuned': int((g.chosen_trial != 0).sum()),
         'median_best_gain_val_%': round(g['best_rel_gain_val_%'].median(), 3)}
    for lab in ['default', 'chosen', 'best']:
        d[f'skill_{lab}_%'] = round(100 * (1 - g[f'sum_ae_{lab}'].sum() / g.sum_ae0.sum()), 2)
    summ.append(d)
SUMM = pd.DataFrame(summ)
for lab in ['chosen', 'best']:
    for h in H:
        a = R[(R.horizon_h == h) & (R.model == 'base')].set_index('station'); b = R[(R.horizon_h == h) & (R.model == 'final')].set_index('station')
        p = stats.wilcoxon(b[f'sum_ae_{lab}'] / b.n, a[f'sum_ae_{lab}'] / a.n).pvalue
        SUMM.loc[(SUMM.horizon_h == h) & (SUMM.model == 'final'), f'p_final_vs_base_{lab}'] = round(p, 4)
SUMM.to_csv(OUT / 'd_nested_tuning_summary.csv', index=False); print(SUMM.to_string(index=False))
