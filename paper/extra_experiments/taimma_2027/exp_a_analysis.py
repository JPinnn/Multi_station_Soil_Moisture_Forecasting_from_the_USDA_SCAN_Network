"""TAIMMA 2027 revision, part A: analyses of the stored predictions (no retraining).
Run from the repository root:  python -I <this file> <repo_root> <out_dir>
Uses data/processed/pred_step9.parquet (A base, B +GFS, C oracle, F final; 5 seeds; test 2024 and 2025)."""
import sys, json, pathlib
REPO, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(REPO / 'src'))
import os; os.chdir(REPO)
from stage2 import *
OUT.mkdir(parents=True, exist_ok=True)
R = {}                                      # every number quoted in the paper / R2R goes here

feat, ho, X, H, PARAMS = load_base()
feat['month'] = pd.to_datetime(feat.date).dt.month
info = feat.set_index('row_id')
P9 = pd.read_parquet(PROCESSED / 'pred_step9.parquet')
A, B, C, F = 'A. current (16 features)', 'B. + GFS (nearest cell)', 'C. + future rain (oracle)', 'F. final stage-2 model'
gfs = pd.read_csv(PROCESSED / 'gfs_rain_forecast.csv', dtype={'date': str})
soil = pd.read_csv(PROCESSED / 'soil_stations.csv').set_index('station')

# ---------------------------------------------------------------- 1. GFS correlation, aligned and shifted by one day
fg = add_columns(feat, gfs, cols=['gfs_prcp_24h', 'gfs_prcp_72h'])
for k, lab in [(0, 'aligned'), (1, 'next day'), (-1, 'previous day')]:
    g2 = gfs.copy(); g2['date'] = (pd.to_datetime(g2.date) - pd.Timedelta(days=k)).dt.strftime('%Y-%m-%d')
    g2 = g2.rename(columns={'gfs_prcp_24h': 'g'})
    t = add_columns(fg, g2, cols=['g'])
    for sp in ['test', 'extra']:
        tt = t[t.split == sp].dropna(subset=['g', 'fut_prcp_24h'])
        R[f'corr24_{lab}_{sp}'] = round(tt.g.corr(tt.fut_prcp_24h), 3)
        R[f'corr24_{lab}_{sp}_n'] = len(tt)
    tt = t.dropna(subset=['g', 'fut_prcp_24h'])
    R[f'corr24_{lab}_all'] = round(tt.g.corr(tt.fut_prcp_24h), 3)

# ---------------------------------------------------------------- 2. uncertainty of skill, paired MAE, gap ratio
def rows_of(ev):
    g = P9[P9['eval'] == ev]
    m = g.groupby(['horizon_h', 'setting', 'row_id']).agg(ae=('ae', 'mean'), ae0=('ae0', 'mean'), station=('station', 'first')).reset_index()
    w = m.pivot_table(index=['horizon_h', 'row_id', 'station'], columns='setting', values='ae').reset_index()
    w['ae0'] = m[m.setting == A].set_index(['horizon_h', 'row_id']).ae0.reindex(pd.MultiIndex.from_frame(w[['horizon_h', 'row_id']])).to_numpy()
    d = pd.to_datetime(info.loc[w.row_id, 'date'].to_numpy())
    w['week'] = d.isocalendar().week.to_numpy().astype(int); w['month'] = d.month
    w['season'] = np.select([w.month.isin([12, 1, 2]), w.month.isin([3, 4, 5]), w.month.isin([6, 7, 8])], ['DJF', 'MAM', 'JJA'], 'SON')
    w['region'] = info.loc[w.row_id, 'region'].to_numpy()
    return w

def stats_of(g):
    s = {k: g[k].sum() for k in (A, B, C, F, 'ae0')}
    sk = {k: 100 * (1 - s[k] / s['ae0']) for k in (A, B, C, F)}
    return {'skA': sk[A], 'skB': sk[B], 'skC': sk[C], 'skF': sk[F], 'dSk': sk[F] - sk[A],
            'dMAE': (s[F] - s[A]) / len(g), 'gap': 100 * (sk[F] - sk[A]) / (sk[C] - sk[A]),
            'gapB': 100 * (sk[B] - sk[A]) / (sk[C] - sk[A])}

def boot(g, unit, n=2000, seed=0):
    rs = np.random.RandomState(seed)
    units = g[unit].unique(); idx = {u: np.flatnonzero(g[unit].to_numpy() == u) for u in units}
    out = []
    for _ in range(n):
        pick = rs.choice(units, len(units))
        out.append(stats_of(g.iloc[np.concatenate([idx[u] for u in pick])]))
    return pd.DataFrame(out)

U = []
for ev in ['test 2024', 'extra 2025']:
    w = rows_of(ev)
    for h in H:
        g = w[w.horizon_h == h]
        pt = stats_of(g)
        row = {'eval': ev, 'horizon_h': h, 'n': len(g), **{k: round(v, 3) for k, v in pt.items()}}
        row['dMAE_mm'] = round(2 * pt['dMAE'], 3)
        for unit in ['station', 'week']:
            b = boot(g, unit)
            for k in ['dSk', 'dMAE', 'gap', 'skF', 'skA']:
                row[f'{k}_{unit}_lo'], row[f'{k}_{unit}_hi'] = np.round(np.percentile(b[k], [2.5, 97.5]), 3)
            row[f'dSk_{unit}_p_le0'] = round(float((b.dSk <= 0).mean()), 4)
        st = g.groupby('station')[[A, F, 'ae0']].sum()
        row['stations_F_better_A'] = int((st[F] < st[A]).sum())
        gain = 100 * (st[A] - st[F]) / st['ae0']
        row['station_gain_median'], row['station_gain_min'], row['station_gain_max'] = np.round([gain.median(), gain.min(), gain.max()], 2)
        for reg, gg in g.groupby('region'):
            s = stats_of(gg); row[f'dSk_{reg}'] = round(s['dSk'], 2); row[f'skF_{reg}'] = round(s['skF'], 2)
        for sea, gg in g.groupby('season'):
            s = stats_of(gg); row[f'dSk_{sea}'] = round(s['dSk'], 2); row[f'n_{sea}'] = len(gg)
        U.append(row)
U = pd.DataFrame(U); U.to_csv(OUT / 'a2_uncertainty.csv', index=False)
print(U.T.to_string())

# ---------------------------------------------------------------- 3. wetting-front effect by strata (24 h, F vs B)
TRN = feat[(feat.split == 'train') & ~feat.frozen_now]
w = rows_of('test 2024'); g = w[w.horizon_h == 24].copy()
r = info.loc[g.row_id]
g['past_rain'] = pd.cut(r.prcp_24h.to_numpy(), [-0.1, 1, 10, np.inf], labels=['<1 mm', '1-10 mm', '>=10 mm'], right=False).astype(str)
q = TRN.groupby('station').sm8.quantile([1 / 3, 2 / 3]).unstack()
lo_, hi_ = q.loc[g.station, 1 / 3].to_numpy(), q.loc[g.station, 2 / 3].to_numpy()
g['antecedent'] = np.where(r.sm8.to_numpy() < lo_, 'dry', np.where(r.sm8.to_numpy() > hi_, 'wet', 'medium'))
clay = soil.clay_20
cq = clay.quantile([1 / 3, 2 / 3])
tex = pd.Series(np.where(clay < cq.iloc[0], 'low clay', np.where(clay > cq.iloc[1], 'high clay', 'medium clay')), index=clay.index)
g['texture'] = tex.loc[g.station].to_numpy()
R['clay_tercile_bounds'] = [round(cq.iloc[0], 1), round(cq.iloc[1], 1)]
R['texture_n_stations'] = tex.value_counts().to_dict()
WF = []
for key in ['past_rain', 'antecedent', 'texture']:
    for lev, gg in g.groupby(key):
        sB, sF, s0 = gg[B].sum(), gg[F].sum(), gg.ae0.sum()
        rs = np.random.RandomState(1); st = gg.station.unique()
        bs = []
        for _ in range(1000):
            pick = rs.choice(st, len(st)); sub = pd.concat([gg[gg.station == s] for s in pick])
            bs.append(100 * (sub[B].sum() - sub[F].sum()) / sub.ae0.sum())
        WF.append({'stratum': key, 'level': lev, 'n': len(gg), 'n_stations': len(st), 'skill_B': round(100 * (1 - sB / s0), 2),
                   'skill_F': round(100 * (1 - sF / s0), 2), 'gain_pts': round(100 * (sB - sF) / s0, 2),
                   'gain_lo': round(np.percentile(bs, 2.5), 2), 'gain_hi': round(np.percentile(bs, 97.5), 2)})
WF = pd.DataFrame(WF); WF.to_csv(OUT / 'a3_wetting_front_strata.csv', index=False); print(WF.to_string(index=False))

# ---------------------------------------------------------------- 4. decisions: events, POD/FAR/CSI with CI, trend rule, alt thresholds
FC_Q, WP_Q, DRY_Q, SEASON = 0.90, 0.02, 0.20, range(4, 10)
TH = TRN.groupby('station').sm8.quantile([FC_Q, WP_Q]).unstack(); TH.columns = ['FC', 'WP']
MDRY = {qq: TRN.groupby(['station', 'month']).sm8.quantile(qq).rename('dry_thr') for qq in (0.10, 0.20, 0.30)}
FIT = feat[feat.split.isin(['train', 'val'])]
D = []
for h in H:
    pm = P9[(P9.horizon_h == h) & (P9['eval'] == 'test 2024')].groupby(['setting', 'row_id']).p.mean().unstack(0)[[A, B, F, C]]
    rr = info.loc[pm.index]
    clim = FIT.groupby(['station', 'month'])[H[h]].median().rename('clim')
    rr = rr.join(clim, on=['station', 'month'])
    d = pd.DataFrame({'horizon_h': h, 'row_id': pm.index, 'station': rr.station.to_numpy(), 'month': rr.month.to_numpy(),
                      'theta0': rr.sm8.to_numpy(), 'theta_obs': (rr.sm8 + rr[H[h]]).to_numpy()})
    d['Persistence'] = d.theta0
    d['Climatology'] = d.theta0 + rr.clim.fillna(0).to_numpy()
    d['Trend (7 d)'] = d.theta0 + (h / 168) * (rr.sm8 - rr.sm8_lag168).fillna(0).to_numpy()
    d['Trend (24 h)'] = d.theta0 + (h / 24) * rr.sm8_d24.fillna(0).to_numpy()
    for s, lab in [(A, 'Base (A)'), (B, 'GFS (B)'), (F, 'Final (F)'), (C, 'Oracle (C)')]:
        d[lab] = d.theta0 + pm[s].to_numpy()
    D.append(d)
D = pd.concat(D, ignore_index=True).join(TH, on='station')
METH = ['Persistence', 'Climatology', 'Trend (7 d)', 'Trend (24 h)', 'Base (A)', 'GFS (B)', 'Final (F)', 'Oracle (C)']

def cont(o, f):
    return np.array([(o & f).sum(), (o & ~f).sum(), (~o & f).sum()])
def sc(c):
    h_, m_, fa = c
    return {'POD': h_ / max(h_ + m_, 1), 'FAR': fa / max(h_ + fa, 1), 'CSI': h_ / max(h_ + m_ + fa, 1)}

EVT = []
def evaluate(name, mask, flag, thr_label, n_boot=1000):
    for h in H:
        d = D[(D.horizon_h == h) & mask(D)]
        obs = flag(d, d.theta_obs)
        sts = d.station.unique()
        for m in METH:
            fc = flag(d, d[m])
            c = cont(obs, fc); s = sc(c)
            per = {st: cont(obs[d.station.to_numpy() == st], fc[d.station.to_numpy() == st]) for st in sts}
            rs = np.random.RandomState(0); bb = []
            for _ in range(n_boot):
                pick = rs.choice(sts, len(sts)); bb.append(sc(np.sum([per[p] for p in pick], axis=0)))
            bb = pd.DataFrame(bb)
            EVT.append({'event': name, 'threshold': thr_label, 'horizon_h': h, 'method': m, 'n_rows': len(d), 'events': int(c[0] + c[1]),
                        'warnings': int(c[0] + c[2]), 'hits': int(c[0]), **{k: round(v, 4) for k, v in s.items()},
                        **{f'{k}_lo': round(np.percentile(bb[k], 2.5), 3) for k in s}, **{f'{k}_hi': round(np.percentile(bb[k], 97.5), 3) for k in s}})

dep = lambda d, th: (d.FC - th) / (d.FC - d.WP)
for mad in (0.4, 0.5, 0.6):
    evaluate('irrigation', lambda d, mad=mad: d.month.isin(SEASON) & (dep(d, d.theta0) < mad),
             lambda d, th, mad=mad: (dep(d, th) >= mad).to_numpy(), f'MAD {int(100 * mad)}%')
for qq in (0.10, 0.20, 0.30):
    Dq = D.drop(columns=[c for c in ['dry_thr'] if c in D]).join(MDRY[qq], on=['station', 'month'])
    D['dry_thr'] = Dq.dry_thr.to_numpy()
    evaluate('drought onset', lambda d: d.theta0 >= d.dry_thr, lambda d, th: (th < d.dry_thr).to_numpy(), f'p{int(100 * qq)}')
EVT = pd.DataFrame(EVT); EVT.to_csv(OUT / 'a4_decisions.csv', index=False)
print(EVT[EVT.threshold.isin(['MAD 50%', 'p20'])][['event', 'horizon_h', 'method', 'events', 'warnings', 'POD', 'FAR', 'CSI', 'CSI_lo', 'CSI_hi']].to_string(index=False))
print(EVT[~EVT.threshold.isin(['MAD 50%', 'p20']) & EVT.method.isin(['Climatology', 'Trend (7 d)', 'Base (A)', 'Final (F)'])][['event', 'threshold', 'horizon_h', 'method', 'events', 'CSI', 'CSI_lo', 'CSI_hi']].to_string(index=False))

# ---------------------------------------------------------------- 5. worked example (one 24-h forecast)
w = rows_of('test 2024'); g24 = w[w.horizon_h == 24]
pm = P9[(P9.horizon_h == 24) & (P9['eval'] == 'test 2024')].groupby(['setting', 'row_id']).p.mean().unstack(0)
cand = info.loc[g24.row_id].assign(pF=pm.loc[g24.row_id, F].to_numpy(), pA=pm.loc[g24.row_id, A].to_numpy())
cand = cand[(cand.prcp_24h >= 10) & (cand.y_d24 > 1) & (cand.y_d24 < 4)]
cand = cand.assign(errF=(cand.y_d24 - cand.pF).abs(), errA=(cand.y_d24 - cand.pA).abs())
cand = cand[(cand.errF < cand.errA)].sort_values('errF')
ex = cand.iloc[0]
R['example'] = {'station': int(ex.station), 'date': ex.date, 'theta0': float(ex.sm8), 'obs_delta': round(float(ex.y_d24), 2),
                'pred_F': round(float(ex.pF), 2), 'pred_A': round(float(ex.pA), 2), 'prcp_24h_past': round(float(ex.prcp_24h), 1),
                'sm2_now': float(ex.sm2), 'sm4_now': float(ex.sm4)}
S = g24[[F, 'ae0']].sum()
R['test24_MAE_F'] = round(S[F] / len(g24), 4); R['test24_MAE_pers'] = round(S['ae0'] / len(g24), 4)
R['test24_skill_F_from_rows'] = round(100 * (1 - S[F] / S['ae0']), 2)
print(cand.head(8)[['station', 'date', 'sm8', 'sm2', 'sm4', 'prcp_24h', 'y_d24', 'pF', 'pA']].to_string())

# ---------------------------------------------------------------- 6. buffers and sample bookkeeping
fr = feat.copy(); fr['d'] = pd.to_datetime(fr.date)
R['last_issue_day_per_split'] = fr.groupby('split').d.max().dt.strftime('%m-%d').to_dict()
json.dump(R, open(OUT / 'a_numbers.json', 'w'), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
