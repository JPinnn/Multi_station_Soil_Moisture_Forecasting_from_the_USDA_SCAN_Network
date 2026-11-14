"""Ham dung chung cho giai doan 2 (Buoc 7-10).

Moi notebook giai doan 2 deu so voi mo hinh goc cua Buoc 6 tren CUNG du lieu, CUNG cach chia nam,
CUNG tham so LightGBM, CUNG seed. Chi khac danh sach bien.
"""
import json, hashlib, pathlib, time
import numpy as np
import pandas as pd
from scipy import stats
from lightgbm import LGBMRegressor

ROOT = pathlib.Path('.')
PROCESSED, REPORT = ROOT / 'data/processed', ROOT / 'report'
SEEDS = [0, 1, 2, 3, 4]
LGBM_BASE = {'subsample_freq': 1, 'verbose': -1, 'n_jobs': -1}
ORACLE_COLS = {24: ['fut_prcp_24h'], 72: ['fut_prcp_24h', 'fut_prcp_72h']}      # giong Buoc 6 (6b.3)
FORBIDDEN_PREFIX = ('y_', 'fut_', 'y24_', 'y72_')
RAIN_BINS, RAIN_LABELS = [0, 1, 10, np.inf], ['dry (<1 mm)', 'light (1-10 mm)', 'heavy (>=10 mm)']
BIG_RISE = 3.0
REF_SKILL = {24: 10.86, 72: 13.87}                                               # Buoc 6, test 2024


# ----------------------------------------------------------------------------- du lieu
def load_base():
    """Nap feat.parquet dung nhu Buoc 4 da kiem tra; tra ve (feat, ho, X_cols, H, PARAMS)."""
    ho = json.load(open(PROCESSED / 'step4_handover.json', encoding='utf-8'))
    f_feat = PROCESSED / 'feat.parquet'
    assert hashlib.sha256(f_feat.read_bytes()).hexdigest() == ho['feat_sha256'], 'feat.parquet khac Buoc 4'
    feat = pd.read_parquet(f_feat)
    win = np.load(ROOT / ho['window']['file'])['win']
    feat['row_id'] = np.arange(len(feat))
    feat['win_ok'] = ~np.isnan(win).any(axis=1)
    feat['date'] = feat['date'].astype(str)
    X_cols = list(ho['features'])
    H = {int(h): v['delta'] for h, v in ho['horizons'].items()}
    PARAMS = {int(h): v['params'] for h, v in json.load(open(REPORT / 'params_best.json', encoding='utf-8')).items()}
    return feat, ho, X_cols, H, PARAMS


def add_columns(feat, extra, on=('station', 'date'), cols=None):
    """Ghep them cot vao feat (left join), khong duoc doi so dong hay thu tu dong."""
    cols = cols or [c for c in extra.columns if c not in on]
    n0 = len(feat)
    out = feat.merge(extra[list(on) + cols], on=list(on), how='left')
    assert len(out) == n0 and (out['row_id'].to_numpy() == np.arange(n0)).all(), 'ghep cot lam doi dong'
    return out


def check_no_leak(cols):
    bad = [c for c in cols if c.startswith(FORBIDDEN_PREFIX)]
    assert not bad, f'Cot bi cam (tuong lai) trong bien: {bad}'


def splits(feat, ho):
    S = {s: feat[feat.split == s].sort_values(['station', 'date']).reset_index(drop=True) for s in ho['split_order']}
    assert all(len(S[s]) == ho['splits'][s]['n_rows'] for s in S), 'so dong cac tap khac Buoc 4'
    return S


def make_lgbm(params, seed):
    return LGBMRegressor(random_state=seed, **{**LGBM_BASE, **params})


# ----------------------------------------------------------------------------- huan luyen
def run_configs(feat, ho, H, PARAMS, configs, seeds=SEEDS, fit_on=('train', 'val'),
                eval_on=(('test 2024', 'test'), ('extra 2025', 'extra')), common_rows=True, allow_oracle=False, verbose=True):
    """configs: {ten: {h: [cot]}}. Hoc tren fit_on, du bao eval_on. Tra ve bang du bao tung dong."""
    S = splits(feat, ho)
    FIT = pd.concat([S[s] for s in fit_on], ignore_index=True)
    EV = {name: (S[s][S[s].win_ok] if common_rows else S[s]).reset_index(drop=True) for name, s in eval_on}
    out, t0 = [], time.perf_counter()
    for h in H:
        for name, cfg in configs.items():
            cols = cfg[h]
            if not allow_oracle or 'oracle' not in name.lower():
                check_no_leak(cols)
            for s in seeds:
                m = make_lgbm(PARAMS[h], s).fit(FIT[cols], FIT[H[h]])
                for ev_name, ev in EV.items():
                    out.append(pd.DataFrame({'horizon_h': h, 'setting': name, 'seed': s, 'eval': ev_name,
                                             'row_id': ev.row_id.to_numpy(), 'station': ev.station.to_numpy(),
                                             'y': ev[H[h]].to_numpy(), 'p': m.predict(ev[cols])}))
            if verbose:
                print(f'  {h} h | {name:38s} xong | {time.perf_counter() - t0:5.0f} s')
    P = pd.concat(out, ignore_index=True)
    P['ae'], P['ae0'] = (P.y - P.p).abs(), P.y.abs()
    return P


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(run, 1.0)
    return adj


def summarize(P, base, oracle=None, n_boot=1000, boot_seed=0):
    """Bang tong hop moi (tam, tap cham, cau hinh): MAE, skill, CI bootstrap theo tram, so tram tot hon,
    Wilcoxon theo tram so voi `base` (hieu chinh Holm trong tung tam x tap cham), ty le lap khoang cach toi oracle."""
    rs = np.random.RandomState(boot_seed)
    rows, per_st = [], []
    for (h, ev, setting), g in P.groupby(['horizon_h', 'eval', 'setting'], sort=False):
        ps = g.groupby('seed')[['ae', 'ae0']].mean()
        sk = 100 * (1 - ps.ae / ps.ae0)
        st = g.groupby(['station', 'seed'])[['ae', 'ae0']].sum().groupby('station').mean()
        n = g[g.seed == g.seed.min()].groupby('station').size()
        a, b = st.ae.to_numpy(), st.ae0.to_numpy(); k = len(a)
        boots = [100 * (1 - a[i].sum() / b[i].sum()) for i in (rs.randint(0, k, k) for _ in range(n_boot))]
        rows.append({'horizon_h': h, 'eval': ev, 'setting': setting, 'n_rows': int(n.sum()),
                     'MAE': ps.ae.mean(), 'MAE_persistence': ps.ae0.mean(), 'skill_%': sk.mean(), 'skill_sd': sk.std(ddof=0),
                     'CI_low_%': np.percentile(boots, 2.5), 'CI_high_%': np.percentile(boots, 97.5),
                     'stations_better': int((st.ae < st.ae0).sum()), 'n_stations': k})
        per_st.append(pd.DataFrame({'horizon_h': h, 'eval': ev, 'setting': setting, 'station': st.index,
                                    'MAE': (st.ae / n).to_numpy(), 'MAE_persistence': (st.ae0 / n).to_numpy()}))
    SUM, BYST = pd.DataFrame(rows), pd.concat(per_st, ignore_index=True)
    BYST['skill_%'] = 100 * (1 - BYST.MAE / BYST.MAE_persistence)
    SUM['p_vs_base'], SUM['p_vs_base_holm'], SUM['gap_closed_%'] = np.nan, np.nan, np.nan
    for (h, ev), g in SUM.groupby(['horizon_h', 'eval']):
        piv = BYST[(BYST.horizon_h == h) & (BYST['eval'] == ev)].pivot(index='station', columns='setting', values='MAE')
        others = [s for s in g.setting if s != base and s != oracle]
        pv = [stats.wilcoxon(piv[s], piv[base]).pvalue for s in others]
        if pv:
            for s, p_raw, p_adj in zip(others, pv, holm(pv)):
                m = (SUM.horizon_h == h) & (SUM['eval'] == ev) & (SUM.setting == s)
                SUM.loc[m, 'p_vs_base'], SUM.loc[m, 'p_vs_base_holm'] = p_raw, p_adj
        if oracle is not None and oracle in set(g.setting):
            skb = g.set_index('setting')['skill_%']
            for s in others:
                m = (SUM.horizon_h == h) & (SUM['eval'] == ev) & (SUM.setting == s)
                SUM.loc[m, 'gap_closed_%'] = 100 * (skb[s] - skb[base]) / (skb[oracle] - skb[base])
    return SUM, BYST


def by_rain(P, feat, H):
    """Skill theo luong mua THAT trong thoi gian du bao (chi de chia nhom) va nhom 'dat am vot len'."""
    info = feat.set_index('row_id')
    rows = []
    for h in H:
        g = P[P.horizon_h == h].copy()
        g['rain'] = pd.cut(info.loc[g.row_id, f'fut_prcp_{h}h'].to_numpy(), RAIN_BINS, labels=RAIN_LABELS, right=False).astype(object)
        g['big'] = np.where(g.y > BIG_RISE, f'big rise (>{BIG_RISE:g} pts)', None)
        for key in ['rain', 'big']:
            for (ev, setting, grp), gg in g.dropna(subset=[key]).groupby(['eval', 'setting', key], sort=False):
                ps = gg.groupby('seed')[['ae', 'ae0']].mean()
                rows.append({'horizon_h': h, 'eval': ev, 'group': grp, 'setting': setting,
                             'n_rows': int((gg.seed == gg.seed.min()).sum()), 'MAE': ps.ae.mean(),
                             'MAE_persistence': ps.ae0.mean(), 'skill_%': 100 * (1 - ps.ae.mean() / ps.ae0.mean())})
    return pd.DataFrame(rows)


def loso(feat, ho, H, PARAMS, configs, seed=0, eval_split='test', verbose=True):
    """Tram chua thay: bo ra tung tram, hoc tren cac tram con lai (train + val), cham tram bi bo (tap eval_split)."""
    S = splits(feat, ho)
    FIT = pd.concat([S['train'], S['val']], ignore_index=True)
    EV = S[eval_split][S[eval_split].win_ok].reset_index(drop=True)
    rows, t0 = [], time.perf_counter()
    for h in H:
        for name, cfg in configs.items():
            cols = cfg[h]; check_no_leak(cols)
            for st in sorted(EV.station.unique()):
                tr, te = FIT[FIT.station != st], EV[EV.station == st]
                p = make_lgbm(PARAMS[h], seed).fit(tr[cols], tr[H[h]]).predict(te[cols])
                y = te[H[h]].to_numpy()
                rows.append({'horizon_h': h, 'setting': name, 'station': st, 'n': len(te),
                             'sum_ae': np.abs(y - p).sum(), 'sum_ae0': np.abs(y).sum()})
            if verbose:
                print(f'  tram chua thay {h} h | {name:30s} xong | {time.perf_counter() - t0:5.0f} s')
    L = pd.DataFrame(rows)
    L['skill_%'] = 100 * (1 - L.sum_ae / L.sum_ae0)
    return L


def loso_summary(L, base):
    out = []
    for (h, setting), g in L.groupby(['horizon_h', 'setting'], sort=False):
        r = {'horizon_h': h, 'setting': setting, 'skill_pooled_%': 100 * (1 - g.sum_ae.sum() / g.sum_ae0.sum()),
             'stations_better': int((g.sum_ae < g.sum_ae0).sum()), 'n_stations': len(g)}
        if setting != base:
            b = L[(L.horizon_h == h) & (L.setting == base)].set_index('station')
            gg = g.set_index('station')
            r['p_vs_base'] = stats.wilcoxon(gg.sum_ae / gg.n, b.loc[gg.index].sum_ae / b.loc[gg.index].n).pvalue
        out.append(r)
    return pd.DataFrame(out)


def check_base(SUM, setting, tol=0.3):
    """Phien ban goc phai ra lai ket qua Buoc 6 (test 2024)."""
    t = SUM[(SUM['eval'] == 'test 2024') & (SUM.setting == setting)].set_index('horizon_h')['skill_%']
    ok = all(abs(t[h] - REF_SKILL[h]) < tol for h in t.index)
    print(('DAT ' if ok else 'LOI ') + f'phien ban goc ra lai Buoc 6: {t.round(2).to_dict()} vs {REF_SKILL}')
    return ok


def show(df, cols=None, nd=3):
    with pd.option_context('display.width', 220, 'display.max_columns', 40, 'display.max_colwidth', 40):
        print((df[cols] if cols else df).round(nd).to_string(index=False))
