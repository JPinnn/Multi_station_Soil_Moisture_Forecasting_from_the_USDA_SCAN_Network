"""Recurrent baseline: LSTM over the preceding 168 h (3-hourly) of hourly SCAN variables + the 16 base features.
Same year split, L1 loss, delta target, 3 seeds; epochs chosen on 2023, refit on 2019-2023, scored on 2024 and 2025
(common rows with a full 168-h history, as for all configurations)."""
import sys, time, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch, torch.nn as nn
from stage2 import load_base, splits
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
feat, ho, X, H, PARAMS = load_base()
VARS = ['sm2', 'sm4', 'sm8', 'sm20', 'prcp_mm', 'tair', 'rh', 'srad', 'wind_ms']
s = pd.read_parquet('data/processed/scan_clean.parquet', columns=['station', 'ts'] + VARS)
stations = s.station.unique(); NH = 61368
st_off = {st: i * NH for i, st in enumerate(stations)}
t0h = s.ts.iloc[0]
A = s[VARS].to_numpy(np.float32)
issue_idx = np.array([st_off[st] for st in feat.station]) + ((pd.to_datetime(feat.ts_issue) - t0h) / pd.Timedelta(hours=1)).astype(int).to_numpy()
LAGS = np.arange(-168, 0, 3)                      # 56 steps, t-168 ... t-3
idx = issue_idx[:, None] + LAGS[None, :]
SEQ = A[idx]                                       # n x 56 x 9
# sanity: sm8 at t-1 vs window file
win = np.load('data/processed/ltsf_window_168h.npz')['win']
chk = A[issue_idx - 1, 2] - A[issue_idx, 2]
ok = ~np.isnan(chk) & ~np.isnan(win[:, -1])
print('window check max diff', np.nanmax(np.abs(chk[ok] - win[ok, -1])), flush=True)
TR = (feat.split == 'train').to_numpy()
mu, sd = np.nanmean(SEQ[TR], axis=(0, 1)), np.nanstd(SEQ[TR], axis=(0, 1))
SEQ = (SEQ - mu) / sd
M = np.isnan(SEQ).any(axis=2, keepdims=True).astype(np.float32)
SEQ = np.nan_to_num(SEQ, nan=0.0); SEQ = np.concatenate([SEQ, M], axis=2).astype(np.float32)
XS = feat[X].to_numpy(np.float32); xm, xs = np.nanmean(XS[TR], 0), np.nanstd(XS[TR], 0) + 1e-6
XS = np.nan_to_num((XS - xm) / xs, nan=0.0).astype(np.float32)

class Net(nn.Module):
    def __init__(s, nin, nx, hid=48):
        super().__init__(); s.rnn = nn.LSTM(nin, hid, batch_first=True)
        s.head = nn.Sequential(nn.Linear(hid + nx, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, q, x):
        _, (h, _) = s.rnn(q); return s.head(torch.cat([h[-1], x], 1)).squeeze(1)

def fit(rows, y, epochs, seed, val=None):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(SEQ.shape[2], XS.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3)
    q, x, yy = torch.tensor(SEQ[rows]), torch.tensor(XS[rows]), torch.tensor(y)
    hist = []
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(yy))
        for b in range(0, len(yy), 256):
            i = perm[b:b + 256]; opt.zero_grad()
            loss = (net(q[i], x[i]) - yy[i]).abs().mean(); loss.backward(); opt.step()
        if val is not None:
            hist.append(float(np.abs(predict(net, val[0]) - val[1]).mean()))
    return net, hist

def predict(net, rows):
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(rows), 2048):
            r = rows[b:b + 2048]; out.append(net(torch.tensor(SEQ[r]), torch.tensor(XS[r])).numpy())
    return np.concatenate(out)

rid = lambda m: np.where(m)[0]
ok_y = lambda c: feat[c].notna().to_numpy()
res, t0 = [], time.perf_counter()
for h, ycol in H.items():
    yv = feat[ycol].to_numpy(np.float32)
    tr = rid((feat.split == 'train').to_numpy() & ok_y(ycol))
    va = rid((feat.split == 'val').to_numpy() & ok_y(ycol))
    trva = rid(feat.split.isin(['train', 'val']).to_numpy() & ok_y(ycol))
    for seed in [0, 1, 2]:
        _, hist = fit(tr, yv[tr], 20, seed, val=(va, yv[va]))
        best = int(np.argmin(hist)) + 1
        net, _ = fit(trva, yv[trva], best, seed)
        for ev, sp in [('test 2024', 'test'), ('extra 2025', 'extra')]:
            r = rid((feat.split == sp).to_numpy() & feat.win_ok.to_numpy() & ok_y(ycol))
            p = predict(net, r)
            res.append(pd.DataFrame({'horizon_h': h, 'seed': seed, 'eval': ev, 'row_id': r, 'station': feat.station.to_numpy()[r], 'y': yv[r], 'p': p}))
        print(f'{h} h seed {seed}: best epoch {best}, val curve {np.round(hist,4).tolist()} | {time.perf_counter()-t0:.0f} s', flush=True)
P = pd.concat(res); P['ae'], P['ae0'] = (P.y - P.p).abs(), P.y.abs()
P.to_parquet('paper/extra_experiments/revision_2026_12/pred_lstm.parquet')
for (h, ev), g in P.groupby(['horizon_h', 'eval']):
    ps = g.groupby('seed')[['ae', 'ae0']].mean(); sk = 100 * (1 - ps.ae / ps.ae0)
    print(h, ev, 'n', len(g) // 3, 'MAE', round(ps.ae.mean(), 4), 'skill', round(sk.mean(), 2), 'sd', round(sk.std(ddof=0), 2), flush=True)
print('DONE')
