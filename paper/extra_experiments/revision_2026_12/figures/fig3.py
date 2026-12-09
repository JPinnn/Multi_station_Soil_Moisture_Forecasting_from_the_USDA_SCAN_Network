import sys; sys.path.insert(0, 'paper/extra_experiments/revision_2026_12/figures'); sys.path.insert(0, 'src')
from style import *
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from stage2 import load_base
feat, ho, X, H, PARAMS = load_base()
P = pd.read_parquet('data/processed/pred_step9.parquet'); P = P[P['eval'] == 'test 2024']
info = feat.set_index('row_id')
bins = [0, 0.5, 5, 10, 25, 50, np.inf]; labs = ['<0.5', '0.5–5', '5–10', '10–25', '25–50', '>50']
names = {'A. current (16 features)': 'base', 'F. final stage-2 model': 'final', 'C. + future rain (oracle)': 'oracle'}
fig, axes = plt.subplots(1, 2, figsize=(W, 1.62), sharey=True)
rows = []
for ax, h in zip(axes, [24, 72]):
    g = P[P.horizon_h == h].copy()
    g['cls'] = pd.cut(info.loc[g.row_id, f'fut_prcp_{h}h'].to_numpy(), bins, labels=labs, right=False)
    m = g.groupby(['cls', 'setting'], observed=True).p.mean().unstack()
    one = g[(g.seed == 0) & (g.setting == 'A. current (16 features)')]; obs = one.groupby('cls', observed=True).y.mean(); n = one.groupby('cls', observed=True).size()
    x = np.arange(len(labs))
    ax.axhline(0, color='#CFDDEA', lw=0.5, zorder=0)
    ax.plot(x, obs.values, color=C['obs'], lw=1.0, marker='o', ms=3, label='Observed', zorder=5)
    ax.plot(x, m['C. + future rain (oracle)'].values, color=C['oracle'], lw=1.3, ls=(0, (4, 2)), label='Oracle', zorder=4)
    ax.plot(x + 0.09, m['F. final stage-2 model'].values, color=C['final'], lw=1.8, marker='s', ms=3.2, label='Final (F)', zorder=6)
    ax.plot(x - 0.09, m['A. current (16 features)'].values, color=C['base'], lw=1.8, marker='^', ms=3.4, label='Base (A)', zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([f'{l}\nn = {k}' for l, k in zip(labs, n.values)], fontsize=6.6)
    ax.set_title(f'{h}-h forecast', loc='left', fontweight='bold')
    for c in labs:
        rows.append({'h': h, 'cls': c, 'n': int(n[c]), 'obs': obs[c], **{names[s]: m.loc[c, s] for s in names}})
axes[0].set_ylabel('Change at 20 cm (% points)'); axes[0].set_yticks([0, 2, 4, 6, 8]); axes[1].tick_params(labelleft=True)
for a in axes: a.set_xlabel('Observed rain in the forecast window (mm)', fontsize=7.5, labelpad=2)

hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.03), handlelength=2.6)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.5)
fig.savefig('paper/extra_experiments/revision_2026_12/figures/fig_rain_response_col2.pdf'); fig.savefig('paper/extra_experiments/revision_2026_12/figures/fig_rain_response_col2.png', dpi=200)
print(pd.DataFrame(rows).round(2).to_string(index=False))
