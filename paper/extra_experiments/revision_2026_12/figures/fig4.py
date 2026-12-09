import sys; sys.path.insert(0, 'paper/extra_experiments/revision_2026_12/figures')
from style import *
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R = pd.read_csv('paper/extra_experiments/revision_2026_12/placebo5_rows.csv')
pm = R.groupby(['kind', 'horizon_h'])['skill_%'].agg(['mean', 'min', 'max'])
print(pm.round(2)); print('draws', R.draw.nunique())
V = {'test': {'A': [10.86, 13.87], 'S': [11.54, 14.58]}, 'loso': {'A': [7.73, 10.22], 'S': [5.22, 7.27]}}
fig, axes = plt.subplots(1, 2, figsize=(W, 1.62), sharey=True)
for ax, (kind, title) in zip(axes, [('test', 'Seen stations (2024)'), ('loso', 'Unseen stations (LOSO)')]):
    x = np.arange(2); w = 0.26
    vals = [(V[kind]['A'], 'Base (A)', '#A7ABB1'), (V[kind]['S'], '+ SSURGO soil', '#8C6D46'),
            ([pm.loc[(kind, h), 'mean'] for h in (24, 72)], '+ Random constants', '#D9B98C')]
    for k, (v, lab, col) in enumerate(vals):
        b = ax.bar(x + (k - 1) * w, v, w * 0.92, color=col, label=lab, edgecolor='none')
        ax.bar_label(b, labels=[f'{u:.1f}' for u in v], fontsize=6.5, fontweight='bold', padding=1.5)
    ax.set_xticks(x); ax.set_xticklabels(['24 h', '72 h']); ax.set_title(title, loc='left', fontweight='bold')
    ax.set_ylim(0, 17.5)
axes[0].set_ylabel('Skill (%)')
hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, ncol=3, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
fig.savefig('paper/extra_experiments/revision_2026_12/figures/fig_soil_placebo_colv2.pdf'); fig.savefig('paper/extra_experiments/revision_2026_12/figures/fig_soil_placebo_colv2.png', dpi=200)
