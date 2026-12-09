import sys; sys.path.insert(0, 'paper/extra_experiments/revision_2026_12/figures')
from style import *
import matplotlib.pyplot as plt, numpy as np, pandas as pd
E = pd.read_csv('report/table_s2_10_events.csv')
M = [('climatology drift', 'Climatology', '#C9CBCF'), ('A. current (16 features)', 'Base (A)', '#A7ABB1'),
     ('F. final stage-2 model', 'Final (F)', '#1D4F91'), ('C. + future rain (oracle)', 'Oracle', '#F1F2F4')]
fig, axes = plt.subplots(1, 2, figsize=(W, 1.62), sharey=True)
for ax, (ev, title) in zip(axes, [('irrigation trigger', 'Irrigation trigger'), ('drought entry', 'Drought onset')]):
    x = np.arange(2); w = 0.2
    for k, (m, lab, col) in enumerate(M):
        v = [E[(E.event == ev) & (E.horizon_h == h) & (E.method == m)].CSI.iloc[0] for h in (24, 72)]
        hatch = '///' if lab == 'Oracle' else None
        b = ax.bar(x + (k - 1.5) * w, v, w * 0.92, color=col, label=lab, edgecolor='#B5B8BD' if hatch else 'none', hatch=hatch, linewidth=0.6)
        ax.bar_label(b, labels=[f'{u:.2f}' for u in v], fontsize=6.3, fontweight='bold', padding=1.5)
    n = [E[(E.event == ev) & (E.horizon_h == h)].events.iloc[0] for h in (24, 72)]
    ax.set_xticks(x); ax.set_xticklabels([f'24 h ({n[0]} events)', f'72 h ({n[1]} events)'])
    ax.set_title(title, loc='left', fontweight='bold'); ax.set_ylim(0, 0.66)
axes[0].set_ylabel('CSI')
hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, ncol=4, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
fig.savefig('paper/extra_experiments/revision_2026_12/figures/fig_decision_colv2.pdf'); fig.savefig('paper/extra_experiments/revision_2026_12/figures/fig_decision_colv2.png', dpi=200)
