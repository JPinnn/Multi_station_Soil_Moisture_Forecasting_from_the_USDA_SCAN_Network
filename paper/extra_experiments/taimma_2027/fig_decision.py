"""Fig. 5 (revision): CSI of the decision experiment. Persistence never issues a warning, so it is replaced by a
simple trend rule (the past 7-day change extrapolated over the lead time).  python -I fig_decision.py <a4_decisions.csv> <out.pdf>"""
import sys, glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import font_manager as fm
for f in glob.glob(os.path.expanduser('~/.fonts/LibertinusSans*.otf')): fm.fontManager.addfont(f)
mpl.rcParams.update({'font.family': 'Libertinus Sans', 'font.size': 7, 'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'axes.edgecolor': '#555555', 'xtick.color': '#555555', 'ytick.color': '#555555', 'text.color': '#222222'})
E = pd.read_csv(sys.argv[1])
E = E[E.threshold.isin(['MAD 50%', 'p20'])]
M = [('Climatology', 'Climatology', '#D9DBDE', None), ('Trend (7 d)', 'Trend rule', '#BCC0C6', None),
     ('Base (A)', 'Base (A)', '#979DA6', None), ('Final (F)', 'Final (F)', '#1D4F91', None), ('Oracle (C)', 'Oracle', '#F3F4F6', '////')]
fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.6), sharey=True)
for ax, (ev, title) in zip(axes, [('irrigation', 'Irrigation trigger'), ('drought onset', 'Drought onset')]):
    x = np.arange(2); w = 0.16
    for k, (m, lab, col, hatch) in enumerate(M):
        v = [E[(E.event == ev) & (E.horizon_h == h) & (E.method == m)].CSI.iloc[0] for h in (24, 72)]
        b = ax.bar(x + (k - 2) * w, v, w * 0.92, color=col, label=lab, hatch=hatch,
                   edgecolor='#B5B8BD' if hatch else 'none', linewidth=0.5)
        ax.bar_label(b, labels=[f'{u:.2f}' for u in v], fontsize=4.6, rotation=90, padding=1.2)
    ax.set_xticks(x); ax.set_xticklabels(['24 h', '72 h'])
    ax.set_title(title, loc='left', fontweight='bold', fontsize=7.5); ax.set_ylim(0, 0.72)
    ax.grid(axis='y', color='#EEEEEE', lw=0.5); ax.set_axisbelow(True); ax.tick_params(labelsize=6)
axes[0].set_ylabel('CSI', fontsize=6.5)
hd, lb = axes[0].get_legend_handles_labels()
fig.legend(hd, lb, ncol=5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, -0.015), fontsize=5.6,
           handlelength=1.1, columnspacing=0.9, handletextpad=0.35)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
fig.savefig(sys.argv[2]); fig.savefig(sys.argv[2].replace('.pdf', '.png'), dpi=250)
