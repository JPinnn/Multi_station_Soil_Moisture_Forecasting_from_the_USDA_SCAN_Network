import matplotlib as mpl, glob, os
from matplotlib import font_manager as fm
for f in glob.glob(os.path.expanduser('~/.fonts/LibertinusSans*.otf')): fm.fontManager.addfont(f)
mpl.rcParams.update({'font.family': 'Libertinus Sans', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'axes.edgecolor': '#333333', 'xtick.color': '#333333', 'ytick.color': '#333333',
    'axes.labelcolor': '#222222', 'text.color': '#222222'})
C = {'base': '#9EC5E8', 'final': '#C0612B', 'oracle': '#1F3A68', 'obs': '#111111', 'clim': '#F3DC8C',
     'oracle_bar': '#B7B1DC', 'ssurgo': '#A9D7A0', 'random': '#F7E7A6', 'gfs': '#E8B48C'}
W = 4.8
