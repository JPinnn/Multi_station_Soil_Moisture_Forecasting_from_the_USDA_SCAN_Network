"""Fig. 1: map of the 22 SCAN stations. Redrawn for the TAIMMA revision so that the two Colorado
stations (Nunn #1 and CPER, 3 km apart) no longer hide each other: both markers are drawn slightly apart
with thin leader lines to their true positions."""
import json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import pandas as pd

geo, meta, out = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 7})
G = json.load(open(geo))
S = pd.read_csv(meta)
ABB = {'Colorado': 'CO', 'New Mexico': 'NM', 'Texas': 'TX', 'Oklahoma': 'OK', 'Kansas': 'KS', 'Nebraska': 'NE',
       'Wyoming': 'WY', 'South Dakota': 'SD', 'Iowa': 'IA', 'Missouri': 'MO', 'Arkansas': 'AR', 'Louisiana': 'LA',
       'Arizona': 'AZ', 'Utah': 'UT'}
STUDY = {'CO', 'NM', 'TX', 'OK', 'KS', 'NE'}
LAB = {'CO': (-105.6, 38.9), 'NM': (-105.9, 32.5), 'TX': (-98.3, 30.9), 'OK': (-96.9, 34.95), 'KS': (-98.3, 38.4),
       'NE': (-99.8, 41.5), 'WY': (-107.5, 42.6), 'SD': (-100.3, 43.6), 'IA': (-93.4, 41.9), 'MO': (-92.4, 38.3),
       'AR': (-92.4, 34.8), 'LA': (-92.0, 31.0), 'AZ': (-111.7, 34.3), 'UT': (-111.7, 39.3)}
X0, X1, Y0, Y1 = -113.5, -90.0, 27.4, 44.0

fig, ax = plt.subplots(figsize=(2.787, 2.256))
fig.subplots_adjust(left=0.13, right=0.985, bottom=0.11, top=0.985)
ax.set_facecolor('#F7F7F5')
for f in G['features']:
    ab = ABB.get(f['properties']['name'])
    geom = f['geometry']
    polys = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
    for poly in polys:
        ring = poly[0]
        if ab in STUDY:
            fc, ec, lw = '#E8E6E1', '#9A9893', 0.7
        else:
            fc, ec, lw = '#F2F2F0', '#D3D3D0', 0.5
        ax.add_patch(Polygon(ring, closed=True, fc=fc, ec=ec, lw=lw, zorder=1))
for ab, (x, y) in LAB.items():
    st = ab in STUDY
    ax.text(x, y, ab, ha='center', va='center', fontsize=8 if st else 6.5, fontweight='bold' if st else 'normal',
            color='#555555' if st else '#A8A8A5', zorder=2)

core, ext = S[S.region == 'core'], S[S.region == 'extended']
ax.scatter(core.lon, core.lat, s=16, marker='o', c='#2F6FD0', ec='white', lw=0.6, zorder=4,
           label=f'Core region ({len(core)})')
# two Colorado stations 3 km apart: draw them apart with leader lines to the true positions
OFFSET = {2017: (-0.45, 0.35), 2197: (0.45, -0.35)}
xs, ys = [], []
for _, r in ext.iterrows():
    dx, dy = OFFSET.get(int(r.station), (0, 0))
    if dx or dy:
        ax.plot([r.lon, r.lon + dx], [r.lat, r.lat + dy], color='#777777', lw=0.5, zorder=3)
    xs.append(r.lon + dx); ys.append(r.lat + dy)
ax.scatter(xs, ys, s=20, marker='^', c='#E8692B', ec='white', lw=0.6, zorder=4, label=f'Extended dry region ({len(ext)})')

ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1); ax.set_aspect(1.15)
ax.set_xticks([-110, -105, -100, -95, -90]); ax.set_xticklabels(['110°W', '105°W', '100°W', '95°W', '90°W'])
ax.set_yticks([30, 35, 40]); ax.set_yticklabels(['30°N', '35°N', '40°N'])
ax.tick_params(labelsize=6.5, length=2, color='#888888', labelcolor='#555555')
for s in ax.spines.values():
    s.set_color('#BBBBBB'); s.set_linewidth(0.6)
leg = ax.legend(title='SCAN stations', loc='lower left', fontsize=5.6, title_fontsize=5.8, frameon=True,
                framealpha=0.95, edgecolor='#CCCCCC', handletextpad=0.2, borderpad=0.35, labelspacing=0.25, handlelength=1.2, borderaxespad=0.3)
fig.savefig(out)
fig.savefig(out.replace('.pdf', '.png'), dpi=200)
