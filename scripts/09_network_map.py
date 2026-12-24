"""Map of the network structure: circuits by voltage, HVDC links, interconnectors and
transmission-connected power stations on the GB outline (NESO GSP regions, dissolved).

Usage: python scripts/09_network_map.py    -> docs/figures/network_map.png"""
import logging
import os

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pypsa
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

matplotlib.use('Agg')
logging.disable(logging.WARNING)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
n = pypsa.Network(os.path.join(ROOT, 'outputs', 'GB_ETYS2024_network_2024.nc'))
geo = os.path.join(ROOT, 'data', 'raw', 'neso', 'gsp', 'gsp_regions_20251204', 'Proj_4326',
                   'GSP_regions_4326_20251204.geojson')
gb = gpd.read_file(geo).dissolve().simplify(0.005)

TX, TX2, GR = '#191919', '#666666', '#e6e6e6'
VOLT = [(400, '#257de0', 1.5, '400 kV'), (275, '#f47230', 1.1, '275 kV'),
        (0, '#00b894', 0.5, '132 kV and below')]
b = n.buses
ac = b[b.carrier == 'AC']

fig, ax = plt.subplots(figsize=(8.2, 11))
gb.plot(ax=ax, color='#f4f4f4', edgecolor='#c8c8c8', linewidth=0.5, zorder=0)

# circuits, drawn lowest voltage first
xy = b[['x', 'y', 'v_nom']].rename(columns={'x': 'lon', 'y': 'lat'})
L = n.lines[['bus0', 'bus1']].join(xy, on='bus0').join(
    xy[['lon', 'lat']].rename(columns={'lon': 'lon1', 'lat': 'lat1'}), on='bus1')
L = L[(np.hypot(L.lon - L.lon1, L.lat - L.lat1) > 1e-4)]
for vmin, col, lw, lab in reversed(VOLT):
    vmax = {400: 1e9, 275: 399, 0: 274}[vmin]
    s = L[(L.v_nom >= vmin) & (L.v_nom <= vmax)]
    segs = np.stack([s[['lon', 'lat']].values, s[['lon1', 'lat1']].values], axis=1)
    ax.add_collection(LineCollection(segs, colors=col, linewidths=lw, zorder=2 + vmin / 400,
                                     capstyle='round'))

# embedded HVDC and interconnectors
dc = n.links[n.links.carrier == 'DC']
XMAX = 3.0
pos = {}                                     # external end, pulled onto the map edge
for name, r in dc.iterrows():
    x0, y0 = b.loc[r.bus0, ['x', 'y']]
    x1, y1 = b.loc[r.bus1, ['x', 'y']]
    ic = name.startswith('IC ')
    if ic:                                   # bus0 is the external end
        (xe, ye), (xg, yg) = (x0, y0), (x1, y1)
        if xe > XMAX:
            ye = yg + (ye - yg) * (XMAX - xg) / (xe - xg)
            xe = XMAX
        pos.setdefault(r.bus0, (xe, ye))
        xe, ye = pos[r.bus0]
        ax.plot([xg, xe], [yg, ye], color=TX2, lw=1.0, ls=(0, (1, 1.5)), zorder=4)
    else:
        ax.plot([x0, x1], [y0, y1], color=TX, lw=1.8, ls=(0, (4, 2)), zorder=4)
for bus, (xe, ye) in pos.items():
    ax.plot(xe, ye, 's', ms=5, color='white', mec=TX2, mew=1, zorder=5)
    left = xe < -4
    ax.annotate(bus.split(' ')[0], (xe, ye), xytext=(-6 if left else 6, 0),
                textcoords='offset points', fontsize=7.5, color=TX2, va='center',
                ha='right' if left else 'left', zorder=6)

# substations at 275/400 kV
sub = ac[(ac.v_nom >= 275) & ~ac.index.str.contains('external')]
ax.scatter(sub.x, sub.y, s=3, color=TX, zorder=5, linewidths=0)

# transmission-connected power stations, sized by capacity (summed per site)
g = n.generators[n.generators.connection == 'transmission'][['bus', 'p_nom']].join(b[['x', 'y']], on='bus')
site = g.groupby([g.x.round(3), g.y.round(3)]).p_nom.sum().reset_index()
ax.scatter(site.x, site.y, s=site.p_nom / 12, facecolors='none', edgecolors=TX2,
           linewidths=0.7, zorder=3)

ax.set_xlim(-8.3, 3.5)
ax.set_ylim(49.8, 61.0)
ax.set_aspect(1 / np.cos(np.radians(55)))
ax.axis('off')
hand = [Line2D([], [], color=c, lw=w * 1.6, label=l) for _, c, w, l in VOLT] + [
    Line2D([], [], color=TX, lw=1.8, ls=(0, (4, 2)), label='HVDC link inside GB'),
    Line2D([], [], color=TX2, lw=1.0, ls=(0, (1, 1.5)), label='Interconnector'),
    Line2D([], [], marker='o', ls='', ms=9, mfc='none', mec=TX2, label='Power station, 1 GW'),
    Line2D([], [], marker='o', ls='', ms=2.5, color=TX, label='Substation, 275/400 kV')]
ax.legend(handles=hand, loc='upper left', frameon=False, fontsize=8.5, labelcolor=TX)
nl = n.lines
ax.set_title('GB transmission network, ETYS 2024', loc='left', fontsize=13,
             fontweight='bold', color=TX)
ax.text(0.0, -0.01, f'{(ac.index.str.contains("external") == False).sum():,} buses, '
        f'{len(nl):,} circuits, {len(n.transformers):,} transformers, '
        f'{(~dc.index.str.startswith("IC ")).sum()} HVDC links, '
        f'{dc.index.str.startswith("IC ").sum()} interconnectors. Circuits drawn as straight lines '
        'between substations; transformers and couplers sit within sites.',
        transform=ax.transAxes, fontsize=7.5, color=TX2, va='top', wrap=True)
out = os.path.join(ROOT, 'docs', 'figures', 'network_map.png')
fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
print(out)
