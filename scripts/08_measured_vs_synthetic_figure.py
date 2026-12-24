"""Figure: hourly demand at one bus with measured substation data, against the synthetic
(standard-profile) model, and cooling efficiency (EER) against air temperature.

Usage: python scripts/08_measured_vs_synthetic_figure.py SYNTHETIC_DEMAND_NC [BUS]
SYNTHETIC_DEMAND_NC is a demand.nc built by step 4 with demand.measured.use: false."""
import os
import sys

import matplotlib
import matplotlib.dates as md
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use('Agg')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
syn = xr.open_dataset(sys.argv[1])
BUS = sys.argv[2] if len(sys.argv) > 2 else 'BOLN11'
mea = xr.open_dataset(os.path.join(ROOT, 'data', 'interim', 'demand', 'demand.nc'))
bw = xr.open_dataset(os.path.join(ROOT, 'data', 'interim', 'weather', 'bus_weather.nc'))
reg = str(mea.measured_source.sel(bus=BUS).values).split(';')[0].split(':')[-1]
G = pd.read_parquet(os.path.join(ROOT, 'data', 'interim', 'measured',
                                 'gsp_measured_gross_2024.parquet'))[reg]

TX, TX2, GR = '#191919', '#666666', '#e6e6e6'
S = ['#257de0', '#f47230', '#00b894', '#f2a600']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GR, 'axes.labelcolor': TX2,
                     'xtick.color': TX2, 'ytick.color': TX2, 'text.color': TX})
fig, ax = plt.subplots(2, 2, figsize=(12, 7.4))


def style(a, title, unit, dates=True):
    a.set_title(title, loc='left', fontsize=10, color=TX, fontweight='bold')
    a.set_ylabel(unit)
    a.grid(axis='y', color=GR, lw=0.6)
    a.spines[['top', 'right']].set_visible(False)
    a.tick_params(length=0)
    if dates:
        a.xaxis.set_major_locator(md.DayLocator())
        a.xaxis.set_major_formatter(md.DateFormatter('%a %d'))


for a, (t0, t1, lab) in zip(ax[0], [('2024-01-15', '2024-01-21T23', '15–21 Jan 2024'),
                                    ('2024-07-29', '2024-08-04T23', '29 Jul – 4 Aug 2024')]):
    s_ = syn.total.sel(bus=BUS, snapshot=slice(t0, t1)).to_series()
    m_ = mea.total.sel(bus=BUS, snapshot=slice(t0, t1)).to_series()
    a.plot(s_.index, s_.values, color=TX2, lw=1.5, ls='--', label='Synthetic (standard profiles)')
    a.plot(m_.index, m_.values, color=S[0], lw=2, label='From UKPN meters (gross of embedded PV/wind)')
    style(a, f'({"a" if t0 < "2024-06" else "b"}) Total demand at bus {BUS}, {lab}', 'MW')
    a.set_ylim(0, max(s_.max(), m_.max()) * 1.3)
    a.legend(loc='upper left', frameon=False, fontsize=8, ncol=1)

# c: daily energy over the year, both versions
a = ax[1, 0]
s_d = syn.total.sel(bus=BUS).to_series().resample('D').mean()
m_d = mea.total.sel(bus=BUS).to_series().resample('D').mean()
a.plot(s_d.index, s_d.values, color=TX2, lw=1.2, ls='--', label='Synthetic')
a.plot(m_d.index, m_d.values, color=S[0], lw=1.6, label='From meters')
style(a, f'(c) Daily mean demand at bus {BUS}, 2024', 'MW', dates=False)
a.xaxis.set_major_locator(md.MonthLocator())
a.xaxis.set_major_formatter(md.DateFormatter('%b'))
a.legend(loc='upper center', frameon=False, fontsize=8, ncol=2)
a.set_ylim(0, max(s_d.max(), m_d.max()) * 1.25)

# d: EER vs air temperature at this bus
a = ax[1, 1]
T = bw.T2m.sel(bus=BUS).values
for v, lab, c in (('eer_ashp_w18', 'Air-to-water HP, 18 °C water', S[2]),
                  ('eer_split_ac', 'Split AC / air-to-air HP', S[0]),
                  ('eer_ashp_w7', 'Air-to-water HP, 7 °C water', S[3]),
                  ('eer_portable', 'Portable AC', S[1])):
    e = mea[v].sel(bus=BUS).values
    o = np.argsort(T)
    a.plot(T[o], e[o], color=c, lw=2, label=lab)
style(a, '(d) Cooling efficiency (EER) against air temperature', 'EER (–)', dates=False)
a.set_xlabel('Air temperature at 2 m (°C)')
a.set_xlim(15, max(32, T.max() + 1))
a.set_ylim(0, 11)
a.legend(loc='upper right', frameon=False, fontsize=8)
fig.suptitle(f'Measured versus synthetic demand, and cooling efficiency (bus {BUS}, GSP region {reg})',
             x=0.01, ha='left', fontsize=12, fontweight='bold')
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = os.path.join(ROOT, 'docs', 'figures', 'measured_vs_synthetic.png')
fig.savefig(out, dpi=200, facecolor='white')
print(out)
