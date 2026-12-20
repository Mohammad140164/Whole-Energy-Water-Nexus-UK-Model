"""Simplest use of the model: load the network, run a power flow for one day, and look at
line loading against the weather-dependent (dynamic) rating and at demand at one bus.

Usage: python scripts/run_example.py [DAY] [BUS]     e.g. 2024-07-31 BOLN11
Needs only the files in outputs/ (pip install "pypsa<1.1" xarray netcdf4)."""
import logging
import os
import sys

import pypsa
import xarray as xr

logging.disable(logging.WARNING)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
O = os.path.join(ROOT, 'outputs')
DAY = sys.argv[1] if len(sys.argv) > 1 else '2024-07-31'
BUS = sys.argv[2] if len(sys.argv) > 2 else 'BOLN11'

# 1. the network: buses, lines, transformers, generators, loads, heat and cooling buses
n = pypsa.Network(os.path.join(O, 'GB_ETYS2024_network_2024.nc'))
print(n)

# 2. linear (DC) power flow with the 2024 dispatch, for every hour of one day
hours = n.snapshots[n.snapshots.normalize() == DAY]
n.lpf(snapshots=hours)

# 3. loading of each circuit against its hourly rating (dynamic for overhead lines)
rating = n.lines.s_nom * n.get_switchable_as_dense('Line', 's_max_pu').loc[hours]
loading = n.lines_t.p0.loc[hours].abs() / rating
top = loading.max().sort_values(ascending=False).head(10)
print(f'\nmost loaded circuits on {DAY} (share of the hourly rating):')
print(top.round(2).to_string())

# 4. demand components at one bus, and its weather
d = xr.open_dataset(os.path.join(O, 'GB_ETYS2024_bus_demand_2024.nc')).sel(bus=BUS)
w = xr.open_dataset(os.path.join(O, 'GB_ETYS2024_bus_weather_2024.nc')).sel(bus=BUS)
cols = ['base_residential', 'base_commercial', 'base_industrial', 'heating_elec_2024',
        'cooling', 'total_electric_demand', 'hp_full_elec', 'cool_full_elec_split']
tab = d[cols].sel(snapshot=DAY).to_dataframe()[cols]
tab['T2m'] = w.T2m.sel(snapshot=DAY).values
tab['eer_split_ac'] = d.eer_split_ac.sel(snapshot=DAY).values
print(f'\nbus {BUS} on {DAY} (MW; measured share of its demand shape: '
      f'{float(d.measured_share):.0%}):')
print(tab.iloc[::3].round(1).to_string())
