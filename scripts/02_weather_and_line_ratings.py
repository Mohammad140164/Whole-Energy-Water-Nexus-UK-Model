"""Step 2: hourly weather at every bus and dynamic thermal ratings of every overhead line.

Inputs : data/interim/network/{buses,lines}.csv (step 1), ERA5 GB box (data/raw/era5),
         AWS Terrain Tiles (ground elevation, cached in data/raw/dem).
Outputs: data/interim/weather/bus_weather.nc      T2m, RH, Td, GHI, wind2m, wind10m, wind_dir
         data/interim/weather/line_thermal.nc     per OHL circuit and hour: dynamic rating,
                                                   weather of the limiting span
         data/interim/network/line_conductors.csv inferred conductor per OHL circuit
         data/interim/network/bus_elevation.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbnet import ieee738 as th                                     # noqa: E402
from gbnet.common import load_config                                # noqa: E402
from gbnet.etys import seasonal_s_max_pu                            # noqa: E402
from gbnet.weather import ERA5, dem_elevation, line_segments, point_weather  # noqa: E402

cfg = load_config()
P = cfg['paths']
net = os.path.join(P['interim'], 'network')
wdir = os.path.join(P['interim'], 'weather')
os.makedirs(wdir, exist_ok=True)
W, LT = cfg['weather'], cfg['line_thermal']
dem_dir = os.path.join(P['raw'], 'dem')

buses = pd.read_csv(f'{net}/buses.csv', index_col=0)
lines = pd.read_csv(f'{net}/lines.csv', index_col=0)
era = ERA5(P['era5'], cfg['year'])
snap = era.snapshots
t0 = time.time()

# ------------------------------------------------------------------ bus weather
buses['elevation'] = dem_elevation(buses.y.values, buses.x.values, dem_dir)
buses[['elevation']].to_csv(f'{net}/bus_elevation.csv')
bw = point_weather(era, buses.y.values, buses.x.values, buses.elevation.values,
                   lapse=W['lapse_rate_K_per_km'])
units = dict(T2m='degC', Td='degC', RH='%', GHI='W m-2', wind2m='m s-1', wind10m='m s-1',
             wind_dir='degree (from)')
desc = dict(T2m='air temperature at 2 m, lapse-rate corrected to bus ground elevation',
            Td='dew point at 2 m', RH='relative humidity at 2 m (Magnus)',
            GHI='global horizontal irradiance, hourly mean',
            wind2m='wind speed at 2 m (FAO-56 log profile; sea roughness offshore)',
            wind10m='wind speed at 10 m', wind_dir='wind direction at 10 m')
ds = xr.Dataset({k: (('snapshot', 'bus'), v, dict(units=units[k], description=desc[k]))
                 for k, v in bw.items()},
                coords=dict(snapshot=snap, bus=buses.index.values,
                            elevation=('bus', buses.elevation.values.astype('float32'))))
ds.attrs.update(source='ERA5 hourly (Copernicus C3S/ECMWF) via the NSF NCAR ERA5 copy on AWS',
                time_convention='hour-beginning UTC; instantaneous fields averaged over t, t+1')
enc = {k: dict(zlib=True, complevel=4) for k in bw}
ds.to_netcdf(f'{wdir}/bus_weather.nc', encoding=enc)
print(f'bus weather {ds.T2m.shape} {time.time()-t0:.0f}s', flush=True)
del bw, ds

# ------------------------------------------------------------------ conductors
ohl = lines[lines.thermal_model].copy()
cond = th.infer_conductors(ohl)
cond.to_csv(f'{net}/line_conductors.csv')

# ------------------------------------------------------------------ line segments
seg = line_segments(ohl, buses, W['segment_spacing_km'])
seg['elevation'] = dem_elevation(seg.lat.values, seg.lon.values, dem_dir)
h = W['conductor_height_m']
alt_all, az_all, doy_all = None, None, None
times_mid = (snap + pd.Timedelta(minutes=30)).values

nT, nL = len(snap), len(ohl)
amp = np.full((nT, nL), np.inf, dtype='float32')                 # A per phase, min over spans
crit = {k: np.zeros((nT, nL), dtype='float32') for k in ('Ta', 'wind', 'phi', 'qs', 'elev')}
li = pd.Series(np.arange(nL), index=ohl.index)
CH = 600
for s0 in range(0, len(seg), CH):
    sg = seg.iloc[s0:s0 + CH]
    pw = point_weather(era, sg.lat.values, sg.lon.values, sg.elevation.values,
                       lapse=W['lapse_rate_K_per_km'], hub_height=h)
    Ta, V, wd = pw['T2m'], pw['wind_h'], pw['wind_dir']
    phi = np.arccos(np.abs(np.cos(np.radians(wd - sg.azimuth.values[None, :]))))
    # below ~1 m/s the hourly wind direction is not defined over a span (CIGRE TB 601):
    # an attack angle of 45 degrees is used instead of the reanalysis direction
    phi = np.where(V < 1.0, np.pi / 4, phi)
    alt, az, doy = th.solar_position(times_mid, sg.lat.values, sg.lon.values)
    c = cond.loc[sg.line]
    D = np.array([th.CONDUCTORS[x]['D'] for x in c.conductor])
    qs = th.solar_heating(pw['GHI'], alt, az, doy, np.radians(sg.azimuth.values), D,
                          LT['absorptivity'], LT['albedo'])
    I = np.empty_like(Ta)
    for cn in c.conductor.unique():
        m = (c.conductor == cn).values
        I[:, m] = th.ampacity(c.T_max.values[m], Ta[:, m], V[:, m], phi[:, m], qs[:, m], cn,
                              sg.elevation.values[m], LT['emissivity']) * c.n_sub.values[m]
    # reduce to circuits: keep the limiting span (lowest ampacity) and its weather
    cols = li[sg.line].values
    for j in np.unique(cols):
        m = np.where(cols == j)[0]
        k = m[np.argmin(I[:, m], axis=1)]
        Ik = I[np.arange(nT), k]
        upd = Ik < amp[:, j]
        amp[upd, j] = Ik[upd]
        for name, arr in (('Ta', Ta), ('wind', V), ('phi', phi), ('qs', qs)):
            crit[name][upd, j] = arr[np.arange(nT), k][upd]
        crit['elev'][upd, j] = sg.elevation.values[k][upd]
    print(f'segments {s0+len(sg)}/{len(seg)} {time.time()-t0:.0f}s', flush=True)

V_kv = ohl.v_nom.values
dlr = (np.sqrt(3) * V_kv * amp * 1e-3).astype('float32')              # MVA, conductor only
# Ratings of the rest of the circuit (terminal equipment, protection, cable sections) are
# not published separately. The conductor DLR is therefore capped: at the ETYS winter
# rating for circuits whose rating is flat across seasons (equipment-limited) or which
# include a cable section, and at cap_factor x winter rating otherwise.
cap_f = LT.get('dlr_cap_factor', 1.25)
cap = np.where(cond.equipment_limited.values | (ohl.kind.values == 'composite'),
               ohl.rating_winter.values, cap_f * ohl.rating_winter.values)
s_dyn = np.minimum(dlr, cap[None, :])
static = seasonal_s_max_pu(ohl, snap, cfg['etys']['seasons']).values * ohl.s_nom.values

lt = xr.Dataset(
    dict(dlr_conductor=(('snapshot', 'line'), dlr,
                        dict(units='MVA', description='IEEE 738 thermal rating of the '
                             'conductor at its design temperature, limiting span')),
         s_dynamic=(('snapshot', 'line'), s_dyn.astype('float32'),
                    dict(units='MVA', description='dynamic circuit rating = min(conductor '
                         'DLR, non-conductor cap)')),
         s_static=(('snapshot', 'line'), static.astype('float32'),
                   dict(units='MVA', description='ETYS seasonal rating')),
         Ta=(('snapshot', 'line'), crit['Ta'], dict(units='degC',
             description='air temperature at the limiting span (lapse corrected)')),
         wind=(('snapshot', 'line'), crit['wind'], dict(units='m s-1',
               description=f'wind speed at conductor height {h} m at the limiting span')),
         phi=(('snapshot', 'line'), crit['phi'], dict(units='rad',
              description='angle between wind and conductor axis at the limiting span')),
         qs=(('snapshot', 'line'), crit['qs'], dict(units='W m-1',
             description='solar heat gain per sub-conductor (CIGRE TB 601, Erbs split)')),
         elevation_span=(('snapshot', 'line'), crit['elev'], dict(units='m'))),
    coords=dict(snapshot=snap, line=ohl.index.values,
                conductor=('line', cond.conductor.values), n_sub=('line', cond.n_sub.values),
                T_max=('line', cond.T_max.values), v_nom=('line', V_kv),
                s_nom=('line', ohl.s_nom.values), cap=('line', cap)))
lt.attrs.update(method='IEEE Std 738-2012 steady-state heat balance; see docs/methodology.md',
                emissivity=LT['emissivity'], absorptivity=LT['absorptivity'],
                conductor_height_m=h, segment_spacing_km=W['segment_spacing_km'])
lt.to_netcdf(f'{wdir}/line_thermal.nc',
             encoding={k: dict(zlib=True, complevel=4) for k in lt.data_vars})
seg.to_csv(f'{wdir}/line_segments.csv', index=False)
r = (s_dyn / static)
print('dynamic/static rating: mean %.3f, p1 %.3f, hours below static %.1f%%'
      % (r.mean(), np.percentile(r, 1), 100 * (r < 1).mean()))
print(f'done {time.time()-t0:.0f}s')
