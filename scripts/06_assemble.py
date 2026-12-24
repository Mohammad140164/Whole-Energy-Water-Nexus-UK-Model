"""Step 6: assemble the deliverables.

outputs/GB_ETYS2024_network_2024.nc   PyPSA network (pypsa >= 1.0): buses, lines (hourly
    s_max_pu = dynamic rating for overhead lines), transformers, HVDC and interconnector
    links, shunts, generators (transmission BM units and distributed generation, hourly
    2024 output), storage, electrical loads by component, heat buses with building heat
    demand, heat-pump links with hourly COP and 2024 heating backup.
outputs/GB_ETYS2024_bus_weather_2024.nc   per bus and hour: T2m, RH, Td, GHI, wind2m, ...
outputs/GB_ETYS2024_bus_demand_2024.nc    per load bus and hour: demand components, building
    heat by sector and use, heat-pump COPs
outputs/GB_ETYS2024_line_thermal_2024.nc     per overhead circuit and hour: weather at the
    limiting span, dynamic and static ratings, replayed flow, conductor temperature
outputs/GB_ETYS2024_static.xlsx              all static tables with provenance
"""
import os
import sys

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbnet.common import load_config                              # noqa: E402

cfg = load_config()
P = cfg['paths']
I = P['interim']
O = P['outputs']
os.makedirs(O, exist_ok=True)
net, gdir = os.path.join(I, 'network'), os.path.join(I, 'generators')
snap = pd.date_range(f"{cfg['year']}-01-01", f"{cfg['year']}-12-31 23:00", freq='h')
tag = f"GB_ETYS2024"

buses = pd.read_csv(f'{net}/buses.csv', index_col=0)
buses['elevation'] = pd.read_csv(f'{net}/bus_elevation.csv', index_col=0).elevation
lines = pd.read_csv(f'{net}/lines.csv', index_col=0)
trafos = pd.read_csv(f'{net}/transformers.csv', index_col=0)
links = pd.read_csv(f'{net}/links.csv', index_col=0)
shunts = pd.read_csv(f'{net}/shunt_impedances.csv', index_col=0)
cond = pd.read_csv(f'{net}/line_conductors.csv', index_col=0)
gens = pd.read_csv(f'{gdir}/generators.csv')
stor = pd.read_csv(f'{gdir}/storage_units.csv')
ics = pd.read_csv(f'{gdir}/interconnectors.csv')
p_hist = pd.read_parquet(f'{gdir}/p_hist.parquet')
p_dg = pd.read_parquet(f'{gdir}/p_dg.parquet')
pmax_dg = pd.read_parquet(f'{gdir}/p_max_pu.parquet')
ic_flow = pd.read_parquet(f'{gdir}/ic_flow.parquet')
dem = xr.open_dataset(os.path.join(I, 'demand', 'demand.nc'))
lt = xr.open_dataset(os.path.join(I, 'weather', 'line_thermal.nc'))
fl = xr.open_dataset(os.path.join(I, 'flows', 'branch_flows.nc'))
ltemp = xr.open_dataset(os.path.join(I, 'flows', 'line_temperature.nc'))

# ------------------------------------------------------------------ OFTO rating consistency
# Some offshore transmission (OFTO) radial circuits have published ratings below the
# metered export of the wind farm they serve, or lack a parallel circuit in ETYS. Their
# ratings are raised to the 2024 peak replayed flow; the ETYS values are kept.
ofto_bus = set(buses.index[buses.licensee == 'OFTO'])
pmax = pd.Series(np.abs(fl.p.values).max(axis=0), index=fl.branch.values)
fixes = []
for df, kind in ((lines, 'line'), (trafos, 'transformer')):
    df['s_nom_etys'] = df.s_nom
    o = df.bus0.isin(ofto_bus) | df.bus1.isin(ofto_bus)
    need = o & (pmax.reindex(df.index).values > df.s_nom.values)
    for n in df.index[need]:
        fixes.append(dict(branch=n, kind=kind, s_nom_etys=df.at[n, 's_nom'],
                          s_nom_model=float(np.ceil(pmax[n]))))
        df.at[n, 's_nom'] = float(np.ceil(pmax[n]))
fixes = pd.DataFrame(fixes)
print(f'OFTO ratings raised to replayed peak flow: {len(fixes)}')

# ------------------------------------------------------------------ network
n = pypsa.Network()
n.set_snapshots(snap)
n.name = 'GB transmission network, ETYS 2024, weather and demand year 2024'
for c in ['AC', 'DC', 'heat', 'cooling']:
    n.add('Carrier', c)

bcols = ['site_code', 'site_name', 'licensee', 'is_offshore', 'location_source', 'elevation']
n.add('Bus', buses.index, v_nom=buses.v_nom, x=buses.x, y=buses.y, carrier=buses.carrier,
      **{c: buses[c] for c in bcols})

# lines
lc = lines.join(cond[['conductor', 'n_sub', 'T_max', 'equipment_limited', 'fit_error']])
lcols = ['rating_winter', 'rating_spring', 'rating_summer', 'rating_autumn', 's_nom_etys',
         'length_ohl_km', 'length_cable_km', 'circuit_type', 'licensee', 'kind', 'thermal_model',
         'conductor', 'n_sub', 'T_max', 'equipment_limited', 'repair_source']
n.add('Line', lc.index, bus0=lc.bus0, bus1=lc.bus1, r=lc.r, x=lc.x, b=lc.b, s_nom=lc.s_nom,
      length=lc.length, carrier='AC', **{c: lc[c] for c in lcols})
# hourly s_max_pu: dynamic rating (overhead and composite circuits), ETYS seasonal otherwise
season = pd.Series(snap.month).map(cfg['etys']['seasons']).values
smax = np.empty((len(snap), len(lc)), dtype='float32')
for s in ('winter', 'spring', 'summer', 'autumn'):
    m = season == s
    smax[m] = (lc[f'rating_{s}'] / lc.s_nom).clip(upper=1).values[None, :]
pos = pd.Series(np.arange(len(lc)), index=lc.index)
j = pos[lt.line.values].values
smax[:, j] = (lt.s_dynamic.values / lc.s_nom.values[j][None, :]).astype('float32')
n.lines_t.s_max_pu = pd.DataFrame(smax, index=snap, columns=lc.index)

tcols = ['licensee', 's_nom_etys', 'r_pu100', 'x_pu100']
n.add('Transformer', trafos.index, bus0=trafos.bus0, bus1=trafos.bus1, r=trafos.r,
      x=trafos.x, b=trafos.b, s_nom=trafos.s_nom, model='t', **{c: trafos[c] for c in tcols})
# Shetland (Kergord 132 kV) is joined to the mainland only by HVDC, so it is its own AC
# sub-network, and it has no transformer. pypsa 1.0.x Network.lpf fails on a sub-network
# without transformers; a zero-impedance transformer in parallel with an existing busbar
# coupler at Kergord avoids this without changing any flow.
n.add('Transformer', 'TX_KERG_PF_WORKAROUND', bus0='KERG1-', bus1='KERG1J', x=1e-4, r=0.0,
      s_nom=9999.0, model='t', licensee='workaround')
n.add('ShuntImpedance', shunts.index, bus=shunts.bus, g=shunts.g, b=shunts.b,
      compensation_type=shunts.compensation_type, dynamic=shunts.dynamic,
      mvar_generation=shunts.mvar_generation, mvar_absorption=shunts.mvar_absorption)
n.add('Link', links.index, bus0=links.bus0, bus1=links.bus1, p_nom=links.p_nom,
      p_min_pu=-1.0, efficiency=links.efficiency, carrier='DC', length=links.length,
      converter=links['type'])

# interconnectors: neighbour buses and links with metered 2024 flows (into GB positive)
NB = {'FR': (50.9, 1.8), 'NL': (51.9, 4.0), 'BE': (51.3, 3.2), 'NO': (58.3, 6.6),
      'DK': (55.5, 8.4), 'NI': (54.8, -5.8), 'IE': (53.3, -6.2)}
for cc, (y, x) in NB.items():
    n.add('Bus', f'{cc} (external)', v_nom=400.0, x=x, y=y, carrier='AC', site_name=cc)
n.add('Link', 'IC ' + ics.name, bus0=(ics.country + ' (external)').values, bus1=ics.bus_gb.values,
      p_nom=ics.p_nom.values, p_min_pu=-1.0, carrier='DC', efficiency=1.0)  # flows metered at GB end
n.links_t.p_set = pd.DataFrame(ic_flow.values, index=snap, columns='IC ' + ic_flow.columns)
# embedded HVDC links: flows of the replay (AC emulation, step 5)
for l in links.index:
    n.links_t.p_set[l] = fl.p.sel(branch=l).values
for cc in NB:                       # neighbours as price-taking sources/sinks
    n.add('Generator', f'{cc} (external) market', bus=f'{cc} (external)', carrier='import',
          p_nom=1e4, p_min_pu=-1.0, marginal_cost=60.0)

# generators
MC = {'nuclear': 10.0, 'biomass': 60.0, 'coal': 90.0, 'CCGT': 70.0, 'OCGT': 110.0,
      'gas_CHP': 70.0, 'other': 70.0, 'hydro': 0.0, 'onwind': 0.0, 'offwind': 0.0,
      'solar': 0.0}
VRE = {'onwind', 'offwind', 'solar', 'hydro'}
for c in sorted(set(gens.carrier) | set(stor.carrier) | {'gas_boiler', 'import'}):
    if c not in n.carriers.index:
        n.add('Carrier', c)
gcols = ['bmu', 'station', 'connection', 'energy_2024_GWh', 'mapping', 'lead_party', 'size_class']
n.add('Generator', gens.name, bus=gens.bus.values, carrier=gens.carrier.values,
      p_nom=gens.p_nom.values, marginal_cost=gens.carrier.map(MC).fillna(70.0).values,
      **{c: gens[c].astype(str).replace('nan', '').values for c in gcols})
tx = gens[gens.connection == 'transmission']
# balanced replay: positive transmission output scaled hourly so that injections match the
# modelled demand exactly (the distributed slack of step 5); raw metered output is written
# separately (bm_metered parquet)
stx_all = stor[stor.connection == 'transmission'].name
raw_pos = p_hist[tx.name].clip(lower=0)
resid = (dem.total.sum('bus').values - p_dg.sum(axis=1).values - ic_flow.sum(axis=1).values
         - p_hist[list(tx.name) + list(stx_all)].sum(axis=1).values)
# as in step 5: metered output (negative values are auxiliary consumption) plus the
# hourly residual shared in proportion to positive output
ph = p_hist[tx.name] + raw_pos.mul(resid / raw_pos.sum(axis=1).values, axis=0)
p_hist[list(tx.name) + list(stx_all)].astype('float32').to_parquet(
    f'{O}/{tag}_bm_metered_{cfg["year"]}.parquet')
pset = pd.concat([ph, p_dg[gens[gens.connection == 'distribution'].name]], axis=1)
n.generators_t.p_set = pset.astype('float32')
vre_tx = tx[tx.carrier.isin(VRE)].name
pm = pd.concat([(raw_pos[vre_tx] / tx.set_index('name').p_nom[vre_tx]).clip(0, 1), pmax_dg],
               axis=1)
n.generators_t.p_max_pu = pm.astype('float32')

scols = ['bmu', 'station', 'connection', 'mapping', 'lead_party', 'size_class']
eff = stor.carrier.map({'pumped_hydro': 0.87, 'battery': 0.92}).fillna(0.8)
n.add('StorageUnit', stor.name, bus=stor.bus.values, carrier=stor.carrier.values,
      p_nom=stor.p_nom.values, max_hours=stor.max_hours.values, efficiency_store=eff.values,
      efficiency_dispatch=eff.values, cyclic_state_of_charge=True,
      **{c: stor[c].astype(str).replace('nan', '').values for c in scols})
stx = stor[stor.connection == 'transmission'].name
n.storage_units_t.p_set = p_hist[stx].astype('float32')

# electrical loads by component
COMP = {'base_residential': 'residential', 'base_commercial': 'commercial',
        'base_industrial': 'industrial', 'heating_elec_2024': 'electric_heating',
        'cooling': 'cooling'}
lb = dem.bus.values
for comp, car in COMP.items():
    if car not in n.carriers.index:
        n.add('Carrier', car)
    names = [f'{b} {comp}' for b in lb]
    n.add('Load', names, bus=lb, carrier=car)
    n.loads_t.p_set[names] = dem[comp].values
# building heat: one heat bus per load bus with the total building heat demand (MW_th)
hb = [f'{b} heat' for b in lb]
n.add('Bus', hb, carrier='heat', x=buses.x.reindex(lb).values, y=buses.y.reindex(lb).values,
      v_nom=1.0)
H = sum(dem[v].values for v in ('heat_res_space', 'heat_res_water', 'heat_com_space',
                                'heat_com_water', 'heat_ind_space'))
n.add('Load', [f'{b} heat demand' for b in lb], bus=hb, carrier='heat')
n.loads_t.p_set[[f'{b} heat demand' for b in lb]] = H
# heat pumps (electricity -> heat), hourly fleet COP = heat / electricity at full HP supply
cop = np.where(dem.hp_full_elec.values > 1e-6, H / np.maximum(dem.hp_full_elec.values, 1e-6),
               3.0).astype('float32')
hp = [f'{b} heat pump' for b in lb]
n.add('Link', hp, bus0=lb, bus1=hb, carrier='heat_pump', p_nom=0.0, p_nom_extendable=True,
      capital_cost=0.0)
n.links_t.efficiency = pd.DataFrame(np.clip(cop, 1.0, 8.0), index=snap, columns=hp)
if 'heat_pump' not in n.carriers.index:
    n.add('Carrier', 'heat_pump')
# 2024 heat supply other than electricity (mostly gas boilers)
n.add('Generator', [f'{b} heat boiler' for b in lb], bus=hb, carrier='gas_boiler',
      p_nom=np.ceil(H.max(axis=0) * 1.1), marginal_cost=35.0, connection='heat')
# building cooling: one cooling bus per load bus with the cooling need if all buildings
# were actively cooled (MW_th); an air-conditioning / reversible air-to-air heat-pump link
# with hourly EER (p_nom 0, extendable, for uptake scenarios); and 'cooling_unmet' for the
# need that no AC meets (most buildings in 2024; passive measures or discomfort).
cb = [f'{b} cool' for b in lb]
n.add('Bus', cb, carrier='cooling', x=buses.x.reindex(lb).values,
      y=buses.y.reindex(lb).values, v_nom=1.0)
Qc = dem.cool_res_need.values + dem.cool_com_need.values
n.add('Load', [f'{b} cooling need' for b in lb], bus=cb, carrier='cooling_need')
n.loads_t.p_set[[f'{b} cooling need' for b in lb]] = Qc
ac = [f'{b} air conditioning' for b in lb]
n.add('Link', ac, bus0=lb, bus1=cb, carrier='air_conditioning', p_nom=0.0,
      p_nom_extendable=True, capital_cost=0.0)
n.links_t.efficiency = pd.concat([n.links_t.efficiency, pd.DataFrame(
    np.clip(dem.eer_split_ac.values, 1.0, 10.0), index=snap, columns=ac)], axis=1)
n.add('Generator', [f'{b} cooling unmet' for b in lb], bus=cb, carrier='cooling_unmet',
      p_nom=np.ceil(Qc.max(axis=0) * 1.1) + 1.0, marginal_cost=0.0, connection='cooling')
for c in ('air_conditioning', 'cooling_unmet', 'cooling', 'cooling_need'):
    if c not in n.carriers.index:
        n.add('Carrier', c)
n.meta = dict(source='github.com/mohammad140164/whole-energy-water-nexus-uk-model',
              year=cfg['year'], docs='docs/methodology.md')
fn = f'{O}/{tag}_network_{cfg["year"]}.nc'
n.export_to_netcdf(fn, float32=True, compression={'zlib': True, 'complevel': 4})
print('network:', fn, f'{os.path.getsize(fn)/1e6:.0f} MB')
print(n.components.buses.static.carrier.value_counts().to_dict() if hasattr(n, 'components')
      else '')

# ------------------------------------------------------------------ companion time series
bw = xr.open_dataset(os.path.join(I, 'weather', 'bus_weather.nc'))
bw.attrs.update(description='Hourly weather at every bus, 2024, UTC hour-beginning',
                source='ERA5 (Copernicus C3S), downscaled; see docs/methodology.md section 2')
fb = f'{O}/{tag}_bus_weather_{cfg["year"]}.nc'
bw.to_netcdf(fb, encoding={v: dict(zlib=True, complevel=6) for v in bw.data_vars})
print('bus weather:', fb, f'{os.path.getsize(fb)/1e6:.0f} MB')
dd = dem.rename({'total': 'total_electric_demand'})
dd.attrs.update(description='Hourly demand components (MW), building heat (MW_th) and heat-'
                'pump COP at load buses, 2024, UTC hour-beginning',
                sources='FES 2024; NESO; When2Heat; see docs/methodology.md section 6')
fd = f'{O}/{tag}_bus_demand_{cfg["year"]}.nc'
dd.to_netcdf(fd, encoding={v: dict(zlib=True, complevel=6) for v in dd.data_vars})
print('bus demand:', fd, f'{os.path.getsize(fd)/1e6:.0f} MB')

flo = fl.p.sel(branch=lt.line.values).rename({'branch': 'line'}).drop_vars(
    ['kind', 'bus0', 'bus1', 's_nom', 'x_pu100'])
dsl = xr.merge([lt, ltemp.drop_vars(['T_max', 'conductor']), flo.rename('p_flow')])
dsl['s_nom'] = ('line', lc.s_nom.reindex(lt.line.values).values)
dsl.attrs.update(description='Overhead circuits: weather at the limiting span, IEEE 738 '
                 'dynamic rating, ETYS seasonal rating, replayed 2024 flow and conductor '
                 'temperature', method='docs/methodology.md, section 4')
fln = f'{O}/{tag}_line_thermal_{cfg["year"]}.nc'
dsl.to_netcdf(fln, encoding={v: dict(zlib=True, complevel=4) for v in dsl.data_vars
                             if dsl[v].ndim == 2})
print('line thermal:', fln, f'{os.path.getsize(fln)/1e6:.0f} MB')

# ------------------------------------------------------------------ static workbook
bsum = pd.DataFrame({f'{v}_GWh': dem[v].sum('snapshot').values / 1e3
                     for v in list(COMP) + ['total', 'heat_res_space', 'heat_res_water',
                                            'heat_com_space', 'heat_com_water',
                                            'heat_ind_space', 'hp_full_elec', 'cool_res_need',
                                            'cool_com_need', 'cool_full_elec_split']},
                    index=lb).round(2)
bsum['peak_total_MW'] = dem.total.max('snapshot').values.round(1)
gsum = gens.groupby(['connection', 'carrier']).agg(n=('name', 'size'), p_nom_MW=('p_nom', 'sum'),
                                                   energy_2024_GWh=('energy_2024_GWh', 'sum'))
lsum = pd.DataFrame({'dlr_mean_over_static': (lt.s_dynamic / lt.s_static).mean('snapshot').values,
                     'dlr_p1_over_static': (lt.s_dynamic / lt.s_static).quantile(0.01, 'snapshot').values,
                     'T_conductor_max': ltemp.T_conductor.max('snapshot').values,
                     'T_conductor_p99': ltemp.T_conductor.quantile(0.99, 'snapshot').values,
                     'hours_above_T_max': (ltemp.T_conductor > ltemp.T_max).sum('snapshot').values},
                    index=lt.line.values).round(3)
readme = pd.DataFrame({'item': [
    'Network', 'Year', 'Units', 'Time', 'Lines', 'Transformers', 'Generators', 'Loads',
    'Heat', 'Licence'], 'description': [
    'ETYS 2024 Appendix B (NESO): every 400/275/132 kV (Scotland) and OFTO circuit, '
    'transformer, compensation device and HVDC link; coordinates per site',
    'Weather, demand and metered generation of calendar year 2024',
    'Lines r, x in ohm, b in S; transformers r, x per unit on s_nom; MW, MVA, MW_th',
    'Hourly, UTC, hour-beginning',
    'Hourly s_max_pu in the network file = IEEE 738 dynamic rating for overhead circuits, '
    'ETYS seasonal rating otherwise; conductor inferred from ETYS seasonal ratings',
    'ETYS B-3 data; x on own rating',
    'Transmission: Elexon BM units with 2024 metered output (B1610); distributed: FES 2024 '
    'regional DG per GSP; see mapping column for provenance of each bus',
    'Per load bus: base residential / commercial / industrial, electric heating 2024, '
    'cooling; reconciled hourly to NESO national demand 2024',
    'Heat buses: total building heat demand (When2Heat method, FES 2024 totals), heat-pump '
    'links with hourly COP, gas-boiler backup for 2024 supply; cooling buses: cooling need if '
    'all buildings were cooled, air-conditioning links with hourly EER, unmet-cooling source',
    'Inputs keep their licences (NESO Open Data Licence, Elexon BMRS licence, Copernicus '
    'licence for ERA5, MIT for When2Heat parameters, OGL for DESNZ); see README']})
fx = f'{O}/{tag}_static.xlsx'
with pd.ExcelWriter(fx) as w:
    readme.to_excel(w, 'README', index=False)
    buses.to_excel(w, 'buses')
    lc.to_excel(w, 'lines')
    trafos.to_excel(w, 'transformers')
    links.to_excel(w, 'hvdc_links')
    ics.to_excel(w, 'interconnectors', index=False)
    shunts.to_excel(w, 'shunts')
    gens.to_excel(w, 'generators', index=False)
    stor.to_excel(w, 'storage_units', index=False)
    gsum.to_excel(w, 'generation_summary')
    bsum.to_excel(w, 'load_bus_annual')
    pd.read_csv(f'{I}/demand/summary.csv', index_col=0).to_excel(w, 'demand_summary')
    lsum.to_excel(w, 'ohl_thermal_summary')
    pd.read_csv(f'{net}/gsp_bus_map.csv').to_excel(w, 'gsp_bus_map', index=False)
    pd.read_csv(f'{gdir}/tx_units.csv', index_col=0).to_excel(w, 'bm_units_2024')
    fixes.to_excel(w, 'ofto_rating_fixes', index=False)
    pd.read_csv(f'{net}/island_repairs.csv').to_excel(w, 'island_repairs', index=False)
    pd.read_csv(f'{net}/moved_sites.csv').to_excel(w, 'moved_sites', index=False)
print('workbook:', fx, f'{os.path.getsize(fx)/1e6:.1f} MB')
