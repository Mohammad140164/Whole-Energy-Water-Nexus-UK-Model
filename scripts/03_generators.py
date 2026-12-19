"""Step 3: transmission generators, storage, interconnectors and distributed generation.

Inputs : Elexon BM unit register and B1610 metered output 2024, ETYS Dir_con_BMUs_to_node,
         Power Station Dictionary crosswalk, curated overrides, NESO historic demand data
         2024 (interconnector flows, embedded solar and wind), FES 2024 regional DG.
Outputs: data/interim/generators/
         tx_units.csv               every metering T_ BM unit, carrier, bus(es), method
         generators.csv             generators (transmission + distributed), one per bus
         storage_units.csv          batteries and pumped hydro (transmission + distributed)
         interconnectors.csv        links GB bus <-> neighbouring system
         p_hist.parquet             hourly metered output 2024 of transmission units (MW)
         p_max_pu.parquet           hourly availability of weather-driven DG (per unit)
         p_dg.parquet               hourly output of distributed generators (MW)
         ic_flow.parquet            hourly interconnector flow into GB (MW)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbnet import fes, generators as G, renewables as RE                # noqa: E402
from gbnet.common import load_config, pgb                               # noqa: E402
from gbnet.mapping import resolve_node, spread_sections                 # noqa: E402
from gbnet.weather import ERA5, point_weather                           # noqa: E402

cfg = load_config()
P = cfg['paths']
net = os.path.join(P['interim'], 'network')
out = os.path.join(P['interim'], 'generators')
os.makedirs(out, exist_ok=True)
raw = P['raw']

buses = pd.read_csv(f'{net}/buses.csv', index_col=0)
by_site = buses.groupby('site_code').apply(lambda d: list(d.index)).to_dict()
snap = pd.date_range(f"{cfg['year']}-01-01", f"{cfg['year']}-12-31 23:00", freq='h')

# ------------------------------------------------------------------ metered BM units
met_file = f'{out}/b1610_hourly.parquet'
if os.path.exists(met_file):
    met = pd.read_parquet(met_file)
else:
    met = G.read_b1610(os.path.join(raw, 'elexon', 'b1610'), snap)
    met.to_parquet(met_file)
reg = pd.DataFrame(json.load(open(os.path.join(raw, 'elexon', 'bmunits.json'))))
reg = reg.dropna(subset=['elexonBmUnit']).drop_duplicates('elexonBmUnit').set_index('elexonBmUnit')
T = [c for c in met if c.startswith('T_') and met[c].abs().max() > 0.5]
units = reg.reindex(T)
units['bmUnitName'] = units.bmUnitName.fillna(pd.Series(T, index=T))
cw = pd.read_csv(pgb(cfg, 'generators', 'power_station_dictionary_bmu_crosswalk.csv'))
units['carrier'] = G.classify(units, cw, met)
gen_units = units[units.carrier != 'demand'].copy()
gen_units['offshore_hint'] = gen_units.carrier.eq('offwind')
mp = G.map_units(cfg, gen_units, buses, cw)
# unresolved wind: offshore if the bus is offshore
w = gen_units.carrier == 'wind'
if w.any():
    off = mp.set_index('bmu').bus.map(buses.is_offshore).groupby(level=0).max()
    gen_units.loc[w, 'carrier'] = np.where(off.reindex(gen_units.index[w]).fillna(False),
                                           'offwind', 'onwind')
reg_cap = pd.to_numeric(gen_units.generationCapacity, errors='coerce').fillna(0)
gen_units['p_nom'] = np.maximum(reg_cap, met[gen_units.index].max()).round(1)
gen_units['energy_2024_GWh'] = (met[gen_units.index].clip(lower=0).sum() / 1e3).round(1)
units.join(mp.groupby('bmu').agg(bus=('bus', lambda s: ';'.join(map(str, s))), method=('method', 'first'))) \
    .loc[:, ['bmUnitName', 'leadPartyName', 'fuelType', 'carrier', 'generationCapacity',
             'demandCapacity', 'bus', 'method']].to_csv(f'{out}/tx_units.csv')
unm = mp[mp.bus.isna()]
if len(unm):
    print('WARNING unmapped units:', list(unm.bmu))
mp = mp.dropna(subset=['bus'])
# Offshore wind farms have several parallel collector (array) busbars and export circuits
# that are not meshed offshore; Dir_con often names only one. Units on a single collector
# busbar are spread over its parallel sections (weighted by transformer rating), and
# duplicate (unit, bus) pairs from 2020 node names are merged.
trafos = pd.read_csv(f'{net}/transformers.csv', index_col=0)
dist = mp.groupby('bmu').dist_km.first()
off = mp[mp.bmu.map(gen_units.carrier) == 'offwind']
mp = pd.concat([mp[mp.bmu.map(gen_units.carrier) != 'offwind']
                .groupby(['bmu', 'bus'], as_index=False)
                .agg(share=('share', 'sum'), method=('method', 'first')),
                spread_sections(off, buses, trafos, 'bmu')], ignore_index=True)
mp['dist_km'] = mp.bmu.map(dist)

# pumped-storage energy capacities (GWh): Dinorwig 9.1, Ffestiniog 1.3, Cruachan 7.1,
# Foyers 6.3 (operators' published figures); batteries 1.5 h (GB 2024 fleet average)
PS_E = {'DINO': 9100.0, 'FFES': 1300.0, 'CRUA': 7100.0, 'FOYE': 6300.0}

gens, stores, p_hist = [], [], {}
for _, r in mp.iterrows():
    u = gen_units.loc[r.bmu]
    name = f'{r.bmu}@{r.bus}' if r.share < 1 else r.bmu
    rec = dict(name=name, bmu=r.bmu, station=u.bmUnitName, bus=r.bus, carrier=u.carrier,
               p_nom=round(u.p_nom * r.share, 2), connection='transmission',
               energy_2024_GWh=round(u.energy_2024_GWh * r.share, 1), mapping=r.method,
               lead_party=u.leadPartyName)
    p_hist[name] = met[r.bmu].values * r.share
    if u.carrier in ('battery', 'pumped_hydro'):
        site = G._core(r.bmu)[:4]
        stations = gen_units.index[gen_units.index.str[2:6] == site]
        e = PS_E.get(site)
        rec['max_hours'] = (round(e / gen_units.loc[stations, 'p_nom'].sum(), 2)
                            if e else 1.5)
        stores.append(rec)
    else:
        gens.append(rec)
p_hist = pd.DataFrame(p_hist, index=snap).astype('float32')
p_hist.to_parquet(f'{out}/p_hist.parquet')

# ------------------------------------------------------------------ interconnectors
neso = pd.read_csv(os.path.join(raw, 'neso', 'demanddata_2024.csv'))
day = pd.to_datetime(neso.SETTLEMENT_DATE, format='%d-%b-%Y')
# settlement period k starts (k-1)*30 min after local midnight: convert via UTC midnight
utc0 = pd.DatetimeIndex([pd.Timestamp(d).tz_localize('Europe/London').tz_convert('UTC')
                         .tz_localize(None) for d in day.dt.date.unique()])
mid = dict(zip(day.dt.date.unique(), utc0))
neso['t'] = [mid[d] + pd.Timedelta(minutes=30 * (sp - 1))
             for d, sp in zip(day.dt.date, neso.SETTLEMENT_PERIOD)]
nh = neso.set_index('t').drop(columns=['SETTLEMENT_DATE', 'SETTLEMENT_PERIOD'])
nh = nh.groupby(level=0).mean().resample('h').mean().reindex(snap).interpolate()
nh.to_parquet(f'{out}/neso_demand_hourly.parquet')

IC = [  # name, NESO column, landing node (ETYS), neighbour, capacity MW (2024)
    ('IFA', 'IFA_FLOW', 'SELL4A', 'FR', 2000), ('IFA2', 'IFA2_FLOW', 'CHIL41', 'FR', 1000),
    ('ElecLink', 'ELECLINK_FLOW', 'SELL4A', 'FR', 1000),
    ('BritNed', 'BRITNED_FLOW', 'GRAI41', 'NL', 1000), ('Nemo', 'NEMO_FLOW', 'RICH41', 'BE', 1000),
    ('NSL', 'NSL_FLOW', 'BLYT21', 'NO', 1400), ('Viking', 'VIKING_FLOW', 'BICF41', 'DK', 1400),
    ('Moyle', 'MOYLE_FLOW', 'AUCH2-', 'NI', 500), ('EWIC', 'EAST_WEST_FLOW', 'FLIB41', 'IE', 500),
    ('Greenlink', 'GREENLINK_FLOW', 'PEMB41', 'IE', 504)]
ics, ic_flow = [], {}
for name, col, node, cc, cap in IC:
    b = resolve_node(node, buses, by_site)
    ics.append(dict(name=name, bus_gb=b, country=cc, p_nom=cap,
                    energy_import_GWh=round(nh[col].clip(lower=0).sum() / 1e3, 1),
                    energy_export_GWh=round(-nh[col].clip(upper=0).sum() / 1e3, 1)))
    ic_flow[name] = nh[col].values
pd.DataFrame(ics).to_csv(f'{out}/interconnectors.csv', index=False)
pd.DataFrame(ic_flow, index=snap).astype('float32').to_parquet(f'{out}/ic_flow.parquet')

# ------------------------------------------------------------------ distributed generation
fes_path = pgb(cfg, 'network', 'ETYS', cfg['etys']['fes_regional'])
dg = fes.embedded_generation(fes_path, cfg['etys']['fes_year_code'])
dg = dg[~((dg.size_class == '>=1MW') & (dg.tech == 'Storage'))]   # = DxStorage batteries
gmap = pd.read_csv(f'{net}/gsp_bus_map.csv')
dgb = dg.merge(gmap, on='gsp_id', how='left')
lost = dgb[dgb.bus.isna()].capacity.sum()
dgb = dgb.dropna(subset=['bus'])
for c in ('capacity', 'wintpk', 'summam', 'summpm'):
    dgb[c] = dgb[c] * dgb.share
# re-scale so that the national DG capacity of each technology is kept
tot = dg.groupby(['tech', 'size_class']).capacity.sum()
got = dgb.groupby(['tech', 'size_class']).capacity.sum()
dgb['capacity'] *= dgb.set_index(['tech', 'size_class']).index.map(tot / got).values
print(f'DG on unmapped GSPs redistributed: {lost:.0f} MW')
CARR = {'Solar': 'solar', 'Wind': 'onwind', 'Hydro': 'hydro', 'Other': 'other',
        'Battery': 'battery', 'CAES': 'CAES', 'LAES': 'LAES'}
dgb['carrier'] = dgb.tech.map(CARR)
dgbus = dgb.groupby(['bus', 'carrier', 'size_class']).agg(
    p_nom=('capacity', 'sum'), wintpk=('wintpk', 'sum'), summam=('summam', 'sum'),
    summpm=('summpm', 'sum')).reset_index()
dgbus = dgbus[dgbus.p_nom > 0.01]

# hourly profiles
era = ERA5(P['era5'], cfg['year'])
sol = dgbus[dgbus.carrier == 'solar'].bus.unique()
wnd = dgbus[dgbus.carrier == 'onwind'].bus.unique()
elev = pd.read_csv(f'{net}/bus_elevation.csv', index_col=0).elevation
pw = point_weather(era, buses.loc[sol, 'y'].values, buses.loc[sol, 'x'].values,
                   elev[sol].values)
cf_pv = RE.pv_capacity_factor((snap + pd.Timedelta(minutes=30)).values,
                              buses.loc[sol, 'y'].values, buses.loc[sol, 'x'].values,
                              pw['GHI'], pw['T2m'], pw['wind10m'])
cap_pv = dgbus[dgbus.carrier == 'solar'].groupby('bus').p_nom.sum().reindex(sol).values
cf_pv *= RE.monthly_calibration(cf_pv, cap_pv, nh.EMBEDDED_SOLAR_GENERATION.values
                                * cap_pv.sum() / nh.EMBEDDED_SOLAR_CAPACITY.values, snap)[:, None]
pw = point_weather(era, buses.loc[wnd, 'y'].values, buses.loc[wnd, 'x'].values,
                   elev[wnd].values, hub_height=60.0)
cf_w = RE.wind_capacity_factor(pw['wind_h'])
cap_w = dgbus[dgbus.carrier == 'onwind'].groupby('bus').p_nom.sum().reindex(wnd).values
cf_w *= RE.monthly_calibration(cf_w, cap_w, nh.EMBEDDED_WIND_GENERATION.values
                               * cap_w.sum() / nh.EMBEDDED_WIND_CAPACITY.values, snap)[:, None]
cf_pv, cf_w = np.clip(cf_pv, 0, 1), np.clip(cf_w, 0, 1)
# hydro: capacity factor of the transmission run-of-river fleet (Elexon NPSHYD units)
hy = [g['name'] for g in gens if g['carrier'] == 'hydro']
hy_cap = sum(g['p_nom'] for g in gens if g['carrier'] == 'hydro')
cf_hy = (p_hist[hy].clip(lower=0).sum(axis=1) / hy_cap).clip(0, 1).values
# other DG (gas CHP and engines, biomass, waste, landfill, AD, diesel): FES output at
# winter peak and summer minima as a share of capacity, by season and time of day
o = dgbus[dgbus.carrier == 'other']
f_w, f_am, f_pm = (o.wintpk.sum() / o.p_nom.sum(), o.summam.sum() / o.p_nom.sum(),
                   o.summpm.sum() / o.p_nom.sum())
season = pd.Series(snap.month).map(cfg['etys']['seasons']).values
hour = snap.hour.values
f_sum = np.where((hour >= 6) & (hour < 12), f_am, f_pm)
cf_oth = np.where(season == 'winter', f_w, np.where(season == 'summer', f_sum,
                                                    0.5 * (f_w + f_sum))).astype('float32')
print(f'other DG output factor: winter {f_w:.2f}, summer am {f_am:.2f}, pm {f_pm:.2f}')
# FES output at the peak and minimum snapshots describes availability at those moments, not
# the year's energy. The annual energy of 'other' DG is set to the FES 2024 Data Workbook,
# sheet ES1, Counterfactual 2024, distributed generation of biomass, biomass CHP, waste,
# waste CHP, other renewables, gas CCGT, gas CHP, gas engines, OCGT and diesel (26.65 TWh),
# keeping the seasonal and time-of-day shape.
E_OTHER_TWH = cfg.get('dg', {}).get('other_TWh', 26.65)
cf_oth *= E_OTHER_TWH * 1e6 / (cf_oth.sum() * o.p_nom.sum())
# distributed hydro: shape of the transmission run-of-river fleet, scaled to a 35 % annual
# load factor (DUKES small-scale hydro load factors are typically 30-40 %)
cf_hy = np.clip(cf_hy * cfg.get('dg', {}).get('hydro_load_factor', 0.35) / cf_hy.mean(), 0, 1)

pmax, pdg = {}, {}
for _, r in dgbus.iterrows():
    tag = 'lt1MW' if r.size_class == '<1MW' else ('ge1MW' if r.size_class == '>=1MW' else 'dx')
    name = f'DG {r.carrier} {tag} {r.bus}'
    rec = dict(name=name, bmu='', station='', bus=r.bus, carrier=r.carrier,
               p_nom=round(r.p_nom, 3), connection='distribution', size_class=r.size_class,
               mapping='FES 2024 regional DG per GSP -> gsp_bus_map')
    if r.carrier in ('battery', 'CAES', 'LAES'):
        rec['max_hours'] = {'battery': 1.5, 'CAES': 8.0, 'LAES': 5.0}[r.carrier]
        stores.append(rec)
        continue
    if r.carrier == 'solar':
        cf = cf_pv[:, list(sol).index(r.bus)]
    elif r.carrier == 'onwind':
        cf = cf_w[:, list(wnd).index(r.bus)]
    elif r.carrier == 'hydro':
        cf = cf_hy
    else:
        cf = cf_oth
    pmax[name] = cf
    pdg[name] = cf * r.p_nom
    rec['energy_2024_GWh'] = round(float(pdg[name].sum()) / 1e3, 1)
    gens.append(rec)
pd.DataFrame(pmax, index=snap).astype('float32').to_parquet(f'{out}/p_max_pu.parquet')
pd.DataFrame(pdg, index=snap).astype('float32').to_parquet(f'{out}/p_dg.parquet')
gdf, sdf = pd.DataFrame(gens), pd.DataFrame(stores)
gdf.to_csv(f'{out}/generators.csv', index=False)
sdf.to_csv(f'{out}/storage_units.csv', index=False)
print(gdf.groupby(['connection', 'carrier']).agg(n=('p_nom', 'size'), GW=('p_nom', 'sum'),
                                                 TWh=('energy_2024_GWh', 'sum'))
      .assign(GW=lambda d: (d.GW / 1e3).round(2), TWh=lambda d: (d.TWh / 1e3).round(2)))
print(sdf.groupby(['connection', 'carrier']).p_nom.sum().div(1e3).round(2))
print('embedded solar TWh model %.2f vs NESO %.2f' % (
    pd.DataFrame(pdg).filter(like='solar').sum().sum() / 1e6,
    nh.EMBEDDED_SOLAR_GENERATION.sum() / 1e6))
