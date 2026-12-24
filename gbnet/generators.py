"""Transmission-connected generators (Elexon BM units) and distributed generation (FES 2024).

Transmission generators are the directly connected BM units (prefix T_) that metered
energy in 2024 (Elexon B1610). Distributed generation comes from the FES 2024 regional
breakdown per GSP (sites >= 1 MW, sites < 1 MW, distribution-connected storage), which
already covers the embedded BM units (prefix E_), so those are not added again.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .common import haversine_km, norm_name, pgb
from .mapping import resolve_node

# Elexon fuel type -> carrier
FUEL = {'CCGT': 'CCGT', 'OCGT': 'OCGT', 'NUCLEAR': 'nuclear', 'COAL': 'coal',
        'BIOMASS': 'biomass', 'NPSHYD': 'hydro', 'PS': 'pumped_hydro', 'OIL': 'oil'}
# Power Station Dictionary fuel / plant type -> carrier
CW_FUEL = {'CCGT': 'CCGT', 'OCGT': 'OCGT', 'NUCLEAR': 'nuclear', 'COAL': 'coal',
           'BIOMASS': 'biomass', 'NPSHYD': 'hydro', 'PS': 'pumped_hydro', 'OIL': 'oil',
           'BATTERY': 'battery', 'SOLAR': 'solar', 'RECIPROCATING': 'gas_engine',
           'CHP': 'gas_CHP', 'GAS': 'OCGT'}


def read_b1610(folder, snapshots, prefixes=('T_', 'E_', 'I_')):
    """Hourly mean metered output (MW) per BM unit from B1610 settlement-period files.

    Settlement periods are local (UK clock) half hours of the settlement date; they are
    converted to UTC and the two half hours of each UTC hour averaged (MWh per half hour
    x 2 = mean MW)."""
    frames = []
    for f in sorted(glob.glob(f'{folder}/*.json')):
        d = pd.DataFrame(json.load(open(f)), columns=['bmu', 'sp', 'q'])
        d = d[d.bmu.str.startswith(prefixes)]
        day = pd.Timestamp(os.path.basename(f)[:10])
        start = day.tz_localize('Europe/London')
        d['t'] = start.tz_convert('UTC').tz_localize(None) + pd.to_timedelta((d.sp - 1) * 30, 'min')
        frames.append(d[['bmu', 't', 'q']])
    d = pd.concat(frames, ignore_index=True)
    d = d.groupby(['t', 'bmu']).q.sum().unstack(fill_value=0.0)       # MWh per half hour
    d = d.resample('h').mean() * 2.0                                   # mean MW
    return d.reindex(snapshots).fillna(0.0)


def _site_buses(site, buses, by_site, prefer='high'):
    b = buses.loc[by_site.get(site, [])]
    b = b[b.carrier == 'AC']
    if not len(b):
        return []
    v = b.v_nom
    return [ (b.index[v == v.max()] if prefer == 'high' else b.index[v == v.min()])[0] ]


def nearest_bus(lat, lon, buses, vmin=0.0, offshore=None):
    b = buses[(buses.carrier == 'AC') & (buses.v_nom >= vmin)]
    if offshore is False:
        b = b[~b.is_offshore.astype(bool)]
    d = haversine_km(lat, lon, b.y.values, b.x.values)
    i = int(np.argmin(d))
    return b.index[i], float(d[i])


def _core(u):
    """BMU code without prefix and unit number, e.g. T_SGRWO-1 -> SGRWO."""
    return u[2:].split('-')[0].rstrip('0123456789_').upper()


def classify(units, cw, metered):
    """Carrier per BM unit from Elexon fuel type, the Power Station Dictionary, names, the
    Elexon unit-code convention for newer units (last letter of the station code: W onshore
    wind, O offshore wind, B battery, S solar, D demand) and the sign of metered energy.
    Units that only consume (station supplies, directly connected industrial demand, rail
    traction supply points, synchronous compensators) are labelled 'demand' and are not
    generators: that demand is already in the FES 2024 direct-connect GSP demand."""
    cw = cw.drop_duplicates('bmu_id').set_index('bmu_id')
    out = {}
    for u, r in units.iterrows():
        f = r.fuelType
        name = f'{u} {r.bmUnitName} {r.leadPartyName} {cw.station_name.get(u, "")}'.upper()
        core = _core(u)
        mn = metered[u].min() if u in metered else 0.0
        mx = metered[u].max() if u in metered else 0.0
        pt = str(cw.plant_type.get(u, '')).lower()
        if mx < 1.0 and mn < 0:
            c = 'demand'
        elif f in FUEL:
            c = FUEL[f]
        elif f == 'WIND' or 'WIND' in name or 'OWF' in name or ' WF' in name:
            if pt in ('offshore', 'onshore'):
                c = 'offwind' if pt == 'offshore' else 'onwind'
            elif core.endswith('O') or 'OFFSHORE' in name:
                c = 'offwind'
            elif core.endswith('W'):
                c = 'onwind'
            else:
                c = 'wind'
        elif (any(k in name for k in ('BESS', 'BATT', 'STORAGE', 'PIVOT POWER', 'ZENOBE',
                                      'ENERGY PARK'))
              or (core.endswith('B') and f == 'OTHER')
              or (mn < -0.3 * mx and mx > 1.0)):
            c = 'battery'
        elif any(k in name for k in ('SOLAR', ' PV', 'PV-')) or (core.endswith('S') and f == 'OTHER'):
            c = 'solar'
        elif str(cw.fuel.get(u, '')).upper() in CW_FUEL:
            c = CW_FUEL[str(cw.fuel.get(u)).upper()]
        elif any(k in name for k in ('CHP', 'PAPER', 'KELLNER', 'ENERGY FROM WASTE', 'EFW')):
            c = 'gas_CHP'
        else:
            c = 'other'
        out[u] = c
    return pd.Series(out)


def map_units(cfg, units, buses, cw, repd=None):
    """Bus (or buses with shares) for each BM unit. Precedence:
    1 ETYS Dir_con_BMUs_to_node (2024 node names resolved to this network),
    2 Power Station Dictionary coordinates, snapped to the BMU-code site if within 30 km,
      else to the nearest AC bus >= 132 kV (offshore units: nearest bus incl. offshore),
    3 BMU-code site prefix (first four letters) = ETYS site code, highest voltage bus,
    4 REPD name match coordinates, as in 2.
    Curated overrides (data/overrides/generator_bus_overrides.csv, each with its source)
    take precedence."""
    by_site = buses.groupby('site_code').apply(lambda d: list(d.index)).to_dict()
    gb = pd.ExcelFile(pgb(cfg, 'network', 'ETYS', 'GB_network.xlsx'))
    dircon = gb.parse('Dir_con_BMUs_to_node')
    cw = cw.drop_duplicates('bmu_id').set_index('bmu_id')
    over = pd.read_csv(os.path.join(cfg['root'], 'data', 'overrides',
                                    'generator_bus_overrides.csv'))
    rows = []
    for u, r in units.iterrows():
        code = u[2:]
        o = over[[bool(pd.Series([u]).str.contains(rx).iloc[0]) for rx in over.bmu_regex]]
        if len(o):
            o = o.iloc[0]
            b = buses[(buses.site_code == o.site_code) & (buses.v_nom == o.v_nom)
                      & (buses.carrier == 'AC')]
            if len(b):
                rows.append(dict(bmu=u, bus=b.index[0], share=1.0,
                                 method='override: ' + o.source, dist_km=np.nan))
                continue
        site = ''.join(ch for ch in code[:4] if ch.isalpha()).upper()
        d = dircon[(dircon['BM Unit Id'] == u) | (dircon['BM Unit Id'] == code)]
        res = [(resolve_node(n, buses, by_site), s) for n, s in
               zip(d['Node Id'], d['% of Metered Volume'])]
        res = [(n, s) for n, s in res if n is not None]
        if res:
            tot = sum(s for _, s in res) or 1.0
            rows += [dict(bmu=u, bus=n, share=s / tot, method='ETYS Dir_con_BMUs_to_node',
                          dist_km=np.nan) for n, s in res]
            continue
        lat, lon, src = np.nan, np.nan, None
        if u in cw.index and pd.notna(cw.latitude.get(u)):
            lat, lon, src = cw.latitude[u], cw.longitude[u], 'Power Station Dictionary coords'
        elif repd is not None:
            key = norm_name(str(r.bmUnitName))
            m = repd[repd.key == key]
            if len(m):
                lat, lon, src = m.lat.iloc[0], m.lon.iloc[0], 'REPD name match coords'
        sb = _site_buses(site, buses, by_site)
        if pd.notna(lat):
            if sb and haversine_km(lat, lon, buses.at[sb[0], 'y'], buses.at[sb[0], 'x']) < 30:
                rows.append(dict(bmu=u, bus=sb[0], share=1.0, method=src + ' + BMU site code',
                                 dist_km=haversine_km(lat, lon, buses.at[sb[0], 'y'],
                                                      buses.at[sb[0], 'x'])))
                continue
            offshore = bool(r.get('offshore_hint', False))
            b, dist = nearest_bus(lat, lon, buses, vmin=0 if offshore else 132.0,
                                  offshore=None if offshore else False)
            rows.append(dict(bmu=u, bus=b, share=1.0, method=src + ' + nearest bus',
                             dist_km=dist))
            continue
        if sb:
            rows.append(dict(bmu=u, bus=sb[0], share=1.0, method='BMU site code',
                             dist_km=np.nan))
            continue
        rows.append(dict(bmu=u, bus=None, share=1.0, method='unmapped', dist_km=np.nan))
    return pd.DataFrame(rows)
