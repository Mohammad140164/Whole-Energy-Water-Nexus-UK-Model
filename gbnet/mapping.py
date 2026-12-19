"""Place grid supply points (GSPs) and BM units on ETYS 2024 buses.

GSP -> bus, in order of precedence:
  1. id is a BM unit (transmission direct connect): ETYS Dir_con_BMUs_to_node
  2. NESO pseudo-GSPs for named large loads: PyPSA-GB cp30_named_load_nodes.csv
  3. ETYS Dem_per_node (GSP -> node with its demand share), GB_network.xlsx
  4. PyPSA-GB gsp_location_overrides.csv
  5. same site code: the lower-voltage side of the site's grid transformers
     (132 kV where the site has 275/400 kV; 33 kV at 132/33 kV sites in Scotland)
  6. nearest bus at <= 132 kV to the GSP point
ETYS 2020 node names that no longer exist in 2024 are resolved to the 2024 bus of the
same site and voltage digit.
"""

import numpy as np
import pandas as pd

from .common import haversine_km, pgb


def resolve_node(node, buses, by_site):
    node = str(node).strip()
    if node in buses.index:
        return node
    cands = by_site.get(node[:4], [])
    same_v = [b for b in cands if len(b) > 4 and len(node) > 4 and b[4] == node[4]]
    if same_v:
        return sorted(same_v)[0]
    return None


def _site_lv_buses(site, buses, by_site):
    cands = [b for b in by_site.get(site, []) if buses.at[b, 'carrier'] == 'AC']
    if not cands:
        return []
    v = buses.loc[cands, 'v_nom']
    if v.max() >= 275 and (v == 132).any():
        target = 132.0
    elif (v == 33).any():
        target = 33.0
    elif (v == 66).any():
        target = 66.0
    else:
        target = v.min()
    return sorted(v.index[v == target])


def gsp_to_buses(cfg, gsp_ids, buses, info):
    by_site = buses.groupby('site_code').apply(lambda d: list(d.index)).to_dict()
    gb = pd.ExcelFile(pgb(cfg, 'network', 'ETYS', 'GB_network.xlsx'))
    dircon = gb.parse('Dir_con_BMUs_to_node')
    dpn = gb.parse('Dem_per_node')
    named = pd.read_csv(pgb(cfg, 'demand', 'cp30_named_load_nodes.csv'), comment='#')
    over = pd.read_csv(pgb(cfg, 'demand', 'gsp_location_overrides.csv'))
    info = info.set_index('gsp_id')
    rows = []

    def add(g, nodes, shares, method):
        ok = [(resolve_node(n, buses, by_site), s) for n, s in zip(nodes, shares)]
        ok = [(n, s) for n, s in ok if n is not None]
        if not ok:
            return False
        tot = sum(s for _, s in ok) or 1.0
        rows.extend(dict(gsp_id=g, bus=n, share=s / tot, method=method) for n, s in ok)
        return True

    for g in gsp_ids:
        gs = str(g)
        d = dircon[dircon['BM Unit Id'] == gs]
        if len(d) and add(g, d['Node Id'], d['% of Metered Volume'], 'ETYS Dir_con_BMUs_to_node'):
            continue
        n = named[named.etys_id == gs]
        if len(n) and isinstance(n.nodes.iloc[0], str):
            nodes = n.nodes.iloc[0].split(';')
            if add(g, nodes, [1.0] * len(nodes), 'PyPSA-GB named load node'):
                continue
        d = dpn[dpn['GSP Id'] == gs]
        if len(d) and add(g, d['Node Id'], d.iloc[:, 3].fillna(1.0).clip(lower=1e-6), 'ETYS Dem_per_node'):
            continue
        nm = info['name'].get(gs) if gs in info.index else None
        o = over[over.gsp_name == nm] if nm is not None else over.iloc[:0]
        if len(o) and isinstance(o.location.iloc[0], str):
            loc = o.location.iloc[0]
            nodes = [loc] if loc in buses.index else _site_lv_buses(loc[:4], buses, by_site)
            if nodes and add(g, nodes, [1.0] * len(nodes), 'PyPSA-GB GSP override'):
                continue
        site = gs.replace('_', '')[:4]
        nodes = _site_lv_buses(site, buses, by_site)
        if nodes and add(g, nodes, [1.0] * len(nodes), 'site code, grid-transformer LV side'):
            continue
        lat = info['lat'].get(gs, np.nan) if gs in info.index else np.nan
        lon = info['lon'].get(gs, np.nan) if gs in info.index else np.nan
        if not np.isfinite(lat) and len(n) and np.isfinite(n.latitude.iloc[0]):
            lat, lon = n.latitude.iloc[0], n.longitude.iloc[0]
        if np.isfinite(lat):
            c = buses[(buses.v_nom <= 132) & (buses.carrier == 'AC') & ~buses.is_offshore.astype(bool)]
            k = int(np.argmin(haversine_km(lat, lon, c.y.values, c.x.values)))
            add(g, [c.index[k]], [1.0], 'nearest bus <= 132 kV')
            continue
        rows.append(dict(gsp_id=g, bus=None, share=1.0, method='unplaced'))
    return pd.DataFrame(rows)


def section_weights(bus, buses, trafos):
    """Parallel sections of a substation busbar: buses of the same site and voltage, each
    weighted by the rating of the transformers that feed it (equal weights if none).

    In ETYS a substation's lower-voltage busbar is often split into sections, one per
    grid transformer (e.g. BRLE11 ... BRLE1B at Bramley 132 kV). The distribution network
    below meshes them, so a GSP's demand, or an offshore wind farm's output on its
    collector busbars, is shared by all sections rather than all on the one named."""
    b = buses.loc[bus]
    sib = buses[(buses.site_code == b.site_code) & (buses.v_nom == b.v_nom)
                & (buses.carrier == 'AC')].index
    if len(sib) <= 1:
        return pd.Series({bus: 1.0})
    t = pd.concat([trafos[['bus0', 's_nom']].rename(columns={'bus0': 'bus'}),
                   trafos[['bus1', 's_nom']].rename(columns={'bus1': 'bus'})])
    w = t[t.bus.isin(sib)].groupby('bus').s_nom.sum().reindex(sib).fillna(0.0)
    if w.sum() <= 0:
        w[:] = 1.0
    return w / w.sum()


def spread_sections(rows, buses, trafos, key):
    """rows: DataFrame with columns key, bus, share, method. Duplicate (key, bus) pairs are
    merged; an item placed on a single bus is spread over that bus's parallel sections."""
    rows = rows.dropna(subset=['bus']).groupby([key, 'bus'], as_index=False) \
        .agg(share=('share', 'sum'), method=('method', 'first'))
    out = []
    for k, d in rows.groupby(key):
        if len(d) == 1:
            w = section_weights(d.bus.iloc[0], buses, trafos)
            # sections named for other items (e.g. another GSP) are not shared
            taken = set(rows.bus[rows[key] != k]) - {d.bus.iloc[0]}
            w = w[[b not in taken for b in w.index]]
            w = w / w.sum() if w.sum() > 0 else pd.Series({d.bus.iloc[0]: 1.0})
            if len(w) > 1:
                out += [{key: k, 'bus': b, 'share': float(s),
                         'method': d.method.iloc[0] + ' + spread over busbar sections'}
                        for b, s in w.items() if s > 0]
                continue
        out += d.to_dict('records')
    return pd.DataFrame(out)
