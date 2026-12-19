"""Build the full GB transmission network from ETYS 2024 Appendix B.

Every circuit, transformer, HVDC link and reactive compensation device that ETYS 2024
Appendix B lists for 2024/25 becomes one PyPSA component; nothing is aggregated.

Node codes follow the NESO convention SSSSVX: a four-letter site code SSSS, a voltage
digit V and a busbar/section letter X. Impedances are published in % on a 100 MVA base.
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from .common import haversine_km, norm_name, osgb_to_wgs84, pgb

VOLTAGE_DIGIT = {'1': 132.0, '2': 275.0, '3': 33.0, '4': 400.0, '5': 11.0, '6': 66.0,
                 '7': 25.0, '8': 22.0, '9': 6.6, '0': 13.0}
LICENSEE = {'a': 'SHET', 'b': 'SPT', 'c': 'NGET', 'd': 'OFTO'}


def _read(x, sheet):
    d = x.parse(sheet, header=1)
    d.columns = [str(c).replace(' ', '').lower() for c in d.columns]
    return d.dropna(subset=['node1', 'node2'])


def _num(s):
    return pd.to_numeric(s, errors='coerce')


def read_appendix_b(path):
    x = pd.ExcelFile(path)
    circuits, xfmrs = [], []
    for k, lic in LICENSEE.items():
        c = _read(x, f'B-2-1{k}')
        c['licensee'] = lic
        circuits.append(c)
        t = _read(x, f'B-3-1{k}')
        t['licensee'] = lic
        xfmrs.append(t)
    circuits = pd.concat(circuits, ignore_index=True)
    xfmrs = pd.concat(xfmrs, ignore_index=True)
    for d in (circuits, xfmrs):
        d['node1'] = d['node1'].astype(str).str.strip()
        d['node2'] = d['node2'].astype(str).str.strip()
    hvdc = x.parse('B-5-1', header=1)
    comp = []
    for k, lic in LICENSEE.items():
        d = x.parse(f'B-4-1{k}', header=1)
        d.columns = [str(c).replace(' ', '').lower() for c in d.columns]
        comp.append(d.assign(licensee=lic))
    comp = pd.concat(comp, ignore_index=True)
    sites = pd.concat([x.parse(f'B-1-1{k}', header=1).assign(licensee=lic)
                       for k, lic in LICENSEE.items()], ignore_index=True)
    sites.columns = ['site_code', 'site_name', 'voltage_kv', 'licensee']
    return circuits, xfmrs, hvdc, comp, sites


# --------------------------------------------------------------------------------------
# Bus voltages
# --------------------------------------------------------------------------------------
def node_voltages(circuits, xfmrs):
    """Nominal voltage per node: OFTO sheets give voltages; elsewhere the voltage digit."""
    v = {}
    standard = {11.0, 13.0, 20.0, 22.0, 33.0, 34.0, 66.0, 132.0, 150.0, 155.0, 220.0, 275.0, 400.0}
    ofto_c = circuits[circuits.licensee == 'OFTO']
    for _, r in ofto_c.iterrows():
        kv = _num(pd.Series([r.get('voltage(kv)')])).iloc[0]
        if np.isfinite(kv) and kv in standard:
            v.setdefault(r.node1, kv); v.setdefault(r.node2, kv)
        elif np.isfinite(kv) and 300 <= kv <= 400 and not r.node1[4:5].isdigit():
            v.setdefault(r.node1, 320.0); v.setdefault(r.node2, 320.0)   # HVDC export cable
    ofto_t = xfmrs[xfmrs.licensee == 'OFTO']
    for _, r in ofto_t.iterrows():
        ratio = str(r.get('voltageratio(kv)', ''))
        parts = [p for p in ratio.replace(' ', '').split('/') if p]
        try:
            hv, lv = float(parts[0]), float(parts[1])
            if hv in standard:
                v.setdefault(r.node1, hv)
            if lv in standard:
                v.setdefault(r.node2, lv)
        except (ValueError, IndexError):
            pass
    nodes = set(circuits.node1) | set(circuits.node2) | set(xfmrs.node1) | set(xfmrs.node2)
    unknown = []
    for n in nodes:
        if n in v:
            continue
        d = n[4] if len(n) > 4 else ''
        if d in VOLTAGE_DIGIT:
            v[n] = VOLTAGE_DIGIT[d]
        else:
            unknown.append(n)
    # nodes without a voltage digit take the voltage of a circuit neighbour
    for _ in range(3):
        for n in list(unknown):
            nb = circuits.loc[circuits.node1 == n, 'node2'].tolist() + \
                circuits.loc[circuits.node2 == n, 'node1'].tolist()
            kv = [v[m] for m in nb if m in v]
            if kv:
                v[n] = kv[0]; unknown.remove(n)
    for n in unknown:
        v[n] = 132.0
    return v


# --------------------------------------------------------------------------------------
# Site coordinates
# --------------------------------------------------------------------------------------
def site_coordinates(cfg, sites_index, circuits, xfmrs, fes_gsp_info):
    """Latitude/longitude per four-letter site code, with the source of each position.

    Order: (1) PyPSA-GB substation coordinates; (2) NESO FES GSP points; (3) name match of
    the ETYS site name against REPD (operational), DUKES 5.11 and geocoded station lists;
    (4) mean position of electrically adjacent located sites (repeated until stable).
    """
    pos = {}
    sc = pd.read_csv(pgb(cfg, 'network', 'ETYS', 'substation_coordinates.csv'))
    for r in sc.itertuples():
        pos[r.site_code] = (r.lat, r.lon, f'pypsa-gb substation_coordinates ({r.source})')
    for r in fes_gsp_info.itertuples():
        s = str(r.gsp_id)[:4]
        if s not in pos and np.isfinite(r.lat):
            pos[s] = (r.lat, r.lon, 'NESO FES 2024 GSP info')
    extra = pd.read_csv(pgb(cfg, 'network', 'ETYS', 'fes2025_regional_breakdown_gsp_info.csv'))
    for r in extra.itertuples():
        s = str(r[1])[:4]
        if s not in pos and np.isfinite(r.Latitude):
            pos[s] = (r.Latitude, r.Longitude, 'NESO FES 2025 GSP info')

    # name match candidates
    cand = []
    repd = pd.read_csv(pgb(cfg, 'renewables', 'repd-q2-jul-2025.csv'), encoding='latin1',
                       low_memory=False)
    repd = repd[repd['Development Status (short)'].isin(['Operational', 'Under Construction'])]
    repd = repd.dropna(subset=['X-coordinate', 'Y-coordinate'])
    lat, lon = osgb_to_wgs84(_num(repd['X-coordinate']), _num(repd['Y-coordinate']))
    cand += [(norm_name(n), a, b, f'REPD Jul 2025: {n}', c) for n, a, b, c in
             zip(repd['Site Name'], lat, lon, _num(repd['Installed Capacity (MWelec)']).fillna(0))]
    dk = pd.read_csv(pgb(cfg, 'generators', 'dukes_power_station_coordinates.csv'))
    lat, lon = osgb_to_wgs84(dk.x_coordinate, dk.y_coordinate)
    cand += [(norm_name(n), a, b, f'DUKES 5.11 2025: {n}', c) for n, a, b, c in
             zip(dk.station_name, lat, lon, dk.capacity_mw.fillna(0))]
    for f in ('nominatim_cache.csv',):
        g = pd.read_csv(pgb(cfg, 'generators', f))
        cand += [(norm_name(n), a, b, f'pypsa-gb {f}: {n}', 0) for n, a, b in
                 zip(g.station_name, g.latitude, g.longitude)]
    by_name = defaultdict(list)
    for n, a, b, src, cap in cand:
        if n and np.isfinite(a):
            by_name[n].append((cap, a, b, src))
    names = sites_index.drop_duplicates('site_code').set_index('site_code')['site_name']
    all_sites = {n[:4] for n in set(circuits.node1) | set(circuits.node2) |
                 set(xfmrs.node1) | set(xfmrs.node2)}
    for s in sorted(all_sites - set(pos)):
        nm = norm_name(names.get(s, ''))
        if not nm:
            continue
        hits = by_name.get(nm)
        if not hits:   # all words of the ETYS name contained in a candidate name
            words = set(nm.split())
            hits = [h for k, v in by_name.items() if words and words <= set(k.split()) for h in v]
        if hits:
            cap, a, b, src = max(hits)
            pos[s] = (a, b, f'name match, {src}')

    # electrical-neighbour averaging for the rest
    edges = pd.concat([circuits[['node1', 'node2']], xfmrs[['node1', 'node2']]])
    adj = defaultdict(set)
    for a, b in zip(edges.node1.str[:4], edges.node2.str[:4]):
        if a != b:
            adj[a].add(b); adj[b].add(a)
    for _ in range(20):
        new = {}
        for s in all_sites - set(pos):
            nb = [pos[m] for m in adj[s] if m in pos]
            if nb:
                new[s] = (float(np.mean([p[0] for p in nb])), float(np.mean([p[1] for p in nb])),
                          'mean of electrically adjacent sites')
        if not new:
            break
        pos.update(new)
    return pos


# --------------------------------------------------------------------------------------
# Network tables
# --------------------------------------------------------------------------------------
def build(cfg, appendix_b, fes_gsp_info):
    circuits, xfmrs, hvdc, comp, sites = read_appendix_b(appendix_b)
    vnom = node_voltages(circuits, xfmrs)
    pos = site_coordinates(cfg, sites, circuits, xfmrs, fes_gsp_info)
    names = sites.drop_duplicates('site_code').set_index('site_code')['site_name']
    lic = pd.concat([circuits[['node1', 'licensee']].rename(columns={'node1': 'n'}),
                     circuits[['node2', 'licensee']].rename(columns={'node2': 'n'}),
                     xfmrs[['node1', 'licensee']].rename(columns={'node1': 'n'}),
                     xfmrs[['node2', 'licensee']].rename(columns={'node2': 'n'})]
                    ).drop_duplicates('n').set_index('n')['licensee']

    nodes = sorted(vnom)
    buses = pd.DataFrame(index=pd.Index(nodes, name='Bus'))
    buses['v_nom'] = [vnom[n] for n in nodes]
    buses['site_code'] = [n[:4] for n in nodes]
    buses['site_name'] = buses.site_code.map(names)
    buses['y'] = [pos.get(n[:4], (np.nan,) * 3)[0] for n in nodes]
    buses['x'] = [pos.get(n[:4], (np.nan,) * 3)[1] for n in nodes]
    buses['location_source'] = [pos.get(n[:4], (None, None, 'unlocated'))[2] for n in nodes]
    buses['licensee'] = buses.index.map(lic)
    sname = buses.site_name.fillna('').str.upper()
    buses['is_offshore'] = (buses.licensee == 'OFTO') & sname.str.contains('OFFSHORE|WIND|PLATFORM|OSP') \
        | sname.str.contains('OFFSHORE')
    buses['carrier'] = 'AC'

    # ---- lines and cables -------------------------------------------------------------
    c = circuits.copy()
    rate = {s: _num(c.get(f'{s}rating(mva)')) for s in ('winter', 'spring', 'summer', 'autumn')}
    single = _num(c.get('rating(mva)'))
    for s in rate:
        rate[s] = rate[s].fillna(single)
    v1 = c.node1.map(vnom); v2 = c.node2.map(vnom)
    ohl = _num(c.get('ohllength(km)')).fillna(0)
    cab = _num(c.get('cablelength(km)')).fillna(0)
    r_pu = _num(c['r(%on100mva)']).fillna(0) / 100
    x_pu = _num(c['x(%on100mva)']).fillna(0) / 100
    b_pu = _num(c['b(%on100mva)']).fillna(0) / 100
    ctype = c.get('circuittype').fillna('').astype(str).str.strip()
    is_xfmr_like = (v1 != v2)
    lines = pd.DataFrame({
        'bus0': c.node1, 'bus1': c.node2, 'v_nom': v1,
        'r': r_pu * v1 ** 2 / 100, 'x': np.maximum(x_pu, 1e-4) * v1 ** 2 / 100,
        'b': b_pu * 100 / v1 ** 2,
        'r_pu100': r_pu, 'x_pu100': x_pu, 'b_pu100': b_pu,
        's_nom': np.maximum.reduce([rate[s].fillna(0) for s in rate]),
        'rating_winter': rate['winter'], 'rating_spring': rate['spring'],
        'rating_summer': rate['summer'], 'rating_autumn': rate['autumn'],
        'length_ohl_km': ohl, 'length_cable_km': cab, 'length': ohl + cab,
        'circuit_type': ctype, 'licensee': c.licensee,
        'is_coupler': (x_pu <= 1e-4) | (rate['winter'] >= 9999),
        'carrier': 'AC'})
    xl = lines[is_xfmr_like.values]
    lines = lines[~is_xfmr_like.values].copy()
    lines.index = [f'L{i:04d}_{a}-{b}' for i, (a, b) in enumerate(zip(lines.bus0, lines.bus1))]
    lines['kind'] = np.where(lines.is_coupler, 'coupler',
                             np.where(lines.length_cable_km <= 0, 'overhead',
                                      np.where(lines.length_ohl_km <= 0, 'cable', 'composite')))
    lines['thermal_model'] = lines.kind.isin(['overhead', 'composite'])
    lines.loc[lines.length_ohl_km <= 0.05, 'thermal_model'] = False

    # ---- transformers -----------------------------------------------------------------
    t = xfmrs.copy()
    s_nom = _num(t['rating(mva)']).fillna(0)
    tv1, tv2 = t.node1.map(vnom), t.node2.map(vnom)
    hv_first = tv1 >= tv2
    b0 = np.where(hv_first, t.node1, t.node2); b1 = np.where(hv_first, t.node2, t.node1)
    rp = _num(t['r(%on100mva)']).fillna(0) / 100
    xp = _num(t['x(%on100mva)']).fillna(0) / 100
    bp = _num(t['b(%on100mva)']).fillna(0) / 100
    s_eff = s_nom.where(s_nom > 0, 100.0)
    trafos = pd.DataFrame({
        'bus0': b0, 'bus1': b1, 's_nom': s_nom.values, 'r': (rp * s_eff / 100).values,
        'x': (np.maximum(xp, 1e-4) * s_eff / 100).values, 'b': (bp * 100 / s_eff).values,
        'r_pu100': rp.values, 'x_pu100': xp.values, 'b_pu100': bp.values,
        'licensee': t.licensee.values, 'source': 'ETYS B-3-1'})
    # circuits that join two voltages are transformers in all but name
    if len(xl):
        hv = xl.v_nom.values
        x2 = pd.DataFrame({
            'bus0': xl.bus0.values, 'bus1': xl.bus1.values, 's_nom': xl.s_nom.values,
            'r': (xl.r_pu100 * xl.s_nom.clip(lower=1) / 100).values,
            'x': (np.maximum(xl.x_pu100, 1e-4) * xl.s_nom.clip(lower=1) / 100).values,
            'b': 0.0, 'r_pu100': xl.r_pu100.values, 'x_pu100': xl.x_pu100.values,
            'b_pu100': xl.b_pu100.values, 'licensee': xl.licensee.values,
            'source': 'ETYS B-2-1 circuit between voltages'})
        trafos = pd.concat([trafos, x2], ignore_index=True)
    trafos.index = [f'T{i:04d}_{a}-{b}' for i, (a, b) in enumerate(zip(trafos.bus0, trafos.bus1))]
    trafos['model'] = 't'

    # ---- HVDC (existing in 2024/25) -----------------------------------------------------
    h = hvdc.copy()
    h.columns = [str(c).replace(' ', '').lower() for c in h.columns]
    h = h[h['existing'].astype(str).str.lower().str.startswith('y')]
    links, dc_buses = [], []
    for r in h.to_dict('records'):
        b0, b1 = str(r['node1']).strip(), str(r['node2']).strip()
        for b in (b0, b1):
            if b not in buses.index:
                dc_buses.append(b)
        links.append(dict(bus0=b0, bus1=b1, p_nom=pd.to_numeric(r['winterrating(mva)'], errors='coerce'),
                          p_min_pu=-1.0, efficiency=0.985, carrier='DC',
                          length=pd.to_numeric(r['length(km)'], errors='coerce'),
                          name_etys=r['interconnectorname'], type=r['type']))
    links = pd.DataFrame(links)
    links.index = [f'HVDC{i:02d}_{n}' for i, n in enumerate(links.name_etys.str.replace(r'\W+', '_', regex=True))]
    for b in sorted(set(dc_buses)):
        # DC hub with no AC node: placed at the mean of the AC terminals it joins
        ends = links.loc[(links.bus0 == b) | (links.bus1 == b)]
        others = [e for e in pd.concat([ends.bus0, ends.bus1]) if e != b and e in buses.index]
        buses.loc[b] = dict(v_nom=320.0, site_code=b[:4], site_name=b, carrier='DC',
                            y=buses.loc[others, 'y'].mean(), x=buses.loc[others, 'x'].mean(),
                            location_source='mean of HVDC terminals', licensee='HVDC',
                            is_offshore=False)

    # ---- reactive compensation ------------------------------------------------------------
    cp = comp.copy()
    cp.columns = [str(c).replace(' ', '').lower() for c in cp.columns]
    cp = cp.dropna(subset=['node'])
    cp['node'] = cp['node'].astype(str).str.strip()
    cp = cp[cp.node.isin(buses.index)]
    gen = _num(cp['mvargeneration']).fillna(0); ab = _num(cp['mvarabsorption']).fillna(0)
    typ = cp['compensationtype'].astype(str)
    fixed = ~typ.str.contains('SVC|STATCOM|Synchronous|SVG', case=False)
    v = cp.node.map(buses.v_nom)
    # fixed devices: susceptance from the net MVAr at nominal voltage, b = Q / V^2 (S)
    q = np.where(gen > 0, gen, -ab)
    shunts = pd.DataFrame({
        'bus': cp.node.values, 'g': 0.0, 'b': np.where(fixed, q / v ** 2, 0.0),
        'mvar_generation': gen.values, 'mvar_absorption': ab.values,
        'compensation_type': typ.values, 'dynamic': (~fixed).values,
        'licensee': cp.licensee.values})
    shunts.index = [f'SH{i:03d}_{b}' for i, b in enumerate(shunts.bus)]

    return buses, lines, trafos, links, shunts


def repair_islands(cfg, buses, lines, trafos, links):
    """Join islands to the main network with the connections ETYS lists elsewhere.

    ETYS Appendix B tabulates offshore wind farm OFTO assets separately from the onshore
    grid, and a few sites use two names (NORW/NORM). The onshore connection points are in
    the ETYS-derived GB_network.xlsx (sheets Extra_WF_edges, Extra_BMUs_edges, AC). Each
    island is joined by (1) such an edge, else (2) a coupler to a main-network bus of the
    same site, else (3) a coupler to the nearest main-network bus of the same voltage.
    """
    import networkx as nx
    G = nx.Graph(); G.add_nodes_from(buses.index)
    for df in (lines, trafos, links):
        G.add_edges_from(zip(df.bus0, df.bus1))
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    main = comps[0]
    gb = pd.ExcelFile(pgb(cfg, 'network', 'ETYS', 'GB_network.xlsx'))
    edges = pd.concat([gb.parse(s)[['Node 1', 'Node 2']].assign(src=s)
                       for s in ('Extra_WF_edges', 'Extra_BMUs_edges', 'AC')])
    ac = gb.parse('AC').set_index(['Node 1', 'Node 2'])
    new_l, new_t, log = [], [], []
    for comp in comps[1:]:
        comp = set(comp)
        rating = pd.concat([lines.loc[lines.bus0.isin(comp) | lines.bus1.isin(comp), 's_nom'],
                            trafos.loc[trafos.bus0.isin(comp) | trafos.bus1.isin(comp), 's_nom']]).max()
        rating = float(rating) if np.isfinite(rating) else 500.0
        hit = edges[(edges['Node 1'].isin(comp) & edges['Node 2'].isin(main)) |
                    (edges['Node 2'].isin(comp) & edges['Node 1'].isin(main))]
        if len(hit):
            a, b_, src = hit.iloc[0]['Node 1'], hit.iloc[0]['Node 2'], hit.iloc[0]['src']
        else:
            sites = {n[:4] for n in comp}
            same = sorted(n for n in main if n[:4] in sites)
            if same:
                a = sorted(comp)[0]; b_ = same[0]; src = 'same-site coupler'
            else:
                isl = buses.loc[sorted(comp)]; m = buses.loc[sorted(main)]
                a = isl.index[0]
                d = haversine_km(isl.y.iloc[0], isl.x.iloc[0], m.y.values, m.x.values)
                d = np.where(m.v_nom.values == isl.v_nom.iloc[0], d, d + 1e4)
                b_ = m.index[int(np.argmin(d))]; src = 'nearest-bus coupler'
        va, vb = buses.at[a, 'v_nom'], buses.at[b_, 'v_nom']
        rec = ac.loc[(a, b_)] if (a, b_) in ac.index else (ac.loc[(b_, a)] if (b_, a) in ac.index else None)
        if isinstance(rec, pd.DataFrame):
            rec = rec.iloc[0]
        if va == vb:
            x_pu = (rec['X (% on 100 MVA)'] / 100) if rec is not None else 1e-4
            r_pu = (rec['R (% on 100 MVA)'] / 100) if rec is not None else 0.0
            new_l.append(dict(bus0=a, bus1=b_, v_nom=va, r=r_pu * va ** 2 / 100,
                              x=max(x_pu, 1e-4) * va ** 2 / 100, b=0.0, s_nom=rating,
                              rating_winter=rating, rating_spring=rating, rating_summer=rating,
                              rating_autumn=rating, length_ohl_km=0.0, length_cable_km=0.0, length=0.0,
                              circuit_type='repair', licensee='repair', is_coupler=True, carrier='AC',
                              kind='coupler', thermal_model=False, repair_source=src))
        else:
            hv, lv = (a, b_) if va > vb else (b_, a)
            x_pu = (rec['X (% on 100 MVA)'] / 100) if rec is not None else 0.15 * 100 / rating
            r_pu = (rec['R (% on 100 MVA)'] / 100) if rec is not None else 0.003 * 100 / rating
            new_t.append(dict(bus0=hv, bus1=lv, s_nom=rating, r=r_pu * rating / 100,
                              x=max(x_pu, 1e-4) * rating / 100, b=0.0, r_pu100=r_pu, x_pu100=x_pu,
                              b_pu100=0.0, licensee='repair', source=f'repair: {src}', model='t'))
        log.append(dict(island=' '.join(sorted(comp)), joined=f'{a}-{b_}', source=src))
        main |= comp
    if new_l:
        nl = pd.DataFrame(new_l)
        nl.index = [f'LR{i:02d}_{a}-{b}' for i, (a, b) in enumerate(zip(nl.bus0, nl.bus1))]
        lines = pd.concat([lines, nl])
    if new_t:
        nt = pd.DataFrame(new_t)
        nt.index = [f'TR{i:02d}_{a}-{b}' for i, (a, b) in enumerate(zip(nt.bus0, nt.bus1))]
        trafos = pd.concat([trafos, nt])
    return lines, trafos, pd.DataFrame(log)


def fix_locations(buses, lines, slack_factor=1.5, slack_km=5.0, n_iter=10):
    """Move sites whose positions contradict the published lengths of their circuits.

    A circuit is inconsistent if the straight-line distance between its ends exceeds
    slack_factor * length + slack_km (routes are longer than straight lines, never
    shorter). A site most of whose circuits are inconsistent is moved to the
    length-weighted mean position of its consistent neighbouring sites.
    """
    L = lines[(~lines.is_coupler) & (lines.length > 0)]
    s0, s1, ln = L.bus0.str[:4].values, L.bus1.str[:4].values, L.length.values
    site = buses.groupby('site_code')[['y', 'x']].first()
    src = buses.groupby('site_code')['location_source'].first().to_dict()
    moved = []
    for _ in range(n_iter):
        d = haversine_km(site.loc[s0, 'y'].values, site.loc[s0, 'x'].values,
                         site.loc[s1, 'y'].values, site.loc[s1, 'x'].values)
        bad = d > slack_factor * ln + slack_km
        cnt = pd.Series(np.r_[np.ones_like(ln), np.ones_like(ln)], index=np.r_[s0, s1]).groupby(level=0).sum()
        nb = pd.Series(np.r_[bad, bad].astype(float), index=np.r_[s0, s1]).groupby(level=0).sum()
        frac = (nb / cnt).fillna(0)
        cand = frac[(frac >= 0.5) & (nb >= 1)].sort_values(ascending=False)
        if cand.empty:
            break
        changed = False
        for s in cand.index:
            m0, m1 = (s0 == s), (s1 == s)
            other = np.r_[s1[m0], s0[m1]]; w = 1.0 / (np.r_[ln[m0], ln[m1]] + 1.0)
            # trust a neighbour unless every one of its own circuits is inconsistent
            ok = frac.reindex(other).fillna(0).values < 1.0
            if not ok.any():
                continue
            new = (np.average(site.loc[other[ok], 'y'], weights=w[ok]),
                   np.average(site.loc[other[ok], 'x'], weights=w[ok]))
            if haversine_km(new[0], new[1], site.at[s, 'y'], site.at[s, 'x']) > 1.0:
                moved.append(dict(site=s, from_y=site.at[s, 'y'], from_x=site.at[s, 'x'],
                                  to_y=new[0], to_x=new[1], old_source=src.get(s)))
                site.loc[s] = new; changed = True
        if not changed:
            break
    moved = pd.DataFrame(moved).drop_duplicates('site', keep='last') if moved else pd.DataFrame()
    for r in moved.itertuples() if len(moved) else []:
        m = buses.site_code == r.site
        buses.loc[m, 'y'] = r.to_y; buses.loc[m, 'x'] = r.to_x
        buses.loc[m, 'location_source'] = f'moved to agree with circuit lengths (was: {r.old_source})'
    return buses, moved


def seasonal_s_max_pu(lines, snapshots, seasons):
    """Hourly s_max_pu from the published seasonal ratings (ratio to s_nom)."""
    season = pd.Series(pd.DatetimeIndex(snapshots).month).map(seasons).values
    out = {}
    for s in ('winter', 'spring', 'summer', 'autumn'):
        out[s] = (lines[f'rating_{s}'] / lines.s_nom.replace(0, np.nan)).fillna(1.0).clip(0, 1)
    arr = np.vstack([out[s].values for s in season])
    return pd.DataFrame(arr, index=snapshots, columns=lines.index)
