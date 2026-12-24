"""Measured distribution-network demand (DNO open data) mapped to ETYS buses.

Currently implemented: UK Power Networks (EPN, LPN, SPN) half-hourly grid transformer
(132/33 kV bulk supply point) power flows, CC BY 4.0, from
ukpowernetworks.opendatasoft.com (dataset ukpn-grid-transformer-operational-data-half-hourly).

Each transformer is located through UKPN's site registers and placed in its NESO GSP
region (point in polygon), which links it to the ETYS buses of that GSP."""
import glob
import os
import re

import numpy as np
import pandas as pd


def norm_site(x):
    x = re.sub(r'[^a-z0-9]+', '_', str(x).lower())
    x = re.sub(r'(_\d+(_\d+)?_?kv)+.*$', '', x)
    x = re.sub(r'_(primary|grid|supergrid|local|compact|ts|s_s|ss)$', '', x)
    return x.strip('_')


def tx_site_key(tx_id):
    k = re.sub(r'_+', '_', tx_id)
    k = re.sub(r'_(\d+kv)_.*$', '', k)
    return re.sub(r'_(grid|local|compact|grid_compact)$', '', k)


def ukpn_locate(raw):
    """tx_id -> site key, lat, lon, licence area, source of the location."""
    tx = pd.concat(pd.read_csv(f, sep=';', usecols=['tx_id']).drop_duplicates()
                   for f in sorted(glob.glob(f'{raw}/gt_hh_*.csv.gz'))).tx_id.unique()
    s = pd.read_csv(f'{raw}/grid-and-primary-sites.csv', sep=';')
    s['key'] = s.sitename.map(norm_site)
    s['grid'] = s.sitetype.eq('Grid Substation')
    s = s.sort_values('grid', ascending=False).dropna(subset=['spatial_coordinates'])
    g = pd.read_csv(f'{raw}/ukpn-grid-transformers.csv', sep=';').dropna(
        subset=['spatial_coordinates'])
    g['key'] = g.sitedesc.map(norm_site)
    loc = {}
    for df, src in ((g, 'ukpn-grid-transformers'), (s, 'grid-and-primary-sites')):
        for k, c, lic in zip(df.key, df.spatial_coordinates,
                             df.get('dno', df.get('licencearea'))):
            loc.setdefault(k, (c, lic, src))
    rows = []
    for t in tx:
        k = tx_site_key(t)
        hit = loc.get(k)
        if hit is None:      # fall back to the longest register key that starts the tx key
            cand = [kk for kk in loc if k.startswith(kk) or kk.startswith(k)]
            if cand:
                hit = loc[max(cand, key=len)]
        if hit is None:
            rows.append(dict(tx_id=t, site=k))
            continue
        lat, lon = (float(v) for v in hit[0].split(','))
        rows.append(dict(tx_id=t, site=k, lat=lat, lon=lon, licence=str(hit[1])[:3],
                         location_source=hit[2]))
    return pd.DataFrame(rows)


def assign_gsp(df, gsp_geojson):
    """Add gsp (NESO GSP region id) and gsp_group by point in polygon, else nearest."""
    import geopandas as gpd
    reg = gpd.read_file(gsp_geojson).to_crs(27700)
    pts = gpd.GeoDataFrame(df.copy(), geometry=gpd.points_from_xy(df.lon, df.lat),
                           crs=4326).to_crs(27700)
    j = gpd.sjoin_nearest(pts, reg[['GSPs', 'GSPGroup', 'geometry']], how='left',
                          distance_col='gsp_distance_m')
    j = j[~j.index.duplicated()]
    out = df.copy()
    out['gsp'] = j.GSPs.values
    out['gsp_group'] = j.GSPGroup.values
    out['gsp_distance_m'] = j.gsp_distance_m.round(0).values
    return out


def ukpn_hourly(raw, year):
    """Wide table: UTC hour-beginning x tx_id, mean active power (MW) of the two
    half-hours; NaN where neither half-hour was recorded."""
    parts = []
    for f in sorted(glob.glob(f'{raw}/gt_hh_{year}-*.csv.gz')):
        d = pd.read_csv(f, sep=';', usecols=['timestamp', 'tx_id', 'active_power_mw'])
        d['timestamp'] = pd.to_datetime(d.timestamp, utc=True).dt.tz_localize(None)
        parts.append(d)
    d = pd.concat(parts)
    w = d.pivot_table(index='timestamp', columns='tx_id', values='active_power_mw',
                      aggfunc='mean')
    w = w.reindex(pd.date_range(f'{year}-01-01', f'{year}-12-31 23:30', freq='30min'))
    return w.resample('h').mean()


def clean_series(x, max_gap=6):
    """Robust cleaning of one transformer's hourly series.

    Flags: stuck values (identical for > 12 h), spikes (|x - rolling median| > 6 MAD and
    > 20 % of the series' p99 range). Gaps of up to max_gap hours are linearly
    interpolated; longer gaps stay NaN (filled later from the GSP's other transformers)."""
    x = x.copy()
    run = x.diff().ne(0).cumsum()
    stuck = x.groupby(run).transform('size') > 12
    x[stuck & x.notna()] = np.nan
    med = x.rolling(25, center=True, min_periods=6).median()
    mad = (x - med).abs().rolling(169, center=True, min_periods=24).median()
    rng = x.quantile(0.99) - x.quantile(0.01)
    spike = ((x - med).abs() > 6 * mad.clip(lower=1e-3)) & ((x - med).abs() > 0.2 * rng)
    x[spike] = np.nan
    return x.interpolate(limit=max_gap, limit_area='inside')
