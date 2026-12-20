"""Measured GSP demand from DNO open data (currently UK Power Networks, EPN and SPN).

Steps
1. Locate every 132/33 kV grid transformer and place it in its NESO GSP region.
2. Clean each hourly series (stuck values, spikes, short gaps); keep only transformers
   with at least 85% valid hours, so the set of meters of a GSP is the same all year.
3. Orientation: some meters report import as negative. Each transformer is regressed on
   national underlying demand (NESO ND + embedded solar + embedded wind) and on the
   modelled solar and wind capacity factors of its GSP; a transformer whose demand
   coefficient is negative and whose series is anti-correlated with national demand
   (r < -0.2) is flipped. A meter that changes convention during the year shows months
   with r < -0.5 next to months with r > 0.5; those months are flipped.
4. Site totals; a missing transformer is filled from its own series one or two weeks
   earlier or later, unless the site's remaining transformers already carry the usual
   site load (a load transfer during an outage), in which case nothing is added.
5. GSP net import = sum of sites. Embedded generation behind the meters is added back:
       net(t) = c + a U(t) + sum_m d_m [month m] - b_s PV(t) - b_w W(t)
          + sum_k e_k [local hour x weekday/weekend k]
   with PV, W the capacity factors of the modelled distributed solar and wind on the GSP's
   buses, so b_s and b_w are the MW of solar and wind behind the meters (bounded
   least squares, >= 0); the hour terms make them identified from day-to-day weather
   rather than from the daily shape. gross = net + b_s PV + b_w W.
6. Level shifts: the largest change over two weeks of the 14-day median ratio of gross
   demand to national demand (max_level_shift). Network switching that moves load to or
   from substations outside the measured set shows up here; step 4 leaves out regions
   above 0.25.

Writes data/interim/measured/: ukpn_tx_locations.csv, ukpn_tx_diagnostics.csv,
gsp_measured_gross_2024.parquet (GSP x hour, MW), gsp_measured_summary.csv,
bus_measured_gross_2024.parquet (bus x hour, MW)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from gbnet.common import load_config  # noqa: E402
from gbnet import measured as M  # noqa: E402

cfg = load_config()
ROOT = cfg['root']
I = os.path.join(ROOT, 'data', 'interim')
O = os.path.join(I, 'measured')
os.makedirs(O, exist_ok=True)
RAW = os.path.join(ROOT, 'data', 'raw', 'dno', 'ukpn')
GSP_GEO = os.path.join(ROOT, 'data', 'raw', 'neso', 'gsp', 'gsp_regions_20251204', 'Proj_4326',
                       'GSP_regions_4326_20251204.geojson')
year = cfg['year']
import glob  # noqa: E402
if not glob.glob(os.path.join(RAW, f'gt_hh_{year}-*.csv.gz')):
    print('no UKPN data in data/raw/dno/ukpn: measured demand skipped; '
          'step 4 uses standard profiles everywhere')
    sys.exit(0)

# ------------------------------------------------------------------ 1 locations
loc = M.assign_gsp(M.ukpn_locate(RAW), GSP_GEO)
gmap = pd.read_csv(os.path.join(I, 'network', 'gsp_bus_map.csv'))
ids = set(gmap.gsp_id)


def model_gsps(region):
    """NESO region id (may join several GSPs with '|') -> model GSP ids."""
    out = []
    for g in str(region).split('|'):
        for c in (g, g.replace('_', '')):
            if c in ids:
                out.append(c)
                break
    return out


loc['model_gsps'] = loc.gsp.map(lambda r: ';'.join(model_gsps(r)))
loc.to_csv(os.path.join(O, 'ukpn_tx_locations.csv'), index=False)

# ------------------------------------------------------------------ 2 hourly, cleaned
raw = M.ukpn_hourly(RAW, year)
snap = raw.index
X = raw.apply(M.clean_series)

# regressors
nh = pd.read_parquet(os.path.join(I, 'generators', 'neso_demand_hourly.parquet')).reindex(snap)
U = (nh.ND + nh.EMBEDDED_SOLAR_GENERATION + nh.EMBEDDED_WIND_GENERATION).values
pdg = pd.read_parquet(os.path.join(I, 'generators', 'p_dg.parquet')).reindex(snap)
gens = pd.read_csv(os.path.join(I, 'generators', 'generators.csv')).set_index('name')
dg_bus = gens.loc[pdg.columns, 'bus']
dg_car = gens.loc[pdg.columns, 'carrier']


def dg_at(buses, carrier, w=None):
    cols = pdg.columns[dg_bus.isin(buses).values & (dg_car == carrier).values]
    if w is None:
        return pdg[cols].sum(axis=1).values
    return sum((pdg[c].values * w.get(dg_bus[c], 0.0) for c in cols), np.zeros(len(snap)))


def cf_at(buses, carrier):
    """Capacity factor of the modelled DG of one carrier on these buses (bus-share
    weighted), used as the shape of embedded generation behind the meters."""
    cols = pdg.columns[dg_bus.isin(buses).values & (dg_car == carrier).values]
    if len(cols) == 0:
        cols = pdg.columns[(dg_car == carrier).values]
    w = np.array([gens.loc[c, 'p_nom'] * buses.get(dg_bus[c], 1.0) for c in cols])
    return (pdg[cols].values @ (w / np.array(gens.loc[cols, 'p_nom']))) / max(w.sum(), 1e-9)


def gsp_buses(region):
    m = gmap[gmap.gsp_id.isin(model_gsps(region))]
    return m.groupby('bus').share.sum().to_dict()       # bus -> share of these GSPs' demand


# ------------------------------------------------------------------ 3 orientation
MIN_VALID = cfg.get('demand', {}).get('measured', {}).get('min_valid_share', 0.85)
diag = []
X_sign = {}
for t in X.columns:
    reg = loc.set_index('tx_id').gsp.get(t)
    x = X[t]
    ok = x.notna().values
    row = dict(tx_id=t, gsp=reg, valid_share=ok.mean())
    if ok.mean() < MIN_VALID:
        row.update(sign=np.nan, use=False,
                   reason=f'valid hours {ok.mean():.0%} < {MIN_VALID:.0%}: a site that drops out '
                          'for months would change the GSP shape')
        diag.append(row)
        continue
    b = gsp_buses(reg)
    pv, wd = cf_at(b, 'solar'), cf_at(b, 'onwind')
    # annual orientation
    A = np.column_stack([np.ones(ok.sum()), (U[ok] - U.mean()) / U.std(),
                         pv[ok] / max(pv.std(), 1e-6), wd[ok] / max(wd.std(), 1e-6)])
    coef, *_ = np.linalg.lstsq(A, x.values[ok], rcond=None)
    r = np.corrcoef(x.values[ok], U[ok])[0, 1]
    s0 = -1.0 if (coef[1] < 0 and r < -0.2) else 1.0
    sgn = np.full(len(snap), s0)
    # change of meter convention during the year: months strongly anti-correlated with
    # demand while other months of the same meter are strongly correlated
    rk = {}
    for mth in range(1, 13):
        mm = (snap.month == mth) & ok
        if mm.sum() >= 24 * 10:
            rk[mth] = s0 * np.corrcoef(x.values[mm], U[mm])[0, 1]
    bad = [m for m, v in rk.items() if v < -0.5]
    flips = bad if bad and any(v > 0.5 for v in rk.values()) else []
    for mth in flips:
        sgn[snap.month == mth] = -s0
    X_sign[t] = sgn
    row.update(a_demand=coef[1], corr_U=r, sign=s0, flipped_months=','.join(map(str, flips)),
               use=True, reason=('flipped' if s0 < 0 else '')
               + (f' convention change, months {flips}' if flips else ''))
    diag.append(row)
diag = pd.DataFrame(diag).set_index('tx_id')
use = diag.index[diag.use.astype(bool)]
X = X[use] * pd.DataFrame(X_sign, index=snap)[use]
print(f'transformers with power data: {raw.shape[1]}, used: {len(use)}, flipped: '
      f'{(diag.sign == -1).sum()}, with a change of convention during the year: '
      f'{(diag.flipped_months.fillna("") != "").sum()}')

# ------------------------------------------------------------------ 4 sites with gap filling
site_of = loc.set_index('tx_id').site
sites = {}
for s, cols in pd.Series(use, index=use).groupby(site_of.reindex(use).values):
    cols = list(cols)
    Xs = X[cols]
    filled = Xs.copy()
    for lag in (168, -168, 336, -336, 504, -504):
        filled = filled.fillna(Xs.shift(lag))
    filled = filled.fillna(Xs.groupby([Xs.index.month, Xs.index.dayofweek >= 5,
                                       Xs.index.hour]).transform('median'))
    valid_sum = Xs.sum(axis=1, min_count=1)
    expected = filled.sum(axis=1)
    missing = Xs.isna().any(axis=1) & Xs.notna().any(axis=1)
    transfer = missing & (valid_sum >= 0.8 * expected)
    tot = expected.where(~transfer, valid_sum)
    sites[s] = tot
    diag.loc[cols, 'site'] = s
site_df = pd.DataFrame(sites)
site_gsp = loc.drop_duplicates('site').set_index('site').gsp

# ------------------------------------------------------------------ 5 GSP net -> gross
gross, summ = {}, []
months = pd.get_dummies(snap.month).values[:, 1:].astype(float)
loc_h = snap.tz_localize('UTC').tz_convert(cfg['tz'])
hk = loc_h.hour.values + 24 * (loc_h.dayofweek.values >= 5)
hours = np.eye(48)[hk][:, 1:]
from scipy.optimize import lsq_linear  # noqa: E402
for reg, ss in site_df.columns.to_series().groupby(site_gsp.reindex(site_df.columns).values):
    mg = model_gsps(reg)
    if not mg:
        continue
    net = site_df[list(ss)].sum(axis=1).values
    b = gsp_buses(reg)
    pv, wd = cf_at(b, 'solar'), cf_at(b, 'onwind')
    A = np.column_stack([np.ones(len(snap)), U / U.mean(), months, hours, -pv, -wd])
    lo = np.r_[np.full(A.shape[1] - 2, -np.inf), 0, 0]
    hi = np.r_[np.full(A.shape[1] - 2, np.inf), 2 * np.abs(net).max(), 2 * np.abs(net).max()]
    sol = lsq_linear(A, net, bounds=(lo, hi))
    coef = sol.x
    bs, bw = float(coef[-2]), float(coef[-1])       # MW of solar / wind behind the meters
    g = net + bs * pv + bw * wd
    r2 = 1 - np.var(net - A @ coef) / np.var(net)
    gross[reg] = g
    q = pd.Series(g / U, index=snap).resample('D').mean()
    wk = q.rolling(14, center=True).median()
    shift = float(((wk.shift(-7) - wk.shift(7)).abs() / wk.abs()).max())
    summ.append(dict(gsp_region=reg, model_gsps=';'.join(mg), n_sites=len(ss),
                     net_TWh=net.sum() / 1e6, gross_TWh=g.sum() / 1e6,
                     solar_behind_MW=bs, wind_behind_MW=bw,
                     solar_behind_TWh=bs * pv.sum() / 1e6, wind_behind_TWh=bw * wd.sum() / 1e6, fit_r2=r2,
                     min_gross_MW=g.min(), peak_gross_MW=g.max(), max_level_shift=shift))
gross = pd.DataFrame(gross, index=snap)
summ = pd.DataFrame(summ)

# measured share of the model's demand at these GSPs (if step 4 has run before; the
# coverage test used in step 4 is computed there)
dfile = os.path.join(I, 'demand', 'demand.nc')
if os.path.exists(dfile):
    import xarray as xr  # noqa: E402
    tot_bus = xr.open_dataset(dfile).total.sum('snapshot').to_series() / 1e6
    summ['model_TWh'] = [sum(tot_bus.get(bb, 0) * sh for bb, sh in gsp_buses(r).items())
                         for r in summ.gsp_region]
    summ['measured_over_model'] = summ.gross_TWh / summ.model_TWh
summ.to_csv(os.path.join(O, 'gsp_measured_summary.csv'), index=False)
diag.to_csv(os.path.join(O, 'ukpn_tx_diagnostics.csv'))
gross.to_parquet(os.path.join(O, f'gsp_measured_gross_{year}.parquet'))

# bus level: a bus fed by several measured regions sums their contributions
bus_g = {}
for reg in gross.columns:
    for bb, sh in gsp_buses(reg).items():
        bus_g[bb] = bus_g.get(bb, 0) + gross[reg].values * sh
bus_g = pd.DataFrame(bus_g, index=snap)
bus_g.to_parquet(os.path.join(O, f'bus_measured_gross_{year}.parquet'))
print(summ.round(3).to_string())
print(f'measured buses: {bus_g.shape[1]}, measured gross {gross.values.sum()/1e6:.1f} TWh')
