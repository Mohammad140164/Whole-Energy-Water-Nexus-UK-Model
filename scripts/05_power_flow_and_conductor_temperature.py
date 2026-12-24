"""Step 5: replay 2024 hour by hour (DC power flow) and compute OHL conductor temperatures.

Injections per bus and hour:
  + metered output of transmission BM units (Elexon B1610; storage negative when charging)
  + interconnector flows into GB (NESO historic demand data)
  + distributed generation (step 3)
  - gross demand (step 4)
The metered transmission generation and interconnector flows do not add up exactly to the
modelled demand (metering scope, E_ BM units, losses); the hourly residual is shared by
the transmission generators in proportion to their output (a distributed slack).

Conductor temperature of each overhead circuit and hour is the steady-state IEEE 738
solution for the current I = |P| / (sqrt(3) V pf) / n_sub (pf = 0.95), with the weather of
the circuit's limiting span (step 2).

Outputs: data/interim/flows/branch_flows.nc, data/interim/flows/line_temperature.nc
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbnet import ieee738 as th, powerflow as PF                  # noqa: E402
from gbnet.common import load_config                              # noqa: E402

cfg = load_config()
P = cfg['paths']
I = P['interim']
net, gdir = os.path.join(I, 'network'), os.path.join(I, 'generators')
odir = os.path.join(I, 'flows')
os.makedirs(odir, exist_ok=True)
t0 = time.time()

buses = pd.read_csv(f'{net}/buses.csv', index_col=0)
lines = pd.read_csv(f'{net}/lines.csv', index_col=0)
trafos = pd.read_csv(f'{net}/transformers.csv', index_col=0)
links = pd.read_csv(f'{net}/links.csv', index_col=0)
bidx = pd.Series(np.arange(len(buses)), index=buses.index)
snap = pd.date_range(f"{cfg['year']}-01-01", f"{cfg['year']}-12-31 23:00", freq='h')
nT, nB = len(snap), len(buses)

# ------------------------------------------------------------------ injections
gens = pd.read_csv(f'{gdir}/generators.csv')
stor = pd.read_csv(f'{gdir}/storage_units.csv')
tx = pd.concat([gens[gens.connection == 'transmission'], stor[stor.connection == 'transmission']])
ph = pd.read_parquet(f'{gdir}/p_hist.parquet')[tx.name.values].values
Ptx = np.zeros((nT, nB))
np.add.at(Ptx.T, bidx[tx.bus].values, ph.T)
ic = pd.read_csv(f'{gdir}/interconnectors.csv')
icf = pd.read_parquet(f'{gdir}/ic_flow.parquet')[ic.name.values].values
Pic = np.zeros((nT, nB))
np.add.at(Pic.T, bidx[ic.bus_gb].values, icf.T)
dg = gens[gens.connection == 'distribution']
pdg = pd.read_parquet(f'{gdir}/p_dg.parquet')[dg.name.values].values
Pdg = np.zeros((nT, nB))
np.add.at(Pdg.T, bidx[dg.bus].values, pdg.T)
dem = xr.open_dataset(os.path.join(I, 'demand', 'demand.nc'))
Pload = np.zeros((nT, nB))
Pload[:, bidx[dem.bus.values].values] = dem.total.values
resid = Pload.sum(1) - Pdg.sum(1) - Pic.sum(1) - Ptx.sum(1)
gpos = np.clip(Ptx, 0, None)
scale = resid / gpos.sum(1)
Ptx_adj = Ptx + gpos * scale[:, None]
Pinj = Ptx_adj + Pic + Pdg - Pload
print('residual shared by transmission generators: mean %.0f MW (%.1f %% of their output), '
      'p5 %.0f, p95 %.0f' % (resid.mean(), 100 * resid.sum() / gpos.sum(),
                             np.percentile(resid, 5), np.percentile(resid, 95)))
assert np.abs(Pinj.sum(1)).max() < 1e-3

# ------------------------------------------------------------------ HVDC calibration
target = cfg.get('power_flow', {}).get('western_hvdc_mean_utilisation', 0.55)
wl = [n for n in links.index if 'Western' in n][0]


def run(k):
    br = PF.branch_table(buses, lines, trafos, links, hvdc_k=k)
    M = PF.ptdf(buses, br)
    return br, M


lo, hi = 0.02, 5.0
for _ in range(12):
    k = np.sqrt(lo * hi)
    br, M = run(k)
    j = br.index.get_loc(wl)
    u = np.abs(Pinj @ M[j]).mean() / links.at[wl, 'p_nom']
    lo, hi = (k, hi) if u > target else (lo, k)
print(f'HVDC equivalent-reactance factor k = {k:.3f}, Western link mean utilisation {u:.2f}')
F = PF.flows(M, Pinj).astype('float32')                       # (nT, n_branch)
print(f'flows {F.shape} {time.time()-t0:.0f}s', flush=True)

# ------------------------------------------------------------------ loading
lt = xr.open_dataset(os.path.join(I, 'weather', 'line_thermal.nc'))
rating = np.zeros(len(br))
rating[:len(lines)] = lines.s_nom.values
rating[len(lines):len(lines) + len(trafos)] = trafos.s_nom.values
rating[len(lines) + len(trafos):] = links.p_nom.values
pf = cfg.get('power_flow', {}).get('power_factor', 0.95)
fl = xr.Dataset(
    dict(p=(('snapshot', 'branch'), F, dict(units='MW', description='active power flow '
                                            'bus0 -> bus1 (DC power flow)'))),
    coords=dict(snapshot=snap, branch=br.index.values, kind=('branch', br.kind.values),
                bus0=('branch', br.bus0.values), bus1=('branch', br.bus1.values),
                s_nom=('branch', rating), x_pu100=('branch', br.x.values)))
fl.attrs.update(hvdc_k=k, power_factor=pf, method='PTDF replay of metered 2024 injections')
fl.to_netcdf(f'{odir}/branch_flows.nc', encoding={'p': dict(zlib=True, complevel=4)})

# ------------------------------------------------------------------ conductor temperature
ohl = lt.line.values
Fo = F[:, [br.index.get_loc(n) for n in ohl]]
S = np.abs(Fo) / pf                                              # MVA
V, nsub = lt.v_nom.values, lt.n_sub.values
I_sub = S * 1e6 / (np.sqrt(3) * V * 1e3) / nsub
Tc = np.empty_like(S, dtype='float32')
for cn in np.unique(lt.conductor.values):
    m = lt.conductor.values == cn
    Tc[:, m] = th.conductor_temperature(I_sub[:, m], lt.Ta.values[:, m], lt.wind.values[:, m],
                                        lt.phi.values[:, m], lt.qs.values[:, m], cn,
                                        lt.elevation_span.values[:, m],
                                        cfg['line_thermal']['emissivity'])
    print(f'  conductor {cn}: {m.sum()} circuits {time.time()-t0:.0f}s', flush=True)
lc = xr.Dataset(
    dict(T_conductor=(('snapshot', 'line'), Tc, dict(units='degC', description='steady-state '
                      'conductor temperature at the limiting span (IEEE 738)')),
         I_phase=(('snapshot', 'line'), (I_sub * nsub).astype('float32'),
                  dict(units='A', description='phase current')),
         loading_static=(('snapshot', 'line'), (S / lt.s_static.values).astype('float32'),
                         dict(units='-', description='|S| / ETYS seasonal rating')),
         loading_dynamic=(('snapshot', 'line'), (S / lt.s_dynamic.values).astype('float32'),
                          dict(units='-', description='|S| / dynamic rating'))),
    coords=dict(snapshot=snap, line=ohl, T_max=('line', lt.T_max.values),
                conductor=('line', lt.conductor.values)))
lc.to_netcdf(f'{odir}/line_temperature.nc',
             encoding={v: dict(zlib=True, complevel=4) for v in lc.data_vars})
exc = (Tc > lt.T_max.values[None, :])
print('conductor temperature: max %.1f C; circuit-hours above design temperature %.3f %%; '
      'circuits ever above %d' % (Tc.max(), 100 * exc.mean(), exc.any(0).sum()))
print(f'done {time.time()-t0:.0f}s')
