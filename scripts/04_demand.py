"""Step 4: hourly demand per bus by component, and building heat demand.

Inputs : FES 2024 regional active demand per GSP and type (R, C, I, H, E, D, T, Z),
         gsp_bus_map (step 1), bus weather (step 2), DG output (step 3), NESO historic
         demand 2024, When2Heat parameters, FES 2024 ED3 heat data (config.yaml).
Output : data/interim/demand/demand.nc   (snapshot x load bus), components in MW:
           base_residential, base_commercial, base_industrial, heating_elec_2024
           (= resistive + storage_heaters + hp_2024), cooling, total
         and building heat (MW thermal): heat_res_space, heat_res_water, heat_com_space,
           heat_com_water, heat_ind_space; COPs; hp_full_elec (electricity if all
           building heat came from heat pumps)
         data/interim/demand/summary.csv, temperature_response.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbnet import demand as DM, fes, heat as H                      # noqa: E402
from gbnet.common import load_config, pgb                           # noqa: E402

cfg = load_config()
P = cfg['paths']
net = os.path.join(P['interim'], 'network')
out = os.path.join(P['interim'], 'demand')
os.makedirs(out, exist_ok=True)
HC = cfg['heat']
snap = pd.date_range(f"{cfg['year']}-01-01", f"{cfg['year']}-12-31 23:00", freq='h')
season = pd.Series(snap.month).map(cfg['etys']['seasons']).values

# ------------------------------------------------------------------ spatial weights
act = fes.active_demand(pgb(cfg, 'network', 'ETYS', cfg['etys']['fes_regional']),
                        cfg['etys']['fes_year_code'])
gmap = pd.read_csv(f'{net}/gsp_bus_map.csv')
a = act.merge(gmap, on='gsp_id', how='inner')
for c in ('peak', 'summer_am', 'summer_pm'):
    a[c] *= a.share
a['summer'] = 0.5 * (a.summer_am + a.summer_pm)
tab = a.pivot_table(index='bus', columns='type', values=['peak', 'summer'], aggfunc='sum',
                    fill_value=0.0)
loadbus = tab.index.values
nb = len(loadbus)


def col(kind, types):
    return sum(tab[(kind, t)] if (kind, t) in tab.columns else 0.0 for t in types).values


W = {  # spatial weights per load bus (normalised below)
    'res': col('summer', ['R', 'E']),            # households (non-heating demand) + EV
    'com': col('summer', ['C']),
    'ind': col('summer', ['I', 'T', 'Z']),
    # winter-peak excess over summer: where electric heating is used today (off-gas areas)
    'res_eheat': np.maximum(col('peak', ['R']) - col('summer', ['R']), 0),
    'com_eheat': np.maximum(col('peak', ['C']) - col('summer', ['C']), 0),
    'ind_eheat': np.maximum(col('peak', ['I']) - col('summer', ['I']), 0),
    'hp2024': col('peak', ['H', 'D']),           # heat pumps and district heating today
}
W['res_heat'], W['com_heat'], W['ind_heat'] = W['res'] - col('summer', ['E']), W['com'], W['ind']
W = {k: v / v.sum() for k, v in W.items()}
M = {  # national magnitudes of non-heating base demand (FES summer mean, MW)
    'res': col('summer', ['R', 'E']).sum(), 'com': col('summer', ['C']).sum(),
    'ind': col('summer', ['I', 'T', 'Z']).sum()}

# ------------------------------------------------------------------ weather at load buses
bw = xr.open_dataset(os.path.join(P['interim'], 'weather', 'bus_weather.nc'))
T = bw.T2m.sel(bus=loadbus).values.astype('float64')
V10 = bw.wind10m.sel(bus=loadbus).values
windy = V10.mean(axis=0) > 4.4          # When2Heat: windy if mean 10 m wind > 4.4 m/s
Tsoil = H.soil_temperature(T)

# ------------------------------------------------------------------ building heat (thermal)
sp_sfh, wa_sfh = H.hourly_profiles(snap, T, 'SFH', windy, cfg['tz'])
sp_mfh, wa_mfh = H.hourly_profiles(snap, T, 'MFH', windy, cfg['tz'])
sp_com, wa_com = H.hourly_profiles(snap, T, 'COM', windy, cfg['tz'])
s = HC['sfh_share_of_residential']
sp_res, wa_res = s * sp_sfh + (1 - s) * sp_mfh, s * wa_sfh + (1 - s) * wa_mfh
A = HC['annual_TWh']
TWh = 1e6                                                      # MWh per TWh
heat = {
    'heat_res_space': sp_res * (A['residential_space'] * TWh * W['res_heat']),
    'heat_res_water': wa_res * (A['residential_water'] * TWh * W['res_heat']),
    'heat_com_space': sp_com * (A['commercial_space'] * TWh * W['com_heat']),
    'heat_com_water': wa_com * (A['commercial_water'] * TWh * W['com_heat']),
    'heat_ind_space': sp_com * (A['industrial_space'] * TWh * W['ind_heat']),
}
del sp_sfh, wa_sfh, sp_mfh, wa_mfh

# ------------------------------------------------------------------ heat pump COP
cA_r, cG_r = H.cop(T, Tsoil, 'radiator')
cA_f, cG_f = H.cop(T, Tsoil, 'floor')
cA_w, cG_w = H.cop(T, Tsoil, 'water')
sk, mx = HC['heat_sinks'], HC['hp_mix']


def inv_cop(cA, cG):                       # electricity per unit heat for the fleet mix
    return mx['ashp'] / cA + mx['gshp'] / cG


ic_space = sk['radiator'] * inv_cop(cA_r, cG_r) + sk['floor'] * inv_cop(cA_f, cG_f)
ic_water = inv_cop(cA_w, cG_w)
space_tot = heat['heat_res_space'] + heat['heat_com_space'] + heat['heat_ind_space']
water_tot = heat['heat_res_water'] + heat['heat_com_water']
hp_full = space_tot * ic_space + water_tot * ic_water
cop_space_ashp = sk['radiator'] * cA_r + sk['floor'] * cA_f
cop_space_gshp = sk['radiator'] * cG_r + sk['floor'] * cG_f

# ------------------------------------------------------------------ cooling need and EER
CC = cfg['cooling']
GHI = bw.GHI.sel(bus=loadbus).values.astype('float64')
dh_heat = np.maximum(CC['heating_balance_C'] - T, 0).sum(axis=0)          # K h per bus
UA_res = heat['heat_res_space'].sum(axis=0) / np.maximum(dh_heat, 1.0)     # MW/K
UA_com = (heat['heat_com_space'] + heat['heat_ind_space']).sum(axis=0) / np.maximum(dh_heat, 1.0)
cool_need = {}
for key, UA in (('res', UA_res), ('com', UA_com)):
    c = CC['residential' if key == 'res' else 'commercial']
    cool_need[key] = DM.cooling_need(T, GHI, snap, UA, c['T_bal'], c['k_sol'], c['hours'],
                                     c['weekdays_only'], cfg['tz'])
Qc = cool_need['res'] + cool_need['com']
eers = {}
for tech, c in CC['eer'].items():
    e1 = DM.eer(T, c['T_evap'], 1.0, cap=1e9)
    if 'seer_target' in c:
        eta = c['seer_target'] * (Qc / e1).sum() / max(Qc.sum(), 1e-9)
    else:
        eta = c['eer_rated_A35'] / float(DM.eer(np.array(35.0), c['T_evap'], 1.0, cap=1e9))
    eers[tech] = DM.eer(T, c['T_evap'], eta)
    seas = Qc.sum() / max((Qc / eers[tech]).sum(), 1e-9)
    print(f'EER {tech}: eta {eta:.3f}, at 35 C {float(DM.eer(np.array(35.0), c["T_evap"], eta)):.2f},'
          f' seasonal {seas:.2f}')
print(f"cooling need if fully cooled: residential {cool_need['res'].sum()/1e6:.1f} TWh_th "
      f"(peak {cool_need['res'].sum(axis=1).max()/1e3:.1f} GW), commercial "
      f"{cool_need['com'].sum()/1e6:.1f} TWh_th (peak {cool_need['com'].sum(axis=1).max()/1e3:.1f} GW)")

# ------------------------------------------------------------------ national target
nh = pd.read_parquet(os.path.join(P['interim'], 'generators', 'neso_demand_hourly.parquet'))
pdg = pd.read_parquet(os.path.join(P['interim'], 'generators', 'p_dg.parquet'))
loss = cfg.get('demand', {}).get('transmission_loss_share', 0.02)
# gross demand at GSPs = transmission demand (ND net of transmission losses) + DG output
U = nh.ND.values * (1 - loss) + pdg.sum(axis=1).values
wpop = W['res'] * M['res'] + W['com'] * M['com'] + W['ind'] * M['ind']
wpop = wpop / wpop.sum()
T_pop = T @ wpop
fit0 = DM.fit_temperature_response(U, T_pop, snap)
print('national demand response:', {k: round(float(v), 2) for k, v in fit0.items()})

# ------------------------------------------------------------------ electric heating 2024
# FES 2024 ED3, Counterfactual 2024 fuel input (TWh): residential storage heaters 14.235,
# residential resistive 6.018, commercial resistive 8.9 (one pathway), industrial-building
# resistive 6.37; heat pumps from ECUK 2025 Annex 1 (config hp_2024_electricity_TWh).
# These include water heating (immersion heaters, point-of-use heaters), which does not
# respond to temperature. The space-heating share f of storage and resistive heating is
# calibrated so that the modelled electric heating has the same heating-degree-day
# response as 2024 national demand (fit0.h): f = (h_national - h_HP) / h_(storage+resistive).
EH = cfg['heat'].get('electric_heating_2024_TWh',
                     dict(res_storage=14.235, res_resistive=6.018, com_resistive=8.9,
                          ind_resistive=6.37))
sh_shape, day = DM.storage_heater_shape(snap, cfg['tz'])
dsum = pd.DataFrame(sp_res, index=day).groupby(level=0).transform('sum').values
ndays = len(np.unique(day))
st_space = sh_shape[:, None] * dsum * (EH['res_storage'] * TWh * W['res_eheat'])
st_water = sh_shape[:, None] / ndays * (EH['res_storage'] * TWh * W['res_eheat'])
rs_space = (sp_res * (EH['res_resistive'] * TWh * W['res_eheat'])
            + sp_com * (EH['com_resistive'] * TWh * W['com_eheat'])
            + sp_com * (EH['ind_resistive'] * TWh * W['ind_eheat']))
rs_water = (wa_res * (EH['res_resistive'] * TWh * W['res_eheat'])
            + wa_com * ((EH['com_resistive'] + EH['ind_resistive']) * TWh
                        * (W['com_eheat'] + W['ind_eheat']) / 2))
hpc = HC['hp_2024_electricity_TWh']
shape_r = sp_res * ic_space + wa_res * ic_water * (A['residential_water'] / A['residential_space'])
shape_c = sp_com * ic_space + wa_com * ic_water * (A['commercial_water'] / A['commercial_space'])
hp2024 = (shape_r / shape_r.sum(axis=0) * hpc['residential'] * TWh * W['hp2024']
          + shape_c / shape_c.sum(axis=0) * hpc['commercial'] * TWh * W['hp2024'])
h_sr = DM.fit_temperature_response((st_space + rs_space).sum(axis=1), T_pop, snap)['h']
h_hp = DM.fit_temperature_response(hp2024.sum(axis=1), T_pop, snap)['h']
f_space = float(np.clip((fit0['h'] - h_hp) / h_sr, 0.2, 1.0))
print(f'space-heating share of storage/resistive electric heating f = {f_space:.2f}')
storage = f_space * st_space + (1 - f_space) * st_water
resist = f_space * rs_space + (1 - f_space) * rs_water
eheat = storage + resist + hp2024
del sp_res, wa_res, sp_com, wa_com, st_space, st_water, rs_space, rs_water

# ------------------------------------------------------------------ cooling
fit = DM.fit_temperature_response(U - eheat.sum(axis=1), T_pop, snap)
print('residual response:', {k: round(float(v), 2) for k, v in fit.items()})
Tc_h = cfg.get('demand', {}).get('cooling_hourly_threshold_C', 20.0)
w_cool = 0.8 * W['com'] + 0.2 * W['res']
cdh = np.maximum(T - Tc_h, 0) * w_cool                          # K h, weighted
E_cool = max(fit['c'], 0.0) * fit['cdd_sum'] * 24.0            # MWh/year implied by fit
cooling = cdh * (E_cool / max(cdh.sum(), 1e-9))
print(f'cooling energy {E_cool/1e6:.2f} TWh, peak {cooling.sum(axis=1).max():.0f} MW')

# ------------------------------------------------------------------ base by sector
shp = DM.sector_shapes(snap, cfg['year'], cfg['tz'])
a_s = {'res': M['res'] * shp.h0.values, 'com': M['com'] * shp.g0.values,
       'ind': M['ind'] * shp.i0.values}
a_tot = a_s['res'] + a_s['com'] + a_s['ind']
base_nat = U - eheat.sum(axis=1) - cooling.sum(axis=1)
k = base_nat / a_tot
base = {s: (k * a_s[s])[:, None] * W[s][None, :] for s in ('res', 'com', 'ind')}
print('hourly base scaling k: mean %.3f, min %.3f, max %.3f' % (k.mean(), k.min(), k.max()))

# ------------------------------------------------------------------ measured GSP demand
# Where a DNO publishes measured substation flows (step 04a), the bus's demand from that
# GSP follows the measured hourly shape (gross of embedded solar and wind), scaled to the
# same annual energy as the FES-based value above. Heating and cooling stay modelled from
# local weather; base = measured total - heating - cooling, split into sectors by the
# hourly sector proportions above. The national total is restored by scaling the base of
# the parts of GB that are not measured, so sum(total) = U(t) still holds.
meas_src = np.full(nb, '', dtype=object)
meas_frac = np.zeros(nb)
mfile = os.path.join(P['interim'], 'measured', f"gsp_measured_gross_{cfg['year']}.parquet")
mcfg = cfg.get('demand', {}).get('measured', {})
if mcfg.get('use', True) and os.path.exists(mfile):
    G = pd.read_parquet(mfile)
    S = pd.read_csv(os.path.join(P['interim'], 'measured', 'gsp_measured_summary.csv'))
    good = S[(S.fit_r2 >= mcfg.get('min_fit_r2', 0.7)) & (S.net_TWh > 0)
             & (S.min_gross_MW >= -0.02 * S.peak_gross_MW)
             & (S.max_level_shift <= mcfg.get('max_level_shift', 0.25))]
    sumtypes = a[a.type.isin(['R', 'E', 'C', 'I', 'T', 'Z'])]
    bf = sumtypes.groupby(['bus', 'gsp_id']).summer.sum()
    frac = (bf / bf.groupby(level='bus').transform('sum')).fillna(0.0)
    bidx = {b: i for i, b in enumerate(loadbus)}
    base_syn = base['res'] + base['com'] + base['ind']
    total_syn = base_syn + eheat + cooling
    E_bus = total_syn.sum(axis=0)
    meas_part = np.zeros_like(total_syn)
    syn_frac = np.ones(nb)
    used = []
    for _, r in good.iterrows():
        gs = r.model_gsps.split(';')
        f_b = np.zeros(nb)
        for (b, g), v in frac.items():
            if g in gs and b in bidx:
                f_b[bidx[b]] += v
        E_model = float((f_b * E_bus).sum())
        cover = r.gross_TWh * 1e6 / max(E_model, 1e-9)
        if cover < mcfg.get('min_coverage', 0.25):
            continue
        shape = G[r.gsp_region].values / G[r.gsp_region].values.sum()
        meas_part += shape[:, None] * (f_b * E_bus)[None, :]
        syn_frac -= f_b
        for i in np.nonzero(f_b)[0]:
            meas_src[i] = (meas_src[i] + ';' if meas_src[i] else '') + f'UKPN:{r.gsp_region}'
        used.append(dict(gsp_region=r.gsp_region, coverage=cover, buses=int((f_b > 0).sum())))
    syn_frac = np.clip(syn_frac, 0.0, 1.0)
    meas_frac = 1.0 - syn_frac
    tot_new = meas_part + syn_frac[None, :] * total_syn
    base_new = tot_new - eheat - cooling
    floor = 0.2 * np.maximum(base_syn, 0)
    n_floor = int((base_new < floor).sum())
    base_new = np.maximum(base_new, floor)
    # restore the national total through the base of the unmeasured share of each bus
    resid = U - (base_new + eheat + cooling).sum(axis=1)
    adj_w = syn_frac[None, :] * base_syn
    k2 = 1.0 + resid / adj_w.sum(axis=1)
    base_new = base_new + adj_w * (k2 - 1.0)[:, None]
    ann = {s: np.maximum(base[s], 0).sum(axis=0) for s in base}
    ann_t = sum(ann.values())
    ok = base_syn > 1e-3
    share = {s: np.where(ok, np.maximum(base[s], 0) / np.where(ok, base_syn, 1.0),
                         (ann[s] / np.where(ann_t > 0, ann_t, 1.0))[None, :]) for s in base}
    base = {s: base_new * share[s] for s in base}
    pd.DataFrame(used).to_csv(f'{out}/measured_regions_used.csv', index=False)
    print(f'measured GSP regions used: {len(used)}, buses with a measured share: '
          f'{int((meas_frac > 0).sum())}, demand-weighted measured share of GB: '
          f'{(meas_frac * E_bus).sum() / E_bus.sum():.1%}; hours floored: {n_floor}; '
          f'unmeasured base scaling k2: mean {k2.mean():.3f}, min {k2.min():.3f}, '
          f'max {k2.max():.3f}')

# ------------------------------------------------------------------ write
f32 = lambda x: x.astype('float32')                            # noqa: E731
total = base['res'] + base['com'] + base['ind'] + eheat + cooling
data = dict(
    base_residential=(f32(base['res']), 'MW', 'household appliances, lighting, cooking, '
                      'EV home charging (FES types R, E), excluding electric heating'),
    base_commercial=(f32(base['com']), 'MW', 'services excluding space heating/cooling (C)'),
    base_industrial=(f32(base['ind']), 'MW', 'industry, rail traction, other (I, T, Z)'),
    heating_elec_2024=(f32(eheat), 'MW', 'electricity for heating in 2024: storage heaters, '
                       'resistive heating, 2024 heat-pump fleet'),
    heating_storage_heaters=(f32(storage), 'MW', 'part of heating_elec_2024'),
    heating_resistive=(f32(resist), 'MW', 'part of heating_elec_2024'),
    heating_hp_2024=(f32(hp2024), 'MW', 'part of heating_elec_2024'),
    cooling=(f32(cooling), 'MW', 'air conditioning, fitted to 2024 national data'),
    total=(f32(total), 'MW', 'sum of base_*, heating_elec_2024 and cooling (gross, at GSP)'),
    heat_res_space=(f32(heat['heat_res_space']), 'MW_th', 'residential space heat demand'),
    heat_res_water=(f32(heat['heat_res_water']), 'MW_th', 'residential hot water demand'),
    heat_com_space=(f32(heat['heat_com_space']), 'MW_th', 'commercial space heat demand'),
    heat_com_water=(f32(heat['heat_com_water']), 'MW_th', 'commercial hot water demand'),
    heat_ind_space=(f32(heat['heat_ind_space']), 'MW_th', 'industrial buildings space heat'),
    hp_full_elec=(f32(hp_full), 'MW', 'electricity if all building heat were supplied by '
                  'heat pumps (ASHP/GSHP mix and emitter mix of config)'),
    cop_ashp_space=(f32(cop_space_ashp), '-', 'ASHP COP, space heating emitter mix'),
    cop_gshp_space=(f32(cop_space_gshp), '-', 'GSHP COP, space heating emitter mix'),
    cop_ashp_water=(f32(cA_w), '-', 'ASHP COP, hot water at 50 C'),
    cop_gshp_water=(f32(cG_w), '-', 'GSHP COP, hot water at 50 C'),
    cool_res_need=(f32(cool_need['res']), 'MW_th', 'residential cooling need if all homes '
                   'were actively cooled (set-point 24 C, see config cooling)'),
    cool_com_need=(f32(cool_need['com']), 'MW_th', 'commercial and industrial buildings '
                   'cooling need if all were actively cooled'),
    cool_full_elec_split=(f32(Qc / eers['split_ac']), 'MW', 'electricity if all cooling '
                          'need were met by split air conditioners / air-to-air heat pumps'),
    eer_split_ac=(f32(eers['split_ac']), '-', 'EER, split AC or reversible air-to-air heat '
                  'pump (seasonal 5.22, BEIS 2021)'),
    eer_portable=(f32(eers['portable']), '-', 'EER, portable AC (seasonal 2.40, BEIS 2021)'),
    eer_ashp_w7=(f32(eers['ashp_w7']), '-', 'EER, reversible air-to-water heat pump, 7 C '
                 'chilled water (fan coils)'),
    eer_ashp_w18=(f32(eers['ashp_w18']), '-', 'EER, reversible air-to-water heat pump, 18 C '
                  'chilled water (underfloor / chilled ceiling)'),
)
ds = xr.Dataset({k: (('snapshot', 'bus'), v, dict(units=u, description=d))
                 for k, (v, u, d) in data.items()}, coords=dict(snapshot=snap, bus=loadbus))
ds['measured_share'] = (('bus',), meas_frac.astype('float32'),
                        dict(units='-', description='share of the bus demand whose hourly '
                             'shape comes from measured DNO substation flows'))
ds['measured_source'] = (('bus',), meas_src.astype(str),
                         dict(description='DNO and GSP region of the measured shape'))
ds.attrs.update(target='sum over buses of total = 0.98 x NESO National Demand + modelled DG')
ds.to_netcdf(f'{out}/demand.nc', encoding={k: dict(zlib=True, complevel=4) for k in data})
summ = pd.DataFrame({k: [float(v[0].sum()) / 1e6, float(v[0].sum(axis=1).max()) / 1e3]
                     for k, v in data.items() if v[1] != '-'}, index=['TWh', 'peak_GW']).T
summ.to_csv(f'{out}/summary.csv')
pd.DataFrame({'national': fit0, 'residual_after_heating': fit}).assign(f_space=f_space)\
    .to_csv(f'{out}/temperature_response.csv')
print(summ.round(2))
