"""Hourly electricity demand per bus, by component.

Components (MW, per bus and hour):
  base_residential   household appliances, lighting, cooking, EV home charging
  base_commercial    services sector excluding space heating and cooling
  base_industrial    industry, rail traction and other loads (FES types I, T, Z)
  heating_elec_2024  electricity used for heating in 2024: resistive and storage heaters
                     and the 2024 heat-pump fleet
  cooling            air conditioning (temperature-driven, fitted to 2024 national data)
and, not part of 2024 demand,
  heat_* (MW thermal) total building heat demand by sector and use, and
  hp_full_elec       electricity if all of that heat were supplied by heat pumps.

See docs/methodology.md for the derivation; this module holds the building blocks.
"""
import datetime as dt

import numpy as np
import pandas as pd

# Bank holidays in England and Wales, 2024 (gov.uk/bank-holidays)
HOLIDAYS_2024 = {dt.date(2024, 1, 1): 'New Year', dt.date(2024, 3, 29): 'Good Friday',
                 dt.date(2024, 4, 1): 'Easter Monday', dt.date(2024, 5, 6): 'Early May',
                 dt.date(2024, 5, 27): 'Spring', dt.date(2024, 8, 26): 'Summer',
                 dt.date(2024, 12, 25): 'Christmas', dt.date(2024, 12, 26): 'Boxing Day'}


def sector_shapes(snapshots_utc, year, tz='Europe/London'):
    """Hourly shapes (mean 1 over May-Aug) for residential (BDEW H0 dynamised), commercial
    (BDEW G0) and industrial (two-level weekday/weekend, demandlib) base demand.
    BDEW profiles are in local time; they are averaged to local hours and mapped to UTC."""
    from demandlib import bdew, particular_profiles as pp
    e = bdew.ElecSlp(year, holidays=HOLIDAYS_2024)
    prof = e.get_scaled_power_profiles({'h0_dyn': 1.0, 'g0': 1.0})
    prof = prof.rename(columns={'h0_dyn': 'h0'})[['h0', 'g0']]
    idx15 = pd.date_range(f'{year}-01-01', periods=len(prof), freq='15min')
    prof.index = idx15
    ilp = pp.IndustrialLoadProfile(idx15, holidays=HOLIDAYS_2024)
    prof['i0'] = ilp.simple_profile(1.0, am=dt.time(7, 0), pm=dt.time(20, 0),
                                    profile_factors={'week': {'day': 1.0, 'night': 0.8},
                                                     'weekend': {'day': 0.8, 'night': 0.7},
                                                     'holiday': {'day': 0.7, 'night': 0.7}})
    hourly = prof.resample('h').mean()                                   # local wall clock
    loc = pd.DatetimeIndex(snapshots_utc).tz_localize('UTC').tz_convert(tz).tz_localize(None)
    loc = loc.floor('h')
    out = hourly.reindex(loc, method='nearest').set_index(pd.DatetimeIndex(snapshots_utc))
    summer = out.index.month.isin([5, 6, 7, 8])
    return out / out[summer].mean()


def storage_heater_shape(snapshots_utc, tz='Europe/London', night=(0, 7), boost=(13, 16),
                         boost_share=0.2):
    """Within-day charging shape of storage heaters (Economy 7 style), sums to 1 per
    local day: (1 - boost_share) spread over the night window, the rest over an afternoon
    boost window."""
    loc = pd.DatetimeIndex(snapshots_utc).tz_localize('UTC').tz_convert(tz)
    h = loc.hour.values
    s = np.where((h >= night[0]) & (h < night[1]), (1 - boost_share) / (night[1] - night[0]),
                 np.where((h >= boost[0]) & (h < boost[1]), boost_share / (boost[1] - boost[0]), 0))
    day = loc.normalize()
    s = pd.Series(s, index=loc).groupby(day).transform(lambda x: x / x.sum()).values
    return s, day


def fit_temperature_response(U, T_pop, snapshots, Th=15.5, Tc=17.3):
    """Daily regression of national demand on population-weighted temperature:

        U_d = sum_k a_k [weekday type k] + harmonics(day of year, 3) + h HDD_d + c CDD_d

    with HDD = max(Th - T_d, 0) and CDD = max(T_d - Tc, 0) (thresholds from the GB
    parameters of Liang, Chen and Keshav 2026 / Heat-Analysis). Returns dict with h, c
    (MW per K-day) and the fit statistics."""
    d = pd.DataFrame({'U': U, 'T': T_pop}, index=snapshots).resample('D').mean()
    doy = d.index.dayofyear.values / 366.0
    X = [np.ones(len(d))]
    wd = d.index.weekday.values
    hol = np.isin(d.index.date, list(HOLIDAYS_2024))
    for k in (5, 6):
        X.append(((wd == k) & ~hol).astype(float))
    X.append(hol.astype(float))
    for n in (1, 2, 3):
        X += [np.sin(2 * np.pi * n * doy), np.cos(2 * np.pi * n * doy)]
    hdd, cdd = np.maximum(Th - d['T'].values, 0), np.maximum(d['T'].values - Tc, 0)
    X += [hdd, cdd]
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, d.U.values, rcond=None)
    res = d.U.values - X @ beta
    cov = np.linalg.inv(X.T @ X) * res.var(ddof=X.shape[1])
    se = np.sqrt(np.diag(cov))
    r2 = 1 - res.var() / d.U.values.var()
    return dict(h=beta[-2], c=beta[-1], h_se=se[-2], c_se=se[-1], r2=r2,
                cdd_days=int((cdd > 0).sum()), cdd_sum=float(cdd.sum()))


def cooling_need(T, GHI, snapshots_utc, UA, T_bal, k_sol, hours, weekdays_only,
                 tz='Europe/London', tau_h=24.0):
    """Hourly cooling thermal need (MW_th) if the buildings were actively cooled.

    Degree-hour model on the building heat-loss coefficient UA (MW/K, per bus):
        Q(t) = UA * max(T_eff(t) + k_sol * GHI(t) - T_bal, 0) * occupied(t)
    T_eff is a 50/50 blend of air temperature and its exponential moving average
    (time constant tau_h), for the thermal mass of the building; T_bal is the cooling
    balance point (set-point minus internal gains); k_sol (K per W/m2) turns solar
    irradiance into an equivalent temperature rise; occupied(t) is 1 in the local hours
    given (and on weekdays only, if requested)."""
    a = 1.0 / tau_h
    ema = np.empty_like(T)
    ema[0] = T[0]
    for i in range(1, len(T)):
        ema[i] = (1 - a) * ema[i - 1] + a * T[i]
    Teff = 0.5 * T + 0.5 * ema + k_sol * GHI
    loc = pd.DatetimeIndex(snapshots_utc).tz_localize('UTC').tz_convert(tz)
    occ = np.isin(loc.hour, list(hours))
    if weekdays_only:
        occ &= loc.dayofweek < 5
    return UA[None, :] * np.maximum(Teff - T_bal, 0.0) * occ[:, None]


def eer(T_out, T_evap, eta, dT_cond=10.0, cap=10.0):
    """Cooling efficiency (EER = cooling output / electricity) as a fraction eta of the
    Carnot value between the evaporator (T_evap, C) and an air-cooled condenser at
    T_out + dT_cond:  EER = eta (T_evap + 273.15) / (T_out + dT_cond - T_evap)."""
    lift = np.maximum(T_out + dT_cond - T_evap, 1.0)
    return np.minimum(eta * (T_evap + 273.15) / lift, cap)
