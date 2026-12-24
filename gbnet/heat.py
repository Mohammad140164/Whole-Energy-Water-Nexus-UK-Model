"""Building heat demand and heat-pump COP time series (When2Heat method).

Method: Ruhnau, Hirth & Praktiknjo (2019), "Time series of heat demand and heat pump
efficiency for energy system modeling", Scientific Data 6:189, which implements the
BDEW/BGW standard load profile method (BDEW 2015, Leitfaden Abwicklung von
Standardlastprofilen Gas) on reanalysis weather. Parameter files (daily sigmoid and
hourly factors) are the When2Heat inputs, Zenodo record 10965295 (MIT licence),
stored in data/when2heat/.

Daily demand factor for building type b (SFH, MFH, COM), reference temperature T:

    h_b(T) = A / (1 + (B / (T - 40))^C) + D + max(m_s T + b_s,  m_w T + b_w)
    water_b(T) = D + m_w T + b_w           (domestic hot water, weakly T-dependent)
    space_b(T) = h_b(T) - water_b(T)

T is the geometric-series reference temperature of the daily mean 2 m air temperature,
T_ref(d) = [T(d) + 0.5 T(d-1) + 0.25 T(d-2) + 0.125 T(d-3)] / 1.875, which carries the
thermal inertia of buildings. Daily energy is spread over hours with the BDEW hourly
factors of the day's temperature class (local time; commercial factors also vary by
weekday). Hot water uses the 25 C class, the profile of a day without space heating.

COP (When2Heat eq. 1-3, with a 0.85 correction for real installations):

    ASHP: 6.08 - 0.09 dT + 0.0005 dT^2      dT = T_sink - T_air
    GSHP: 10.29 - 0.21 dT + 0.0012 dT^2     dT = T_sink - T_soil
    sink: radiators 40 - 1.0 T_air, floor heating 30 - 0.5 T_air, hot water 50 C
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data' / 'when2heat'
TEMP_CLASSES = np.array([-15, -10, -5, 0, 5, 10, 15, 20, 25, 30])


def _read(name, **kw):
    return pd.read_csv(DATA / name, sep=';', decimal=',', **kw)


def daily_parameters():
    p = _read('daily_demand.csv', header=[0, 1], index_col=0)
    p.columns = [f'{b}_{w}' for b, w in p.columns]
    return p.apply(pd.to_numeric)


def hourly_factors(building):
    if building == 'COM':
        f = _read('hourly_factors_COM.csv')
        f.columns = ['weekday', 'time'] + [int(c) for c in f.columns[2:]]
        f['hour'] = f['time'].str[:2].astype(int)
        return f.set_index(['weekday', 'hour']).drop(columns='time').astype(float)
    f = _read(f'hourly_factors_{building}.csv', index_col=0)
    f.index = [int(i[:2]) for i in f.index]
    f.columns = [int(c) for c in f.columns]
    return f.astype(float)


def reference_temperature(daily_mean):
    """Geometric-series reference temperature (days along axis 0)."""
    t = np.asarray(daily_mean, dtype=float)
    lag = lambda k: np.concatenate([np.repeat(t[:1], k, axis=0), t[:-k]], axis=0)
    return (t + 0.5 * lag(1) + 0.25 * lag(2) + 0.125 * lag(3)) / 1.875


def daily_factors(T_ref, building, windy):
    """Space and water daily factors for one building type. windy: bool array."""
    p = daily_parameters()
    out = {}
    for w in ('normal', 'windy'):
        q = p[f'{building}_{w}']
        sig = q['A'] / (1.0 + (q['B'] / (T_ref - 40.0)) ** q['C']) + q['D']
        lin_s = q['m_s'] * T_ref + q['b_s']
        lin_w = q['m_w'] * T_ref + q['b_w']
        total = sig + np.maximum(lin_s, lin_w)
        water = q['D'] + lin_w
        out[w] = (np.maximum(total - water, 0.0), np.maximum(water, 0.0))
    space = np.where(windy, out['windy'][0], out['normal'][0])
    water = np.where(windy, out['windy'][1], out['normal'][1])
    return space, water


def _temp_class(T):
    idx = np.clip(np.floor((np.asarray(T) + 15) / 5).astype(int), 0, len(TEMP_CLASSES) - 1)
    return TEMP_CLASSES[idx]


def hourly_profiles(times_utc, T_air, building, windy, tz='Europe/London'):
    """Normalised hourly space and water heat profiles (each column sums to 1 over the year).

    times_utc: hourly DatetimeIndex (UTC) covering whole local days is not required;
    T_air: array (n_time, n_loc) of 2 m temperature (C); windy: bool array (n_loc,).
    Returns (space, water) arrays (n_time, n_loc).
    """
    idx = pd.DatetimeIndex(times_utc).tz_localize('UTC') if pd.DatetimeIndex(times_utc).tz is None \
        else pd.DatetimeIndex(times_utc)
    local = idx.tz_convert(tz)
    day = local.normalize()
    df = pd.DataFrame(T_air, index=local)
    daily = df.groupby(day).mean()
    T_ref = reference_temperature(daily.values)
    space_d, water_d = daily_factors(T_ref, building, np.asarray(windy)[None, :])
    cls = _temp_class(daily.values)                               # day class by daily mean
    f = hourly_factors(building)
    dpos = daily.index.get_indexer(day)
    hours = local.hour.values
    n_t, n_l = T_air.shape
    fs = np.empty((n_t, n_l)); fw = np.empty((n_t, n_l))
    if building == 'COM':
        wd = local.weekday.values
        for c in TEMP_CLASSES:
            col = f[c]
            v = col.reindex(pd.MultiIndex.from_arrays([wd, hours])).values
            m = cls[dpos] == c
            fs[m] = np.broadcast_to(v[:, None], (n_t, n_l))[m]
        fw[:] = f[25].reindex(pd.MultiIndex.from_arrays([wd, hours])).values[:, None]
    else:
        for c in TEMP_CLASSES:
            v = f[c].reindex(hours).values
            m = cls[dpos] == c
            fs[m] = np.broadcast_to(v[:, None], (n_t, n_l))[m]
        fw[:] = f[25].reindex(hours).values[:, None]
    space = space_d[dpos] * fs
    water = water_d[dpos] * fw
    space /= np.maximum(space.sum(axis=0, keepdims=True), 1e-12)
    water /= np.maximum(water.sum(axis=0, keepdims=True), 1e-12)
    return space, water


def soil_temperature(T_air, hours_per_step=1.0, tau_days=30.0, damping=0.6):
    """Soil temperature near 1 m depth: annual mean plus a damped, lagged air anomaly."""
    a = np.asarray(T_air, dtype=float)
    mean = a.mean(axis=0, keepdims=True)
    alpha = hours_per_step / (tau_days * 24.0)
    s = np.empty_like(a); s[0] = a[0]
    for k in range(1, len(a)):
        s[k] = s[k - 1] + alpha * (a[k] - s[k - 1])
    return mean + damping * (s - mean)


def cop(T_air, T_soil, sink='radiator', correction=0.85):
    """Heat pump COP for air- and ground-source pumps for a given heat sink."""
    if sink == 'radiator':
        T_sink = 40.0 - 1.0 * T_air
    elif sink == 'floor':
        T_sink = 30.0 - 0.5 * T_air
    elif sink == 'water':
        T_sink = np.full_like(T_air, 50.0)
    else:
        raise ValueError(sink)
    dA = T_sink - T_air
    dG = T_sink - T_soil
    ashp = correction * (6.08 - 0.09 * dA + 0.0005 * dA ** 2)
    gshp = correction * (10.29 - 0.21 * dG + 0.0012 * dG ** 2)
    return ashp, gshp
