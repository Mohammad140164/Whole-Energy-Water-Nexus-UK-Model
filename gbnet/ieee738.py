"""Steady-state thermal model of bare overhead conductors (IEEE Std 738-2012).

Only overhead lines (OHL) are modelled. Underground and submarine cables are buried
or immersed, so air temperature, wind and sunshine barely act on them over hours;
their ratings stay at the published seasonal values.

Heat balance per metre of conductor, in steady state:

    q_c(T_s) + q_r(T_s) = q_s + I^2 R(T_s)

    q_c  convective cooling   IEEE 738-2012 eq. 3a, 3b (forced) and 5c (natural),
                              the largest of the three is used
    q_r  radiative cooling    IEEE 738-2012 eq. 7b
    q_s  solar heating        CIGRE TB 601 (2014) eq. 5-7, driven by measured global
                              horizontal irradiance (ERA5) split into beam and diffuse
                              with the Erbs et al. (1982) correlation, in place of the
                              IEEE clear-sky polynomial, so cloudy hours are not
                              heated as if clear
    R    AC resistance        linear in temperature, IEEE 738-2012 eq. 10

All functions are vectorised with numpy and broadcast over lines, segments and hours.
Units are SI: metres, m/s, degrees Celsius, W/m, A, ohm/m, W/m^2.
"""

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Conductor library: GB transmission OHL conductors (names as used by NGET, SPT, SHET)
# D: overall diameter (m); R20: DC resistance at 20 C (ohm/m); alpha: temperature
# coefficient of resistance (1/K); kac: AC/DC ratio (skin effect, steel-core heating).
# Sources: BS EN 50182 tables for ACSR and AAAC; manufacturer datasheets.
# --------------------------------------------------------------------------------------
CONDUCTORS = {
    #                 D (m)      R20 (ohm/m)  alpha     kac    type
    'Dog':      dict(D=14.15e-3, R20=0.2733e-3, alpha=0.00403, kac=1.01, kind='ACSR 100 mm2'),
    'Wolf':     dict(D=18.13e-3, R20=0.1871e-3, alpha=0.00403, kac=1.01, kind='ACSR 150 mm2'),
    'Lynx':     dict(D=19.53e-3, R20=0.1441e-3, alpha=0.00403, kac=1.01, kind='ACSR 175 mm2'),
    'Zebra':    dict(D=28.62e-3, R20=0.0674e-3, alpha=0.00403, kac=1.02, kind='ACSR 400 mm2'),
    'Poplar':   dict(D=18.75e-3, R20=0.1400e-3, alpha=0.00360, kac=1.01, kind='AAAC 200 mm2'),
    'Upas':     dict(D=24.71e-3, R20=0.0976e-3, alpha=0.00360, kac=1.01, kind='AAAC 300 mm2'),
    'Rubus':    dict(D=31.50e-3, R20=0.0583e-3, alpha=0.00360, kac=1.02, kind='AAAC 500 mm2'),
    'Araucaria':dict(D=37.26e-3, R20=0.0430e-3, alpha=0.00360, kac=1.03, kind='AAAC 700 mm2'),
    # High-temperature low-sag conductor used to uprate GB routes (gap-type thermal-resistant
    # aluminium alloy, Zebra-sized). Represented approximately: Zebra geometry, TAL
    # conductivity (~60 % IACS, R20 about 4 % above Zebra), operated at 150-170 C.
    'GZTACSR':  dict(D=28.62e-3, R20=0.0700e-3, alpha=0.00400, kac=1.02,
                     kind='GZTACSR (Zebra size), approximate'),
}


def r_ac(conductor, T):
    """AC resistance per metre of one sub-conductor at temperature T (C)."""
    c = CONDUCTORS[conductor] if isinstance(conductor, str) else conductor
    return c['kac'] * c['R20'] * (1.0 + c['alpha'] * (np.asarray(T) - 20.0))


# --------------------------------------------------------------------------------------
# Air properties at film temperature (IEEE 738-2012 eq. 13a, 14a, 15a)
# --------------------------------------------------------------------------------------
def air_viscosity(T_film):
    return 1.458e-6 * (T_film + 273.0) ** 1.5 / (T_film + 383.4)


def air_density(T_film, elevation):
    He = np.asarray(elevation)
    return (1.293 - 1.525e-4 * He + 6.379e-9 * He ** 2) / (1.0 + 0.00367 * T_film)


def air_conductivity(T_film):
    return 2.424e-2 + 7.477e-5 * T_film - 4.407e-9 * T_film ** 2


def wind_direction_factor(phi):
    """K_angle, IEEE 738-2012 eq. 4a; phi = angle between wind and conductor axis (rad)."""
    return 1.194 - np.cos(phi) + 0.194 * np.cos(2 * phi) + 0.368 * np.sin(2 * phi)


# --------------------------------------------------------------------------------------
# Heat terms
# --------------------------------------------------------------------------------------
def convective_cooling(Ts, Ta, wind, phi, D, elevation):
    """q_c (W/m): max of forced (eq. 3a, 3b) and natural (eq. 5c) convection."""
    Tf = 0.5 * (Ts + Ta)
    mu, rho, kf = air_viscosity(Tf), air_density(Tf, elevation), air_conductivity(Tf)
    dT = np.maximum(Ts - Ta, 0.0)
    Re = D * rho * np.maximum(wind, 0.0) / mu
    K = wind_direction_factor(phi)
    qc1 = K * (1.01 + 1.35 * Re ** 0.52) * kf * dT
    qc2 = K * 0.754 * Re ** 0.6 * kf * dT
    qcn = 3.645 * rho ** 0.5 * D ** 0.75 * dT ** 1.25
    return np.maximum(np.maximum(qc1, qc2), qcn)


def radiative_cooling(Ts, Ta, D, emissivity):
    """q_r (W/m), IEEE 738-2012 eq. 7b."""
    return 17.8 * D * emissivity * (((Ts + 273.0) / 100.0) ** 4 - ((Ta + 273.0) / 100.0) ** 4)


def solar_position(times_utc, lat, lon):
    """Solar altitude and azimuth (rad), NOAA/Spencer approximation (error < 0.5 deg).

    times_utc: numpy datetime64 array (n_time,); lat, lon in degrees, broadcastable.
    Returns arrays shaped (n_time, *lat.shape).
    """
    t = np.asarray(times_utc, dtype='datetime64[m]')
    doy = (t.astype('datetime64[D]') - t.astype('datetime64[Y]')).astype(int) + 1
    hour = (t - t.astype('datetime64[D]')).astype(float) / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    shape = (-1,) + (1,) * np.ndim(lat)
    eqtime, decl, hour = eqtime.reshape(shape), decl.reshape(shape), hour.reshape(shape)
    latr = np.radians(lat)
    tst = hour * 60.0 + eqtime + 4.0 * np.asarray(lon)          # true solar time, minutes
    ha = np.radians(tst / 4.0 - 180.0)                           # hour angle
    cos_zen = np.sin(latr) * np.sin(decl) + np.cos(latr) * np.cos(decl) * np.cos(ha)
    zen = np.arccos(np.clip(cos_zen, -1, 1))
    alt = np.pi / 2 - zen
    az = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(latr) - np.tan(decl) * np.cos(latr)) + np.pi
    return alt, az, doy.reshape(shape)


def erbs_split(ghi, alt, doy):
    """Split GHI into beam-normal (DNI) and diffuse horizontal (DHI), Erbs et al. (1982)."""
    I0 = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * doy / 365.0))
    sin_alt = np.sin(alt)
    up = sin_alt > 0.0436                                         # sun above 2.5 deg
    kt = np.where(up, ghi / np.maximum(I0 * sin_alt, 1e-6), 0.0)
    kt = np.clip(kt, 0, 1)
    kd = np.where(kt <= 0.22, 1 - 0.09 * kt,
                  np.where(kt <= 0.80,
                           0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4,
                           0.165))
    dhi = np.where(up, kd * ghi, ghi)
    dni = np.where(up, (ghi - dhi) / np.maximum(sin_alt, 0.0436), 0.0)
    return np.maximum(dni, 0.0), np.maximum(dhi, 0.0)


def solar_heating(ghi, alt, az, doy, line_azimuth, D, absorptivity, albedo=0.2):
    """q_s (W/m), CIGRE TB 601 eq. (5)-(7) with measured irradiance.

    q_s = alpha_s * D * [ I_B (sin(eta) + pi/2 * F * sin(H_s)) + I_d (1 + pi/2 * F) ]
    eta is the angle between the sun's rays and the conductor axis.
    """
    dni, dhi = erbs_split(ghi, alt, doy)
    cos_eta = np.cos(np.maximum(alt, 0.0)) * np.cos(az - line_azimuth)
    sin_eta = np.sqrt(np.clip(1.0 - cos_eta ** 2, 0, 1))
    sin_hs = np.maximum(np.sin(alt), 0.0)
    q = absorptivity * D * (dni * (sin_eta + 0.5 * np.pi * albedo * sin_hs)
                            + dhi * (1 + 0.5 * np.pi * albedo))
    return np.where(alt > 0, q, 0.0)


# --------------------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------------------
def conductor_temperature(I_sub, Ta, wind, phi, qs, conductor, elevation,
                          emissivity=0.8, T_hi=250.0, tol=0.01):
    """Steady-state conductor temperature (C) carrying I_sub amperes per sub-conductor.

    Solves q_c + q_r - q_s - I^2 R(T) = 0 by bisection; the residual is monotonic in T for
    any physical current below the melting-point ampacity, so bisection always converges.
    """
    c = CONDUCTORS[conductor] if isinstance(conductor, str) else conductor
    D = c['D']
    I2 = np.asarray(I_sub, dtype=float) ** 2
    lo = np.broadcast_to(np.asarray(Ta, dtype=float), np.broadcast(I2, Ta, wind, qs).shape).copy()
    hi = np.full_like(lo, T_hi)
    for _ in range(int(np.ceil(np.log2((T_hi + 40) / tol)))):
        mid = 0.5 * (lo + hi)
        f = (convective_cooling(mid, Ta, wind, phi, D, elevation)
             + radiative_cooling(mid, Ta, D, emissivity) - qs - I2 * r_ac(c, mid))
        pos = f > 0                                              # too hot: cooling wins
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return 0.5 * (lo + hi)


def ampacity(T_max, Ta, wind, phi, qs, conductor, elevation, emissivity=0.8):
    """Thermal rating (A per sub-conductor) at maximum conductor temperature T_max (C)."""
    c = CONDUCTORS[conductor] if isinstance(conductor, str) else conductor
    D = c['D']
    q = (convective_cooling(T_max, Ta, wind, phi, D, elevation)
         + radiative_cooling(T_max, Ta, D, emissivity) - qs)
    return np.sqrt(np.maximum(q, 0.0) / r_ac(c, T_max))


def mva_from_amps(I_sub, n_sub, v_kv):
    """Three-phase circuit rating (MVA) from current per sub-conductor and bundle size."""
    return np.sqrt(3.0) * v_kv * 1e3 * I_sub * n_sub / 1e6


def amps_from_mva(S_mva, n_sub, v_kv):
    return S_mva * 1e6 / (np.sqrt(3.0) * v_kv * 1e3) / n_sub


# --------------------------------------------------------------------------------------
# Seasonal rating assumptions used to infer conductor and design temperature from the
# published ETYS seasonal ratings (ENA Engineering Recommendation P27 conditions:
# 0.5 m/s wind perpendicular to the line, no solar gain, seasonal ambient temperature).
# --------------------------------------------------------------------------------------
P27_AMBIENT = {'winter': 2.0, 'spring': 9.0, 'summer': 20.0, 'autumn': 12.0}
P27_WIND = 0.5
DESIGN_TEMPERATURES = (50.0, 65.0, 75.0, 90.0)
HTLS_TEMPERATURES = (150.0, 170.0)
BUNDLES = (1, 2, 3, 4)


def p27_rating_mva(conductor, n_sub, T_max, v_kv, season, emissivity=0.8, elevation=100.0):
    I = ampacity(T_max, P27_AMBIENT[season], P27_WIND, np.pi / 2, 0.0, conductor,
                 elevation, emissivity)
    return mva_from_amps(I, n_sub, v_kv)


def candidate_set():
    """(conductor, bundle, design temperature) combinations considered: ACSR up to 75 C,
    AAAC up to 90 C, HTLS at 150-170 C (twin to quad bundles only on HTLS)."""
    out = []
    for c in CONDUCTORS:
        for n in BUNDLES:
            if c == 'GZTACSR':
                out += [(c, n, T) for T in HTLS_TEMPERATURES if n >= 2]
            elif c in ('Dog', 'Wolf', 'Lynx', 'Zebra'):
                out += [(c, n, T) for T in DESIGN_TEMPERATURES if T <= 75]
            else:
                out += [(c, n, T) for T in DESIGN_TEMPERATURES]
    return out


def infer_conductors(lines, v_col='v_nom', seasons=('winter', 'spring', 'summer', 'autumn')):
    """Vectorised conductor inference for many circuits (DataFrame with rating_<season>
    columns in MVA). Matches the current per phase (so voltage-independent) of all four
    seasonal ratings: error = mean |I_fit/I_etys - 1| over seasons. Circuits with a flat
    seasonal rating (summer >= 0.98 winter) are limited by terminal equipment or by a cable
    section, not by the conductor; for them only the winter rating is fitted, as a lower
    bound of the conductor rating (the smallest conductor at least as strong is chosen)."""
    cand = candidate_set()
    Icand = np.array([[ampacity(T, P27_AMBIENT[s], P27_WIND, np.pi / 2, 0.0, c, 100.0) * n
                       for s in seasons] for c, n, T in cand])                 # (k, 4) A/phase
    V = lines[v_col].values.astype(float)
    Ie = np.stack([lines[f'rating_{s}'].values / (np.sqrt(3) * V * 1e-3) for s in seasons], 1)
    flat = lines['rating_summer'].values >= 0.98 * lines['rating_winter'].values
    err = np.abs(Icand[None, :, :] / Ie[:, None, :] - 1).mean(axis=2)          # (n, k)
    # equipment-limited: smallest candidate whose winter rating >= ETYS winter
    ratio_w = Icand[None, :, 0] / Ie[:, None, 0]
    err_flat = np.where(ratio_w >= 1.0, ratio_w - 1.0, 10 + (1 - ratio_w))
    err = np.where(flat[:, None], err_flat, err)
    k = err.argmin(axis=1)
    out = pd.DataFrame({'conductor': [cand[i][0] for i in k],
                        'n_sub': [cand[i][1] for i in k],
                        'T_max': [cand[i][2] for i in k],
                        'fit_error': err[np.arange(len(k)), k],
                        'equipment_limited': flat}, index=lines.index)
    for j, s in enumerate(seasons):
        out[f'fit_{s}'] = Icand[k, j] * np.sqrt(3) * V * 1e-3
    return out


def infer_conductor(winter_mva, summer_mva, v_kv, candidates=None):
    """Choose (conductor, bundle, design temperature) whose P27 ratings best match ETYS.

    The match minimises the relative error of the winter rating and of the summer/winter
    ratio, so both the size of the conductor and its design temperature are identified.
    Returns dict with conductor, n_sub, T_max, fitted ratings and the residual error.
    """
    if candidates is None:
        candidates = candidate_set()
    best = None
    ratio = summer_mva / winter_mva if winter_mva > 0 else np.nan
    for c, n, T in candidates:
        w = p27_rating_mva(c, n, T, v_kv, 'winter')
        s = p27_rating_mva(c, n, T, v_kv, 'summer')
        err = abs(w / winter_mva - 1.0) + (abs(s / w - ratio) if np.isfinite(ratio) else 0.0)
        if best is None or err < best['error']:
            best = dict(conductor=c, n_sub=n, T_max=T, winter_fit=w, summer_fit=s, error=err)
    return best
