"""Hourly capacity factors of distributed solar PV and wind at buses from ERA5 weather.

Solar PV: GHI split into beam and diffuse (Erbs), transposed to a south-facing 35 deg
plane (isotropic sky, albedo 0.2), cell temperature with the Faiman model, PVWatts
power with -0.37 %/K, inverter loading ratio 1.15 (output clipped at 1/1.15 of DC rating
before conversion to AC per unit) and 14 % system losses. Results are per unit of AC
capacity. A monthly national factor then calibrates the fleet to NESO's embedded solar
estimate (PV_Live based), so the regional and hourly variation comes from ERA5 and the
level from metered-scale estimates.

Wind: wind speed at hub height (power law from 10 m and 100 m ERA5 wind), a smoothed
generic power curve (cut-in 3 m/s, rated 12 m/s, cut-out 25 m/s), calibrated monthly
to NESO's embedded wind estimate.
"""
import numpy as np

from .ieee738 import erbs_split, solar_position


def pv_capacity_factor(times_utc_mid, lat, lon, ghi, T_air, wind10, tilt=35.0, azimuth=180.0,
                       albedo=0.2, gamma=-0.0037, ilr=1.15, losses=0.14):
    alt, az, doy = solar_position(times_utc_mid, lat, lon)
    dni, dhi = erbs_split(ghi, alt, doy)
    b, a = np.radians(tilt), np.radians(azimuth)
    cos_inc = (np.sin(alt) * np.cos(b) + np.cos(alt) * np.sin(b) * np.cos(az - a))
    poa = (dni * np.clip(cos_inc, 0, None) + dhi * (1 + np.cos(b)) / 2
           + ghi * albedo * (1 - np.cos(b)) / 2)
    poa = np.where(alt > 0, poa, 0.0)
    T_cell = T_air + poa / (25.0 + 6.84 * wind10)                       # Faiman (u0, u1)
    p_dc = poa / 1000.0 * (1 + gamma * (T_cell - 25.0)) * (1 - losses)  # per kW DC
    p_ac = np.minimum(p_dc * ilr, 1.0) * 0.96                            # per kW AC
    return np.clip(p_ac, 0, 1).astype('float32')


def wind_capacity_factor(V_hub, v_in=3.0, v_rated=12.0, v_out=25.0, sigma=1.0):
    """Generic power curve smoothed with a Gaussian of `sigma` m/s, which stands for the
    spread of wind speeds over a fleet of sites inside one ERA5 cell."""
    v = np.linspace(0, 35, 701)
    pc = np.where(v < v_in, 0.0, np.where(v < v_rated, ((v - v_in) / (v_rated - v_in)) ** 3,
                                          np.where(v < v_out, 1.0, 0.0)))
    off = np.arange(-80, 81) * 0.05                                      # m/s, grid step
    k = np.exp(-0.5 * (off / sigma) ** 2)
    pcs = np.convolve(pc, k / k.sum(), mode='same')
    return np.interp(V_hub, v, pcs).astype('float32')


def monthly_calibration(cf, cap, target, snapshots):
    """Scale factors per month so that sum over buses of cap*cf matches target (MW)."""
    import pandas as pd
    model = pd.Series((cf * cap[None, :]).sum(axis=1), index=snapshots)
    tgt = pd.Series(np.asarray(target, float), index=snapshots)
    f = (tgt.groupby(snapshots.month).sum() / model.groupby(snapshots.month).sum()).clip(0.3, 3)
    return f.reindex(snapshots.month).values
