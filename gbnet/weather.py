"""Hourly weather at buses and along overhead-line routes from ERA5 (0.25 deg, hourly).

Time convention: snapshots are hour-beginning UTC (snapshot t describes t .. t+1).
* Instantaneous analysis fields (2 m temperature, 2 m dew point, 10 m and 100 m wind) are
  averaged over the two analysis times bounding the hour, t and t+1.
* Surface solar radiation downwards (ssrd) is an accumulation from the 06/18 UTC forecasts;
  the step ending at t+1 is the hourly energy of snapshot t, so GHI = ssrd / 3600 W/m2.

Downscaling to a point (bus or line segment):
* bilinear interpolation of the four surrounding ERA5 cells;
* temperature corrected from the ERA5 orography to the site height with a lapse rate
  (6.5 K/km), dew point with 1.8 K/km (roughly conserving specific humidity), relative
  humidity from the corrected pair with the Magnus formula (Alduchov and Eskridge 1996);
* 2 m wind from 10 m wind with the logarithmic profile of FAO-56 (eq. 47, u2 = 0.748 u10
  over grass); over sea (ERA5 land-sea mask < 0.5) a sea roughness z0 = 0.2 mm is used;
* wind at conductor height h from the 10 m and 100 m winds with a power law whose exponent
  is fitted each hour: alpha = ln(V100/V10)/ln(10), clipped to [0.05, 0.45].
"""
import glob
import os

import numpy as np
import pandas as pd

from .common import haversine_km, initial_bearing

ERA5_EPOCH = pd.Timestamp('1900-01-01')
G = 9.80665


class ERA5:
    """GB box of ERA5 2024 fields as written by the download step (numpy arrays)."""

    def __init__(self, folder, year):
        self.folder, self.year = folder, year
        self.lat = np.load(f'{folder}/lat.npy')          # descending
        self.lon = np.load(f'{folder}/lon.npy')          # ascending
        self.orog = np.load(f'{folder}/inv_z.npy') / G    # m
        self.lsm = np.load(f'{folder}/inv_lsm.npy')
        self.snapshots = pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00', freq='h')
        self._cache = {}

    # -- raw fields on the grid, aligned to snapshots ---------------------------------
    def _instant(self, var):
        if var in self._cache:
            return self._cache[var]
        arr = np.concatenate([np.load(f'{self.folder}/{var}_{self.year}{m:02d}.npy')
                              for m in range(1, 13)], axis=0)
        nxt = np.concatenate([arr[1:], arr[-1:]], axis=0)
        out = 0.5 * (arr + nxt)
        self._cache[var] = out
        return out

    def _ghi(self):
        if 'ghi' in self._cache:
            return self._cache['ghi']
        ghi = np.full((len(self.snapshots),) + self.orog.shape, np.nan, dtype='float32')
        pos = pd.Series(np.arange(len(self.snapshots)), index=self.snapshots)
        for f in sorted(glob.glob(f'{self.folder}/ssrd_*.npz')):
            z = np.load(f)
            init = ERA5_EPOCH + pd.to_timedelta(z['init'].astype('int64'), unit='h')
            for i, t0 in enumerate(init):
                start = t0 + pd.to_timedelta(np.arange(12), unit='h')    # step k ends t0+k+1
                ok = start.isin(pos.index)
                if ok.any():
                    ghi[pos[start[ok]].values] = z['ssrd'][i][ok] / 3600.0
        ghi = np.clip(ghi, 0, None)
        if np.isnan(ghi).any():
            raise ValueError('missing ssrd steps')
        self._cache['ghi'] = ghi
        return ghi

    def field(self, name):
        if name == 'ghi':
            return self._ghi()
        return self._instant(name)

    # -- interpolation -----------------------------------------------------------------
    def weights(self, lat, lon):
        """Bilinear weights: returns (i0, j0, w) with w of shape (n, 4) for cells
        (i0,j0), (i0+1,j0), (i0,j0+1), (i0+1,j0+1)."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        fi = (self.lat[0] - lat) / 0.25
        fj = (lon - self.lon[0]) / 0.25
        i0 = np.clip(np.floor(fi).astype(int), 0, len(self.lat) - 2)
        j0 = np.clip(np.floor(fj).astype(int), 0, len(self.lon) - 2)
        di, dj = np.clip(fi - i0, 0, 1), np.clip(fj - j0, 0, 1)
        w = np.stack([(1 - di) * (1 - dj), di * (1 - dj), (1 - di) * dj, di * dj], axis=1)
        return i0, j0, w

    @staticmethod
    def interp(arr, i0, j0, w):
        """arr: (..., nlat, nlon) -> (..., n)."""
        return (arr[..., i0, j0] * w[:, 0] + arr[..., i0 + 1, j0] * w[:, 1]
                + arr[..., i0, j0 + 1] * w[:, 2] + arr[..., i0 + 1, j0 + 1] * w[:, 3])


def magnus_rh(T_c, Td_c):
    a, b = 17.625, 243.04
    return np.clip(100 * np.exp(a * Td_c / (b + Td_c) - a * T_c / (b + T_c)), 1, 100)


def point_weather(era, lat, lon, elevation, lapse=6.5, dew_lapse=1.8, hub_height=None):
    """Hourly weather at points. Returns dict of (n_snapshots, n_points) float32 arrays:
    T2m (degC), RH (%), Td (degC), GHI (W/m2), wind2m (m/s), wind10m, wind_dir (deg, the
    direction the wind blows FROM) and, if hub_height is given, wind_h (m/s)."""
    i0, j0, w = era.weights(lat, lon)
    z_era = era.interp(era.orog, i0, j0, w)
    sea = era.interp(era.lsm, i0, j0, w) < 0.5
    dz = (z_era - np.asarray(elevation, float)) / 1000.0
    T = era.interp(era.field('2t'), i0, j0, w) - 273.15 + lapse * dz
    Td = era.interp(era.field('2d'), i0, j0, w) - 273.15 + dew_lapse * dz
    Td = np.minimum(Td, T)
    u10 = era.interp(era.field('10u'), i0, j0, w)
    v10 = era.interp(era.field('10v'), i0, j0, w)
    V10 = np.hypot(u10, v10)
    f2 = np.where(sea, np.log(2 / 2e-4) / np.log(10 / 2e-4), 4.87 / np.log(67.8 * 10 - 5.42))
    out = dict(T2m=T, Td=Td, RH=magnus_rh(T, Td), GHI=era.interp(era.field('ghi'), i0, j0, w),
               wind10m=V10, wind2m=V10 * f2,
               wind_dir=(np.degrees(np.arctan2(-u10, -v10)) + 360) % 360)
    if hub_height is not None:
        u100 = era.interp(era.field('100u'), i0, j0, w)
        v100 = era.interp(era.field('100v'), i0, j0, w)
        V100 = np.hypot(u100, v100)
        alpha = np.clip(np.log(np.maximum(V100, 0.1) / np.maximum(V10, 0.1)) / np.log(10),
                        0.05, 0.45)
        out['wind_h'] = V10 * (hub_height / 10.0) ** alpha
        out['wind_dir_h'] = (np.degrees(np.arctan2(-u100, -v100)) + 360) % 360
    return {k: v.astype('float32') for k, v in out.items()}


def line_segments(lines, buses, spacing_km=2.0):
    """Sample each line's straight route between its end buses every `spacing_km`
    (great circle; at least one segment). Returns a DataFrame with one row per segment:
    line, lat, lon, azimuth (deg from north), seg_km (share of the route length)."""
    rows = []
    for name, l in lines.iterrows():
        a, b = buses.loc[l.bus0], buses.loc[l.bus1]
        d = haversine_km(a.y, a.x, b.y, b.x)
        n = max(1, int(np.ceil(d / spacing_km)))
        f = (np.arange(n) + 0.5) / n
        lat = a.y + f * (b.y - a.y)       # adequate at these distances (< 0.1 % error)
        lon = a.x + f * (b.x - a.x)
        az = initial_bearing(a.y, a.x, b.y, b.x) if d > 0 else 0.0
        for k in range(n):
            rows.append((name, k, lat[k], lon[k], az, d / n))
    return pd.DataFrame(rows, columns=['line', 'seg', 'lat', 'lon', 'azimuth', 'seg_km'])


def dem_elevation(lat, lon, tile_dir, zoom=11):
    """Ground elevation (m) from the AWS Terrain Tiles (Terrarium encoding; sources include
    SRTM, OS Terrain 50 in GB and ETOPO1 offshore). Zoom 11 is ~ 45 m pixels at 55 N.
    Bilinear within a tile; sea is clipped to 0 m. Tiles are cached in tile_dir."""
    import io
    import urllib.request
    from PIL import Image
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    n = 2 ** zoom
    xf = (lon + 180) / 360 * n
    yf = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2 * n
    tx, ty = np.floor(xf).astype(int), np.floor(yf).astype(int)
    out = np.empty(len(lat))
    os.makedirs(tile_dir, exist_ok=True)
    for (a, b) in sorted(set(zip(tx, ty))):
        f = f'{tile_dir}/{zoom}_{a}_{b}.png'
        if not os.path.exists(f):
            url = f'https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{zoom}/{a}/{b}.png'
            data = urllib.request.urlopen(url, timeout=60).read()
            open(f + '.tmp', 'wb').write(data)
            os.replace(f + '.tmp', f)
        im = np.asarray(Image.open(f).convert('RGB'), float)
        e = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
        m = (tx == a) & (ty == b)
        px = np.clip((xf[m] - a) * 256 - 0.5, 0, 254.999)
        py = np.clip((yf[m] - b) * 256 - 0.5, 0, 254.999)
        i0, j0 = py.astype(int), px.astype(int)
        di, dj = py - i0, px - j0
        out[m] = (e[i0, j0] * (1 - di) * (1 - dj) + e[i0 + 1, j0] * di * (1 - dj)
                  + e[i0, j0 + 1] * (1 - di) * dj + e[i0 + 1, j0 + 1] * di * dj)
    return np.clip(out, 0, None)
