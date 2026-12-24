"""Shared helpers: configuration, paths, coordinate conversion, name normalisation."""

import re
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    cfg = yaml.safe_load(open(ROOT / 'config.yaml'))
    cfg['root'] = ROOT
    for k, v in cfg['paths'].items():
        p = Path(v)
        cfg['paths'][k] = p if p.is_absolute() else ROOT / p
    return cfg


def pgb(cfg, *parts):
    """Path inside the PyPSA-GB data folder."""
    return Path(cfg['paths']['pypsa_gb']).joinpath(*parts)


def osgb_to_wgs84(x, y):
    from pyproj import Transformer
    t = Transformer.from_crs('EPSG:27700', 'EPSG:4326', always_xy=True)
    lon, lat = t.transform(np.asarray(x, float), np.asarray(y, float))
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def initial_bearing(lat1, lon1, lat2, lon2):
    """Bearing from point 1 to point 2, radians clockwise from north."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.mod(np.arctan2(y, x), 2 * np.pi)


_STOP = {'substation', 'power', 'station', 'windfarm', 'wind', 'farm', 'offshore', 'onshore',
         'grid', 'supply', 'point', 'gsp', 'kv', 'the', 'and', 'extension', 'ext', 'ltd',
         'limited', 'project', 'phase', 'energy', 'park', 'scheme', 'site', 'plant'}


def norm_name(s):
    s = re.sub(r'\(.*?\)', ' ', str(s).lower())
    s = re.sub(r'[^a-z0-9 ]', ' ', s)
    return ' '.join(w for w in s.split() if w not in _STOP and not w.isdigit())
