"""Step 0: download every input into data/raw (not tracked in git; each keeps its licence).

  data/raw/pypsa-gb/...   data files from PyPSA-GB (MIT) at a pinned commit, plus the NESO
                          workbooks it lists in neso_documents.yaml (checked by SHA-256):
                          ETYS 2024 Appendix B, Regional breakdown of FES 2024, FES 2024
                          Data Workbook
  data/raw/era5/          ERA5 hourly 2024, GB box, from the NSF NCAR ERA5 copy on AWS
                          (2t, 2d, 10u, 10v, 100u, 100v, ssrd; orography and land-sea mask)
  data/raw/elexon/        BM unit register; B1610 metered output per unit, every settlement
                          period of 2024 (Elexon Insights API)
  data/raw/neso/          NESO historic demand data 2024 (national demand, embedded solar
                          and wind, interconnector flows)
  data/raw/neso/gsp/      NESO GSP region boundaries (20251204)
  data/raw/dno/ukpn/      UK Power Networks open data (CC BY 4.0): half-hourly grid
                          transformer flows for the year, site and transformer registers,
                          embedded capacity registers, LTDS table 3b, standard profiles.
                          Rows need a free account: set UKPN_API_KEY (or run where a proxy
                          adds the Authorization header); skipped otherwise.
  data/raw/dem/           AWS Terrain Tiles, fetched on demand by step 2

Usage: python scripts/00_fetch_inputs.py [--skip-era5] [--skip-b1610] [--skip-dno]
Downloads are resumable: existing files are kept.
"""
import argparse
import calendar
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gbnet.common import load_config                                  # noqa: E402

cfg = load_config()
RAW = cfg['paths']['raw']
YEAR = cfg['year']
COMMIT = cfg['pypsa_gb_commit']
PGB_FILES = [
    'neso_documents.yaml',
    'network/ETYS/GB_network.xlsx',
    'network/ETYS/substation_coordinates.csv',
    'network/ETYS/fes2025_regional_breakdown_gsp_info.csv',
    'renewables/repd-q2-jul-2025.csv',
    'generators/dukes_power_station_coordinates.csv',
    'generators/nominatim_cache.csv',
    'generators/power_station_dictionary_bmu_crosswalk.csv',
    'generators/tec-register-11-10-2024.csv',
    'demand/cp30_named_load_nodes.csv',
    'demand/gsp_location_overrides.csv',
]
NESO_DOCS = ['network/ETYS/ETYS 2024 Appendix-B V1.xlsx',
             'network/ETYS/Regional breakdown of FES24 data.xlsx',
             'FES/Future Energy Scenarios 2024 Data Workbook_V006_0.xlsx']
UA = {'User-Agent': 'gbnet-data-fetch/1.0'}


def get(url, path, sha256=None, tries=5):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for a in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                          timeout=300).read()
            break
        except Exception as e:                                       # noqa: BLE001
            print('retry', url, e)
            time.sleep(5 * (a + 1))
    else:
        raise RuntimeError(f'failed: {url}')
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f'SHA-256 mismatch for {url}')
    with open(path + '.tmp', 'wb') as f:
        f.write(data)
    os.replace(path + '.tmp', path)
    print('ok', path)
    return path


def pypsa_gb():
    base = f'https://raw.githubusercontent.com/andrewlyden/PyPSA-GB/{COMMIT}/data/'
    root = cfg['paths']['pypsa_gb']
    for f in PGB_FILES:
        get(base + urllib.request.quote(f), os.path.join(root, f))
    docs = yaml.safe_load(open(os.path.join(root, 'neso_documents.yaml')))
    entries = {d['path'].removeprefix('data/'): d for d in
               (docs['documents'] if isinstance(docs, dict) else docs)}
    for f in NESO_DOCS:
        d = entries[f]
        get(d['url'], os.path.join(root, f), d.get('sha256'))


def era5():
    out = os.path.join(RAW, 'era5')
    os.makedirs(out, exist_ok=True)
    import fsspec
    import h5py
    B = 'https://nsf-ncar-era5.s3.amazonaws.com'
    I0, I1, W0, E1 = 114, 165, 1406, 9                 # 61.5..49.0 N, 8.5 W..2.0 E
    np.save(f'{out}/lat.npy', 90 - 0.25 * np.arange(I0, I1))
    np.save(f'{out}/lon.npy', np.concatenate([0.25 * np.arange(W0, 1440) - 360,
                                              0.25 * np.arange(0, E1)]))

    def box(v, lead):
        sl = (slice(None),) * lead
        return np.concatenate([v[sl + (slice(I0, I1), slice(W0, None))],
                               v[sl + (slice(I0, I1), slice(0, E1))]], axis=-1)

    inv = f'{B}/e5.oper.invariant/197901/e5.oper.invariant.'
    for code, name in (('128_129_z', 'z'), ('128_172_lsm', 'lsm')):
        p = f'{out}/inv_{name}.npy'
        if not os.path.exists(p):
            with fsspec.open(f'{inv}{code}.ll025sc.1979010100_1979010100.nc').open() as f, \
                    h5py.File(f, 'r') as h:
                np.save(p, box(h[name.upper()], 1)[0].astype('float32'))
    AN = {'2t': '128_167_2t', '2d': '128_168_2d', '10u': '128_165_10u', '10v': '128_166_10v',
          '100u': '228_246_100u', '100v': '228_247_100v'}

    def an(job):
        var, m = job
        p = f'{out}/{var}_{YEAR}{m:02d}.npy'
        if os.path.exists(p):
            return
        nd = calendar.monthrange(YEAR, m)[1]
        u = (f'{B}/e5.oper.an.sfc/{YEAR}{m:02d}/e5.oper.an.sfc.{AN[var]}.ll025sc.'
             f'{YEAR}{m:02d}0100_{YEAR}{m:02d}{nd:02d}23.nc')
        with fsspec.open(u, block_size=4 * 2**20).open() as f, h5py.File(f, 'r') as h:
            k = [k for k in h if k.startswith('VAR_')][0]
            np.save(p, box(h[k], 1).astype('float32'))
        print('ok', p)

    def ssrd(job):
        url, tg = job
        p = f'{out}/ssrd_{tg}.npz'
        if os.path.exists(p):
            return
        with fsspec.open(url, block_size=16 * 2**20).open() as f, h5py.File(f, 'r') as h:
            np.savez(p, ssrd=box(h['SSRD'], 2).astype('float32'),
                     init=h['forecast_initial_time'][:])
        print('ok', p)

    urls = []
    for ym in [f'{YEAR-1}12'] + [f'{YEAR}{m:02d}' for m in range(1, 13)]:
        x = urllib.request.urlopen(f'{B}/?list-type=2&prefix=e5.oper.fc.sfc.accumu/{ym}/'
                                   f'e5.oper.fc.sfc.accumu.128_169_ssrd').read().decode()
        urls += [(f'{B}/{k}', k.split('.')[-2]) for k in re.findall(r'<Key>([^<]+)</Key>', x)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(ssrd, urls))
        list(ex.map(an, [(v, m) for m in range(1, 13) for v in AN]))


def elexon(b1610=True):
    out = os.path.join(RAW, 'elexon')
    get('https://data.elexon.co.uk/bmrs/api/v1/reference/bmunits/all', f'{out}/bmunits.json')
    if not b1610:
        return
    os.makedirs(f'{out}/b1610', exist_ok=True)
    clock = {}                                   # settlement periods on clock-change days
    for d in (dt.date(YEAR, 3, 31), dt.date(YEAR, 10, 27)):
        clock[d] = 46 if d.month == 3 else 50

    def day(d):
        p = f'{out}/b1610/{d}.json'
        if os.path.exists(p):
            return
        rows = []
        for sp in range(1, clock.get(d, 48) + 1):
            u = ('https://data.elexon.co.uk/bmrs/api/v1/datasets/B1610?settlementDate='
                 f'{d}&settlementPeriod={sp}&format=json')
            for a in range(6):
                try:
                    x = json.loads(urllib.request.urlopen(u, timeout=60).read())['data']
                    rows += [(r['bmUnit'], sp, r['quantity']) for r in x]
                    break
                except Exception:                                  # noqa: BLE001
                    time.sleep(3 * (a + 1))
            else:
                raise RuntimeError(f'B1610 {d} {sp}')
        json.dump(rows, open(p + '.tmp', 'w'))
        os.replace(p + '.tmp', p)

    days = [dt.date(YEAR, 1, 1) + dt.timedelta(i) for i in range(366 if calendar.isleap(YEAR)
                                                               else 365)]
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(day, days))


def neso():
    get('https://api.neso.energy/dataset/8f2fe0af-871c-488d-8bad-960426f24601/resource/'
        'f6d02c0f-957b-48cb-82ee-09003f2ba759/download/demanddata_2024.csv',
        os.path.join(RAW, 'neso', 'demanddata_2024.csv'))


def neso_gsp():
    import zipfile
    d = os.path.join(RAW, 'neso', 'gsp')
    z = f'{d}/gsp_regions_20251204.zip'
    get('https://api.neso.energy/dataset/2810092e-d4b2-472f-b955-d8bea01f9ec0/resource/'
        'c5647312-afab-4a58-8158-2f1efed1d7fc/download/gsp_regions_20251204.zip', z)
    if not os.path.exists(f'{d}/gsp_regions_20251204'):
        zipfile.ZipFile(z).extractall(f'{d}/gsp_regions_20251204')


def ukpn():
    import gzip
    import urllib.parse
    d = os.path.join(RAW, 'dno', 'ukpn')
    os.makedirs(d, exist_ok=True)
    B = 'https://ukpowernetworks.opendatasoft.com/api/explore/v2.1/catalog/datasets'
    hdr = dict(UA)
    if os.environ.get('UKPN_API_KEY'):
        hdr['Authorization'] = 'Apikey ' + os.environ['UKPN_API_KEY']

    def fetch(url, path, gz=False):
        if os.path.exists(path):
            return
        body = urllib.request.urlopen(urllib.request.Request(url, headers=hdr),
                                      timeout=1800).read()
        if body.count(b'\n') < 2:
            print('UKPN: no rows returned (API key missing?) for', url.split('?')[0])
            return
        with (gzip.open if gz else open)(path + '.tmp', 'wb') as f:
            f.write(body)
        os.replace(path + '.tmp', path)
        print('ok', path)

    for m in range(1, 13):
        y2, m2 = (YEAR + 1, 1) if m == 12 else (YEAR, m + 1)
        w = f"timestamp>=date'{YEAR}-{m:02d}-01' and timestamp<date'{y2}-{m2:02d}-01'"
        fetch(f'{B}/ukpn-grid-transformer-operational-data-half-hourly/exports/csv?'
              + urllib.parse.urlencode({'where': w}), f'{d}/gt_hh_{YEAR}-{m:02d}.csv.gz', gz=True)
    for ds in ('ukpn-grid-transformers', 'grid-and-primary-sites', 'ukpn-grid-supply-points',
               'ukpn-grid-supply-points-overview', 'ukpn-embedded-capacity-register',
               'ukpn-embedded-capacity-register-1-under-1mw',
               'ukpn-ltds-table-3b-load-data-true', 'ukpn-standard-profiles-electricity-demand'):
        fetch(f'{B}/{ds}/exports/csv', f'{d}/{ds}.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-era5', action='store_true')
    ap.add_argument('--skip-b1610', action='store_true')
    ap.add_argument('--skip-dno', action='store_true')
    a = ap.parse_args()
    pypsa_gb()
    neso()
    neso_gsp()
    if not a.skip_dno:
        ukpn()
    elexon(b1610=not a.skip_b1610)
    if not a.skip_era5:
        era5()
