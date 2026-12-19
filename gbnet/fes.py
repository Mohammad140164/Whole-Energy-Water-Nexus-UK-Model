"""Read the NESO FES 2024 regional breakdown (ETYS 2024 spatial demand and generation data).

Per Grid Supply Point (GSP), for each FES pathway and year:
  Active   gross active demand at winter peak, summer AM (minimum) and summer PM, by
           demand type R residential, C commercial, I industrial, H heat pumps,
           E electric vehicles, D district heat, T transmission-connected demand,
           Z electrolysers
  DG       distribution-connected generation >= 1 MW by technology (capacity, MW)
  Sub1MW   distribution-connected generation < 1 MW by technology
  DxStorage distribution-connected storage
"""

import pandas as pd


def _sheet(path, name, header=2, ncols=None):
    d = pd.read_excel(path, sheet_name=name, header=header)
    d = d.loc[:, ~d.columns.astype(str).str.startswith('Unnamed')]
    return d.iloc[:, :ncols] if ncols else d


def gsp_info(path):
    d = pd.read_excel(path, sheet_name='GSP info', header=4).iloc[:, 1:]
    d.columns = ['gsp_id', 'gsp_group', 'minor_flop', 'name', 'lat', 'lon', 'comments'][:d.shape[1]]
    return d.dropna(subset=['gsp_id'])


def active_demand(path, year_code):
    d = _sheet(path, 'Active', ncols=7)
    d.columns = ['scenario', 'gsp_id', 'peak', 'summer_am', 'summer_pm', 'type', 'year']
    d = d[d.year == year_code]
    return d.groupby(['gsp_id', 'type'])[['peak', 'summer_am', 'summer_pm']].mean().reset_index()


def embedded_generation(path, year_code):
    out = []
    for sheet, size in (('DG', '>=1MW'), ('Sub1MW', '<1MW')):
        d = _sheet(path, sheet, ncols=8)
        d.columns = ['scenario', 'tech', 'year', 'gsp_id', 'capacity', 'wintpk', 'summam', 'summpm']
        d = d[d.year == year_code]
        g = d.groupby(['gsp_id', 'tech'])[['capacity', 'wintpk', 'summam', 'summpm']].mean().reset_index()
        g['size_class'] = size
        out.append(g)
    st = _sheet(path, 'DxStorage')
    st.columns = [str(c).strip().lower() for c in st.columns]
    loc = 'location' if 'location' in st.columns else 'etys_location'
    st = st[st['year'] == year_code]
    s = st.groupby([loc, 'tech'])['capacity'].mean().reset_index().rename(columns={loc: 'gsp_id'})
    s['size_class'] = 'storage'
    out.append(s)
    return pd.concat(out, ignore_index=True)
