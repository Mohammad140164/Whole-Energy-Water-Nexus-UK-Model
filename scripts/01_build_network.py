"""Step 1: full ETYS 2024 transmission network (buses, lines, transformers, HVDC, shunts)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gbnet import etys, fes  # noqa: E402
from gbnet.common import load_config, pgb  # noqa: E402
from gbnet.mapping import gsp_to_buses, spread_sections  # noqa: E402


def main():
    cfg = load_config()
    out = Path(cfg['paths']['interim']) / 'network'
    out.mkdir(parents=True, exist_ok=True)
    fes_path = pgb(cfg, 'network', 'ETYS', cfg['etys']['fes_regional'])
    info = fes.gsp_info(fes_path)
    info.to_csv(out / 'fes_gsp_info.csv', index=False)
    buses, lines, trafos, links, shunts = etys.build(
        cfg, pgb(cfg, 'network', 'ETYS', cfg['etys']['appendix_b']), info)
    lines, trafos, repairs = etys.repair_islands(cfg, buses, lines, trafos, links)
    buses, moved = etys.fix_locations(buses, lines)
    repairs.to_csv(out / 'island_repairs.csv', index=False)
    moved.to_csv(out / 'moved_sites.csv', index=False)
    print(f'islands joined: {len(repairs)}; sites moved for length consistency: {len(moved)}')
    for name, df in dict(buses=buses, lines=lines, transformers=trafos, links=links,
                         shunt_impedances=shunts).items():
        df.to_csv(out / f'{name}.csv')
    print(f'buses {len(buses)}  lines {len(lines)}  transformers {len(trafos)}  '
          f'HVDC {len(links)}  shunts {len(shunts)}')
    print(lines.kind.value_counts().to_string())
    print(buses.location_source.str.split(' ').str[0].value_counts().to_string())
    print('unlocated buses:', int(buses.y.isna().sum()))
    # GSP -> bus(es) with shares, used for demand and distributed generation
    act = fes.active_demand(fes_path, cfg['etys']['fes_year_code'])
    gm = gsp_to_buses(cfg, sorted(act.gsp_id.unique()), buses, info)
    unplaced = gm[gm.bus.isna()]
    gm = spread_sections(gm, buses, trafos, 'gsp_id')
    gm.to_csv(out / 'gsp_bus_map.csv', index=False)
    pk = act.groupby('gsp_id').peak.sum()
    print('GSP placement (peak MW by method):')
    print(gm.assign(mw=gm.gsp_id.map(pk) * gm.share).groupby(gm.method.str.split(' \\+').str[0])
          .mw.sum().round(0).to_string())
    print('unplaced GSPs (their demand is spread pro rata):', len(unplaced),
          round(pk.reindex(unplaced.gsp_id).sum(), 1), 'MW')


if __name__ == '__main__':
    main()
