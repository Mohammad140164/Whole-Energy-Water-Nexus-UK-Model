# Whole Energy–Water Nexus UK Model: GB transmission network, 2024

This repository holds a bus-by-bus, circuit-by-circuit model of the GB transmission
network (NESO ETYS 2024) for every hour of 2024. It contains:

- **Network**:
  - 2,083 buses at their substation coordinates;
  - 1,556 circuits (overhead, cable, composite, couplers);
  - 1,494 transformers;
  - 4 embedded HVDC links;
  - 10 interconnectors;
  - 503 compensation devices.
- **Weather per bus** (ERA5, downscaled):
  - 2 m temperature;
  - relative humidity;
  - global horizontal irradiance;
  - wind speed at 2 m (and 10 m, direction, dew point).
- **Overhead-line temperature**: the IEEE 738 heat balance, solved along every 2 km span,
  gives:
  - an hourly dynamic rating;
  - the conductor temperature for the replayed 2024 flows.

  Cables keep their seasonal ratings.
- **Generation**:
  - transmission power stations (Elexon BM units, 2024 metered output, mapped to buses);
  - distributed generation per bus, separate by technology and size (FES 2024), with
    hourly profiles;
  - storage;
  - interconnector flows.
- **Demand per bus**, each hourly:
  - base load split into residential, commercial and industrial;
  - 2024 electric heating;
  - cooling;
  - total building heat demand (residential, commercial and industrial; space and water)
    with heat-pump COP, and the electricity that heat would need if supplied by heat pumps;
  - cooling need if buildings were air-conditioned, with hourly EER for split AC,
    portable AC and reversible air-to-water heat pumps.

  Where distribution networks publish metered substation flows, the hourly shape comes
  from the meters (so far UK Power Networks' East and South East areas: 26 buses, 9.0% of
  GB demand); elsewhere from standard profiles. In every hour the national total matches
  NESO metered demand.

The method is described in full in [`docs/methodology.md`](docs/methodology.md).

![Network map](docs/figures/network_map.png)

## Quick start

With the files of `outputs/` in place:

```bash
pip install "pypsa<1.1" xarray netcdf4
python scripts/run_example.py 2024-07-31 BOLN11
```

This loads the network, runs a linear power flow for every hour of the day with the
2024 dispatch, lists the circuits most loaded against their hourly (dynamic) rating, and
prints the demand components, weather and cooling efficiency at one bus. Loading the
year-long network takes a few minutes. Change the date or the bus to look elsewhere; bus
names are in the `buses` sheet of `GB_ETYS2024_static.xlsx`. `scripts/09_network_map.py`
draws the map above.

## Outputs (`outputs/`, built by the scripts; not tracked in git)

| File | Content |
|---|---|
| `GB_ETYS2024_network_2024.nc` | PyPSA network (pypsa 1.0): all components and 2024 hourly series; `n.lpf()` reproduces the replay |
| `GB_ETYS2024_bus_weather_2024.nc` | hourly weather at every bus: T2m, RH, Td, GHI, wind2m, wind10m, wind_dir |
| `GB_ETYS2024_bus_demand_2024.nc` | at the 539 load buses, hourly: demand components, building heat (by sector and use), heat-pump COP, cooling need and EER; per bus `measured_share` / `measured_source` |
| `GB_ETYS2024_line_thermal_2024.nc` | per overhead circuit: weather at the limiting span, dynamic and seasonal ratings, flow, conductor temperature |
| `GB_ETYS2024_static.xlsx` | every static table, with the provenance of each bus, generator and mapping |
| `GB_ETYS2024_bm_metered_2024.parquet` | raw 2024 metered output of transmission BM units |

```python
import pypsa, xarray as xr
n = pypsa.Network("outputs/GB_ETYS2024_network_2024.nc")
w = xr.open_dataset("outputs/GB_ETYS2024_bus_weather_2024.nc")         # w.T2m, w.RH, w.GHI, w.wind2m
d = xr.open_dataset("outputs/GB_ETYS2024_bus_demand_2024.nc")          # d.base_residential, d.heat_res_space, ...
t = xr.open_dataset("outputs/GB_ETYS2024_line_thermal_2024.nc")        # t.T_conductor, t.s_dynamic
n.loads[n.loads.carrier == "residential"]                              # base residential per bus
```

## Example

![Example output](docs/figures/example_week.png)

(a, b) Demand components and 2 m air temperature at bus MANN11 in a cold January week. (c, d) On the
400 kV overhead line SMEA4Q-STHA4B in a warm summer week, calm air on 31 July cuts the dynamic rating
to about 460 MVA, and the conductor reaches 59 °C at the same flow. Made with `scripts/07_example_figure.py`.

![Measured versus synthetic demand](docs/figures/measured_vs_synthetic.png)

At a bus with UK Power Networks meter data, the hourly demand follows the meters (blue)
rather than standard profiles (dashed); panel (d) shows the hourly cooling efficiency of
four air-conditioning and reversible heat-pump types. Made with
`scripts/08_measured_vs_synthetic_figure.py`.

## Reproduce

```bash
pip install "pypsa<1.1" xarray "pandas<3" netcdf4 h5netcdf h5py fsspec openpyxl pyyaml \
            demandlib pyarrow scipy pillow geopandas
export UKPN_API_KEY=...                  # free account at ukpowernetworks.opendatasoft.com
python scripts/00_fetch_inputs.py        # inputs into data/raw (ERA5 and B1610 take a while)
python scripts/01_build_network.py
python scripts/02_weather_and_line_ratings.py
python scripts/03_generators.py
python scripts/04a_measured_demand.py    # measured substation demand (needs data/raw/dno)
python scripts/04_demand.py
python scripts/05_power_flow_and_conductor_temperature.py
python scripts/06_assemble.py
```

Settings are in `config.yaml`: year, thermal parameters, heat totals, cooling parameters
and DG energy. Without a UKPN key, step 04a is skipped and all buses use standard profiles.

## Data licences

The inputs are downloaded, not redistributed, and each keeps its own terms:

- NESO data: the NESO Open Data Licence for data-portal datasets. ETYS and FES workbooks
  come from the NESO website, whose terms allow personal copies; check them before sharing
  derived files.
- Elexon BMRS data: the BMRS data licence.
- ERA5: the Copernicus licence.
- When2Heat parameters (in `data/when2heat/`): their own licence (see that folder).
- DESNZ statistics: the Open Government Licence.
- UK Power Networks open data: CC BY 4.0 (attribution: UK Power Networks).
- Data files from PyPSA-GB: MIT.

The code in this repository is under the licence in `LICENSE`.
