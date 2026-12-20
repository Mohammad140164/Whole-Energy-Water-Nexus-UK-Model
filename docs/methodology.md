# GB transmission network (ETYS 2024) with hourly weather, demand, generation and line temperatures for 2024: method

This document describes how every number in the outputs is made. The scripts in `scripts/`
run in order (00 to 06); the helpers are in `gbnet/`. Section 4 covers the conductor
temperature method.

Time convention throughout: hourly snapshots, UTC, hour-beginning (snapshot `t` covers `t`
to `t+1`). Year: calendar 2024, which has 8,784 hours.

---

## 1. Network: buses, circuits, transformers, HVDC, compensation (`01_build_network.py`, `gbnet/etys.py`)

**Source.** NESO *Electricity Ten Year Statement 2024, Appendix B* (system technical data).
The workbook's sheets are:

| Sheet | Content |
|---|---|
| B-1-1x | site list |
| B-2-1x | circuits, per transmission owner (SHET, SPT, NGET, OFTO) |
| B-3-1x | transformers |
| B-4-1x | reactive compensation |
| B-5-1 | HVDC |

The ETYS 2023 Appendix B fills attributes missing from 2024.

**Nodes.** An ETYS node code is `SSSSVX`:

* site `SSSS`;
* voltage digit `V`: 4 = 400 kV, 2 = 275 kV, 1 = 132 kV, 3 = 33 kV, 6 = 66 kV, ...;
* section `X`.

Every node that appears in a circuit, transformer or compensation table becomes a bus. The
voltage comes from the digit. OFTO tables give explicit voltages, which are used if they are
standard values. A 300–400 kV value on a non-standard code is taken as a 320 kV DC
converter bus.

**Impedances.** ETYS gives R, X and B in % on 100 MVA:

* Lines: `r_ohm = r_pu100 · V²/100` and `b_S = b_pu100 · 100/V²`.
* Transformers (PyPSA, per unit on own rating): `x = x_pu100 · s_nom/100`.
* A circuit whose two ends are at different voltages is a transformer.

**Ratings.** Each circuit carries its four ETYS seasonal ratings: winter (Nov–Feb), spring
(Mar–Apr), summer (May–Aug) and autumn (Sep–Oct). `s_nom` is the largest of the four. Each
circuit is also classified as one of:

* `overhead`: overhead line only;
* `cable`: underground or submarine cable only;
* `composite`: both overhead and cable sections;
* `coupler`: zero-length busbar coupler.

**Coordinates.** Each site is located from the first source that knows it:

1. PyPSA-GB `substation_coordinates.csv`;
2. FES 2024 GSP coordinates;
3. FES 2025 GSP coordinates;
4. a name match against REPD (Jul 2025), DUKES 5.11 and a geocoding cache;
5. the mean of the site's electrical neighbours.

A site is then **moved** if at least half of its circuits are much longer in straight
line than their stated length (more than 1.5 × length + 5 km). It goes to the
length-weighted mean of its trusted neighbours. 28 sites were moved (`moved_sites`
sheet).

**Connectivity.** 14 islands, mostly offshore wind farms whose OFTO tables name nodes
absent elsewhere, were joined. Each join uses, in order of preference:

1. a PyPSA-GB network edge;
2. a same-site coupler;
3. the nearest bus.

All joins are listed in `island_repairs`. The result is one synchronous network, plus
Shetland, which is joined to it only by HVDC.

**Result:**

* 2,083 buses;
* 1,556 lines: 795 overhead, 345 cable, 217 composite, 199 couplers;
* 1,494 transformers;
* 4 HVDC links: Western HVDC and the Caithness–Moray–Shetland three terminals;
* 503 compensation devices. Fixed devices have `b = Q/V²`; SVCs and STATCOMs are flagged
  `dynamic`.

## 2. Weather at every bus (`02_weather_and_line_ratings.py`, `gbnet/weather.py`)

**Source.** ERA5 hourly reanalysis on a 0.25° grid, read from the NSF NCAR copy on AWS,
for a box from 49–61.5° N and 8.5° W–2° E. The fields used are:

* 2 m temperature and 2 m dew point;
* wind components at 10 m and 100 m;
* surface solar radiation downwards (`ssrd`);
* orography and land–sea mask.

Ground elevation of buses and line spans comes from the AWS Terrain Tiles (zoom 11, about
45 m resolution).

**Downscaling to a point:**

* **Interpolation.** All fields are interpolated bilinearly from the four surrounding cells.
* **Timing.** Instantaneous fields are averaged over the analysis times `t` and `t+1`. ssrd
  is a forecast accumulation, so the step ending at `t+1` is the energy of hour `t`, and
  `GHI = ssrd/3600` W/m².
* **Temperature.** Lapse-rate corrected from ERA5 orography to ground elevation:
  `T = T_ERA5 + 6.5 K/km · (z_ERA5 − z)`.
* **Dew point.** Corrected at 1.8 K/km, which roughly conserves specific humidity.
* **Relative humidity.** From the Magnus formula (Alduchov and Eskridge 1996):
  `RH = 100 · exp(a·Td/(b+Td) − a·T/(b+T))`, with a = 17.625 and b = 243.04 °C.
* **Wind at 2 m.** From the logarithmic profile: over land, FAO-56 eq. 47,
  `u2 = u10 · 4.87 / ln(67.8·10 − 5.42) = 0.748 u10`; over sea (land–sea mask below 0.5), a
  roughness of z0 = 0.2 mm gives `u2 = 0.851 u10`.
* **Wind at height h.** For conductors and turbines, a power law fitted each hour to the
  two ERA5 levels: `α = ln(V100/V10)/ln 10`, clipped to [0.05, 0.45], and
  `V_h = V10 · (h/10)^α`.

**Bus variables** (file `bus_weather`):

| Variable | Description |
|---|---|
| `T2m` | air temperature at 2 m (°C) |
| `RH` | relative humidity (%) |
| `Td` | dew point (°C) |
| `GHI` | global horizontal irradiance (W/m²) |
| `wind2m` | wind speed at 2 m (m/s) |
| `wind10m` | wind speed at 10 m (m/s) |
| `wind_dir` | wind direction (degrees) |

## 3. Overhead line conductors (`gbnet/ieee738.py: infer_conductors`)

Temperature, wind and sun change the rating of **bare overhead conductors** only.
Underground and submarine cables sit in soil or water with large thermal time constants
(days to weeks), so their ETYS seasonal ratings are kept.

ETYS does not publish conductor types. Its seasonal ratings, however, come from ENA
Engineering Recommendation P27 conditions:

* wind of 0.5 m/s perpendicular to the line;
* no sun;
* ambient temperatures of 2 °C (winter), 9 °C (spring), 20 °C (summer) and 12 °C
  (autumn);
* a design (maximum) conductor temperature.

The conductor is therefore identified by inversion. For every candidate (conductor,
bundle of 1–4 sub-conductors, design temperature), the IEEE 738 rating is computed under
P27 conditions for the four seasons. The candidate chosen minimises the mean relative error
of the four seasonal currents, which identifies both the conductor size (from the level)
and the design temperature (from the winter/summer ratio).

**Candidate conductors** (BS EN 50182 data):

| Family | Conductors | Design temperatures |
|---|---|---|
| ACSR | Dog, Wolf, Lynx, Zebra | 50, 65, 75 °C |
| AAAC | Poplar, Upas, Rubus, Araucaria | 50–90 °C |
| HTLS (gap-type, Zebra-sized, approximate) | GZTACSR | 150, 170 °C |

**Equipment-limited circuits.** A circuit whose rating is the same in all seasons (summer
≥ 0.98 × winter) is limited by terminal equipment or a cable section, not by the conductor.
For these 79 circuits, the smallest candidate at least as strong as the winter rating is
chosen.

**Fit.** Over 902 conductor-limited circuits, the median error is 2.2% and the 90th
percentile 6.2%. The inferred conductor is a *thermally equivalent* conductor that
reproduces the published ratings; it is not necessarily the conductor physically strung.

## 4. Line temperature and dynamic rating, IEEE Std 738-2012 (`gbnet/ieee738.py`)

### 4.1 Heat balance

In steady state, per metre of one sub-conductor at surface temperature `Ts`:

```
q_c(Ts) + q_r(Ts) = q_s + I² R(Ts)
```

**Convection, `q_c`** (IEEE 738 eq. 3a, 3b, 5c). The largest of three terms is used.
With film temperature `Tf = (Ts+Ta)/2` and `ΔT = Ts − Ta`:

```
Re  = D ρf V / μf
K   = 1.194 − cos φ + 0.194 cos 2φ + 0.368 sin 2φ          (wind direction factor, eq. 4a)
qc1 = K (1.01 + 1.35 Re^0.52) kf ΔT                        (low wind)
qc2 = K 0.754 Re^0.6 kf ΔT                                 (high wind)
qcn = 3.645 ρf^0.5 D^0.75 ΔT^1.25                          (natural convection)
```

The air properties follow IEEE 738 eq. 13a, 14a and 15a:

```
μf = 1.458e-6 (Tf+273)^1.5 / (Tf+383.4)
ρf = (1.293 − 1.525e-4 He + 6.379e-9 He²) / (1 + 0.00367 Tf)
kf = 2.424e-2 + 7.477e-5 Tf − 4.407e-9 Tf²
```

**Radiation, `q_r`** (eq. 7b), with emissivity ε = 0.8 for a weathered conductor:

```
q_r = 17.8 D ε [((Ts+273)/100)^4 − ((Ta+273)/100)^4]
```

**Solar heating, `q_s`** (CIGRE TB 601 eq. 5–7). ERA5 GHI, which includes clouds, is
split into beam and diffuse with the Erbs et al. (1982) correlation:

```
q_s = α D [ DNI (sin η + π/2 · albedo · sin Hs) + DHI (1 + π/2 · albedo) ]
```

Here α = 0.8, albedo = 0.2, `Hs` is the solar altitude and `η` the angle of incidence of
the beam on the conductor axis, from the line azimuth. The sun position uses the
NOAA/Spencer approximation at the middle of the hour. This replaces the IEEE clear-sky
polynomial, so cloudy hours are not heated as if clear.

**Resistance** (linear in temperature, eq. 10, with the AC/DC ratio `kac` for skin
effect):

```
R(T) = kac R20 [1 + α20 (T − 20)]
```

### 4.2 Weather along the route

Each overhead or composite circuit is sampled every 2 km along the great circle between
its end buses, giving 10,210 spans for 981 circuits. For every span and hour:

* `Ta`: ERA5 2 m temperature at the span, lapse-rate corrected to the span's ground
  elevation;
* `V`: wind at a conductor height of 20 m (power law, section 2);
* `φ`: angle between the wind direction and the span azimuth. Below 1 m/s the hourly
  direction is undefined over a span, so φ = 45° is used (CIGRE TB 601 practice);
* `q_s`: from GHI, sun position and span azimuth;
* elevation `He`: for air density.

### 4.3 Dynamic rating

The thermal rating of a span is the current that brings the conductor exactly to its
design temperature `Tmax` (closed form):

```
I_span(t) = sqrt( (q_c(Tmax) + q_r(Tmax) − q_s) / R(Tmax) )    per sub-conductor
```

* The circuit's conductor rating at hour `t` is the minimum over its spans (the *limiting
  span*), times the bundle size: `DLR = √3 · V · n_sub · min_spans I_span`.
* The rest of the circuit (terminal equipment, protection, cable sections) is not
  published. The usable dynamic rating is therefore `s_dynamic = min(DLR, cap)`:
  * for equipment-limited and composite circuits, `cap` = ETYS winter rating;
  * for others, `cap` = 1.25 × winter rating (`line_thermal.dlr_cap_factor`).

The network file's `lines_t.s_max_pu` is `s_dynamic/s_nom` for overhead and composite
circuits, and the ETYS seasonal rating otherwise. Both ratings are in the line-thermal
file.

**2024 result.** On average the dynamic rating is 1.23 × the seasonal rating. In 4.4% of
circuit-hours it is below the seasonal rating; the 1st percentile is 0.87. Lines with a low
design temperature (50 °C) in still, sunny, warm air fall to about a quarter of their
seasonal rating.

### 4.4 Conductor temperature

Given a current, the conductor temperature `Ts` solves the heat balance:

```
f(Ts) = q_c(Ts) + q_r(Ts) − q_s − I² R(Ts) = 0
```

* `f` increases monotonically in `Ts`, so the root is found by bisection on [Ta, 250 °C]
  to 0.01 K.
* The current comes from the 2024 replay (section 7):
  `I = |P| / (√3 · V · pf) / n_sub`, with pf = 0.95.
* The weather is that of the limiting span; the hottest span is the limiting one for any
  current.
* A value of 250 °C means the flow has no thermal equilibrium below 250 °C; it marks a
  replay overload, not a physical state.

**2024 result:**

* The median conductor temperature is 11.7 °C, the 99th percentile 29.7 °C and the 99.9th
  percentile 41.8 °C.
* The circuit-hours above design temperature (0.017%) come from a few circuits that the
  replay overloads.

The functions `conductor_temperature(I, Ta, V, φ, q_s, conductor, elevation)` and
`ampacity(Tmax, ...)` can be called with any current, for example flows from an
optimisation.

**Validation of the implementation** against the IEEE 738-2012 Annex B example (Drake
ACSR, 100 °C, Ta = 40 °C, 0.61 m/s):

| Quantity | This code | IEEE example |
|---|---|---|
| q_c | 82.08 W/m | 81.93 W/m |
| q_r | 39.11 W/m | 39.1 W/m |
| I | 1,025.4 A | 1,025 A |
| Ts at 1,025 A | 99.94 °C | — |

P27 checks: quad Zebra at 400 kV and 75 °C gives 3,411 MVA (winter) and 2,994 MVA
(summer).

## 5. Generators, storage and interconnectors (`03_generators.py`, `gbnet/generators.py`)

### Transmission-connected generators

These are Elexon BM units with prefix `T_` that metered energy in 2024 (B1610 settlement
metering, all 17,568 settlement periods). Hourly output is the mean of the two half hours
of each UTC hour. 368 units metered energy; 110 of them only consume (station supplies,
directly connected industrial loads, rail traction, synchronous compensators). Those are
demand already in the FES direct-connect GSPs and are not generators.

**Carrier.** Taken from, in order:

1. the Elexon fuel type;
2. the Power Station Dictionary;
3. the unit and party names;
4. the Elexon code convention (last letter of the station code: W onshore wind, O offshore
   wind, B battery, S solar, D demand);
5. the sign of metered energy.

**Bus.** Taken from, in order:

1. curated overrides with sources, mostly from the NESO TEC register's connection sites
   (`data/overrides/generator_bus_overrides.csv`);
2. ETYS `Dir_con_BMUs_to_node` (2024 node names resolved);
3. Power Station Dictionary coordinates, snapped to the BMU-code site if within 30 km,
   else the nearest bus of at least 132 kV;
4. the BMU-code site.

Each generator's `mapping` column records which rule placed it. Offshore wind units on one
collector busbar are spread over the parallel collector sections in proportion to their
transformer ratings, because each export circuit carries its share.

**Capacity.** `p_nom` = max(registered capacity, 2024 metered peak).

**Storage.** Batteries use 1.5 h. Pumped storage uses the operators' energy figures:

| Station | Energy |
|---|---|
| Dinorwig | 9.1 GWh |
| Cruachan | 7.1 GWh |
| Foyers | 6.3 GWh |
| Ffestiniog | 1.3 GWh |

**2024 totals:**

| Carrier | Capacity (GW) | Metered energy (TWh) |
|---|---|---|
| CCGT | 29.8 | 68.2 |
| nuclear | 6.4 | 38.3 |
| offshore wind | 17.2 | 46.8 |
| onshore wind | 7.0 | 13.6 |
| biomass | 3.1 | 16.2 |
| coal (Ratcliffe, closed Sep 2024) | 2.0 | 1.6 |
| hydro | 0.4 | 0.6 |
| OCGT | 0.7 | — |
| pumped storage | 3.1 | — |
| transmission batteries | 1.3 | — |

### Distributed generation (DG)

Source: FES 2024 regional breakdown, per GSP, for 2024/25, averaged over the four
pathways. It has three tables:

* sites ≥ 1 MW (`DG`);
* sites < 1 MW (`Sub1MW`);
* distribution storage (`DxStorage`).

The `DG` table's own storage rows duplicate `DxStorage` and are dropped. GSPs are placed on
buses as for demand (section 6). Each bus can carry separate distributed generators per
technology and size class (`DG <tech> ge1MW|lt1MW|dx <bus>`).

| Technology | Capacity (GW) | Hourly profile | 2024 energy (TWh) |
|---|---|---|---|
| Solar | 17.15 | PV model per bus on ERA5 (south-facing 35° plane, isotropic sky, Faiman cell temperature, −0.37 %/K, inverter loading ratio 1.15, 14% losses), monthly calibration to NESO's embedded solar estimate | 13.5 |
| Onshore wind | 6.61 | generic smoothed power curve at 60 m hub height, monthly calibration to NESO's embedded wind estimate | 15.2 |
| Hydro | 0.52 | shape of the transmission run-of-river fleet, 35% load factor | 1.5 |
| Other (gas CHP and engines, OCGT, diesel, biomass, waste, landfill, AD) | 11.5 | FES output at winter peak and at summer morning and afternoon minima, scaled to FES 2024 ES1 distributed generation | 26.65 |
| Storage | 3.95 | none (no dispatch data) | — |

### Interconnectors

Ten links, with hourly 2024 flows from NESO historic demand data (positive = import to
GB):

* IFA, IFA2 and ElecLink (France);
* BritNed (Netherlands);
* Nemo (Belgium);
* NSL (Norway);
* Viking (Denmark);
* Moyle (Northern Ireland);
* EWIC and Greenlink (Ireland).

## 6. Demand per bus (`04_demand.py`, `gbnet/demand.py`, `gbnet/heat.py`)

### Placing GSPs on buses (`gbnet/mapping.py`)

Each of the 464 GSPs with demand goes to one or more buses, from the first rule that
applies:

1. ETYS `Dir_con_BMUs_to_node` (direct connects);
2. PyPSA-GB named load nodes;
3. ETYS `Dem_per_node` (GSP to node with shares);
4. PyPSA-GB GSP overrides;
5. the lower-voltage side of the site's grid transformers;
6. the nearest bus at or below 132 kV.

A GSP on one section of a split busbar is shared over the parallel sections, in
proportion to the ratings of the transformers that feed them, because the distribution
network below meshes them. Sections named for other GSPs are not shared. This gives 539
load buses. 93 MW of peak demand on GSPs without a node is spread pro rata.

### Electrical components (MW)

| Component | Content | Spatial weight | Hourly shape | 2024 TWh | Peak GW |
|---|---|---|---|---|---|
| `base_residential` | appliances, lighting, cooking, EV home charging | FES type R + E (summer mean) | BDEW H0, dynamised | 66.5 | 19.9 |
| `base_commercial` | services, excluding heating and cooling | FES C | BDEW G0 | 84.8 | 21.6 |
| `base_industrial` | industry, rail traction, other | FES I + T + Z | two-level weekday/weekend | 93.7 | 17.9 |
| `heating_elec_2024` | storage heaters + resistive + 2024 heat pumps | winter-peak excess of R, C, I over summer (where electric heating is used today); FES H + D for heat pumps | see below | 37.9 | 18.4 |
| `cooling` | air conditioning | 0.8 × commercial + 0.2 × residential | hourly cooling degree-hours above 20 °C | 0.23 | 1.7 |
| **total** | gross demand at GSPs | | | **283.1** | **50.3** |

BDEW profiles are in local time; bank holidays are those of England and Wales 2024. Where
measured substation data exist (next section), the hourly shape of the bus total comes from
the meters instead.

**Reconciliation.** In every hour the national sum of `total` equals NESO 2024 national
demand × 0.98 (transmission losses removed) plus modelled DG output. A single hourly
factor scales the three base components; heating and cooling are bottom-up.

**Electric heating in 2024.** From the FES 2024 ED3 Counterfactual, in fuel input:

* residential storage heaters 14.2 TWh;
* residential resistive heating 6.0 TWh;
* commercial resistive heating 8.9 TWh;
* industrial-building resistive heating 6.4 TWh.

Heat pumps add 1.97 TWh (residential) and 0.41 TWh (other) of electricity (ECUK 2025,
Annex 1).

* **Space-heating share.** These figures include hot water, which does not respond to
  temperature. The space-heating share was calibrated so that modelled electric heating has
  the same heating-degree-day response as national demand: 353 MW per K·day, from a daily
  regression of 2024 national demand. The resulting share is f = 0.47. After this, the
  residual demand has no heating response left (−7 ± 28 MW per K·day).
* **Storage heaters.** They charge 80% in 00:00–07:00 and 20% in 13:00–16:00 local time.
  Their daily energy follows the day's space heat.

**Cooling.** The same daily regression, with HDD = max(15.5 − T, 0) and CDD =
max(T − 17.3, 0), gives:

* 141 ± 144 MW per K·day on national demand;
* 214 ± 137 MW per K·day after removing electric heating.

The thresholds are the GB values of Liang, Chen and Keshav (2026). 2024 had a cool summer
(44 cooling degree-days), so the implied cooling energy is small (0.23 TWh) and its
uncertainty large.

### Measured demand shapes (`04a_measured_demand.py`, `gbnet/measured.py`)

Where a distribution network operator (DNO) publishes measured substation flows, the
hourly shape of a bus's demand comes from the meters, not from standard profiles. In this
version that is UK Power Networks (UKPN): the half-hourly active power through every
132/33 kV grid transformer in its East of England (EPN) and South East (SPN) areas
(CC BY 4.0; downloading rows needs a free account). London (LPN) is supplied mostly
132/11 kV and is not in that dataset.

1. **Location.** Each transformer is matched by site name to UKPN's site and transformer
   registers, which give coordinates, and placed in its NESO GSP region (boundaries of
   4 December 2025) by point in polygon. All 269 transformers are located; 221 report
   active power.
2. **Cleaning.** Values stuck for more than 12 h and spikes (more than 6 median absolute
   deviations from a 25 h rolling median and more than 20% of the range) are removed; gaps
   up to 6 h are interpolated. Only transformers with at least 85% valid hours are used
   (180 of 221), so the set of meters behind a GSP's shape is the same all year (Three
   Bridges, for example, stops reporting after May and is left out).
3. **Orientation.** Some meters record import as negative. Each transformer is regressed on
   national underlying demand (NESO ND + embedded solar + embedded wind) and on the solar
   and wind output modelled at its GSP. A transformer whose demand coefficient is negative
   and whose series is anti-correlated with national demand (r < −0.2) is flipped: 31 of
   180 used. A meter that changes convention during the year shows months with r < −0.5
   next to months with r > 0.5; those months are flipped (6 transformers; Clacton's two
   meters, for example, are reversed from January to August).
4. **Gaps and load transfers.** Per site, a missing transformer is filled from its own
   series one, two or three weeks earlier or later. During an outage the remaining
   transformers often carry the site load; if they already carry at least 80% of the usual
   site total, nothing is added.
5. **Embedded generation.** Transformer flows are net of the generation below them. Per GSP
   region, with bounded least squares:

       net(t) = c + a U(t) + Σ_m d_m [month m] + Σ_k e_k [local hour × day type k]
                − b_s PV(t) − b_w W(t)

   U is national underlying demand; PV and W are the capacity factors of the modelled
   distributed solar and wind at the GSP's buses, so b_s and b_w (≥ 0) are the MW of solar
   and wind behind the meters. The hour terms mean b_s is identified from day-to-day
   changes in cloud, not from the daily shape. Gross demand = net + b_s PV + b_w W. For
   example, 256 MW of solar is found behind the Norwich Main / Sallow meters and 216 MW
   behind Bramford.
6. **Level shifts.** Network switching that moves load to or from substations outside the
   measured set changes the level of a region's total (Bury and Thetford in the Bramford
   region, for example). For each region, max_level_shift is the largest change over two
   weeks of the 14-day median of gross demand divided by national demand.
7. **Use.** A GSP region is used if the fit has R² ≥ 0.7, net import is positive, gross
   demand does not go below −2% of its peak, max_level_shift ≤ 0.25, and the meters cover at least 25% of the
   region's modelled demand (the rest is 132 kV customers, 132/11 kV substations and
   transformers without power data). Its measured hourly shape replaces the synthetic shape
   of that GSP's share of each bus, **scaled to the same annual energy** as the FES-based
   value, so the spatial totals stay those of FES. Heating and cooling stay modelled from
   local weather; base = measured total − heating − cooling (not below 20% of the synthetic
   base), split into residential, commercial and industrial by the hourly sector
   proportions of the synthetic model. The national total is then restored by scaling the
   base of the unmeasured parts of GB (factor 0.97–1.03).

Result: 15 GSP regions, 26 buses, 9.0% of GB demand follow measured shapes
(`measured_share` and `measured_source` per bus in the demand file). At those buses
the demand now correlates 1.0 with the meters, against 0.85–0.93 for the synthetic shapes,
and its day-to-day variation is that of the meters.

**Extending to other DNOs.** SP Energy Networks, Electricity North West and Northern
Powergrid publish similar half-hourly flows on the same kind of portal, and NGED publishes
supergrid transformer flows (April 2022 to March 2023; registered users). All need free
accounts; with keys, the same steps apply. For a year other than the measured one, the
regression of step 5 can predict demand from weather and calendar.

### Building heat demand (MW_th) and heat pumps

**Method.** When2Heat (Ruhnau, Hirth and Praktiknjo 2019), which applies the BDEW/BGW
standard load profiles to reanalysis temperature:

* **Daily demand.** Daily sigmoid functions of the geometric reference temperature
  `T_ref = (T_d + 0.5 T_{d−1} + 0.25 T_{d−2} + 0.125 T_{d−3}) / 1.875`. Profiles are for
  single-family houses (79%), multi-family houses (21%) and commercial buildings, with
  windy and normal sites.
* **Hourly split.** Hourly factors by temperature class and, for commercial buildings,
  weekday. Hot water uses the 25 °C class.

**Totals.** FES 2024 ED3 "Thermal demand", 2024: residential 299.1 TWh, commercial 100.9
TWh, industrial buildings 17.4 TWh. Space and water are split 80/20 (residential) and 88/12
(commercial):

| Variable | 2024 TWh_th | Peak GW_th |
|---|---|---|
| `heat_res_space` | 239.3 | 121 |
| `heat_res_water` | 59.8 | 15.9 |
| `heat_com_space` | 88.8 | 48.1 |
| `heat_com_water` | 12.1 | 2.7 |
| `heat_ind_space` | 17.4 | 9.4 |

**COP** (When2Heat; 0.85 correction for real installations):

* ASHP: `6.08 − 0.09ΔT + 0.0005ΔT²`, with ΔT = T_sink − T_air;
* GSHP: `10.29 − 0.21ΔT + 0.0012ΔT²`, with ΔT = T_sink − T_soil;
* sinks: radiators 40 − T_air, floor heating 30 − 0.5 T_air, hot water 50 °C;
* soil temperature: a damped, lagged air temperature.

The fleet is 85% ASHP / 15% GSHP, with 90% radiators and 10% floor heating.

`hp_full_elec` is the electricity if all building heat came from heat pumps: 116.6 TWh,
peak 75 GW.

In the network file, each load bus has a heat bus carrying the total building heat demand,
with:

* a heat-pump link (hourly COP, `p_nom_extendable`) for electrification studies;
* a gas-boiler generator for the 2024 supply.

The 2024 electric part of heating is already in `heating_elec_2024`.

### Cooling need and air-conditioning efficiency

For air-conditioning and reversible heat-pump scenarios, each load bus has the cooling
need if its buildings were actively cooled, and hourly cooling efficiencies (EER).

**Cooling need** (MW_th), residential and commercial:

    Q(t) = UA × max(T_eff(t) + k_sol × GHI(t) − T_bal, 0) × occupied(t)

* UA (MW/K) of each bus = its modelled space-heat demand / its heating degree-hours below
  15.5 °C, so cooling uses the same building stock as heating.
* T_eff = ½ air temperature + ½ its 24 h exponential average (thermal mass);
  k_sol = 0.005 K per W/m².
* Balance point: 21 °C residential, 18 °C commercial. These are the set-points of BEIS
  (2021), *Cooling in the UK* (24 °C homes, 23–24 °C offices), less internal gains.
* Occupied hours: residential 12:00–24:00 local (domestic cooling peaks in the early
  evening, BEIS 2021), commercial 08:00–19:00 on weekdays.

In 2024 weather (a cool summer) this gives 3.1 TWh_th residential (peak 31.7 GW_th) and
4.0 TWh_th commercial (peak 21.4 GW_th).

**EER** = η × Carnot between the evaporator and an air-cooled condenser at T_air + 10 K:

| Variable | Technology | Evaporator | Calibration | EER at 35 °C | Seasonal 2024 |
|---|---|---|---|---|---|
| `eer_split_ac` | split AC / reversible air-to-air heat pump | 8 °C | seasonal 5.22 (BEIS 2021, Table 17, fixed cooling 2025) | 3.54 | 5.22 |
| `eer_portable` | portable AC | 8 °C | seasonal 2.40 (BEIS 2021, Table 17) | 1.63 | 2.40 |
| `eer_ashp_w7` | reversible air-to-water heat pump, fan coils | 2 °C | 3.0 at A35/W7 (typical rating) | 3.00 | 4.14 |
| `eer_ashp_w18` | reversible air-to-water heat pump, underfloor | 13 °C | 4.3 at A35/W18 (typical rating) | 4.30 | 6.84 |

`cool_full_elec_split` is the electricity if all cooling need were met by split units:
1.4 TWh in 2024, peak 11.7 GW. The `cooling` component (0.23 TWh) is the cooling actually
seen in 2024 national demand. Most non-domestic cooling and humidification (about 6.2 TWh
in 2019, ECUK; 6.2 TWh by reversible air-to-air heat pumps in ECUK 2025) runs all year,
so it is part of `base_commercial`.

In the network file, each load bus also has a cooling bus with the cooling need, an
`air_conditioning` link with hourly EER (`p_nom` 0, extendable) and a `cooling_unmet`
source for the need that no air conditioner meets.

## 7. 2024 replay: flows and conductor temperatures (`05_power_flow_and_conductor_temperature.py`)

**Injections.** Per bus and hour:

```
injection = metered transmission output (storage negative when charging)
          + interconnector flows
          + DG output
          − gross demand
```

**Residual.** Metered generation and modelled demand differ by 5% of transmission
generation on average (metering scope, embedded BM units, losses). The residual is shared
by transmission generators in proportion to their output (a distributed slack).

**Flows.** DC power flow with a PTDF matrix built from per-unit reactances on 100 MVA.

**HVDC.** The embedded links are represented by an equivalent reactance (AC emulation),
`x = k · 0.3 Ω/km · length / (400²/100)`. `k` is calibrated so that the Western link's mean
utilisation is 55%.

**Check.** PyPSA's own `n.lpf()` on the delivered network reproduces these flows to within
about 16 MW, the HVDC link losses.

**OFTO ratings.** 61 offshore transmission branches have published ratings below the
metered export of their wind farm, or lack a parallel circuit. Their `s_nom` is raised to
the replayed peak flow; the ETYS value is kept as `s_nom_etys` and the changes are listed
in `ofto_rating_fixes`.

## 8. Known limitations

* **Coordinates.** Straight routes between substation coordinates stand in for the real
  routes of the lines. Coordinates of some small sites are approximate (see
  `location_source`).
* **Conductors.** Inferred conductors are thermal equivalents. Ratings of terminal
  equipment are not published, so the DLR cap is an assumption.
* **Replay.** The DC replay ignores reactive power and losses. Its flows depend on metered
  dispatch (which includes balancing actions) and on the modelled spatial demand.
  Overloads of a few circuits in the replay point to local mapping or data gaps rather than
  real conditions.
* **Cooling.** Weakly identified in a cool year. The method extends directly to hot years
  by changing `year`.
* **Measured demand.** Only UKPN's East and South East areas are measured so far (9.0% of
  GB demand); 17 of UKPN's 32 regions fail the quality tests (mostly network switching
  to unmeasured substations, low coverage or net export). Measured shapes are scaled to FES annual energy; their sector split is
  modelled. Embedded generation behind the meters is estimated by regression.
* **Cooling need.** The degree-hour model and its parameters (balance points, solar factor,
  hours) are simple and configurable; they are not calibrated to measured cooling loads.
* **FES spatial data.** Sector splits (R/C/I) are FES estimates per GSP. Electric-heating
  locations use the FES winter-peak excess as a proxy.

## Sources

* NESO, *Electricity Ten Year Statement 2024*, Appendix B; *ETYS 2023 Appendix B*.
* NESO, *Future Energy Scenarios 2024*: Data Workbook (ED3, ES1) and Regional breakdown of
  FES 2024 data.
* NESO, Historic demand data 2024 (api.neso.energy).
* Elexon, BMRS Insights API: BM unit register and B1610 actual generation output per unit.
* Copernicus Climate Change Service, ERA5 hourly data on single levels (Hersbach et al.
  2020), via the NSF NCAR Research Data Archive copy on AWS.
* IEEE Std 738-2012, *Standard for Calculating the Current-Temperature Relationship of Bare
  Overhead Conductors*.
* CIGRE Technical Brochure 601 (2014), *Guide for thermal rating calculations of overhead
  lines*.
* ENA Engineering Recommendation P27, *Current rating guide for high voltage overhead
  lines*.
* Erbs, Klein and Duffie (1982), Solar Energy 28, 293–302.
* Ruhnau, Hirth and Praktiknjo (2019), *Time series of heat demand and heat pump efficiency
  for energy system modeling*, Scientific Data 6:189; When2Heat parameters (Zenodo
  10965295).
* BDEW standard load profiles (demandlib).
* DESNZ, *Energy Consumption in the UK 2025*, Annex 1.
* Allen et al. (1998), FAO Irrigation and Drainage Paper 56.
* Liang, Chen and Keshav (2026), *Heatwave-induced capacity bottlenecks in European
  electricity grids*, Nature Energy (GB demand temperature thresholds).
* UK Power Networks Open Data Portal (CC BY 4.0): grid transformer operational data
  (half-hourly), grid and primary sites, grid transformers, embedded capacity registers.
* NESO, GIS boundaries for GB Grid Supply Points (20251204).
* BEIS (2021), *Cooling in the UK*, Research Paper 2021/050 (AECOM, Delta-EE, University of
  Exeter).
* PyPSA-GB (MIT): substation coordinates, ETYS-derived mapping tables, Power Station
  Dictionary crosswalk, REPD/DUKES/TEC data files.
