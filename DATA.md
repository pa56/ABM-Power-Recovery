# Inputs

No data are distributed with this repository. The code expects the following inputs; where they are and how their
columns are called is set in `config.json` (template: `config.example.json`).

## 1. Historical outage tables (statistical analysis and decay model)

Two spreadsheets with one row per outage.

**Distribution-level table** (`data.distribution_table`; `data.distribution_skiprows` = number of rows above the
header row). Columns, with the key used in `columns.distribution`:

| Key | Content |
|---|---|
| `date`, `time` | Start of the outage (date as YYYYMMDD, time as HHMM). |
| `duration_min` | Duration in minutes. |
| `lat`, `lng` | Location. |
| `cause` | Cause category. |
| `detail` | Supplementary cause text. |
| `outage_level` | Level of the outage in the system. |
| `customers` | Number of customers affected. |

**Transmission-level table** (`data.transmission_table`, sheet `data.transmission_sheet`). Keys in
`columns.transmission`: `year`, `date`, `time`, `cause`, `detail`, `customers`, `duration_min`, `lat`, `lng`,
`est_lat`, `est_lng`. It is only loaded together with the distribution-level table; the analysis uses the
distribution-level table.

Filters applied by the scripts (as described in the manuscript): zero-duration records, the wildfire-related cause
category, planned outages and company-initiated outages are removed.

`filters.submodel_cause` is the cause category for which `e4_trajectory_chain.py` fits a separate decay model.

## 2. Outage layers of the earthquake events (ABM)

One point layer per event (`data.event_dir` + `data.event_files`), with one row per outage and these columns:

| Column | Content |
|---|---|
| `start_time`, `end_timest` | Start and end of the outage (parsed with `pandas.to_datetime`). |
| `lat`, `lng` | Location (used for the nearest road-network node and for great-circle distances). |
| `Customers` | Number of customers affected. |
| `Device` | Type of the failed device; the model gives priority to `Substation`, then `OCB`, then `RECLOSER`. |
| `PR` | Access class of the outage: 1 = normal, 2 = the first crew reaches the feeder about one day later. |
| feeder number (`columns.event.feeder_number`) | Integer feeder identifier; the drivers derive the feeder group from it. |
| device label (`columns.event.device_label`) | Text label of the device; labels ending in `columns.event.substation_suffix` are treated as substations (`F22` drivers only). |

Event codes used throughout: `N14`, `E10`, `H24` and `F22` stand for the Napa, Eureka, Humboldt and Ferndale
earthquakes of the manuscript.

`F22.first_outage_local_hour` is the local hour (0-23) of the first outage of the `F22` event; the summary
scripts use it to count restorations at night and after the third morning.

## 3. Road networks (ABM)

GraphML files of the drivable road network of each study area, created with OSMnx. Edges need `length`; if
`travel_time` is missing the drivers add edge speeds and travel times with OSMnx. For the three-event sweep the file
is passed with `--graph`. Three files are listed in `data.graphs`: the network of the `H24` study area (`H24`, used
by `p3b_abm_assignment.py`), and for `F22` the network with the river bridge (`F22_bridge`) and the same network
with the bridge removed (`F22_nobridge`).

`build_f22_graph_v2.py` shows how the `F22` network was assembled without downloading: from OSMnx cache files in
`data.osmnx_cache_dir`, cut to the extent of the outages plus 25 km. It writes the file listed as `F22_bridge`.
