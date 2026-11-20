## Authors
- Prateek Arora
- Kexun Li
- Luis Ceferino

# Power-outage recovery after earthquakes: analysis and agent-based model

Code for the manuscript on modelling the recovery of power outages (statistical analysis of historical outages, an
exponential decay model of blackout recovery, and an agent-based model (ABM) of repair crews applied to four
earthquake events).

**The outage data are not part of this repository.** They were provided by the utility under a non-disclosure
agreement and cannot be shared. The repository contains code and documentation only: no data, no per-outage
results, no coordinates, no names of columns or files of the original data. To run the code you need your own data
in the layout described in `docs/DATA.md`.

## Citation

If you use this code in your research, please cite:

Arora, P., et al. (2026). Modeling Post-Earthquake Power Recovery through Agent-Based Reconstruction of California Events.

## License

This project is licensed under the MIT License.

## Contents

|---|---|
| `src/abm.py` | The agent-based model (`OutageSimulation`), unchanged from the version used for the manuscript. |
| `src/abm_night.py` | The same model with one addition: a chosen subset of the crews works at night. |

## Setup

Python 3.12.14 was used (3.12 or later is required). Package versions used for the manuscript are listed in
`requirements.txt`.

## The model in brief

`OutageSimulation(outage_gdf, num_crews, graph, crews_work_at_night=True, share_crew=False)` simulates the repair
of a set of outages by `num_crews` crews on a road network (a NetworkX graph loaded from GraphML, built with OSMnx).

- Outages are grouped by feeder. Feeder groups are clustered by road-network distance (DBSCAN, then merged until
  the number of clusters equals the number of crews) and each cluster is assigned to one crew.
- Within its queue a crew repairs higher-priority devices first and otherwise the nearest outage.
- With `share_crew=True` an idle crew may take the nearest active outage of another crew.
- With `crews_work_at_night=False` crews stop between 22:00 and 07:00.
- Random inputs: mobilisation time of the first job, repair time, and the delay before the first crew arrives on a
  feeder (drawn from uniform distributions; see the source). `numpy.random.seed(seed)` is set before each run, so
  a run is reproducible for the same package versions.

The model file was written for pandas 2. The drivers apply a small compatibility patch (`Timestamp.round`) at run
time so that the unchanged model also runs under pandas 3.

## Limitations
- Road networks are read from local GraphML files; the scripts never download anything.
