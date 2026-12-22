# Rain retention in the root zone: event tables and code

Code and derived data for the manuscript

> El-Naggar, A.G. A state-dependent retention curve for rainfall stored in the root zone, tested across open soil moisture networks. Manuscript submitted for publication.

Archived at Zenodo: https://doi.org/10.5281/zenodo.25521723 (this DOI covers all versions).

The study measures how much of each rain event is retained in the root zone (0–100 cm and 0–50 cm) at stations of the U.S. Climate Reference Network (USCRN) and the International Soil Moisture Network (ISMN), fits a two-parameter retention curve scaled by the storage deficit before the rain, compares it with effective rainfall formulas and machine-learning benchmarks, and applies it without refitting to two irrigated sites.

## Retention curve

```
R = D * x / (1 + x^n)^(1/n),   x = max(P - k * ET0w, 0) / D
```

`R` storage gain two dry days after the event (mm), `P` event rainfall (mm), `D` storage deficit before the event (mm), `ET0w` reference evapotranspiration of the event window (mm). Fitted values: `n = 1.57`, `k = 0.59` for 0–100 cm; `n = 1.25`, `k = 0.53` for 0–50 cm.

## Folders

| Folder | Content |
|---|---|
| `preprocessing/` | Daily station tables from the NOAA USCRN files and the ISMN archive; event definition (steps 00 to 09) |
| `analysis/` | Final analysis: cross-validation by station, forms of the curve, benchmarks, LSTM, monthly formulas, nested selection of the form, station diagnosis, local storage capacity (steps 11c to 24). `ANALYSIS_PLAN.md` is the plan that was fixed before the final runs, with the deviations noted |
| `irrigated_sites/` | Application without refitting to pivot-irrigated plots in New Zealand (step 30) and to the Bushland, Texas, weighing lysimeters (step 40) |
| `figures/` | Scripts for Figs. 1 to 3 and 5 to 7 (`16_figures_a.py`, `16_figures_b.py`, `25_figure7_irrigated.py`); Fig. 4 is made by `analysis/17_lstm_collect.py` |
| `results/` | Event tables, station tables and result files behind every number, table and figure of the manuscript |

## Results files

| File | Content |
|---|---|
| `results/0-100cm/events_final.csv.gz` | 72,254 rain events at 255 stations, 0–100 cm |
| `results/0-50cm/events_final.csv.gz` | 97,700 rain events at 333 stations, 0–50 cm |
| `results/*/per_station.csv` | Station list with coordinates, network, number of events and skill |
| `results/*/monthly.csv` | Station-months used for the comparison with the CROPWAT, TR-21 and FAO/AGLW formulas |
| `results/*/results_*.json` | Skill scores, parameters and confidence intervals |
| `results/0-100cm/lstm/` | Training logs and configuration search of the LSTM benchmark |
| `results/irrigated/` | Event tables and scores of the two irrigated sites |
| `results/stations/` | Skill by station, no-response share, soil texture; tests of the storage capacity of the sensor-free version |

Main columns of the event tables (all depths in mm):

| Column | Meaning |
|---|---|
| `station`, `net`, `lon`, `lat` | Station (network:name), network, coordinates |
| `start`, `end`, `ndays` | First and last rain day of the event, number of days |
| `P`, `Pmax` | Event rainfall and largest daily rainfall |
| `ET` | Reference evapotranspiration (Hargreaves–Samani) from the first rain day to the reading day |
| `S0`, `S1` | Storage on the day before the event and on the second dry day after it |
| `Sfc`, `range` | Upper storage limit of the station and storage range |
| `D` | Storage deficit before the event (`Sfc - S0`) |
| `Dm` | Deficit simulated by the daily water balance (no soil sensor) |
| `Db` | Deficit read one day earlier (check on shared measurement error) |
| `Rs` | Storage gain limited to 0..P (primary target) |
| `R` | Storage gain plus reference evapotranspiration of the window, limited to 0..P (FAO-25 form) |
| `fold` | Station fold of the cross-validation (0 to 4) |
| `f_*`, `L_me_*`, `L_wa_*`, `lstm_*` | Predictions for stations left out of fitting: benchmarks, forms of the curve with measured deficit (`L_me_`) and with simulated deficit (`L_wa_`), LSTM |

The two tables in `results/irrigated/` use the same quantities with site-specific names: water input (`P` in the New Zealand table, `W` in the Bushland table) is rainfall plus irrigation, `R` is the storage gain, `pred` or `curve100` the retention curve without refitting, `fixed` the fixed share, and `loss_only` a rule without the deficit (water input minus *k* times reference evapotranspiration). `kind` separates events with rain only, irrigation only, and both. `results_nz_plot_labels_as_archived.json` gives the New Zealand scores when the archived treatment labels of the plots are used instead of the assignment by wetting dates.

Other columns are intermediate values of earlier steps; their definitions are in the scripts.

## Running the code

Python 3.11 or later; packages in `requirements.txt`. Each script states its inputs and outputs in its first lines and takes its paths as command-line arguments. The figure scripts run from the `figures/` folder on the files in `results/`; Fig. 2 also needs the daily station table produced by the preprocessing steps.

The raw station data are not redistributed here. They are available from the providers:

- USCRN daily files: NOAA National Centers for Environmental Information, https://www.ncei.noaa.gov/access/crn/
- ISMN archive: https://ismn.earth (free registration)
- Bushland, Texas, lysimeter water balance data sets: USDA Ag Data Commons, DOIs 10.15482/USDA.ADC/1526334, 1526370, 1527917, 1528081 and 1528713
- New Zealand trial data: from the author on request until their publication as a data set

## Licence

Code: MIT licence (`LICENSE`). Derived tables in `results/`: Creative Commons Attribution 4.0 (`LICENSE-DATA.md`). The terms of the original data providers apply to the underlying observations. The coastline file in `figures/ext/` is from Natural Earth (public domain).

## Contact

Ahmed G. El-Naggar, IHE Delft Institute for Water Education, Delft, the Netherlands.
