# Naryn snow hydrology (Kazakh Altai, East Kazakhstan)

Code and result tables for two articles prepared for the *Scientific Journal of Astana IT University*:

1. **Spatial discretization and precipitation correction in physically based snowpack modelling**
   (Kanat B., Sailaubayeva N., Rakhimzhanova A.) — folder `snowpack_sntherm/`.
2. **Added value of process-based hydrological features for neural network streamflow modelling**
   (Sailaubayeva N., Kanat B., Rakhimzhanova A.) — folder `hecms_lstm/`.

Study area: Naryn (Ulken Naryn) River catchment above the Kazhydromet Yubileynoe gauge (No. 11117), about 1350 km².

## Structure
| Folder | Content |
|---|---|
| `snowpack_sntherm/scripts` | ERA5-Land forcing per elevation zone / 0.1° cell, SNTHERM runs, MODIS MOD10A1 processing, Budyko–Fu precipitation correction, factorial evaluation, warming scenarios |
| `snowpack_sntherm/results` | Evaluation metrics against MODIS, factorial effects, seasonal errors, mass-balance check, warming response per cell |
| `hecms_lstm/scripts` | DEM-based sub-basins and response units, HEC-HMS project generation and calibration, LSTM/XGBoost ablation (M1–M4), evaluation |
| `hecms_lstm/results` | Test metrics per model and seed, factorial effects, seasonal flood errors, HEC-HMS performance, water balance, MODIS check |
| `figures` | Script and 600 dpi figures (Times-compatible 8 pt labels) |

## Data
Input data are not redistributed here:
- ERA5-Land — Copernicus Climate Data Store, https://doi.org/10.24381/cds.e2161bac
- Copernicus GLO-30 DEM — https://doi.org/10.5270/ESA-c5d3d65
- MODIS/Terra MOD10A1 v6.1 — NSIDC, https://doi.org/10.5067/MODIS/MOD10A1.061
- Daily discharge and water level at Yubileynoe — Kazhydromet (available on request from Kazhydromet).

Models: SNTHERM89.rev4 (U.S. Army CRREL), HEC-HMS 4.13 (U.S. Army Corps of Engineers), PyTorch, XGBoost.
Scripts use absolute paths of the original working environment; adjust paths before running.

## License
MIT
