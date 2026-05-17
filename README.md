# Convergent Cross Mapping of Daily SST and Z500

This repository contains the Convergent Cross Mapping (CCM) code used to test for directional ocean-to-atmosphere coupling in:

> Murphy, V., Yaniv, R., Lembo, V., Bordoni, S., & Hochman, A. (2026). North Atlantic SST drives sub-seasonal variability and predictability of the large-scale circulation. *npj Climate and Atmospheric Science* (under review).

The script reproduces all panels of Figure 1 in the manuscript (CCM library-size convergence, cross-map lag dependence, and the parameter-space asymmetry).

## What this code does

For two coupled time series X and Y, CCM (Sugihara et al. 2012) tests whether X causally drives Y by attractor manifold reconstruction. If X drives Y, then X's dynamics are embedded in the manifold of Y, and the time series of X can be reconstructed from M_Y. We denote the cross-map skill of predicting X from M_Y as ρ(X | M_Y). A positive asymmetry Δρ = ρ(X | M_Y) − ρ(Y | M_X) that emerges with library size is the signature of X causally driving Y.

Specifically, the script:

1. Loads daily NetCDF files of SST and Z500 anomalies over the North Atlantic
2. Builds spatial embeddings (lat/lon grid points as embedding dimensions)
3. Performs library-size convergence CCM at $E=3$, $\tau=1$ across $L = 100$ to $20{,}000$ days (Figure 1a)
4. Performs the cross-map lag sweep at $L = 20{,}000$, $E = 3$, $\tau = 1$ across $\ell = 0$–$30$ days (Figure 1b)
5. Saves all numerical results to CSV and JSON
6. Produces the figures used in the manuscript

The full $(E, \tau)$ parameter sweep that produces Figure 1c and Supplementary Figure S1 is performed by running the same analysis across the parameter grid; the relevant configuration is documented in the manuscript Methods.

## Figure-by-figure mapping

| Manuscript figure | Function called | Output file |
|---|---|---|
| Figure 1a (convergence) | `SimpleCCM.plot_ccm_results()` | `ccm_convergence.png`, `ccm_convergence_density.png` |
| Figure 1b (lag sweep) | `SimpleCCM.lag_sweep()` + plot block in `run_real_ccm_analysis()` | `ccm_rho_vs_lag.png` |
| Figure 1c (τ sweep) | Driven externally — re-run `run_real_ccm_analysis(...)` across `(E, τ)` parameter grid | `north_atlantic_*_lag_sweep.csv` per configuration |
| Supplementary Figure S1 (heat map) | Aggregate of all $(E, \tau)$ sweep outputs | (post-processed externally) |

The Sugihara schematic figure (`ccm_schematic.png`) produced by `SimpleCCM.plot_sugihara_schematic()` is for didactic illustration and is not used in the manuscript.

## Inputs

The script expects two NetCDF files:

**Input 1: Daily SST (default name `sst_daily_1950_2024.nc`)**

| Variable | Description | Units |
|----------|-------------|-------|
| `sst` | Daily sea surface temperature, dims (time, latitude, longitude) | K or °C |

The default analysis region is the North Atlantic: 0–65°N, 80°W–5°W.

**Input 2: Daily Z500 anomalies (default name `processed_z500_80W_45E_detrended_1deg.nc`)**

| Variable | Description | Units |
|----------|-------------|-------|
| `z500` | Daily 500 hPa geopotential height anomalies, detrended, regridded to 1°×1°, dims (time, latitude, longitude) | m or m² s⁻² |

Both files must have aligned `time` dimensions covering the same daily range (1950–2024 in our analysis).

## Reproducing the input data

Neither input file is deposited with this repository. The raw data is publicly available:

- **SST:** [HadISST](https://www.metoffice.gov.uk/hadobs/hadisst/) (monthly) or [ERA5 SST](https://cds.climate.copernicus.eu/) from the Copernicus Climate Data Store (daily). The CCM analysis in the manuscript uses daily ERA5 SST regridded to 1°.
- **Z500:** [ERA5](https://cds.climate.copernicus.eu/) 500 hPa geopotential, accessed via the Copernicus Climate Data Store. The `processed_z500_*` file is constructed by daily-averaging the hourly ERA5 fields, then detrending and regridding to 1°.

The preprocessing pipeline is being deposited as a separate repository (forthcoming).

## Outputs

Written to the directory specified by `--out`:

- `ccm_convergence.png` — library-size convergence (Figure 1a)
- `ccm_convergence_density.png` — density-style alternative of Figure 1a
- `ccm_schematic.png` — Sugihara-style schematic of phase-space embedding (didactic only)
- `ccm_rho_vs_lag.png` — cross-map lag dependence (Figure 1b)
- `north_atlantic_*.csv` — numerical CCM results (forward and reverse cross-map skills, lag sweeps)
- `north_atlantic_*.json` — analysis summary and metadata

## Requirements

- Python 3.9 or higher
- numpy
- pandas
- xarray
- matplotlib
- scipy
- scikit-learn
- tqdm
- netCDF4

See [`requirements.txt`](requirements.txt) for tested versions.

## Usage

Default paths:

```bash
python ccm_analysis_01.py
```

Custom paths and parameters:

```bash
python ccm_analysis_01.py \
    --sst /path/to/sst_daily.nc \
    --z500 /path/to/z500_daily.nc \
    --out my_ccm_output \
    --E 3 \
    --tau 1 \
    --max-lag 30 \
    --n-realizations 30
```

To reproduce the full parameter sweep used for Figure 1c and Supplementary Figure S1, run the script repeatedly across the 15 embedding dimensions and 8 time-delay steps documented in the manuscript Methods, and aggregate the resulting CSV outputs.

## Method

CCM is implemented following Sugihara et al. (2012). For each library size $L$:

1. A library of length $L$ is randomly sampled from the time-delay-embedded manifold of variable $Y$
2. The $k$ nearest neighbours of each query point are found in the library (default $k = E + 1$)
3. Simplex projection is used to predict the corresponding values of variable $X$
4. The Pearson correlation $\rho$ between predicted and observed $X$ is the cross-map skill
5. The procedure is repeated across multiple bootstrap realisations to obtain a distribution of $\rho$
6. Convergence with increasing $L$ is the diagnostic of directional coupling

Statistical significance of the asymmetry $\Delta\rho$ is assessed by two-sided Wilcoxon signed-rank tests across bootstrap realisations, with Bonferroni correction across the 120 $(E, \tau)$ parameter combinations tested in the full sweep.

## Citation

If you use this code, please cite the associated paper (above) and the code DOI (Zenodo, to be added once published).

## License

MIT — see [`LICENSE`](LICENSE).

## Contact

Victor Murphy
victor.murphy@mail.huji.ac.il
ORCID: [0009-0003-8811-2276](https://orcid.org/0009-0003-8811-2276)
The Hebrew University of Jerusalem

## References

Sugihara, G., May, R., Ye, H., Hsieh, C.-h., Deyle, E., Fogarty, M., & Munch, S. (2012). Detecting causality in complex ecosystems. *Science*, **338**(6106), 496–500. https://doi.org/10.1126/science.1227079

Takens, F. (1981). Detecting strange attractors in turbulence. In *Dynamical Systems and Turbulence, Warwick 1980* (pp. 366–381). Springer.
