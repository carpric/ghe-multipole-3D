# Three-dimensional transient multipole expansion for ground heat exchangers under groundwater flow

This repository contains the implementation and verification data for the method described in the [manuscript by Carlos Prieto (2026, PDF)](manuscript/Prieto-2026-3D-Multipoles.pdf).

The three-dimensional model calculates the fluid temperature and heat transfer rate along each pipe of a single or parallel U-tube ground heat exchanger. For a prescribed load at the borehole head, it determines how heat diffusion beyond the two ends of the borehole affects the return temperature, with or without steady horizontal groundwater flow.

The transient multipole expansion of the borehole cross-section is extended along the depth to account for axial conduction in the grout and ground. The calculations follow the fluid from its first circulation through 25 years of operation. For seasonal loads, a validity map gives the range of annual thermal imbalances for which neglecting end effects changes the return temperature by at most 0.10 K throughout the design period.

The semi-analytical solution uses circular heat potentials in the grout and radial spectral functions in the ground. The wall and end-face fluxes are determined by continuity of temperature. The fluid energy balance is integrated along each U-tube, with an ideal bend. The code truncates the expansions, evaluates integrals and solves for the coupled coefficients on successive time intervals. The finite-element (FE) calculations provide an independent check.

## Run a new exchanger

Use Python 3.11 and a C++17 compiler available as `c++`. The radial series is compiled in a temporary directory when needed. Run the commands below from the repository root. No installation of the project itself is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run_case.py examples/single-u.json
python run_case.py examples/parallel-u.json
```

Copy either [single U-tube](examples/single-u.json) or [two parallel U-tubes](examples/parallel-u.json) to a new JSON file and change the inputs. Run `python run_case.py my-case.json --out results/my-case`. Each case computes a step response through 25 years from a uniform initial temperature. It can run without the reference files, the experimental workbook or an FE installation.

- Enter pipe centers in meters relative to the borehole axis. Consecutive pairs give the descending and ascending legs of each branch. Groundwater flows in the positive x direction.
- `Pe` is the Péclet number based on borehole radius and the thermal advection velocity. Use zero for conduction. The examples cover a single U-tube and two parallel branches. Branch fractions are positive, sum to one and must admit a common travel time increment.
- `flow_kg_s` is the total mass flow rate. Specify the resistance of each pipe per unit length in `pipe_resistance_mK_W`. It is held fixed when the flow changes.
- `heat_W_m` is positive for injection and negative for extraction. The total input is the active length multiplied by this value. `ends` selects either `finite` or `insulated`. In the latter case the upper and lower planes are insulated across their entire extent.

Each output directory contains the input record and `intervals.csv`. Temperatures and heat rates are **means over each interval**, bounded by `start_s` and `end_s`. The mixed return and supply temperatures are in °C. Branch, return and wall rises are relative to the initial temperature and expressed in K. `q0_mean` is the mean heat transfer rate per unit length of the first pipe in W/m. `q0_64mm` is the corresponding average over the last 64 mm next to the bend. Pipe and branch indices start at zero. The two end-face rates, `top_W` and `base_W`, are positive out of the grout.

## Reproduce the results

```sh
python reproduce.py replay
python reproduce.py solve --jobs 2
```

**Replay** recomputes the comparisons and seven numerical plots from saved temperature and heat-rate histories. **Solve** recomputes the heat potentials, fluid temperatures and axial profiles before comparing them with saved FE histories. Both commands check the computed tables against the reference values. Use the Beier workbook to include the laboratory comparisons and two additional plots.

The output is written under `results/replay/` or `results/solve/`. The paths below are relative to the selected output directory. Choose a new `--out` directory after changing numerical settings. Completed cases and kernel tables are reused when resuming a calculation. Use `--no-plots` for tables alone or `--tex` for the manuscript typography with a local LaTeX installation, Latin Modern and AMS math fonts. The borehole schematic is separate from the computed plots.

| Calculation | Main results | Plots in `figures/` |
| --- | --- | --- |
| Travel times, return temperature jumps and continuous injection | `circulation/arrivals.csv`, `front.csv`, `history.csv` | `circulation.pdf`, `duration.pdf` |
| Heat transfer through the ends and near the bend | `depth/end_flux.csv`, `sensitivity.csv`, `seasonal/mesh_steps.csv` | `constant.pdf`, `depth.pdf` |
| Parallel circuits under a common supply temperature | `depth/branches.csv` | `duration.pdf` |
| Seasonal loads and the effect of axial grout conduction | `seasonal/seasonal.csv`, `grout.csv`, `grout_crossing.csv` | `season.pdf`, `years.pdf` |
| Limits on annual imbalance and comparison with a moving finite line source | `seasonal/intervals.csv`, `MFLS.csv` | `validity.pdf` |
| Spectral, time and spatial resolution checks | `seasonal/shift.csv`, `refinement.csv`, `direct.csv`, `fe/sensitivity.csv` | |
| Variable circulation and heater storage in the sandbox | `sandbox/comparison.csv`, `energy.csv`, `lab_history.csv` | `beier.pdf`, `sand.pdf` |

### Interpretation

The seasonal study combines six active lengths from 50 to 300 m, eight Péclet numbers from 0 to 1, seven annual imbalances and four design periods. Annual imbalance is net injection divided by the sum of injected and extracted energy magnitudes. The mean absolute load is 14 W/m. The criterion is the largest absolute difference in mixed return temperature between insulated and finite ends **over the entire design period**. The admissible imbalance limits apply to the specified geometry, properties, load history and tolerance.

For a tolerance of 0.10 K, the counts meeting the criterion are 227, 216, 214 and 211 of 336 at 10, 15, 20 and 25 years, respectively. The FE calculation gives the same classifications. The moving finite line source predicts a wall temperature. Its comparison with the return-temperature criterion is restricted to the stated load cases.

Flow fraction and heat fraction can differ. At 4 kW in conduction, the branch carrying 35% of the flow transfers about 1,587 W after 25 years. The power is calculated from its heat capacity rate and temperature drop.

### Laboratory experiment

The [Beier et al. experiment](https://doi.org/10.1016/j.geothermics.2010.12.007) uses the [property estimates of Naldi et al.](https://doi.org/10.3390/en14041149). Supply the original `data_bhe.xls` separately. The workbook contains the sheets `TRT degC` and `sand thermistors deg C`. The measured power and circulation rate drive the computation. Temperature errors use the available observations at their recorded times.

```sh
python reproduce.py beier --workbook /path/to/data_bhe.xls
python reproduce.py replay --workbook /path/to/data_bhe.xls --tex
```

The first command recomputes the experiment at two resolutions and repeats it at the mean circulation rate. The second uses saved predictions. The full-record RMS differences from the measured inlet and outlet temperatures are 0.072 and 0.077 K, respectively. Placing the workbook at `data/data_bhe.xls` also enables this study for `solve` and `replay`. Keep the generated measurement histories local.

### Independent FE verification

The optional environment includes DOLFINx, Gmsh and a real-valued PETSc build. Run the FE calculations in a single process. The verification code assembles its own cross-sectional weak forms on fitted meshes, reduces the transverse system using FE responses, then couples the axial and fluid equations. It does not import the multipole solver.

```sh
conda env create -f environment-fe.yml
conda activate ghe-multipole-3d-fe
python reproduce.py solve --fresh-fe --out results/independent
```

Add `--workbook /path/to/data_bhe.xls` to include the laboratory experiment. To run just one FE case, use `python -m verification.experiment 100 0 c 1 0 1`. This specifies length, Péclet number, mesh, fraction of axial grout conduction retained, insulated-end flag and time refinement. The output goes to `results/fe/`. Mesh generation and linear algebra libraries can affect the last digits. A failed numerical check leaves the output tables available for inspection.

## Code and data

- [multipole3d](multipole3d/) contains the heat potentials, spectral measure, axial functions and fluid paths.
- [sandbox](sandbox/) treats the insulated experimental apparatus, aluminum sleeve and external heater.
- [studies](studies/) defines the loads, comparisons, validity map and plot generation.
- [verification](verification/) implements the independent FE reference.
- [reference](reference/) contains computed histories and expected numerical results. The solver can compute a new case without this directory.

Please cite the software using [CITATION.cff](CITATION.cff). The [MIT license](LICENSE) applies only to the software and its documentation. The experimental workbook is distributed separately by its authors.
