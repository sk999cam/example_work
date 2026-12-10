# example_work

Example work from my PhD, "The Effective Modeling of Reverse Transition". Proprietary in-house code, notably the 3DNS solver, is confidential and not included. This repo mainly contains pre- and post-processing scripts, plus the reports and publications resulting from the work.

The repo holds two studies. Each folder follows the order of the work: pre-processing, running, post-processing.

| Folder | Study | Status |
|---|---|---|
| `study_1_flat_plate_trips/` | DNS of a tripped boundary layer under turbine-like acceleration | Published: paper and slides in this repo |
| `study_2_film_cooled/` | DNS, LES, IDDES and RANS of a film cooling hole | Paper in preparation: code only, no results |
| `paper/`, `presentations/`, `figures/` | Manuscript, slides and two result figures for study 1 | |

## Study 1: flat plate with trips

Film cooling holes on a high-pressure turbine blade perturb the suction-surface boundary layer and can trip it to turbulence. The strong acceleration on the same surface can reverse that trip. I use direct numerical simulation (DNS) of a flat plate to find out which effect wins.

The plate carries an idealised blade loading: the Mach number rises to 0.5 at peak suction (x = 0.6) and falls to 0.4 at exit. Spanwise-periodic hemispherical trips stand in for the coolant jets. Twelve cases vary the trip location (x = 0.2, 0.3, 0.45, giving acceleration parameter K = 4.46e-6, 3.32e-6, 2.30e-6 at the trip) and the trip radius (0.5, 0.33, 0.29, 0.25 of the inlet boundary layer thickness). A thirteenth case has no trip. Each grid has 9216 x 288 x 576 points.

![Imposed and achieved loading](figures/fig_Mis_K.svg)

*Isentropic Mach number and acceleration parameter along the plate, with the three trip locations (paper Fig. 5a).*

![Turbulent kinetic energy in the boundary layer](figures/fig_tke.png)

*Turbulent kinetic energy inside the boundary layer for the untripped case (top) and trips at x = 0.2, 0.3 and 0.45 (paper Fig. 8a).*

```
study_1_flat_plate_trips/
  common/              functions.py: shared library (file readers and writers, boundary layer
                       integrals, plotting defaults) and the SLURM job templates
  01_preprocessing/    design the loading, build the case, generate inlet turbulence
  02_running/          submit, restart and download DNS runs on the cluster
  03_postprocessing/   convergence checks, mean flow, spectra, unsteady wall data, visualisation
```

### 1. Pre-processing (`01_preprocessing/`)

| Script | Purpose |
|---|---|
| `distributions.py` | Builds the idealised Mach number distribution and the K distribution it implies, for a chosen peak location and Reynolds number. |
| `distributions_check.py` | Compares candidate loadings and marks the trip locations against K = 3e-6. |
| `make_case.py` | Writes a full case folder: grid, block dimensions, freestream boundary condition, inlet boundary layer, trip definition, solver input file, SLURM script. It is set up for the x = 0.2, r = 0.5 δ99 case. |
| `bl_calc.py` | Solves the Blasius equation and scales the profile to a target momentum thickness. |
| `make_turbulence.py` | Sizes the synthetic turbulence box from the grid and writes the input for the inlet turbulence generator. |
| `view_turb.py` | Interactive slice viewer for the generated turbulence box. |
| `interp_flow.py`, `interp_flow_chunked.py` | Interpolate a converged coarse solution onto a finer grid to start the next run. |
| `double_domain.py` | Repeats a flow field in span to widen the domain. |

### 2. Running (`02_running/`)

| Script | Purpose |
|---|---|
| `run_cases.sh` | Chains up to 15 restarts of one case. It backs up the restart files, submits the job, polls the log, and reports finished, failed or stalled jobs. |
| `download_files.sh` | Pulls time-averaged files, wall snapshots, probes and text inputs from the cluster, skipping files already present. |
| `../common/slurm_templates/` | Job templates for Isambard 3 and ARCHER2. `make_case.py` fills in the node and task counts. |

The runs behind the paper used Isambard 3.

### 3. Post-processing (`03_postprocessing/`)

| Folder | Script | Purpose |
|---|---|---|
| `1_convergence_and_resolution/` | `check_conv.py` | Loss at domain exit against averaging time, the statistical convergence test. |
| | `grid_resolution.py` | Grid spacing over Kolmogorov length and resolved entropy generation (Fig. 4). |
| `2_mean_flow/` | `process_means.py` | Reduces the time-averaged solver output to one pickle per case. The plotting scripts read these pickles. |
| | `GPPS_Plots.py` | Paper figures: loading and K (Fig. 5), boundary layer integral properties (Fig. 7), tke and production contours (Fig. 8, 12), integrated tke and its components (Fig. 9, 10). |
| | `plot_flowfield_means.py` | Trip size comparison (Fig. 13) and the seminar figures. |
| | `blayer_profiles.py` | Wall-normal profiles at chosen stations. |
| `3_spectra/` | `ZFFT.py` | Spanwise spectra of v' along the plate (Fig. 11). |
| `4_unsteady_wall_data/` | `plot_ucu_cf.py` | Instantaneous skin friction from wall snapshots, and the separation bubble location in each snapshot. |
| | `plot_tke_snapshots.py` | Near-wall tke snapshots (Fig. 14). |
| | `plot_bub_intermittancy.py` | Probability of separation against streamwise position (Fig. 16). |
| | `st_diagrams_otsu.py`, `st_diagrams_otsu_notrip.py` | Space-time diagrams with Otsu thresholding to separate turbulent spots from laminar flow. |
| `5_visualisation/` | `Q_crit.py` | Q-criterion on the stretched grid. |
| | `export_to_paraview.py` | Writes a 3D snapshot to VTK for ParaView. |
| | `plot_flow_lr.py` | Slices through a low-resolution snapshot, with a NaN check. |

### Paper and presentations

| File | Content |
|---|---|
| `paper/GPPS-TC-2026-0005_proceedings.pdf` | "The Effect of Discrete Perturbations on Boundary Layer Transition in HP Turbines", Proceedings of the Global Power and Propulsion Society, GPPS Montreal26, September 2026. Proceedings version, licensed CC BY-NC-ND 4.0. |
| `presentations/2026-09_GPPS_TC_presentation.pdf` | Conference slides for the paper. |
| `presentations/2026-01_Whittle_Seminar.pdf` | Whittle Laboratory seminar, January 2026: the trip study, with early work on vortex structures. |
| `presentations/2024-11_Whittle_Seminar.pdf` | Whittle Laboratory seminar, November 2024: motivation and the first constant-K simulations. |

## Study 2: film cooling hole

Study 1 replaced the coolant jet with a solid trip. Study 2 simulates the jet itself: a shaped cooling hole fed from a plenum, blowing into a flat-plate boundary layer with freestream turbulence. The same geometry runs at several levels of modelling (RANS, IDDES, LES, and DNS on three meshes of about 50, 100 and 193 million points) so that the models can be compared with the DNS point by point.

**This folder has no results.** The study feeds a paper in preparation, so the figures, tables, findings and write-up stay out of the repo until that paper is published. I also removed result values from the script comments. The code shows the method.

See `study_2_film_cooled/README.md` for the script list. The stages are:

| Folder | Stage |
|---|---|
| `01_meshing/` | Pointwise Glyph scripts build the multi-block structured mesh around the hole. Python tools size the blocks, set point counts, coarsen the mesh into a family, and remove spacing jumps at block interfaces. |
| `02_rans_precursor/` | STAR-CCM+ macros set up, run and export the RANS and IDDES cases on the same mesh. The RANS solution starts the DNS. |
| `03_dns_setup_and_running/` | Converts the mesh and the RANS field into a DNS case, generates inlet turbulence, defines the statistics and samplers, and moves runs to and from three clusters. Includes the scaling study scripts. |
| `04_postprocessing/` | Readers for the solver output, run checks, mean fields and budgets, probe spectra, SPOD and multi-resolution DMD of near-wall snapshots, two-point correlation lengths, vortex identification and rendering. |

## Using the scripts

These are research scripts. The case paths point to my data stores (`/mnt/Tank/...`, `/mnt/Elements/...`). You need the solver and its output to run them, so read them as a record of method.

Study 1 scripts set the case at the top of the file and import the shared library with `from functions import *`:

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/study_1_flat_plate_trips/common
python study_1_flat_plate_trips/01_preprocessing/make_case.py
```

Study 2 scripts take arguments; each docstring gives the usage line.

## Left out

- The DNS solvers, their source, binaries and module files.
- Other in-house tools: the compressible Blasius solver that `write_inlet_bl` calls, the synthetic inlet turbulence generator, the MATLAB pre- and post-processing library, and `fd_ops`, the Python copy of the solver's derivative operators that some study 2 scripts import.
- Results, findings and write-up of study 2.
- Simulation data. One case holds several hundred gigabytes.
