# Study 2: film cooling hole

Scale-resolving simulation of a shaped film cooling hole on a flat plate. The same geometry runs as RANS, IDDES, LES and DNS (three meshes of about 50, 100 and 193 million points), with matching boundary conditions, so that the models can be compared with the DNS.

## No results here

The study feeds a paper in preparation. Figures, tables, findings, notes and the write-up stay out of the repo until that paper is published. I removed result values from the script comments and left out the analysis scripts that implement the paper's main comparison. The scripts below show how I built the meshes, ran the cases and reduced the data.

## 1. Meshing (`01_meshing/`)

| Folder | Content |
|---|---|
| `pointwise/blocking/` | Glyph scripts that build the block layout around the hole from an optimised block file, and split the collar and intersection curves. |
| `pointwise/butterfly/` | Glyph scripts for the O-grid inside the hole and its junction with the plate blocks. |
| `pointwise/dimensioning/` | Glyph scripts that read and apply point counts and wall spacings to every connector. |
| `pointwise/extrude/` | Glyph scripts that extrude the plate blocks and set the wall-normal distribution. |
| `python/blocking/` | Block layout optimiser (skew and size), with GUIs to inspect and edit the layout. |
| `python/dimensioning/` | Point-count model for the whole mesh, friction velocity estimate for wall spacing, load balance estimate. |
| `python/coarsening/` | Tool that resamples the fine mesh into coarser members of the same family and checks the 1-to-1 interfaces. `coarsen/` is its package. |
| `python/patching/` | Finds first-cell spacing jumps across block interfaces and moves interior points to remove them. |

## 2. RANS and IDDES precursor (`02_rans_precursor/`)

| Folder | Content |
|---|---|
| `macros/` | STAR-CCM+ Java macros: import the CGNS mesh, set regions, periodicity, physics and boundaries, tune the plenum pressure to the target blowing ratio, switch to unsteady and IDDES, map a solution between meshes, export fields and histories. `setup_case.sh` chains them. |
| `python/` | Blasius inlet profile, convergence histories, boundary layer post-processing, run comparison, and the interpolation of a DNS field back onto the STAR mesh. |

## 3. DNS setup and running (`03_dns_setup_and_running/`)

| Folder | Content |
|---|---|
| `case_setup/` | `make_dns_case.py` turns a CGNS mesh into a solver case: grid files, input deck, boundary files, domain decomposition, job script. `rans_to_dns.py` and `dns_to_dns.py` build the starting field. The `make_tke_*`, `make_slabs.py` and `make_*_ext.py` scripts define the statistics, probes, planes and snapshot volumes. |
| `inflow_turbulence/` | Builds the synthetic freestream turbulence box and checks it against the target at the inlet. |
| `cluster/` | Upload and download scripts for CSD3, ARCHER2 and MareNostrum 5, and the job scripts of one case. |
| `scaling/` | Generates the strong-scaling cases, collects the timings and plots them. |

## 4. Post-processing (`04_postprocessing/`)

| Folder | Content |
|---|---|
| `io/` | Readers for the statistics, restart and sampler files; a worker pool with a memory budget; plane sampling. |
| `run_checks/` | Checks of a downloaded run (mass balance, restart consistency, statistics), comparison of two runs, grid spacing over Kolmogorov length by region. |
| `fields_and_statistics/` | Monitor and probe histories, probe spectra, mean fields, boundary layer development, counter-rotating vortex pair, turbulent kinetic energy budget, length and time scales, plane movies. |
| `modal_analysis/` | Snapshot reader, SPOD, multi-resolution DMD, and integral lengths from two-point correlations. |
| `vortex_visualisation/` | Q-criterion and Rortex fields from snapshots and from the mean, with ParaView rendering to frames and video. |

## Notes

- The scripts import each other across these folders. In the working tree they sat in fewer directories, so add the folders you need to `PYTHONPATH`.
- Several post-processing scripts import `fd_ops` or `fd_ops_f`. That module copies the solver's derivative operators and is not in the repo.
- Cluster account codes, user names and project paths are placeholders.
