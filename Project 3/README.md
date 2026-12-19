# Team F · MTH321 Project 3
## Can a one-dimensional wave explain the Tohoku arrivals?

The experiment compares the first two consecutive whole UTC minutes at or above 0.10 m with DART measurements on 11 March 2011. It reports the **first** of the pair. All times below are UTC. The target is an absolute timing residual of at most 180 s. Measurements, observations reconstructed from pressure and tide, exact solutions and discretised solutions are kept distinct.

[Integration plan and links to the pilot](docs/upgrade.md) · [Data sources and terms](code/data/README.md)

## Reproduce the study

From the repository root, run `cd "Project 3"`. In this directory, use CPython 3.12. The reference run used 3.12.16 on Linux. Create a virtual environment with `python -m venv .venv` and activate it with `source .venv/bin/activate` on macOS/Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run

```sh
python -m pip install -r requirements.txt
python code/tests.py
python code/run_all.py
```

The second command runs 10 unit tests without using saved results. The last command includes those tests, recomputes the study and checks 20 conditions. It needs no internet, display, TeX installation or video encoder. Run with assertions enabled. The reference run took about 20 s, depending on hardware. NumPy, SciPy, Matplotlib and Pillow versions are pinned in `requirements.txt`. The small random audit uses NumPy seed 42.

The separate course ZIP contains a worked run. This repository generates `code/results/` locally and excludes it from version control. The driver builds a temporary directory, checks the new outputs and then replaces its result files. The driver ignores previously saved results as inputs. It leaves any unrelated files alone. See `verification.json`, `independent.txt` and `SHA256SUMS` in the results directory. On Linux, verify the generated results there with `sha256sum -c SHA256SUMS`. Rendering, line endings and floating-point roundoff can depend on the machine. Compare numerical columns and detector decisions across platforms.

## Results to look for

| Station | Observed | Constant depth, exact | Residual | ETOPO, local launch | Residual |
|---|---|---|---|---|---|
| 21418 | 06:15 | 06:27 | +12 min | 06:35 | +20 min |
| 21413 | 07:03 | 07:14 | +11 min | 07:23 | +20 min |

The primary window ends at 06:40. No qualifying pair exists for 21413 in that window. The table uses the separate extension to 08:00 there. A missing pair produces a blank field. The local launch sets the initial elevation rate using the wave speed near the source. The flat comparison at 21413 uses the outgoing travelling solution. The fitted shortening in `transfer.csv` is a retrospective diagnostic. It cannot identify a unique source or validate a warning model.

## Evidence guide

All filenames in the last column refer to `code/results/`. LF is leapfrog, MP is implicit midpoint, and FV is the characteristic upwind finite-volume method. The variable-depth work uses the two conservative nodal discretisations of the scalar wave equation. FV is restricted to constant depth.

| Question | Source under code/ | Main results |
|---|---|---|
| Which samples count? | observations.py | dart_summary.csv, dart_minutes.csv, dart_sensitivity.csv, dart_observations.pdf |
| How are the paths constructed? | bathymetry.py, sitemap.py | sites.pdf, profile_*.csv, bathymetry_checks.csv, depth_contributions.csv, depth_bound_21418.csv |
| What are the separate orders and stability limits? | bench.py, report_tables.py | bench_convergence.csv, orders.tex, bench_stress_summary.csv, bench_cross.csv |
| What happens to energy and phase, and how much work meets the tolerance? | bench.py | bench_fidelity_summary.csv, bench_cost.csv, bench_*.pdf |
| What changes when the right end moves? | wavesystem.py, event.py, eventplots.py | boundary.csv, station_*.csv, energy_*.csv, boundary.pdf |
| Does radiation remove every reflected frequency? | reflection.py | reflection.csv, reflection.pdf |
| Does a local launch affect the result? | event.py, eventplots.py | variable_test.csv, variable.csv, sampled_variable.csv, depth_*.csv, bathy.pdf, rates.pdf |
| Could another source fit? | event.py, eventplots.py | pulse_sensitivity.csv, transfer.csv, shift_rules.csv, transfer.pdf |
| What is visible in the wave field? | movie.py | snapshots.npz, movie_metadata.json, evolution.pdf, boundary.gif |
| Can independent calculations reproduce the results? | tests.py, independent.py, run_all.py | independent.txt, verification.json |

Use the full time traces for extrema. The animation subsamples the computation. The 155 saved times and spatial axes are described in `movie_metadata.json`. An optional MP4 can be made with FFmpeg from this directory using `ffmpeg -i code/results/boundary.gif -vf "fps=24,format=yuv420p" -c:v libx264 -crf 16 -movflags +faststart boundary.mp4`.

## Interpreting the numerical checks

- The standing-wave problem is dimensionless. Fix the time resolution for the space study. For the time study compare with the exact evolution of the fixed grid. The final orders approach 2, 2 and 1 in both experiments. The stress case intentionally crosses the explicit stability limits. Its growth is an expected outcome.
- For the cost table, compare the first passing row per method and Courant number. Row counts, factorisations and solves measure different work. They do not predict elapsed time.
- For the station tests `h_m`, `k_s` and `T_s` use SI units. On a 1 km mesh the short fixed boundary produces a return of almost 1 m relative to the long interval. With radiation this discrepancy is less than 0.0001 m for LF and MP. The driven harmonic test still detects reflection at short wavelengths.
- In `variable.csv`, `local` uses the source speed and `original` uses the station speed. The latter launches waves in both directions. The suffix `far_open` denotes the long interval with radiation. The free end carries a half-cell mass. Missing diagnostics denote checks performed only in other designated runs.
- The driver checks the benchmark histories, algebraic residuals, energy plus boundary losses, a nonuniform coefficient exact solution and the detector decisions. An independent dense matrix exponential tests the displacement and velocity system. A separate spherical rotation and regular-grid interpolator test the profiles. Agreement is conditional on the same prescribed data and geometry.

## Data and authorship

See [data provenance and use terms](code/data/README.md) and the two linked data notes. The repository includes original DART event records and a checked extract of ETOPO, plus the optional procedure to reconstruct the extract. The map uses reduced cells only for display. The course report gives the full derivation, references, limitations and AI claim audits. ChatGPT assisted extensively with implementation, tests, derivations, data retrieval, analysis, visualisation and drafting. The computational checks document execution. Individual contributions and human review must be attested by the members themselves.

## Repository copies

The original Week 11 exercise, mathematical notes and slide sample are separate from this revised study. The report and presentation for review are kept in `report/` and `slides/` when their respective stages have been integrated. These copies omit the roster and actual individual records. Use the separately maintained course files for submission. Never commit personal statements, names, student numbers or signatures to this branch.
