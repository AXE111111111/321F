# P3 integration plan

The starting point is the existing [project introduction](../Instructions/README.md), [Week 11 start-up check](../TeamFweek11.md) and [mathematical notes](../mathematical%20theory/README.md). The original pilot treats 21418 with a single depth and distant endpoints. Its example, theory and presentation files remain intact.

This branch integrates an existing AI-assisted analysis in reviewable units. The commits record integration and subsequent checks. They do not reconstruct prior development dates or attribute individual contributions. The team must verify the work and document actual ownership separately.

| Question | Check before accepting the change |
|---|---|
| Which measurement marks a rise? | Use two consecutive minutes, check a gap and retain the empty result for 21413 before extending its window. |
| Does relief explain the error? | Check raster registration, independent path integration and the local launch rate. |
| Does a third scheme help? | Compare LF, MP and characteristic upwind FV on a common wave. Separate spatial and temporal error before comparing cost. |
| Can the outlet return a wave? | Move the end inside the travel horizon and compare against both the long domain and a driven harmonic. |
| Is the study reproducible? | Start with no output directory, rerun the tests and generate evidence from the archived inputs. |
| Can readers audit the conclusion? | Link plots and tables to the driver and keep private contribution records separate. |

Start in the Project 3 directory with CPython 3.12 and an isolated environment. Install dependencies with `python -m pip install -r requirements.txt`. Run `python code/observations.py` to create the two-station measurement comparison under `code/results/`. See the [DART archive notes](../code/data/dart/README.md) for provenance.

The two-station comparison is retrospective. Threshold choices, the extended window and the fitted common shortening must remain explicit. Computation and drafting included substantial ChatGPT assistance. A successful script run alone cannot establish human review.
