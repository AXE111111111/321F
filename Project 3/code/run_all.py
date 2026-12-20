"""Offline reproduction. python code/run_all.py from the extracted archive root."""

import os

os.environ["MPLBACKEND"] = "Agg"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import csv, hashlib, json, platform, sys, time, unittest
from tempfile import TemporaryDirectory
import numpy as np
import matplotlib, scipy, PIL
import report_tables
import independent, tests, bench, observations, bathymetry, sitemap, event, reflection, eventplots, movie


REQUIRED_ROWS = {
    "transfer": (2, ("station", "exact_minute", "shortening_low_m", "shortening_high_exclusive_m")),
    "variable_test": (8, ("method", "N", "M", "error")),
    "bench_convergence": (30, ("axis", "method", "N", "M", "max_error")),
    "bench_fidelity_summary": (9, ("method", "measured_error_rad", "predicted_error_rad", "measured_amplitude", "predicted_amplitude")),
}

FIGURES = {
    "bathy.pdf", "bench_convergence.pdf", "bench_fidelity.pdf", "bench_stress.pdf",
    "boundary.pdf", "dart_observations.pdf", "evolution.pdf", "rates.pdf",
    "reflection.pdf", "sites.pdf", "transfer.pdf",
}


def verify(out):
    def rows(name):
        with (out / (name + ".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    checks = {}

    def ok(name, condition):
        if not condition:
            raise AssertionError(name)
        checks[name] = True

    for name, (count, columns) in REQUIRED_ROWS.items():
        table = rows(name)
        ok(
            name + " rows and columns",
            len(table) == count
            and all(z.get(c) not in (None, "") for z in table for c in columns),
        )
    ok(
        "variable-coefficient orders present",
        sum(1 for z in rows("variable_test") if z["order"]) == 6,
    )
    s = rows("dart_summary")
    ok("window censoring", len(s) == 4 and s[2]["observed_utc"] == s[2]["exact_utc"] == "")
    ok("two measured arrival times", event.read_observations(out) == {21418: 1717, 21413: 4597})
    a = rows("transfer")
    ok(
        "analytic model checked at UTC grid",
        all(z["exact_minute"] == s[i]["exact_utc"] for i, z in zip([0, 3], a)),
    )
    ok("time shift convention", rows("shift_rules")[-1]["first_minute"] == "07:02")
    tr = rows("boundary")
    ok("all fixed and open runs", len(tr) == 36)
    ok(
        "coarse FV counterexample",
        all(
            z["minute_utc"]
            == ("06:26" if (z["h_m"] == "2000" and z["method"] == "FV") else "06:27")
            for z in tr
        ),
    )
    ok(
        "analytic reflection",
        all(
            abs(float(z["return_vs_far_m"]) - 1) < 0.001
            for z in tr
            if z["boundary"] == "fixed" and z["method"] != "FV"
        ),
    )
    ok(
        "radiating residual decreases",
        all(
            np.all(
                np.diff(
                    [
                        float(z["return_vs_far_m"])
                        for z in tr
                        if z["boundary"] == "open" and z["method"] == m
                    ]
                )
                < 0
            )
            for m in ["LF", "MP"]
        ),
    )
    ok(
        "sub-mm radiation at 1 km",
        all(
            float(z["return_vs_far_m"]) < 1.0e-4
            for z in tr
            if z["boundary"] == "open" and z["h_m"] == "1000"
        ),
    )
    ok(
        "prior four constant-depth results",
        all(
            abs(float(z["error_vs_exact_minute_m"]) - goal) < 5.0e-6
            for z, goal in zip(
                [
                    x
                    for x in tr
                    if x["boundary"] == "far"
                    and x["method"] != "FV"
                    and x["h_m"] in ("2000", "1000")
                ],
                [0.01141, 0.01947, 0.00319, 0.00567],
            )
        ),
    )
    v = rows("variable")
    ok(
        "energy plus loss",
        max(float(z["energy_defect"]) for z in tr + v if z["energy_defect"]) < 2.0e-10,
    )
    ok(
        "midpoint algebra",
        max(float(z["solve_residual"]) for z in tr + v if z["solve_residual"]) < 1.0e-11,
    )
    ok(
        "two launch rates at both sites",
        len(v) == 28
        and all(int(z["residual_s"]) == (1140 if z["model"] == "original" else 1200) for z in v),
    )
    ok(
        "nonuniform coefficient test",
        all(1.98 < float(z["order"]) < 2.02 for z in rows("variable_test") if z["order"]),
    )
    ok("regional lower bound", float(rows("depth_bound_21418")[0]["front_lower_bound_s"]) > 1897)
    ok(
        "smooth orders",
        all(
            abs(float(z["pair_order"]) - (1 if z["method"] == "FV" else 2)) < 0.03
            for z in rows("bench_convergence")
            if (z["axis"] == "space" and z["N"] == "256")
            or (z["axis"] == "time" and z["M"] == "512")
        ),
    )
    ok(
        "phase and damping",
        all(
            abs(float(z["predicted_error_rad"]) - float(z["measured_error_rad"])) < 1e-8
            and abs(float(z["measured_amplitude"]) / float(z["predicted_amplitude"]) - 1) < 1e-8
            for z in rows("bench_fidelity_summary")
        ),
    )
    ok("six matched targets", sum(z["passed"] == "True" for z in rows("bench_cost")) == 6)
    ok("driven reflection", max(float(z["discrepancy"]) for z in rows("reflection")) < 1.0e-10)
    ok(
        "figures",
        {q.name for q in out.glob("*.pdf")} == FIGURES
        and all((out / q).stat().st_size > 0 for q in FIGURES)
        and (out / "boundary.gif").is_file(),
    )
    return checks


def main():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    root = Path(__file__).resolve().parent
    start = time.perf_counter()
    testsuite = unittest.defaultTestLoader.loadTestsFromModule(tests)
    res = unittest.TextTestRunner(verbosity=1).run(testsuite)
    if not res.wasSuccessful():
        raise RuntimeError("Tests failed")
    with TemporaryDirectory(dir=root) as scratch:
        out = Path(scratch)
        for module in [
            observations,
            bathymetry,
            sitemap,
            bench,
            event,
            reflection,
            eventplots,
            movie,
            independent,
            report_tables,
        ]:
            t = time.perf_counter()
            module.run(out)
            print(f"{module.__name__:14s} {time.perf_counter()-t:6.2f} s", flush=True)
        checks = verify(out)
        info = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "pillow": PIL.__version__,
            "unit_tests": res.testsRun,
            "checks": checks,
        }
        (out / "verification.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
        with (out / "SHA256SUMS").open("w", encoding="ascii") as f:
            for path in sorted(out.glob("*")):
                if path.name != "SHA256SUMS":
                    f.write(
                        hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name + "\n"
                    )
        dest = root / "results"
        dest.mkdir(exist_ok=True)
        for path in out.iterdir():
            path.replace(dest / path.name)
    print(
        f"{len(checks)} result checks passed. Total {time.perf_counter()-start:.1f} s. See code/results/."
    )


if __name__ == "__main__":
    main()
