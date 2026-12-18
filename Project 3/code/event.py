"""Protocol for the two 2011 records, the manufactured benchmark and the return experiment."""

import csv
import math
from datetime import datetime, timedelta
import numpy as np
from wavesystem import wave, upwind

G, W = 9.81, 120000.0
stations = {21418: (38.718, 148.698, 5500.0), 21413: (30.528, 152.123, 5874.0)}
epoch = datetime(2011, 3, 11, 5, 46, 23)
left, right, short = -1500000.0, 1500000.0, 620000.0


def write(out, name, rows):
    with (out / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def distance(s):
    a, b, c, d = map(math.radians, (38.322, 142.369, *stations[s][:2]))
    hav = math.sin((a - c) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 12742000.0 * math.asin(math.sqrt(hav))


def pulse(x):
    return np.where((x > -W) & (x < 0.0), np.sin(np.pi * x / W) ** 2, 0.0)


def integral(x):
    z = np.clip(x, -W, 0.0)
    return (z + W) / 2 - W * np.sin(2 * np.pi * z / W) / (4 * np.pi)


def detector(t, y):
    ok = y >= 0.1
    idx = np.flatnonzero(ok[1:] & ok[:-1] & (np.diff(t) == 60))
    return int(t[idx[0]]) if len(idx) else None


def clock(s):
    return (epoch + timedelta(seconds=float(s))).strftime("%H:%M") if s is not None else "none"


def minutes(s):
    return 817 + np.arange(41 if s == 21418 else 121) * 60


def read_observations(out):
    # Only postprocessing uses observed detections. Solver and source are unchanged.
    obs = {}
    with (out / "dart_minutes.csv").open(encoding="utf-8") as f:
        archive = list(csv.DictReader(f))
    for s in stations:
        signal = {
            int(r["seconds_after_origin"]): float(r["corrected_m"])
            for r in archive
            if int(r["station"]) == s and r["corrected_m"]
        }
        times = minutes(s)
        obs[s] = detector(times, np.array([signal.get(t, np.nan) for t in times]))
        if obs[s] is None:
            raise ArithmeticError("A residual requires two detections")
    return obs


def inverse(out):
    detected = read_observations(out)
    rows = []
    variants = []
    for s in stations:
        D = distance(s)
        c = np.sqrt(G * stations[s][2])
        obs = detected[s]
        delta = W / np.pi * np.arcsin(np.sqrt(0.1))
        crossing = (D + delta) / c
        model = detector(minutes(s), pulse(D - c * minutes(s)))
        l = D + delta - c * (obs + 180)
        r = D + delta - c * (obs - 240)

        if s == 21418:
            fit = D + delta - c * obs
            middle = fit + 30 * c
        for name, shift in [("catalogue", 0.0), ("edge", fit), ("midpoint", middle)]:
            crossing_shifted = (D + delta - shift) / c
            # Inclusive threshold, snapped analytically to minute lattice.
            q = (crossing_shifted - 817.0) / 60
            tm = 817 + 60 * math.ceil(round(q, 10))
            assert tm + 60 <= minutes(s)[-1] and (W - 2 * delta) / c > 120
            variants.append(
                dict(
                    station=s,
                    rule=name,
                    shift_m=shift,
                    crossing_s=crossing_shifted,
                    first_minute=clock(tm),
                    residual_s=tm - obs,
                )
            )
            # For the synthetic fit only, handle machine roundoff at the exact threshold.
            sampled = detector(minutes(s), np.round(pulse(D - shift - c * minutes(s)), 13))
            if tm != sampled:
                raise AssertionError("analytic and sampled crossing disagree")
            if name == "edge":
                time = sampled
        rows.append(
            dict(
                station=s,
                D_m=D,
                c_mps=c,
                front_s=D / c,
                cross_s=crossing,
                observed_s=obs,
                exact_minute=clock(model),
                resid_s=model - obs,
                shortening_low_m=l,
                shortening_high_exclusive_m=r,
                equal_minute_low_m=D + delta - c * obs,
                equal_minute_high_exclusive_m=D + delta - c * (obs - 60),
                fit_m=fit,
                adjusted_cross_s=(D - fit + delta) / c,
                adjusted_utc=clock(time),
                adjusted_resid_s=time - obs,
            )
        )
    write(out, "transfer.csv", rows)
    write(out, "shift_rules.csv", variants)
    sweep = []
    for amp in (0.5, 1.0, 2.0):
        for width in (60000.0, 120000.0, 180000.0):
            for s in stations:
                c = math.sqrt(G * stations[s][2])
                D = distance(s)
                z = D - c * minutes(s)
                y = np.where((z >= -width) & (z <= 0), amp * np.sin(np.pi * z / width) ** 2, 0)
                tm = detector(minutes(s), y)
                sweep.append(
                    dict(
                        amplitude_m=amp,
                        width_m=width,
                        station=s,
                        minute=clock(tm),
                        residual_s=tm - detected[s] if tm else "none",
                    )
                )
    write(out, "pulse_sensitivity.csv", sweep)


def variable_test(out):
    """Exact non-constant coefficient eigenmode on [0,1], x mapped to log(1+x)."""
    rows = []
    beta = np.pi / np.log(2.0)
    for method in ("LF", "MP"):
        for N in (40, 80, 160, 320):
            x = np.linspace(0, 1, N + 1)
            h, T = 1 / N, 0.375
            M = 2 * N
            f = np.sin(beta * np.log1p(x)) / np.sqrt(1 + x)
            f[[0, -1]] = 0
            a = (1 + x[:-1] + h / 2) ** 2
            res, _, budget, _, _ = wave(method, h, a, T / M, M, f, np.zeros_like(f), budget=True)
            err = np.max(abs(res - f * np.cos(np.sqrt(beta**2 + 0.25) * T)))
            rows.append(
                dict(
                    method=method,
                    N=N,
                    M=M,
                    T=T,
                    error=err,
                    order=np.log2(last / err) if N > 40 else "",
                    energy_defect=max(abs(budget[:, 1] / budget[0, 1] - 1)),
                )
            )
            last = err
    write(out, "variable_test.csv", rows)


def event_run(out, s, model, h, method, bc, record=False):
    detected = read_observations(out)
    D = distance(s)
    c = math.sqrt(G * stations[s][2])
    end = right if bc == "far" else short
    x = np.arange(left, end + h, h)
    face = x[:-1] + 0.5 * h
    T = 3300 if s == 21418 else 8100
    opened = bc == "open" or model != "flat"
    a = np.full_like(face, c * c)
    source = c
    endpoint = c
    cmax = c
    if model != "flat":
        pos, H = np.loadtxt(out / f"profile_{s}.csv", skiprows=1, delimiter=",", unpack=True)
        assert abs(pos[-1] * 1000 - D) < 0.02 and H.min() > 0
        a = G * np.interp(face, 1000 * pos, H)
        cmax = math.sqrt(G * H.max())
        endpoint = math.sqrt(G * H[-1])
        if model == "local":
            source = math.sqrt(G * H[0])
    M = math.ceil(T * cmax / (0.5 * h))
    k = T / M
    t = k * np.arange(M + 1)
    probe = (D - left) / h
    balance = h == 1000 and method != "FV"
    budget_error = exit_fraction = resid = ""
    if method == "FV":
        assert model == "flat"
        p = np.diff(integral(x)) / h
        y = upwind(p, np.zeros_like(p), c * k / h, M, probe, opened)
    else:
        q0 = pulse(x)
        v0 = np.where((x > -W) & (x < 0.0), -source * np.pi / W * np.sin(2 * np.pi * x / W), 0.0)
        _, y, b, resid, snap = wave(
            method,
            h,
            a,
            k,
            M,
            q0,
            v0,
            endpoint if opened else 0.0,
            probe=probe,
            budget=balance,
            record=record,
        )
        if balance:
            budget_error = np.max(abs((b[:, 1] + b[:, 2]) / b[0, 1] - 1))
            exit_fraction = b[-1, 2] / b[0, 1]
            np.savetxt(
                out / f"energy_{s}_{model}_{bc}_{method}.csv",
                b,
                delimiter=",",
                header="time_s,energy,cumulative_loss",
                comments="",
            )
    clockgrid = minutes(s)
    yc = np.interp(clockgrid, t, y)
    found = detector(clockgrid, yc)
    exact = pulse(D - c * clockgrid)
    ref = pulse(D - c * t)
    if bc == "fixed":
        ref -= pulse(2 * end - D - c * t)
    row = dict(
        station=s,
        model=model,
        boundary=bc,
        method=method,
        h_m=h,
        M=M,
        k_s=k,
        T_s=T,
        c_max=cmax,
        launch_rate_mps=source,
        peak_m=max(y),
        minute_utc=clock(found),
        residual_s=found - detected[s] if found is not None else "",
        margin_m=min(abs(yc - 0.1)),
        error_vs_exact_minute_m=max(abs(yc - exact)) if model == "flat" else "",
        own_exact_full_error_m=max(abs(y - ref)) if model == "flat" else "",
        return_vs_far_m="",
        energy_defect=budget_error,
        energy_out_fraction=exit_fraction,
        solve_residual=resid,
        delta_to_finer_m="",
    )
    if record:
        return row, t, y, yc, snap
    return row, t, y, yc, None


def flats(out):
    rows = []
    arrays = {}
    for h in (2000, 1000, 500, 250):
        for method in ("LF", "MP", "FV"):
            for bc in ("far", "fixed", "open"):
                record = h == 1000 and method == "LF" and bc != "far"
                row, t, y, yc, snap = event_run(out, 21418, "flat", h, method, bc, record)
                if bc == "far":
                    far = y
                after = t >= (2 * short - distance(21418)) / math.sqrt(G * 5500)
                row["return_vs_far_m"] = np.max(abs(y[after] - far[after]))
                rows.append(row)
                if record:
                    arrays[bc if bc == "fixed" else "opened"] = snap[1]
                    if bc == "open":
                        np.savez_compressed(
                            out / "snapshots.npz",
                            x=np.arange(left, short + 1, h) / 1000,
                            t=snap[0],
                            station=distance(21418) / 1000,
                            **arrays,
                        )
                if h == 1000:
                    np.savetxt(
                        out / f"station_{method}_{bc}.csv",
                        np.c_[t, y],
                        delimiter=",",
                        header="time_s,height_m",
                        comments="",
                    )
    write(out, "boundary.csv", rows)
    return rows


def depths(out):
    rows = []
    samples = []
    for s in stations:
        for model in ("local", "original"):
            for method in ("LF", "MP"):
                for h in ((2000, 1000, 500, 250) if s == 21418 else (2000, 1000, 500)):
                    row, t, y, yc, _ = event_run(out, s, model, h, method, "far")
                    row["boundary"] = "far_open"
                    if h < 2000:
                        rows[-1]["delta_to_finer_m"] = max(abs(yc - last))
                    last = yc
                    rows.append(row)
                    for sec, level in zip(minutes(s), yc):
                        samples.append(
                            dict(
                                station=s,
                                rate=model,
                                method=method,
                                h_m=h,
                                seconds=int(sec),
                                utc=clock(sec),
                                height_m=level,
                            )
                        )
                    if h == 500:
                        np.savetxt(
                            out / f"depth_{s}_{model}_{method}.csv",
                            np.c_[t, y],
                            delimiter=",",
                            header="time_s,height_m",
                            comments="",
                        )
    write(out, "variable.csv", rows)
    write(out, "sampled_variable.csv", samples)
    return rows


def run(out):
    inverse(out)
    variable_test(out)
    flats(out)
    depths(out)
