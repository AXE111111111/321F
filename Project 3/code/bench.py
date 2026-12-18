"""Independent constant-coefficient regression experiments for the team report.

No solver below evolves a scalar amplification factor. We evolve every
unknown, including the two wall treatments. Modal formulae serve as oracles.
Domain [0,1], c = 1, elevation zero at both ends. Initially the elevation
is sin(mode*pi*x) and velocity is zero, hence the elevation rate is zero.
"""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.linalg.lapack import dgttrf, dgttrs

METHODS = ("LF", "MP", "FV")
NAMES = {"LF": "Leapfrog", "MP": "Midpoint", "FV": "Upwind FV"}
COLORS = {"LF": "#23426B", "MP": "#B03A2E", "FV": "#00716F"}
TREF = 3.0 / 8.0


def _check_grid(method, N, mode):
    if method not in METHODS or not (isinstance(N, int) and N >= 4):
        raise ValueError("Expected LF, MP or FV and at least four intervals.")
    if not (isinstance(mode, int) and 1 <= mode < N):
        raise ValueError("Use an integer mode strictly between zero and N.")


def _shape(method, N, mode):
    """Exact initial values at nodes or exact averages over the FV cells."""
    if method == "FV":
        return np.sinc(mode / (2 * N)) * np.sin((np.arange(N) + 0.5) * (mode * np.pi / N))
    return np.sin(np.arange(1, N) * (mode * np.pi / N))


def reference(method, N, t, mode=1, *, semidiscrete=False):
    """Projected continuum solution or exact-in-time solution on that grid."""
    _check_grid(method, N, mode)
    xi = mode * np.pi / N
    if not semidiscrete:
        q = np.cos(mode * np.pi * t)
    elif method == "FV":
        q = np.exp(N * (np.cos(xi) - 1) * t) * np.cos(N * np.sin(xi) * t)
    else:
        q = np.cos(2 * N * np.sin(xi / 2) * t)
    return q * _shape(method, N, mode)


def _stencil(q):
    """Unscaled three-point second difference with known zero ends."""
    r = -2 * q
    r[1:] += q[:-1]
    r[:-1] += q[1:]
    return r


def _unfold_step(s, nu):
    """One conservative upwind sweep of the unfolded two-characteristic mesh.

    For cells numbered 0,...,N-1, s = [p[0:N], -m[N-1::-1]]. Its cyclic
    predecessor supplies p_in=-m[0] and m_in=-p[-1] at the two walls.
    """
    v = (1 - nu) * s
    v[1:] += nu * s[:-1]
    v[0] += nu * s[-1]
    return v


def simulate(method, N, M, nu, mode=1, *, stress=False, trace=False):
    """Perform M full-grid steps with dt=nu/N and return (q, trace, counts).

    q has N-1 interior nodal values (LF, MP) or N cell means (FV).
    Only the instability experiment may set stress=True. With trace=True,
    return an elevation norm and measured complex mode at steps 0,...,M.
    Even when tracing, diagnostics never feed back into a solver.
    """
    _check_grid(method, N, mode)
    if not (isinstance(M, int) and M > 0 and np.isfinite(nu) and nu > 0):
        raise ValueError("Use M>0 and finite positive nu.")
    if method != "MP" and nu > 1 and not stress:
        raise ValueError("CFL guard. Only the labelled stress test bypasses it.")
    q0 = _shape(method, N, mode)
    q = q0.copy()
    counts = dict(sweeps=0, rows=0, factorisations=0, solves=0)
    history = {}
    k = nu / N
    xi = mode * np.pi / N
    omega = 2 * N * np.sin(xi / 2)
    if trace:
        history["peak"] = np.empty(M + 1)
        history["peak"][0] = np.max(np.abs(q0))
        phasor = np.ones(M + 1, dtype=complex)
        projector = q0 / np.dot(q0, q0)
    if method == "FV":
        s = np.concatenate([0.5 * q, -0.5 * q[::-1]])
        if trace:
            wave = np.exp(1j * xi * (np.arange(2 * N) + 0.5))
            extractor = wave / np.dot(wave, s)
        for n in range(1, M + 1):
            s = _unfold_step(s, nu)
            counts["sweeps"] += 1
            counts["rows"] += s.size
            if trace:
                history["peak"][n] = np.max(np.abs(s[:N] - s[: N - 1 : -1]))
                phasor[n] = np.dot(extractor, s)
        q = s[:N] - s[: N - 1 : -1]
    elif method == "LF":
        if trace:
            cos_a = 1 - (k * omega) ** 2 / 2
            sin_a = np.sqrt(max(0.0, 1 - cos_a**2))
        for n in range(1, M + 1):
            delta = nu**2 * _stencil(q)
            counts["sweeps"] += 1
            counts["rows"] += q.size
            if n == 1:
                old, q = q, q + 0.5 * delta  # Taylor start with zero initial rate
            else:
                old, q = q, (2 * q - old) + delta
            if trace:
                history["peak"][n] = np.max(np.abs(q))
                a = np.dot(projector, q)
                b = (np.dot(projector, old) - cos_a * a) / sin_a if sin_a > 0 else np.nan
                phasor[n] = complex(a, b)  # no real rotation angle for z>2
    else:
        v = np.zeros_like(q)
        d = np.full(N - 1, 1 + 0.5 * nu**2)
        off = np.full(N - 2, -(nu**2) / 4)
        *lu, info = dgttrf(off, d, off.copy())
        if info != 0:
            raise ArithmeticError(f"Tridiagonal factorisation failed ({info}).")
        counts["factorisations"] += 1

        def energy():
            grad = np.diff(np.r_[0.0, q, 0.0])
            return 0.5 * (N * np.dot(grad, grad) + np.dot(v, v) / N)

        if trace:
            history["energy"] = np.empty(M + 1)
            history["energy"][0] = energy()
        for n in range(1, M + 1):
            rhs = v + (0.5 * k * N**2) * _stencil(q)
            counts["sweeps"] += 1
            counts["rows"] += q.size
            w, info = dgttrs(*lu, rhs[:, None])
            if info != 0:
                raise ArithmeticError(f"Tridiagonal solve failed ({info}).")
            counts["solves"] += 1
            w = w[:, 0]
            q += k * w
            v = 2 * w - v
            if trace:
                history["peak"][n] = np.max(np.abs(q))
                phasor[n] = np.dot(projector, q) - 1j * np.dot(projector, v) / omega
                history["energy"][n] = energy()
    if trace:
        history["amplitude"] = np.abs(phasor)
        history["phase"] = np.unwrap(np.angle(phasor))
    if not np.isfinite(q).all():
        raise FloatingPointError("Nonfinite benchmark solution.")
    return q, history, counts


def _csv(out, name, rows):
    with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _norm(x):
    return float(np.max(np.abs(x)))


def _refinements(out):
    rows = []
    for axis in ("space", "time"):
        for method in METHODS:
            prev = None
            for i in range(5):
                N, M = (16 * 2**i, 15360) if axis == "space" else (64, 32 * 2**i)
                k = TREF / M
                q, _, _ = simulate(method, N, M, k * N)
                grid = reference(method, N, TREF, semidiscrete=True)
                exact = reference(method, N, TREF)
                e_time, e_space = _norm(q - grid), _norm(grid - exact)
                e = _norm(q - exact) if axis == "space" else e_time
                rows.append(
                    dict(
                        axis=axis,
                        method=method,
                        N=N,
                        M=M,
                        T=TREF,
                        h=1 / N,
                        k=k,
                        nu=k * N,
                        max_error=e,
                        pair_order="" if prev is None else math.log2(prev / e),
                        grid_vs_continuum=e_space,
                        numerical_vs_grid=e_time,
                        time_over_space=e_time / e_space,
                        numerical_vs_continuum=_norm(q - exact),
                    )
                )
                prev = e
    _csv(out, "bench_convergence", rows)
    return rows


def _stress(out):
    traces, summary = [], []
    N, M, mode = 64, 100, 63
    for method in METHODS:
        nus = (0.95, 1.05, 4.0, 16.0) if method == "MP" else (0.95, 1.05)
        for nu in nus:
            _, diag, _ = simulate(method, N, M, nu, mode, stress=True, trace=True)
            peak = diag["peak"] / diag["peak"][0]
            rel = diag["energy"] / diag["energy"][0] if method == "MP" else None
            for n in range(M + 1):
                traces.append(
                    dict(
                        method=method,
                        N=N,
                        mode=mode,
                        nu=nu,
                        step=n,
                        t=n * nu / N,
                        peak_over_initial=peak[n],
                        energy_ratio=rel[n] if rel is not None else "",
                    )
                )
            summary.append(
                dict(
                    method=method,
                    N=N,
                    M=M,
                    mode=mode,
                    nu=nu,
                    T=M * nu / N,
                    peak_over_initial=max(peak[1:]),
                    max_energy_drift=_norm(rel - 1) if rel is not None else "",
                )
            )
    _csv(out, "bench_stress", traces)
    _csv(out, "bench_stress_summary", summary)
    return traces


def _fidelity(out):
    traces, summary = [], []
    N, mode, T = 80, 8, 12.5
    xi = mode * np.pi / N
    for method in METHODS:
        for M in (2500, 2000, 1600):
            nu = N * T / M
            _, diag, _ = simulate(method, N, M, nu, mode, trace=True)
            z = 2 * nu * np.sin(xi / 2)
            if method == "FV":
                G = 1 - nu + nu * np.exp(1j * xi)
                alpha, rho = np.angle(G), abs(G)
            elif method == "LF":
                alpha, rho = 2 * np.arcsin(z / 2), 1.0
            else:
                alpha, rho = 2 * np.arctan(z / 2), 1.0
            periods = np.arange(M + 1) * (mode * T / (2 * M))
            phase_lag = diag["phase"] - periods * (2 * np.pi)
            for n in range(M + 1):
                traces.append(
                    dict(
                        method=method,
                        N=N,
                        mode=mode,
                        nu=nu,
                        step=n,
                        periods=periods[n],
                        error_rad=phase_lag[n],
                        amplitude=diag["amplitude"][n],
                    )
                )
            summary.append(
                dict(
                    method=method,
                    N=N,
                    M=M,
                    mode=mode,
                    nu=nu,
                    T=T,
                    measured_error_rad=phase_lag[-1],
                    predicted_error_rad=M * alpha - mode * np.pi * T,
                    measured_amplitude=diag["amplitude"][-1],
                    predicted_amplitude=rho**M,
                    max_energy_drift=(
                        _norm(diag["energy"] / diag["energy"][0] - 1) if method == "MP" else ""
                    ),
                )
            )
    _csv(out, "bench_fidelity", traces)
    _csv(out, "bench_fidelity_summary", summary)
    return traces


def _cost(out):
    rows = []
    target = 1.0e-4
    stations = np.arange(1, 16)
    exact = np.sin(np.pi * stations / 16) * np.cos(np.pi * TREF)
    for nu in (0.5, 1.0):
        for method in METHODS:
            for exp in range(4, 15):
                N = 2**exp
                M = int(N * TREF / nu)
                q, _, count = simulate(method, N, M, nu)
                j = stations * (N // 16)
                samples = 0.5 * (q[j - 1] + q[j]) if method == "FV" else q[j - 1]
                error = _norm(samples - exact)
                rows.append(
                    dict(
                        method=method,
                        N=N,
                        M=M,
                        T=TREF,
                        nu=nu,
                        k=nu / N,
                        h=1 / N,
                        common_max_error=error,
                        target=target,
                        passed=error <= target,
                        **count,
                    )
                )
                if error <= target:
                    break
            else:
                raise ArithmeticError(f"{method} never reached target.")
    _csv(out, "bench_cost", rows)
    return rows


def _compare_codes(out):
    """Feed the same data to the separate experiment and event codes."""
    if __package__:
        from .wavesystem import wave, upwind
    else:
        from wavesystem import wave, upwind
    rows = []
    for method in METHODS:
        for mode in (1, 13, 63):
            N, M, nu = 64, 127, 0.55
            q, _, _ = simulate(method, N, M, nu, mode)
            a = _shape(method, N, mode)
            if method == "FV":
                # Event FV returns a probe history. Read every cell except the
                # rightmost centre (that reader requires a right neighbour).
                candidate = np.array(
                    [upwind(0.5 * a, 0.5 * a, nu, M, j + 0.5, False)[-1] for j in range(N - 1)]
                )
                q = q[:-1]
            else:
                q0 = np.r_[0.0, a, 0.0]
                event = wave(method, 1 / N, np.ones(N), nu / N, M, q0, np.zeros_like(q0))
                candidate = event[0][1:-1]
            err = _norm(q - candidate)
            if not err < 1.0e-11:
                raise AssertionError(f"Event solver and benchmark disagree ({method}, {mode})")
            rows.append(
                dict(
                    method=method,
                    N=N,
                    mode=mode,
                    M=M,
                    nu=nu,
                    T=M * nu / N,
                    samples=len(q),
                    max_abs_difference=err,
                )
            )
    _csv(out, "bench_cross", rows)


def check():
    """Fast algebra and full-grid regression checks for external test harnesses."""
    p = np.array([0.3, 0.5, 0.1, 0.7])
    m = np.array([0.9, 0.2, 0.8, 0.4])
    # Compare the folded ring to independently specified physical wall fluxes.
    s = _unfold_step(np.r_[p, -m[::-1]], 0.6)
    np.testing.assert_allclose(s[:4], 0.4 * p + 0.6 * np.r_[-m[0], p[:-1]])
    np.testing.assert_allclose(-s[4:][::-1], 0.4 * m + 0.6 * np.r_[m[1:], -p[-1]])
    for method in METHODS:
        N, M, mode, nu = 32, 23, 5, 0.55
        q, diag, counts = simulate(method, N, M, nu, mode, trace=True)
        xi = mode * np.pi / N
        z = 2 * nu * np.sin(xi / 2)
        a = {
            "LF": np.cos(2 * M * np.arcsin(z / 2)),
            "MP": np.cos(2 * M * np.arctan(z / 2)),
            "FV": ((1 - nu + nu * np.exp(1j * xi)) ** M).real,
        }[method]
        np.testing.assert_allclose(q, _shape(method, N, mode) * a, atol=2.0e-13, rtol=0)
        if counts["sweeps"] != M or counts["solves"] != (M if method == "MP" else 0):
            raise AssertionError("Incorrect solver work counters.")
        if method == "MP":
            np.testing.assert_allclose(diag["energy"], diag["energy"][0], rtol=1e-12)
        else:
            try:
                simulate(method, N, M, 1.05, mode)
            except ValueError:
                continue
            raise AssertionError("CFL guard failure.")


def run(out):
    """Produce all verification figures and raw tables in one directory."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    check()
    _compare_codes(out)
    refs = _refinements(out)
    stress = _stress(out)
    fidelity = _fidelity(out)
    _cost(out)
    _figures(out, refs, stress, fidelity)


def _figures(out, refs, stress, fidelity):
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import NullLocator, LogFormatterMathtext

    navy, ink = COLORS["LF"], "#1F2933"
    rc = {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.titlesize": 10.5,
        "axes.titlepad": 6,
        "axes.titlecolor": navy,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#99A8BA",
        "axes.linewidth": 0.6,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "axes.labelpad": 2.2,
        "legend.borderaxespad": 0.1,
        "legend.fontsize": 8.6,
        "legend.frameon": False,
        "legend.handlelength": 1.7,
    }

    def panels():
        fig = Figure(figsize=(6.25, 2.4))
        ax, bx = fig.subplots(1, 2)
        fig.subplots_adjust(left=0.108, right=0.973, bottom=0.184, top=0.876, wspace=0.405)
        for a in (ax, bx):
            a.set_axisbelow(True)
            a.grid(axis="y", color="#E0E5EB", linewidth=0.5)
        return fig, ax, bx

    def save(fig, name):
        fig.savefig(out / f"bench_{name}.pdf", metadata={"CreationDate": None})
        fig.clear()

    def series(data, method, nu):
        return [r for r in data if r["method"] == method and r["nu"] == nu]

    with rc_context(rc):
        fig, ax, bx = panels()
        for a, axis, var, name in [
            (ax, "space", "N", r"Intervals $N$"),
            (bx, "time", "M", r"Time steps $M$"),
        ]:
            for method, marker, style, size in zip(
                METHODS, ("o", "x", "^"), ("-", "--", "-."), (5.5, 3.9, 4.0)
            ):
                rr = [r for r in refs if r["method"] == method and r["axis"] == axis]
                x = [r[var] for r in rr]
                a.loglog(
                    x,
                    [r["max_error"] for r in rr],
                    marker=marker,
                    ls=style,
                    color=COLORS[method],
                    markerfacecolor="white",
                    markersize=size,
                    mew=1.0,
                    lw=1.25,
                    label=NAMES[method],
                )
            a.set_xticks(x, [str(z) for z in x])
            a.set_xlim(0.88 * x[0], 1.15 * x[-1])
            a.set_xlabel(name)
            a.set_ylabel("Maximum elevation error")
            a.xaxis.set_minor_locator(NullLocator())
            a.yaxis.set_minor_locator(NullLocator())
        ax.set_title(r"Space  ·  $M=15{,}360$")
        bx.set_title(r"Time  ·  $N=64$")
        ax.set_ylim(9e-7, 0.077)
        bx.set_ylim(2.7e-8, 0.018)
        ax.set_yticks([1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
        bx.set_yticks([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
        ax.legend(loc="lower left", handletextpad=0.5, labelspacing=0.14, borderpad=0.20)
        bx.text(
            0.42, 0.73, r"$p_t\approx 1$", color=COLORS["FV"], transform=bx.transAxes, va="top"
        )
        bx.text(0.37, 0.30, r"$p_t\approx 2$", color=navy, transform=bx.transAxes, va="top")
        save(fig, "convergence")

        fig, ax, bx = panels()
        ax.set_title(r"High mode  ·  $m=63$, $N=64$")
        bx.set_title("Midpoint energy balance")
        for method in ("LF", "FV"):
            rr = series(stress, method, 1.05)
            ax.semilogy(
                [r["step"] for r in rr],
                [r["peak_over_initial"] for r in rr],
                color=COLORS[method],
                lw=1.2,
                label=NAMES[method],
            )
        ax.set_ylim(0.25, 3e28)
        ax.set_yticks([1.0, 1e7, 1e14, 1e21, 1e28])
        ax.set_ylabel(r"$\|q^n\|_\infty/\|q^0\|_\infty$")
        ax.set_xlabel(r"Step $n$ at $\nu=1.05$")
        ax.legend(loc="upper left")
        for nu, col, ls in zip(
            (0.95, 1.05, 4.0, 16.0),
            [navy, COLORS["MP"], COLORS["FV"], "#7B5E88"],
            ["-", "--", "-.", ":"],
        ):
            rr = series(stress, "MP", nu)
            bx.plot(
                [r["step"] for r in rr],
                [r["energy_ratio"] for r in rr],
                lw=1.25,
                color=col,
                ls=ls,
                label=rf"$\nu={nu:g}$",
            )
        bx.set_ylim(0.95, 1.05)
        bx.set_yticks([0.95, 1, 1.05])
        bx.set_ylabel(r"$E^n/E^0$")
        bx.set_xlabel(r"Step $n$")
        bx.legend(
            loc="upper center", ncol=2, columnspacing=0.9, labelspacing=0.25, handletextpad=0.45
        )
        drift = max(abs(r["energy_ratio"] - 1) for r in stress if r["method"] == "MP")
        upper = int(np.ceil(np.log10(max(drift, np.finfo(float).eps))))
        bx.text(
            0.5,
            0.17,
            rf"Peak drift $\leq 10^{{{upper}}}$",
            transform=bx.transAxes,
            ha="center",
            color=navy,
            fontsize=9.5,
        )
        for a in (ax, bx):
            a.set_xlim(0, 100)
            a.set_xticks(range(0, 101, 20))
        save(fig, "stress")

        fig, ax, bx = panels()
        ax.set_title("Accumulated phase error")
        bx.set_title("Amplitude retained")
        for method, ls in zip(METHODS, ["-", "--", "-."]):
            rr = series(fidelity, method, 0.5)
            x = [r["periods"] for r in rr]
            ax.plot(
                x,
                [r["error_rad"] for r in rr],
                color=COLORS[method],
                lw=1.4,
                ls=ls,
                label=NAMES[method],
            )
            bx.semilogy(x, [r["amplitude"] for r in rr], color=COLORS[method], lw=1.4, ls=ls)
        ax.set_ylim(-2.1, 0.2)
        bx.set_ylim(5e-12, 5.0)
        bx.set_yticks([1, 1e-3, 1e-6, 1e-9])
        bx.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_yticks([0, -0.5, -1, -1.5, -2])
        ax.set_ylabel("Numerical minus exact (rad)")
        bx.set_ylabel("Relative mode amplitude")
        ax.legend(loc="lower left", handletextpad=0.5, labelspacing=0.25)
        bx.text(
            0.97,
            0.818,
            "Leapfrog and midpoint",
            transform=bx.transAxes,
            ha="right",
            color=navy,
            fontsize=9.3,
        )
        bx.text(0.66, 0.43, "Upwind FV", transform=bx.transAxes, color=COLORS["FV"], fontsize=9.3)
        for a in (ax, bx):
            a.set_xlabel("Continuum periods")
            a.set_xlim(0, 50)
            a.set_xticks(range(0, 51, 10))
        save(fig, "fidelity")


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "results")
