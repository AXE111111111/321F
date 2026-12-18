"""Auxiliary audit based on a dense matrix exponential and independent arc rotation."""

import numpy as np
from wavesystem import wave
import bench, reflection, bathymetry
from scipy.linalg import expm
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation


def check_wave():
    rg = np.random.default_rng(42)
    N = 13
    h = 0.25
    a = rg.uniform(0.1, 2.0, size=N)
    k = 0.015
    for c in (0.0, np.sqrt(a[-1])):
        n = N if c else N - 1
        D = (np.diag(np.ones(N + 1)) - np.diag(np.ones(N), -1))[1:, 1 : n + 1]
        K = D.T @ np.diag(a / h) @ D
        m = np.eye(n) * h
        m[-1, -1] *= 0.5 if c else 1.0
        b = np.zeros((n, n))
        b[-1, -1] = c
        u0, v0 = rg.normal(size=(2, N + 1))
        u0[0] = v0[0] = 0.0
        u0[-1] = v0[-1] = 0.0
        y0 = np.r_[u0[1 : n + 1], v0[1 : n + 1]]
        mat = np.block(
            [[np.zeros_like(m), np.eye(n)], [-np.linalg.solve(m, K), -np.linalg.solve(m, b)]]
        )
        ref = expm(mat * k * 20) @ y0
        for method in ["LF", "MP"]:
            errors = []
            for r in [1, 2, 4, 8]:
                old, q, E, res, _ = wave(method, h, a, k / r, 20 * r, u0, v0, c, budget=True)
                errors.append(np.max(abs(old[1 : n + 1] - ref[:n])))
                assert max(abs((E[:, 1] + E[:, 2]) / E[0, 1] - 1)) < 1e-12
                if method == "MP":
                    eye = np.eye(2 * n)
                    R = np.linalg.solve(eye - 0.5 * k / r * mat, eye + 0.5 * k / r * mat)
                    assert (
                        max(abs((np.linalg.matrix_power(R, 20 * r) @ y0)[:n] - old[1 : n + 1]))
                        < 1e-12
                    )
            orders = np.log2(np.array(errors[:-1]) / errors[1:])
            assert np.max(abs(orders - 2)) < 0.005
            print("end impedance", float(c), method, "temporal orders", orders)


def check_bathy():
    grid, off_i, off_j = bathymetry.load_grid()
    y = 45 - (np.arange(grid.shape[0]) + off_i + 0.5) / 240.0
    x = 135 + (np.arange(grid.shape[1]) + off_j + 0.5) / 240.0
    R = RegularGridInterpolator((y, x), -grid)
    toxyz = lambda p: (
        lambda a, b: np.array([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    )(*np.deg2rad(p))
    for s, endpoint in bathymetry.STATIONS.items():
        ss, h = bathymetry.profile(s)
        a, b = toxyz(bathymetry.SOURCE), toxyz(endpoint)
        ax = np.cross(a, b)
        ax /= np.linalg.norm(ax)
        d = np.arccos(a @ b)
        vec = Rotation.from_rotvec(np.linspace(0, d, len(h))[:, None] * ax[None, :]).apply(a)
        pts = np.rad2deg(
            np.stack([np.arcsin(vec[:, 2]), np.arctan2(vec[:, 1], vec[:, 0])], axis=1)
        )
        hh = R(pts)
        assert max(abs(hh - h)) < 1.0e-6
        t = np.trapezoid(1 / np.sqrt(9.81 * hh), ss * 1000)
        assert abs(t - bathymetry.travel_seconds(ss, h)) < 1.0e-7
        print(s, "max depth discrepancy in m", max(abs(hh - h)), "front in s", t)


def check_reflection():
    print(
        "reflection max err",
        max(
            abs(pred - meas)
            for m in ("LF", "MP")
            for ppw in (3.0, 7.0, 9.0, 12.0, 29.0)
            for nu in (0.02, 0.5, 0.9, 0.998)
            for pred, meas in [reflection.reflection(m, ppw, nu, N=13)]
        ),
    )
    for nu in (0.3, 0.5, 0.85):
        N = 64
        m = 15
        xi = m * np.pi / N
        M = 77
        z = 2 * nu * np.sin(xi / 2)
        for method in ("LF", "MP", "FV"):
            u, trace, counts = bench.simulate(method, N, M, nu, m, trace=True)
            amp = {
                "MP": (1 + 1j * z / 2) / (1 - 1j * z / 2),
                "LF": 1 - z * z / 2 + 1j * z * np.sqrt(1 - z * z / 4),
                "FV": 1 - nu + nu * np.exp(1j * xi),
            }[method]
            expected = amp ** np.arange(M + 1)
            observed = trace["amplitude"] * np.exp(1j * trace["phase"])
            assert max(abs(expected - observed)) < 1e-12


def run(out):
    from contextlib import redirect_stdout

    with (out / "independent.txt").open("w", encoding="utf-8") as stream, redirect_stdout(stream):
        check_wave()
        check_bathy()
        check_reflection()
        print("All additional checks passed.")


if __name__ == "__main__":
    check_wave()
    check_bathy()
    check_reflection()
