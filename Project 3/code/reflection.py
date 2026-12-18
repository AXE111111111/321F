"""Reflection of discrete harmonics. Solve a driven complex tridiagonal problem
at unit wave speed and unit mesh width, then decompose its last two samples.
"""

import numpy as np
from scipy.linalg import solve_banded
from wavesystem import matrices
from event import write


def reflection(method, ppw, nu=0.5, N=113):
    xi = 2 * np.pi / ppw
    beta = np.sin(xi / 2)
    d = np.cos(xi / 2)
    if method == "LF":
        angle = 2 * np.arcsin(nu * beta)
        gamma = np.sqrt(1 - (nu * beta) ** 2)
        acc = -4 * (np.sin(angle / 2) / nu) ** 2
        vel = -1j * np.sin(angle) / nu
    elif method == "MP":
        angle = 2 * np.arctan(nu * beta)
        gamma = 1.0
        vel = -2j * np.tan(angle / 2) / nu
        acc = vel**2
    else:
        raise ValueError(method)
    theory = (d - gamma) / (d + gamma)
    mass, loss, diag, off = matrices(1.0, np.ones(N), 1.0)
    band = np.zeros((3, N), complex)
    band[1] = diag + acc * mass + vel * loss
    band[0, 1:] = off
    band[2, :-1] = off
    rhs = np.zeros(N, complex)
    rhs[0] = 1.0  # q_0 is a prescribed unit time harmonic
    q = solve_banded((1, 1), band, rhs)
    incoming, back = np.linalg.solve(
        [[1.0, 1.0], [np.exp(-1j * xi), np.exp(1j * xi)]], q[[-1, -2]]
    )
    return theory, back / incoming


def run(out):
    rows = []
    for method in ["LF", "MP"]:
        for ppw in (3, 4, 6, 8, 12, 20, 40, 80, 160):
            theory, actual = reflection(method, ppw)
            rows.append(
                dict(
                    method=method,
                    N=113,
                    nu=0.5,
                    points_per_wave=ppw,
                    predicted=theory,
                    measured_real=actual.real,
                    measured_imag=actual.imag,
                    discrepancy=abs(actual - theory),
                )
            )
    write(out, "reflection.csv", rows)
    assert max(row["discrepancy"] for row in rows) < 1e-10
