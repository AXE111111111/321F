"""Wave solver on a uniform mesh. SI units for event runs, arbitrary consistent units for tests.
Left elevation fixed at zero. Right endpoint either fixed or locally outgoing.
No time loop is delegated to an ODE solver. All tridiagonal systems are SPD.
"""

import numpy as np
from scipy.linalg.lapack import dpttrf, dpttrs


def matrices(h, face, outgoing=0.0):
    """Lumped masses, resistance diagonal and spring diagonals. face is a=c^2."""
    a = np.asarray(face, dtype=float) / h
    if h <= 0 or len(a) < 2 or np.any(a <= 0) or outgoing < 0 or not np.isfinite(a).all():
        raise ValueError("grid and coefficients must be positive and finite")
    diag = a[:-1] + a[1:]
    if outgoing:
        diag = np.r_[diag, a[-1]]
    m = np.full_like(diag, h)
    r = np.zeros_like(diag)
    if outgoing:
        m[-1] *= 0.5
        r[-1] = outgoing
    return m, r, diag, -a[1 : len(diag)]


def multiply(diag, off, q):
    u = diag * q
    u[1:] += off * q[:-1]
    u[:-1] += off * q[1:]
    return u


def wave(method, h, face, k, steps, q0, v0, outgoing=0.0, probe=None, record=False, budget=False):
    """Initial vectors include fixed nodes. Return final full field plus diagnostics.
    probe is distance in mesh intervals from left, so stations can be off the grid.
    Leapfrog energies at half steps, midpoint energies at integer steps.
    """
    m, r, d, e = matrices(h, face, outgoing)
    sl = slice(1, None if outgoing else -1)
    if len(q0) != len(face) + 1 or len(v0) != len(q0) or k <= 0 or steps < 1:
        raise ValueError("invalid initial data or step")
    if q0[0] or v0[0] or (not outgoing and (q0[-1] or v0[-1])):
        raise ValueError("incompatible endpoint")
    q = np.asarray(q0[sl], float).copy()
    v = np.asarray(v0[sl], float).copy()
    trace = np.zeros(steps + 1)
    if probe is not None:
        j = int(probe) - 1
        w = probe - int(probe)
        if not (0 <= j < len(m) - 1):
            raise ValueError("use an interior probe")
    snap = []
    take = set(np.linspace(0, steps, 155).round().astype(int)) if record else set()

    def store(n):
        if probe is not None:
            trace[n] = (1 - w) * q[j] + w * q[j + 1]
        if n in take:
            snap.append(np.r_[0.0, q] if outgoing else np.r_[0.0, q, 0.0])

    def K(p):
        return multiply(d, e, p)

    def energy(p, z, b):
        return 0.5 * ((m * z * z).sum() + (b * K(p)).sum())

    store(0)
    bal = []
    loss = 0.0
    maxres = 0.0
    if method == "LF":
        if k * np.sqrt(max(face)) / h >= 1:
            raise ValueError("strict wave CFL required in event solver")
        old, q = q, q + k * v - 0.5 * k * k * (K(q) + r * v) / m
        store(1)
        if budget:
            bal.append((0.5 * k, energy(q, (q - old) / k, old), 0.0))
        plus, minus = m + 0.5 * k * r, m - 0.5 * k * r
        for n in range(2, steps + 1):
            nxt = (2 * m * q - minus * old - k * k * K(q)) / plus
            loss += r[-1] * (nxt[-1] - old[-1]) ** 2 / (4 * k)
            old, q = q, nxt
            store(n)
            if budget:
                bal.append(((n - 0.5) * k, energy(q, (q - old) / k, old), loss))
    elif method == "MP":
        a, b = m + 0.5 * k * r + 0.25 * k * k * d, 0.25 * k * k * e
        fact, sub, info = dpttrf(a, b)
        if info:
            raise ArithmeticError(("DPTTRF", info))
        if budget:
            bal.append((0.0, energy(q, v, q), 0.0))
        for n in range(1, steps + 1):
            rhs = m * v - 0.5 * k * K(q)
            vel, info = dpttrs(fact, sub, rhs[:, None])
            if info:
                raise ArithmeticError(("DPTTRS", info))
            vel = vel[:, 0]
            if n in (1, steps // 2, steps):
                scale = max(abs(rhs).max(), np.finfo(float).tiny)
                maxres = max(maxres, abs(multiply(a, b, vel) - rhs).max() / scale)
            loss += k * r[-1] * vel[-1] ** 2
            q += k * vel
            v = 2 * vel - v
            store(n)
            if budget:
                bal.append((n * k, energy(q, v, q), loss))
    else:
        raise ValueError(method)
    full = np.zeros(len(q0))
    full[sl] = q
    if not np.isfinite(full).all():
        raise ArithmeticError("nonfinite field")
    return full, trace, np.array(bal), maxres, (np.array(sorted(take)) * k, np.array(snap))


def upwind(p0, m0, courant, steps, probe, opened):
    """Cell averages of right and left characteristics, upwind flux and Euler step."""
    if not 0 <= courant <= 1:
        raise ValueError("upwind CFL")
    p, m = p0.copy(), m0.copy()
    i = int(probe - 0.5)
    w = probe - 0.5 - i
    y = np.empty(steps + 1)
    for n in range(steps + 1):
        y[n] = (1 - w) * (p[i] + m[i]) + w * (p[i + 1] + m[i + 1])
        if n == steps:
            break
        pin, min_ = -m[0], 0.0 if opened else -p[-1]
        p[1:] += courant * (p[:-1] - p[1:])
        m[:-1] += courant * (m[1:] - m[:-1])
        p[0] += courant * (pin - p[0])
        m[-1] += courant * (min_ - m[-1])
    return y
