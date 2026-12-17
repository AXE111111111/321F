"""Offline extraction of two 1-D depth profiles from the archived ETOPO cells.

The geometry uses a sphere, the raster is registered at pixel centres, and the
1-D profiles are evaluated at equal arc length. This is a prescribed path,
not a ray-tracing calculation. Run the optional data/etopo/rebuild.py only
when rebuilding the archived raw cells from the original NOAA GeoTIFFs.
"""

from pathlib import Path
import csv
import hashlib
import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "etopo"
SOURCE = (38.322, 142.369)
STATIONS = {21418: (38.718, 148.698), 21413: (30.528, 152.123)}
R_KM = 6371.0
G = 9.81
CATALOGUE_M = {21418: 5500.0, 21413: 5874.0}
N_PROFILE = 20001
SAMPLES_PER_DEG = 240.0


def unit_xyz(position):
    lat, lon = np.deg2rad(position)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def arc(station, n=N_PROFILE):
    """Return arc length (km), latitude and longitude (degrees) on the minor arc."""
    a = unit_xyz(SOURCE)
    b = unit_xyz(STATIONS[int(station)])
    angle = np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))
    theta = np.linspace(0.0, angle, n)
    xyz = (np.outer(np.sin(angle - theta), a) + np.outer(np.sin(theta), b)) / np.sin(angle)
    lat = np.rad2deg(np.arcsin(xyz[:, 2]))
    lon = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    return R_KM * theta, lat, lon


def pixels(lat, lon):
    """Indices on the merged 15-arcsecond NOAA grid, before cropping."""
    return (45.0 - lat) * SAMPLES_PER_DEG - 0.5, (lon - 135.0) * SAMPLES_PER_DEG - 0.5


def load_grid():
    filename = DATA / "etopo_cells.npz"
    expected_hash = (DATA / "etopo_cells.sha256").read_text().split()[0]
    if hashlib.sha256(filename.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("ETOPO archive checksum failed")
    with np.load(filename, allow_pickle=False) as bank:
        return bank["elevation_m"], int(bank["row0"]), int(bank["col0"])


def profile(station, n=N_PROFILE, grid=None):
    """Bilinear weights on neighbouring pixel centres, in float64."""
    if grid is None:
        grid = load_grid()
    z, row0, col0 = grid
    x, lat, lon = arc(station, n)
    row, col = pixels(lat, lon)
    row, col = row - row0, col - col0
    i, j = np.floor(row).astype(int), np.floor(col).astype(int)
    if i.min() < 0 or j.min() < 0 or i.max() + 1 >= z.shape[0] or j.max() + 1 >= z.shape[1]:
        raise ValueError("Route leaves ETOPO subset")
    a, b = row - i, col - j
    north = (1 - b) * z[i, j] + b * z[i, j + 1]
    south = (1 - b) * z[i + 1, j] + b * z[i + 1, j + 1]
    depth = -((1 - a) * north + a * south)
    if np.any(~np.isfinite(depth)) or depth.min() <= 0.0 or depth.max() >= 99999.0:
        raise ValueError("Missing or non-ocean cell on path")
    return x, depth


def travel_seconds(x_km, h_m):
    """Composite trapezoidal rule for the front, on the supplied arc nodes."""
    slowness = 1.0 / np.sqrt(G * h_m)
    return 500.0 * np.dot(np.diff(x_km), slowness[:-1] + slowness[1:])


def route_diagnostics(out, grid):
    """Separate the near-source and offshore contributions to the depth change."""
    with (out / "depth_contributions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "station",
                "from_km",
                "to_km",
                "catalogue_m",
                "constant_s",
                "etopo_s",
                "difference_s",
            ]
        )
        for station, h0 in CATALOGUE_M.items():
            x, h = profile(station, grid=grid)
            # Include a node exactly at the prechosen 100 km split.
            for lo, hi in [(0.0, 100.0), (100.0, x[-1]), (0.0, x[-1])]:
                u = np.r_[lo, x[(x > lo) & (x < hi)], hi]
                ht = np.interp(u, x, h)
                variable = travel_seconds(u, ht)
                constant = 1000.0 * (hi - lo) / np.sqrt(G * h0)
                w.writerow([station, lo, hi, h0, constant, variable, variable - constant])
    # Every pixel used on this particular arc lies inside the study rectangle.
    # Bilinear weights are nonnegative and sum to one, so its deepest cell
    # bounds all interpolated depths along this arc and their linear interpolant.
    z, row0, col0 = grid
    lat = 45 - (row0 + np.arange(z.shape[0]) + 0.5) / SAMPLES_PER_DEG
    lon = 135 + (col0 + np.arange(z.shape[1]) + 0.5) / SAMPLES_PER_DEG
    rr = (lat >= 38.28) & (lat <= 38.77)
    cc = (lon >= 142.34) & (lon <= 148.73)
    patch = z[np.ix_(rr, cc)]
    x, p, l = arc(21418)
    i, j = pixels(p, l)
    i = np.floor(i - row0).astype(int)
    j = np.floor(j - col0).astype(int)
    if not (np.isfinite(patch).all() and (rr[i] & rr[i + 1] & cc[j] & cc[j + 1]).all()):
        raise ValueError("21418 route not covered by the rectangle")
    deepest = -float(patch.min())
    bound_s = 1000 * x[-1] / np.sqrt(G * deepest)
    with (out / "depth_bound_21418.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["region_cells", "max_depth_m", "distance_km", "front_lower_bound_s"])
        w.writerow([patch.size, deepest, x[-1], bound_s])


def run(out):
    """Write profiles and a direct-grid quadrature refinement audit."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grid = load_grid()
    route_diagnostics(out, grid)
    with (out / "bathymetry_checks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "station",
                "arc_nodes",
                "distance_km",
                "spacing_m",
                "source_depth_m",
                "receiver_depth_m",
                "min_depth_m",
                "max_depth_m",
                "arc_km_at_max_depth",
                "front_s",
            ]
        )
        for station in STATIONS:
            for n in (1001, 10001, N_PROFILE, 100001):
                x, h = profile(station, n, grid)
                w.writerow(
                    [
                        station,
                        n,
                        x[-1],
                        1000 * x[1],
                        h[0],
                        h[-1],
                        h.min(),
                        h.max(),
                        x[h.argmax()],
                        travel_seconds(x, h),
                    ]
                )
                if n == N_PROFILE:
                    np.savetxt(
                        out / f"profile_{station}.csv",
                        np.column_stack((x, h)),
                        header="x_km,depth_m",
                        delimiter=",",
                        comments="",
                        fmt="%.12f",
                    )


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "results")
