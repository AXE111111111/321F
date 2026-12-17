"""DART measurements and an independent, continuous, constant-depth check.

The time index is integer minutes after midnight on 2011-03-11 UTC. Measurement
times must fall on the grid exactly. No pressure observation is resampled.
Run from any directory with "python path/to/observations.py".
"""

import csv
import hashlib
import math
import re
import statistics
from decimal import Decimal
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager, pyplot as plt

DATA = Path(__file__).resolve().parent / "data" / "dart"
ORIGIN = 5 * 3600 + 46 * 60 + 23
BASE = range(300, 345)
START, STOP, LATE = 360, 400, 480
STATIONS = (21418, 21413)
LEVEL = 0.10
NAVY, BRICK, TEAL = "#23426B", "#B03A2E", "#00716F"


def check_inputs():
    """Verify NOAA source bytes before parsing the selected records."""
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source bytes changed for {name}. See data/dart/README.md")


def station_info(site):
    """Use the event catalogue consistently, including its nominal depths."""
    page = (DATA / "2011honshu_dart.html").read_text(encoding="utf-8")
    block = next(b for b in page.split("<tr>") if f">{site}</td>" in b)
    fields = re.findall(r"<td[^>]*>([0-9.]+)</td>", block.split("</tr>")[0])
    if len(fields) != 4 or int(fields[0]) != site:
        raise ValueError(f"Check event catalogue entry for {site}")
    H, lat, lon = map(float, fields[1:])
    # Haversine formula on the same sphere as the model geometry.
    p, q, r, s = map(math.radians, (38.322, 142.369, lat, lon))
    a = math.sin((r - p) / 2) ** 2 + math.cos(p) * math.cos(r) * math.sin((s - q) / 2) ** 2
    distance = 2 * 6371000 * math.asin(math.sqrt(a))
    return H, lat, lon, distance


def readings(site):
    """Return (height, fitted tide, native residual) in m, keyed by clock minute."""
    rows = {}
    filename = DATA / f"dart{site}_20110301to20110320_meter.txt"
    for line in filename.read_text(encoding="ascii").splitlines():
        cols = line.split()
        year, month, day, hour, minute, second = map(int, cols[1:7])
        stamp = 60 * hour + minute
        if (year, month, day) != (2011, 3, 11) or second != 0 or not BASE.start <= stamp <= LATE:
            continue
        values = tuple(map(Decimal, cols[7:10]))
        if not all(x.is_finite() and x != 9999 for x in values):
            continue
        if stamp in rows:
            raise ValueError(f"Duplicate minute {stamp} at {site}")
        rows[stamp] = values
    if not all(i in rows for i in BASE):
        raise ValueError("Baseline coverage changed")
    return rows


def detect(y, end=STOP, level=LEVEL, stride=1, phase=0, start=START):
    """First of two valid adjacent sampled times. A missing sample breaks a pair."""
    if stride <= 0 or not 0 <= phase < stride:
        raise ValueError("Invalid sampling interval or phase")
    for i in range(start + phase, end - stride + 1, stride):
        if y.get(i, -math.inf) >= level and y.get(i + stride, -math.inf) >= level:
            return i
    return None


def exact_pulse(stamp, H, distance):
    """Model elevation at the same UTC instant, with A=1 m and W=120 km."""
    xi = distance - math.sqrt(9.81 * H) * (60 * stamp - ORIGIN)
    return math.sin(math.pi * xi / 120000) ** 2 if -120000 <= xi <= 0 else 0.0


def utc(i):
    return "" if i is None else f"{i//60:02d}:{i%60:02d}"


def write_csv(out, name, fields, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(fields.split())
        writer.writerows(rows)


def verify():
    # Equality counts. A lone final point, a gap or a NaN cannot create a hit.
    if detect({398: 0.1, 399: 0.1}) != 398 or detect({399: 0.15, 400: 0.1}) != 399:
        raise AssertionError("Threshold equality or inclusive end failed")
    if any(
        detect(t) is not None
        for t in (
            {400: 1.0},
            {400: 1.0, 401: 1.0},
            {362: 1.0, 364: 1.0},
            {360: float("nan"), 361: 1.0},
        )
    ):
        raise AssertionError("A non-pair was counted")


def plot(out, records):
    # Prefer the P2 typeface. Portable fallbacks only change the lettering.
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next(f for f in ("TeX Gyre Pagella", "P052", "DejaVu Serif") if f in fonts)
    style = {
        "font.family": family,
        "font.size": 9.6,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#8793A1",
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": "#38485A",
        "ytick.color": "#38485A",
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
    }
    with mpl.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7.65, 2.92))
        fig.subplots_adjust(left=0.088, right=0.974, bottom=0.207, top=0.786, wspace=0.21)
        for ax, site in zip(axes, STATIONS):
            obs, sim = records[site]
            first = site == 21418
            lo, hi = (START, STOP) if first else (START, LATE)
            x = list(range(lo, hi + 1))
            i, j = detect(obs, hi), detect(sim, hi)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DFE6ED", lw=0.45)
            ax.axhline(LEVEL, color=BRICK, ls=":", lw=1.1)
            ax.plot(
                x,
                [obs.get(t, math.nan) for t in x],
                color=NAVY,
                lw=1.05,
                marker=".",
                ms=2.4 if first else 1.4,
                label="DART residual after centring",
            )
            ax.plot(
                x,
                [sim[t] for t in x],
                color=TEAL,
                lw=1.35,
                dashes=(3, 1.55),
                label="Exact constant-depth pulse",
            )
            ax.scatter(
                [i, i + 1],
                [obs[i], obs[i + 1]],
                s=17,
                marker="o",
                color=BRICK,
                zorder=4,
                label="First observed pair",
            )
            ax.scatter(
                [j], [sim[j]], s=20, marker="D", edgecolor=TEAL, facecolor="white", zorder=4
            )
            ax.annotate(
                utc(i),
                xy=(i, obs[i]),
                xytext=(i - (hi - lo) * (0.133 if first else 0.23), 0.89 if first else 0.63),
                ha="right",
                color=BRICK,
                fontsize=9.6,
                arrowprops=dict(arrowstyle="-", lw=0.75, color=BRICK),
            )
            ax.annotate(
                utc(j),
                xy=(j, sim[j]),
                xytext=(j + (hi - lo) * 0.153, 0.50 if first else 0.32),
                ha="left",
                color=TEAL,
                fontsize=9.6,
                arrowprops=dict(arrowstyle="-", lw=0.8, color=TEAL),
            )
            step = 10 if first else 30
            labels = list(range(lo, hi + 1, step))
            ax.set_xticks(labels, [utc(t) for t in labels], fontsize=9)
            ax.set_xlim(lo, hi)
            if first:
                ax.set_yticks([-1, 0, 1, 2])
                ax.set_ylim(-1.11, 2.10)
                ax.set_ylabel("Equivalent height (m)")
            else:
                ax.set_yticks([-0.4, 0, 0.4, 0.8])
                ax.set_ylim(-0.50, 1.08)
                ax.axvline(STOP, color="#7C8897", linewidth=0.7, dashes=(2, 2))
                ax.text(STOP - 2, 0.94, "06:40", fontsize=8.7, ha="right", color="#536272")
            ax.set_title(
                f"DART {site}" + ("   /   primary window" if first else "   /   extended window"),
                loc="left",
                pad=6,
                fontsize=10.3,
                color=NAVY,
            )
            ax.set_xlabel("11 March 2011 (UTC)", fontsize=9, labelpad=3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.52, 1.015),
            ncol=3,
            frameon=False,
            fontsize=9.4,
            columnspacing=1.5,
            handletextpad=0.5,
        )
        fig.savefig(
            out / "dart_observations.pdf", metadata={"CreationDate": None, "ModDate": None}
        )
        plt.close(fig)


def run(out):
    """Regenerate UTC traces, timing checks, paired sensitivity and a vector plot."""
    check_inputs()
    verify()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summaries, sensitivity, traces, records = [], [], [], {}
    for site in STATIONS:
        H, lat, lon, D = station_info(site)
        rows = readings(site)
        b = statistics.median(rows[t][2] for t in BASE)
        # Decimal subtraction preserves equality at the five-decimal precision.
        y = {t: float(v[2] - b) for t, v in rows.items()}
        sim = {t: exact_pulse(t, H, D) for t in range(BASE.start, LATE + 1)}
        records[site] = (y, sim)
        direct = {t: h - tide for t, (h, tide, _) in rows.items()}
        b2 = statistics.median(direct[t] for t in BASE)
        reconstructed = {t: float(d - b2) for t, d in direct.items()}
        error = max(abs(direct[t] - rows[t][2]) for t in rows)
        if error > Decimal("0.00002"):
            raise ValueError(f"Raw/tide/residual inconsistency at {site}")
        for t in range(BASE.start, LATE + 1):
            obs = [*rows[t], f"{y[t]:.5f}"] if t in rows else [""] * 4
            traces.append((site, utc(t), 60 * t - ORIGIN, *obs, f"{sim[t]:.10f}"))
        for end in (STOP, LATE):
            i, j = detect(y, end), detect(sim, end)
            check = detect(reconstructed, end)
            if i != check:
                raise ValueError("Raw-minus-tide reconstruction altered detection")
            valid = sum(t in y for t in range(START, end + 1))
            gap = "" if i is None or j is None else j - i
            summaries.append(
                (
                    site,
                    H,
                    lat,
                    lon,
                    f"{D:.4f}",
                    b,
                    b2,
                    error,
                    utc(START),
                    utc(end),
                    valid,
                    utc(i),
                    utc(check),
                    utc(j),
                    gap,
                )
            )
            checks = [(1, 0, v) for v in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)]
            checks += [(s, p, LEVEL) for s in (2, 3, 5) for p in range(s)]
            for s, p, level in checks:
                a = detect(y, end, level, s, p)
                m = detect(sim, end, level, s, p)
                sensitivity.append(
                    (
                        site,
                        utc(end),
                        f"{level:.2f}",
                        s,
                        p,
                        utc(a),
                        utc(m),
                        "" if a is None or m is None else m - a,
                    )
                )
    write_csv(
        out,
        "dart_minutes.csv",
        "station utc seconds_after_origin raw_m fitted_tide_m residual_m corrected_m exact_m",
        traces,
    )
    write_csv(
        out,
        "dart_summary.csv",
        "station depth_m lat_N lon_E distance_m baseline_m baseline_reconstructed_m "
        "max_raw_minus_tide_vs_residual_m start_utc end_utc valid_minutes observed_utc "
        "reconstructed_utc exact_utc exact_minus_observed_min",
        summaries,
    )
    write_csv(
        out,
        "dart_sensitivity.csv",
        "station end_utc threshold_m stride_min offset_min observed_utc exact_utc "
        "exact_minus_observed_min",
        sensitivity,
    )
    plot(out, records)
    return records


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "results")
