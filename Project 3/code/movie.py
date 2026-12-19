"""Short-domain wave fields and buoy histories, with fixed axes and exact solutions.

Input snapshots.npz contains x in km, t in s, station in km, and fields
fixed, opened of shape (len(t), len(x)) in metres. No synthetic frames are
interpolated in time. Sampled station values are linear in the two adjacent
spatial nodes. GIF and static PDF use the same data.
"""

from pathlib import Path
import json
import math
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

NAVY, RED, TEAL = "#23426B", "#B03A2E", "#00716F"
INK, GREY, HAIR = "#1F2933", "#465C71", "#CBD6DF"
BG = "#FFFFFF"
C = math.sqrt(9.81 * 5500) / 1000.0  # km/s
W = 120.0  # km
END = 620.0  # km
NUM_STEPS = 1534
CONFIG = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "text.color": INK,
    "axes.labelcolor": GREY,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "axes.edgecolor": HAIR,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "pdf.compression": 9,
    "savefig.facecolor": BG,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.unicode_minus": True,
}


def pulse(x):
    """Initial profile, x in km."""
    return np.where((-W <= x) & (x <= 0), np.sin(np.pi * x / W) ** 2, 0.0)


def _reference(x, t):
    """Image solution on the short domain before any left boundary influence."""
    direct = pulse(x - C * t)
    return direct - pulse(2 * END - x - C * t), direct


def _axes(ax, xx, xticks, size, labels=True):
    ax.set_xlim(*xx)
    ax.set_xticks(xticks)
    ax.set_ylim(-1.19, 1.19)
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=size, length=2, width=0.6, pad=4, labelleft=labels)
    for y in [-1, 0, 1]:
        ax.axhline(y, color=HAIR if y else "#95A9BC", lw=0.55 if y else 0.7, zorder=0)
    ax.set_axisbelow(True)


def _static(out, x, t, station, fixed, opened):
    # Two analytic markers share a position where the traces agree. The
    # radiating trace is wider so coincidence remains legible in monochrome.
    targets = ((station + 28) / C, (END + 40) / C, (2 * END - station + W / 2) / C)
    chosen = [int(np.argmin(abs(t - time))) for time in targets]
    titles = ["Incident wave", "At the right end", "Return at the buoy"]
    fig = plt.figure(figsize=(10.4, 3.30))
    for i, (k, title) in enumerate(zip(chosen, titles)):
        ax = fig.add_axes([0.060 + 0.314 * i, 0.219, 0.283, 0.55])
        _axes(ax, (405, 630), [420, 480, 540, 600], 11.0, labels=i == 0)
        ax.axvline(station, ls=(0, (3, 2)), lw=1.0, color=GREY, zorder=1)
        ax.axvline(END, lw=1.65, color=INK, zorder=1)
        ax.plot(x, opened[k], color=TEAL, lw=3.4, zorder=2)
        ax.plot(x, fixed[k], color=RED, lw=1.45, ls=(0, (5, 2.3)), zorder=3)
        xmark = np.arange(410, 621, 10)
        exact, free = _reference(xmark, t[k])
        for y in (exact, free):
            ax.plot(
                xmark, y, ls="none", marker="o", ms=3.2, mec=NAVY, mfc="white", mew=0.85, zorder=4
            )
        ax.set_title(f"{title}   /   {t[k]:.0f} s", color=NAVY, fontsize=12.4, loc="left", pad=7)
        if not i:
            ax.set_ylabel("Elevation (m)", fontsize=11.8)
        if i == 1:
            ax.set_xlabel("Position along the path (km)", fontsize=11.8, labelpad=4)
    key = [
        Line2D([], [], lw=2.2, color=RED, ls=(0, (5, 2.3)), label="Fixed"),
        Line2D([], [], lw=2.7, color=TEAL, label="Radiating"),
        Line2D(
            [], [], ls="none", marker="o", ms=4, mec=NAVY, mfc="white", label="Exact solutions"
        ),
        Line2D([], [], lw=1.2, ls=(0, (3, 2)), color=GREY, label=f"Buoy at {station:.2f} km"),
        Line2D([], [], lw=1.7, color=INK, label="End at 620 km"),
    ]
    fig.legend(
        handles=key,
        loc="upper center",
        ncol=5,
        frameon=False,
        fontsize=11.2,
        borderaxespad=0,
        bbox_to_anchor=(0.51, 1),
        columnspacing=1.4,
        handletextpad=0.5,
    )
    fig.savefig(out / "evolution.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return chosen


def _palette():
    """Common anti-aliased palette for constant colours across frames."""
    bases = [
        INK,
        NAVY,
        RED,
        TEAL,
        GREY,
        HAIR,
        "#95A9BC",
        "#F8E8E5",
        "#E6F2F2",
        "#F8F1EE",
        "#7E96B0",
    ]
    colors = [[255, 255, 255]]
    for h in bases:
        target = np.array(Image.new("RGB", (1, 1), h).getpixel((0, 0)))
        for a in np.linspace(1, 0.04, 23):
            colors.append(np.rint(a * target + (1 - a) * 255).astype(int).tolist())
    colors.extend([[255, 255, 255]] * (256 - len(colors)))
    p = Image.new("P", (1, 1))
    p.putpalette(np.ravel(colors).tolist())
    return p


def _movie(out, x, t, station, fixed, opened, h, k):
    """Render two synchronized spatial fields and station histories."""
    fig = plt.figure(figsize=(12.4, 7.55), dpi=100)
    fig.text(
        0.043,
        0.925,
        "The fixed end sends an inverted pulse back to the buoy",
        color=NAVY,
        fontsize=22.0,
        weight="bold",
    )
    fig.text(
        0.044,
        0.873,
        f"Leapfrog     /     Depth 5,500 m     /     Grid {h:g} km     /     "
        f"Time step {k:.4f} s     /     Courant number {C*k/h:.4f}",
        fontsize=14.5,
        color=GREY,
    )
    fig.add_artist(
        Line2D([0.044, 0.960], [0.849, 0.849], lw=0.9, color=HAIR, transform=fig.transFigure)
    )
    timebox = fig.text(0.959, 0.928, "", ha="right", fontsize=20, color=NAVY)
    counter = fig.text(0.959, 0.873, "", ha="right", fontsize=14, color=GREY)
    live = [timebox, counter]
    upper = []
    for i, (name, color) in enumerate([("Fixed right end", RED), ("Radiating right end", TEAL)]):
        ax = fig.add_axes([0.078 + 0.475 * i, 0.558, 0.405, 0.202])
        _axes(ax, (-145, 645), [-100, 0, 100, 200, 300, 400, 500, 600], 12.3)
        ax.set_ylabel("Elevation (m)", fontsize=13)
        ax.set_xlabel("Position (km)", fontsize=13, labelpad=2)
        ax.set_title(name, loc="left", fontsize=17, color=color, pad=11, weight="bold")
        ax.axvline(station, ls=(0, (3.0, 2)), lw=1.2, color=GREY, zorder=1)
        ax.axvline(END, lw=1.7, color=INK, zorder=1)
        v = ax.text(0.995, 1.09, "", ha="right", fontsize=14, color=color, transform=ax.transAxes)
        (line,) = ax.plot([], [], lw=2.5, color=color, zorder=3)
        (sample,) = ax.plot(
            [], [], ls="none", marker="o", mfc="white", mec=NAVY, mew=1, ms=4.2, zorder=4
        )
        (dot,) = ax.plot(
            [], [], ls="none", marker="o", mfc=color, mec="white", mew=1, ms=7, zorder=5
        )
        upper.append((line, sample, dot, v))
        live.extend([line, sample, dot, v])
    lower = fig.add_axes([0.078, 0.152, 0.880, 0.202])
    _axes(lower, (0, t[-1]), [0, 500, 1000, 1500, 2000, 2500, 3000, 3300], 12.5)
    lower.set_ylabel("Elevation (m)", fontsize=13)
    lower.set_xlabel("Time since origin (s)", fontsize=13, labelpad=2)
    lower.set_title(
        f"Simulated buoy record at {station:.2f} km",
        loc="left",
        color=NAVY,
        fontsize=17,
        weight="bold",
        pad=10,
    )
    lower.axvspan((2 * END - station) / C, t[-1], color="#F8F1EE", zorder=-1)
    lower.text(
        0.997,
        1.10,
        "Shaded interval starts at the predicted return, 2,961 s",
        transform=lower.transAxes,
        fontsize=13.3,
        ha="right",
        color=GREY,
    )
    lower.text(0.028, 0.79, "Fixed", transform=lower.transAxes, fontsize=13.8, color=RED)
    lower.text(0.028, 0.105, "Radiating", transform=lower.transAxes, fontsize=13.8, color=TEAL)
    for level, color, ls in ((0.82, RED, "--"), (0.15, TEAL, "-")):
        lower.plot(
            [0.120, 0.168], [level, level], transform=lower.transAxes, lw=2.5, ls=ls, color=color
        )
    # A true data-space time cursor moves across fixed axes.
    cursor = lower.axvline(0, ls="-", color=GREY, lw=1.0, zorder=1)
    (gopen,) = lower.plot([], [], lw=3.4, color=TEAL, zorder=2)
    (gfix,) = lower.plot([], [], lw=1.8, ls=(0, (4, 2)), color=RED, zorder=3)
    tips = []
    for color in (RED, TEAL):
        (tip,) = lower.plot(
            [], [], ls="none", marker="o", ms=7, mfc=color, mec="white", mew=1, zorder=5
        )
        tips.append(tip)
    live.extend([cursor, gopen, gfix, *tips])
    fig.text(
        0.044,
        0.034,
        "Lines join grid nodes. White circles show exact solutions every 20 km. "
        "Dashed lines mark the buoy. Ends at −1,500 km (off screen) and 620 km.",
        fontsize=12.2,
        color=GREY,
    )
    for artist in live:
        artist.set_animated(True)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    visible = (x >= -148) & (x <= END)
    xs = np.arange(-140, END + 0.1, 20)
    readings = [
        np.array([np.interp(station, x, f) for f in fields]) for fields in (fixed, opened)
    ]
    palette = _palette()
    frames = []
    for i, now in enumerate(t):
        fig.canvas.restore_region(background)
        timebox.set_text(f"t = {now:,.1f} s")
        counter.set_text(f"Frame {i+1} / {len(t)}")
        for j, (fields, ref) in enumerate(zip((fixed, opened), _reference(xs, now))):
            line, sample, dot, v = upper[j]
            line.set_data(x[visible], fields[i, visible])
            sample.set_data(xs, ref)
            value = readings[j][i]
            dot.set_data([station], [value])
            v.set_text(
                (
                    "Buoy   " + (f"{value:+.3f}" if abs(value) >= 0.0005 else "0.000") + " m"
                ).replace("-", "−")
            )
            tips[j].set_data([now], [value])
        gfix.set_data(t[: i + 1], readings[0][: i + 1])
        gopen.set_data(t[: i + 1], readings[1][: i + 1])
        cursor.set_xdata([now, now])
        for artist in live:
            fig.draw_artist(artist)
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    # Retain a constant physical clock except for a pause at each end.
    stamp = np.rint(1200 * (t - t[0]) / (t[-1] - t[0])).astype(int)
    duration = (np.diff(stamp) * 10).tolist() + [1650]
    duration[0] += 500
    frames[0].save(
        out / "boundary.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=duration,
        optimize=False,
        disposal=1,
    )
    plt.close(fig)


def run(out):
    out = Path(out)
    with np.load(out / "snapshots.npz", allow_pickle=False) as data:
        x, t, fixed, opened = [data[key].astype(float) for key in ("x", "t", "fixed", "opened")]
        station = float(np.asarray(data["station"]).item())
    if not (
        x.ndim == t.ndim == 1
        and fixed.shape == opened.shape == (len(t), len(x))
        and np.all(np.diff(t) > 0)
        and np.allclose(x[[0, -1]], [-1500, END])
        and np.allclose(t[[0, -1]], [0, 3300])
        and np.allclose(np.diff(x), 1.0)
        and 552.2 < station < 552.3
        and np.isfinite(fixed).all()
        and np.isfinite(opened).all()
    ):
        raise ValueError("Unexpected short-domain geometry, times or wave field.")
    h, k = x[1] - x[0], t[-1] / NUM_STEPS
    # Compare against independent full histories and the image solution before
    # rendering. This catches switched field labels and spatial/time indexing.
    checks = {}
    for label, field, ref in zip(
        ("fixed", "open"), (fixed, opened), _reference(x[None, :], t[:, None])
    ):
        err = float(np.max(np.abs(field - ref)))
        if err > 0.015:
            raise ValueError(f"{label} snapshot error above 15 mm at the 1 km grid")
        checks[label + "_max_field_error_m"] = err
        path = out / f"station_LF_{label}.csv"
        if path.is_file():
            tm, values = np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)
            history = np.array([np.interp(station, x, y) for y in field])
            mismatch = float(np.max(np.abs(history - np.interp(t, tm, values))))
            if mismatch > 1e-10:
                raise ValueError("Saved wave fields and station trace disagree")
            checks[label + "_max_history_mismatch_m"] = mismatch
    with plt.rc_context(CONFIG):
        snapshots = _static(out, x, t, station, fixed, opened)
        _movie(out, x, t, station, fixed, opened, h, k)
    meta = {
        "data": "snapshots.npz",
        "checks": checks,
        "method": "Leapfrog, constant depth 5500 m",
        "axes": {"x": "km", "t": "s after origin", "station": "km", "fixed": "m", "opened": "m"},
        "fixed_and_opened_shape": [len(t), len(x)],
        "dimension_order": ["t", "x"],
        "h_km": h,
        "k_s": k,
        "steps": NUM_STEPS,
        "courant": C * k / h,
        "speed_km_s": C,
        "static_frames_zero_based": snapshots,
        "static_times_s": [float(t[i]) for i in snapshots],
        "station_interpolation": "linear in x at the saved times",
        "fixed_reference": "pulse(x-c*t)-pulse(2*L-x-c*t)",
        "radiating_reference": "pulse(x-c*t)",
        "pulse": "sin(pi*x/120)^2 over [-120,0] km, zero otherwise, amplitude 1 m",
        "right_end_km": END,
        "expected_return_s": (2 * END - station) / C,
        "note": "History segments connect saved samples. Use full time steps for reported maxima.",
    }
    (out / "movie_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "results")
