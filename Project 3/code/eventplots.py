"""Report and talk figures. Everything is read from generated tables."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import ScalarFormatter
from event import distance, G, stations, short

navy, brick, teal, grey, hair = "#23426B", "#B03A2E", "#00716F", "#42566A", "#DBE3EA"
fonts = {f.name for f in font_manager.fontManager.ttflist}
face = next(f for f in ["TeX Gyre Pagella", "P052", "DejaVu Serif"] if f in fonts)
style = {
    "font.family": face,
    "mathtext.fontset": "stix",
    "font.size": 9.4,
    "legend.fontsize": 8.7,
    "text.color": navy,
    "axes.labelcolor": grey,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#B2C0CE",
    "xtick.color": grey,
    "ytick.color": grey,
    "axes.titlepad": 7,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "axes.titlesize": 10.3,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "axes.titlecolor": navy,
    "lines.linewidth": 1.55,
    "axes.axisbelow": True,
}


def save(fig, out, name):
    fig.savefig(
        out / f"{name}.pdf",
        bbox_inches="tight",
        pad_inches=0.065,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def table(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def run(out):
    out = Path(out)
    with plt.rc_context(style):
        boundary(out)
        bathy(out)
        transfer(out)
        reflection(out)
        rates(out)


def boundary(out):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(7.25, 2.36), gridspec_kw={"width_ratios": [1.28, 1]}
    )
    fig.subplots_adjust(wspace=0.32)
    c = (G * 5500) ** 0.5
    t0 = (2 * short - distance(21418)) / c
    a.axvspan(t0, 3300, color="#FAEEEA")
    for method, col in [("LF", navy), ("MP", teal)]:
        z = {}
        for bc in ["fixed", "open", "far"]:
            t, z[bc] = np.loadtxt(
                out / f"station_{method}_{bc}.csv", delimiter=",", skiprows=1, unpack=True
            )
        if method == "LF":
            for name, color, dash, label in [
                ("fixed", brick, "-", "Fixed"),
                ("open", teal, "-", "Radiating"),
                ("far", navy, "--", "Far"),
            ]:
                a.plot(t, z[name], color=color, ls=dash, label=label)
        b.plot(t, 1000 * (z["open"] - z["far"]), color=col, label=method)
    a.set(
        xlim=(2200, 3300),
        ylim=(-1.14, 1.14),
        xticks=[2200, 2500, 2800, 3100, 3300],
        ylabel="Elevation (m)",
    )
    a.text(t0 + 35, 0.56, "Return\nwindow", ha="left", color=brick, fontsize=8.7)
    a.set_title("Leapfrog at DART 21418", loc="left")
    b.set_title("Radiating minus far", loc="left")
    b.set(
        xlim=(t0, 3300),
        ylim=(-0.116, 0.116),
        xticks=[3000, 3100, 3200, 3300],
        ylabel="Difference (mm)",
    )
    for ax in (a, b):
        ax.grid(axis="y", color=hair, lw=0.55)
        ax.set_xlabel("Seconds after origin")
    a.legend(loc="lower left", labelspacing=0.19)
    b.legend(loc="upper right", ncol=2, columnspacing=0.85, handlelength=1.6)
    save(fig, out, "boundary")


def bathy(out):
    fig, ax = plt.subplots(
        2,
        2,
        figsize=(7.55, 3.35),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [1.1, 1]},
    )
    fig.subplots_adjust(hspace=0.1, wspace=0.12)
    for j, s in enumerate(stations):
        x, h = np.loadtxt(out / f"profile_{s}.csv", delimiter=",", skiprows=1, unpack=True)
        c = np.sqrt(G * stations[s][2])
        d = 1 / np.sqrt(G * h) - 1 / c
        delta = np.r_[0, np.cumsum(500 * np.diff(x) * (d[1:] + d[:-1]))]
        a, b = ax[:, j]
        for u in (a, b):
            u.axvspan(0, 100, color="#F8E9E2")
            u.set_xlim(0, x[-1])
            u.grid(axis="y", color=hair, lw=0.5)
        a.set_title("DART " + str(s), loc="left")
        a.plot(x, h / 1000, color=navy, lw=1.05)
        a.axhline(stations[s][2] / 1000, ls="--", color=teal, lw=1.15)
        a.set(yticks=[0, 2, 4, 6, 8], ylim=(8.4, -0.15))
        b.plot(x, delta, color=brick)
        b.scatter([x[-1]], [delta[-1]], color=brick, s=12, clip_on=False)
        b.text(0.98, 0.12, f"+{delta[-1]:.1f} s", ha="right", color=brick, transform=b.transAxes)
        b.set(xlabel="Distance from origin (km)", yticks=[0, 150, 300, 450], ylim=(-25, 480))
        if j == 0:
            a.set_ylabel("Depth (km)")
            b.set_ylabel("Excess time (s)")
    save(fig, out, "bathy")


def transfer(out):
    tr = table(out / "transfer.csv")
    fig, ax = plt.subplots(figsize=(7.35, 1.53))
    lo, hi = [
        np.array([float(z[k]) / 1000 for z in tr])
        for k in ("equal_minute_low_m", "equal_minute_high_exclusive_m")
    ]
    ax.axvspan(max(lo), min(hi), color="#F3DEBF")
    for j, (l, r) in enumerate(zip(lo, hi)):
        col = (navy, teal)[j]
        y = 1 - j
        ax.hlines(y, l, r, color=col, lw=2.3)
        ax.scatter([l, r], [y, y], s=28, color=[col, "white"], edgecolor=col, lw=1.3, zorder=5)
        ax.text(l - 0.44, y, f"{l:.2f}", color=col, ha="right", va="center")
        ax.text(r + 0.44, y, f"{r:.2f}", color=col, ha="left", va="center")
    ax.text(
        (max(lo) + min(hi)) / 2,
        1.45,
        "1.61 km shared",
        ha="center",
        va="center",
        color=brick,
        fontsize=9,
    )
    ax.set_xlim(148, 184)
    ax.set_ylim(-0.46, 1.78)
    ax.set_yticks([0, 1], ["21413", "21418"])
    ax.set_xlabel("Effective path shortening (km)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, out, "transfer")


def reflection(out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 2.35))
    fig.subplots_adjust(wspace=0.37)
    data = table(out / "reflection.csv")
    for method, col, m in [("LF", navy, "o"), ("MP", brick, "s")]:
        x = np.geomspace(3, 160, 301)
        d = np.cos(np.pi / x)
        gam = np.sqrt(1 - 0.25 * np.sin(np.pi / x) ** 2) if method == "LF" else 1.0
        a.loglog(x, abs((d - gam) / (d + gam)), color=col, lw=1.25, label=method)
        arr = [z for z in data if z["method"] == method]
        a.scatter(
            [float(z["points_per_wave"]) for z in arr],
            [abs(float(z["measured_real"])) for z in arr],
            edgecolors=col,
            facecolors="white",
            marker=m,
            s=15,
            zorder=5,
        )
        t, en, loss = np.loadtxt(
            out / f"energy_21418_flat_open_{method}.csv", delimiter=",", skiprows=1, unpack=True
        )
        if method == "LF":
            b.plot(t, en / en[0], color=navy, label="Inside")
            b.plot(t, loss / en[0], color=teal, ls="--", label="Outflow")
            b.plot(t, (en + loss) / en[0], color=grey, lw=0.9, ls=":", label="Sum")
    a.set(xlabel="Points per wavelength", ylabel="Reflection magnitude", xticks=[3, 10, 40, 160])
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.set_title("Driven harmonic problem", loc="left")
    b.set(
        xlim=(2500, 3300),
        ylim=(-0.06, 1.09),
        xlabel="Seconds after origin",
        ylabel="Fraction of initial energy",
        xticks=[2500, 2700, 2900, 3100, 3300],
    )
    b.set_title("Energy at the open end (LF)", loc="left")
    for u in (a, b):
        u.grid(axis="y", lw=0.5, color=hair)
        u.legend(loc="lower left", labelspacing=0.23)
    save(fig, out, "reflection")


def rates(out):
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.25), sharey=True)
    fig.subplots_adjust(wspace=0.1)
    for s, a in zip(stations, axes):
        start = 42 if s == 21418 else 90
        for model, col, lab in [
            ("local", navy, "Source speed"),
            ("original", brick, "Station speed"),
        ]:
            t, y = np.loadtxt(
                out / f"depth_{s}_{model}_LF.csv", delimiter=",", skiprows=1, unpack=True
            )
            a.plot(t / 60, y, color=col, label=lab)
        a.axhline(0.10, color=grey, ls=":", lw=0.9)
        a.set_title(f"DART {s}", loc="left")
        a.set(
            xlim=(start, 55 if s == 21418 else 112),
            ylim=(-0.04, 1.15),
            xlabel="Minutes after origin",
        )
        a.grid(axis="y", lw=0.5, color=hair)
    axes[0].set_ylabel("Elevation (m)")
    axes[0].legend(loc="upper left", labelspacing=0.26)
    save(fig, out, "rates")


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "results")
