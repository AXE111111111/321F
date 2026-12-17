"""Plot great-circle distances on a map of the two DART stations.

The map is a locator. The coordinate grid is equirectangular at 35.5 N.
ETOPO 2022, 15 arcsec, surface (DOI 10.25921/fd45-gt74) supplies the
coastline and bathymetric shading. Run 'python sitemap.py --tiles DIR'
to regenerate the small relief raster from the two original GeoTIFFs in
DIR. The routine loads the checked source tiles via data/etopo/rebuild.py.
Only the map uses these block means. Neither model uses them.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt

from bathymetry import SOURCE, STATIONS, arc

HERE = Path(__file__).resolve().parent
MAP = HERE / "data" / "etopo" / "locator.npy"
NORTH, SOUTH, WEST, EAST = 41, 30, 135, 155
BLOCK = 8


def make_raster(tiles):
    from data.etopo.rebuild import load_tile

    union = np.hstack([load_tile(west, tiles) for west in (135, 150)])
    z = union[(45 - NORTH) * 240 : (45 - SOUTH) * 240, : (EAST - WEST) * 240]
    if not np.isfinite(z).all() or z.min() < -11500:
        raise ValueError("Missing or invalid elevation.")
    a, b = z.shape
    grid = z.reshape(a // BLOCK, BLOCK, b // BLOCK, BLOCK).mean(axis=(1, 3), dtype=np.float64)
    np.save(MAP, np.rint(grid).astype("<i2"), allow_pickle=False)
    MAP.with_suffix(".sha256").write_text(
        hashlib.sha256(MAP.read_bytes()).hexdigest() + "  " + MAP.name + "\n", encoding="ascii"
    )


def run(out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if (
        hashlib.sha256(MAP.read_bytes()).hexdigest()
        != MAP.with_suffix(".sha256").read_text().split()[0]
    ):
        raise ValueError("Locator grid checksum failed")
    z = np.load(MAP, allow_pickle=False)
    h, w = z.shape
    lon = WEST + (np.arange(w) + 0.5) * BLOCK / 240
    lat = NORTH - (np.arange(h) + 0.5) * BLOCK / 240
    families = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("TeX Gyre Pagella", "P052", "DejaVu Serif") if f in families)
    navy, brick, muted = "#23426B", "#9F3829", "#34465D"
    terrain = LinearSegmentedColormap.from_list(
        "sea", ["#f3f9fc", "#e0eff5", "#c6deeb", "#83b4cd"], N=128
    )
    terrain.set_bad("#e6e4d8")
    with matplotlib.rc_context(
        {
            "font.family": font,
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
            "axes.edgecolor": "#8793A1",
        }
    ):
        fig, ax = plt.subplots(figsize=(4.2, 2.92))
        ax.imshow(
            np.ma.masked_where(z >= 0, -z),
            origin="upper",
            extent=(WEST, EAST, SOUTH, NORTH),
            norm=matplotlib.colors.Normalize(0, 8000, clip=True),
            cmap=terrain,
            interpolation="nearest",
        )
        ax.contour(lon, lat, z, levels=[0], colors=["#7a7d72"], linewidths=0.35)
        ax.set_aspect(1 / np.cos(np.deg2rad((NORTH + SOUTH) / 2)))
        ax.set_xlim(WEST, EAST)
        ax.set_ylim(SOUTH, NORTH)
        ax.set_xticks([138, 144, 150], ["138°E", "144°E", "150°E"])
        ax.set_yticks([32, 36, 40], ["32°N", "36°N", "40°N"])
        ax.tick_params(axis="both", length=2.7, pad=3, labelsize=9.0, colors=muted)
        for station, (p, l) in STATIONS.items():
            _, y, x = arc(station, 401)
            ax.plot(x, y, lw=1.2, color=navy, zorder=3)
            ax.scatter(
                l,
                p,
                s=21,
                facecolor=navy,
                edgecolors="white",
                linewidth=0.55,
                zorder=5,
                marker="s",
            )
        p, l = SOURCE
        ax.scatter(l, p, s=42, facecolor=brick, edgecolors="white", linewidth=0.55, zorder=5)
        ax.text(142.30, 38.95, "Epicentre", ha="left", va="bottom", color=brick)
        ax.text(149.1, 38.73, "DART 21418", ha="left", va="center", color=navy)
        ax.text(151.42, 30.55, "DART 21413", ha="right", va="center", color=navy)
        ax.text(
            139.24,
            36.85,
            "Honshu",
            ha="center",
            va="center",
            rotation=35,
            color="#625948",
            fontsize=9.3,
            fontstyle="italic",
        )
        ax.text(
            143.45,
            33.05,
            "Pacific Ocean",
            ha="center",
            va="center",
            color=muted,
            fontsize=9.3,
            fontstyle="italic",
        )
        fig.tight_layout(pad=0.22)
        fig.savefig(
            out / "sites.pdf",
            bbox_inches="tight",
            pad_inches=0.03,
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path, help="Rebuild the map raster from NOAA tiles")
    args = parser.parse_args()
    if args.tiles:
        make_raster(args.tiles)
    run(HERE / "results")
