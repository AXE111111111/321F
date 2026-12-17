"""Optional NOAA re-fetch and lossless subsetting. Never called by the offline run.

Examples from the directory holding bathymetry.py:
    python data/etopo/rebuild.py
    python data/etopo/rebuild.py --tiles /path/to/previous/downloads
Requires Pillow with libtiff/deflate support in addition to NumPy and SciPy.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import bathymetry as bt

PREFIX = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/"
HASHES = {
    135: "3bc9f9dd2d6403b20e8d2b9e0142ef41c6d0c8ed2c79bdbac4531bb09862308e",
    150: "f23f0ee8d075752dcc5e5c18bd42f3999bcfcf071ed9ab3517310b769852e4eb",
}


def load_tile(west, directory):
    name = f"ETOPO_2022_v1_15s_N45E{west}_surface.tif"
    tile = directory / name
    if not tile.exists():
        print(f"Fetching {PREFIX+name}")
        with urlopen(PREFIX + name, timeout=150) as source:
            tile.write_bytes(source.read())
    if hashlib.sha256(tile.read_bytes()).hexdigest() != HASHES[west]:
        raise ValueError(f"NOAA file checksum mismatch for {name}")
    with Image.open(tile) as im:
        tags = im.tag_v2
        if im.size != (3600, 3600) or im.mode != "F" or tags[33922][3:5] != (west, 45):
            raise ValueError("Unexpected GeoTIFF coordinates or pixel type")
        np.testing.assert_allclose(tags[33550][:2], [1 / 240, 1 / 240], rtol=1.0e-12)
        keys = np.asarray(tags[34735][4:]).reshape(-1, 4)
        if [1025, 0, 1, 1] not in keys.tolist():
            raise ValueError("PixelIsArea expected")
        return np.asarray(im).copy()


def archive(directory):
    full = np.hstack([load_tile(west, directory) for west in (135, 150)])
    # 21418: keep the rectangular region of the original study, using pixel centres.
    lat = 45 - (np.arange(3600) + 0.5) / 240
    lon = 135 + (np.arange(7200) + 0.5) / 240
    keep = np.zeros(full.shape, dtype=bool)
    keep[np.ix_((lat >= 38.28) & (lat <= 38.77), (lon >= 142.34) & (lon <= 148.73))] = True
    print("21418 rectangle cells and maximum depth", keep.sum(), -full[keep].min())
    # 21413: keep a small corridor plus a halo around its interpolation stencils.
    _, p, l = bt.arc(21413, 100001)
    r, c = bt.pixels(p, l)
    ij = np.unique(np.floor(np.column_stack((r, c))).astype(int), axis=0)
    for i, j in ij:
        keep[i - 3 : i + 5, j - 3 : j + 5] = True
    if np.any(~np.isfinite(full[keep])) or np.any(full[keep] == -99999):
        raise ValueError("NoData in extract")
    row_ix, col_ix = np.nonzero(keep)
    row0, col0 = row_ix.min(), col_ix.min()
    box = np.s_[row0 : row_ix.max() + 1, col0 : col_ix.max() + 1]
    z = np.where(keep[box], full[box], np.float32(np.nan))
    print("Retained cells", np.isfinite(z).sum())
    # Compare the offline interpolation routine with SciPy on the uncut tiles.
    for station in bt.STATIONS:
        _, p, l = bt.arc(station)
        full_h = -map_coordinates(full, bt.pixels(p, l), order=1, output=np.float64)
        _, archived_h = bt.profile(station, grid=(z, row0, col0))
        np.testing.assert_allclose(archived_h, full_h, rtol=0, atol=1e-8)
        print(station, "max depth difference (m)", np.abs(archived_h - full_h).max())
    target = HERE / "etopo_cells.npz"
    np.savez_compressed(target, elevation_m=z, row0=row0, col0=col0)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    (HERE / "etopo_cells.sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tiles", type=Path, help="GeoTIFF folder, missing tiles will be downloaded"
    )
    args = parser.parse_args()
    if args.tiles is None:
        with tempfile.TemporaryDirectory() as d:
            archive(Path(d))
    else:
        args.tiles.mkdir(exist_ok=True, parents=True)
        archive(args.tiles)
