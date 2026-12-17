# Bathymetry | source, archive and checks

NOAA National Centers for Environmental Information (2022).
*ETOPO 2022 15 Arc-Second Global Relief Model.* NOAA National Centers for
Environmental Information. [DOI 10.25921/fd45-gt74](https://doi.org/10.25921/fd45-gt74).
[Product page](https://www.ncei.noaa.gov/products/etopo-global-relief-model).
Accessed 14 December 2026. The extract uses the ice-surface elevation version.

## Primary data

The two original raster files were downloaded directly from NOAA. Original
SHA-256 digests, verified before extracting cells, are given below.

| Tile | Size in bytes | SHA-256 |
|---|---:|---|
| [N45E135](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/ETOPO_2022_v1_15s_N45E135_surface.tif) | 17,959,004 | `3bc9f9dd2d6403b20e8d2b9e0142ef41c6d0c8ed2c79bdbac4531bb09862308e` |
| [N45E150](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/ETOPO_2022_v1_15s_N45E150_surface.tif) | 13,203,188 | `f23f0ee8d075752dcc5e5c18bd42f3999bcfcf071ed9ab3517310b769852e4eb` |

The offline archive `etopo_cells.npz` retains 214,376 native float32
elevations in metres relative to EGM2008, with no smoothing or rounding.
It contains all 180,894 pixel centres in the rectangle 38.28–38.77° N,
142.34–148.73° E for 21418, and an additional corridor along the
21413 route. The second corridor includes both sides of each bilinear
stencil plus three extra cells per side. Shared cells are stored once.
The archive omits the rest of the tiles. NaN marks positions outside the
selection. The reader checks the local SHA-256 digest. It rejects any
route with a missing or non-ocean depth.

The two tiles, each 3,600 by 3,600 cells, are joined west to east. For
zero-based indices `i,j` in `elevation_m`, the WGS 84 centre coordinates
are `lat = 45 − (row0 + i + 0.5)/240` and
`lon = 135 + (col0 + j + 0.5)/240`. The scalar offsets `row0,col0` are
included in the archive. The half-pixel shifts follow the GeoTIFF
PixelIsArea registration. A corner convention would move every sample.

## Reproducing the profiles

The main offline run calls `bathymetry.run(out)`. To produce only these
files, run `python bathymetry.py` in the folder containing that script.
It needs only NumPy and the archived subset.

- The source is at 38.322° N, 142.369° E. The endpoints are DART 21418
  at 38.718° N, 148.698° E and DART 21413 at 30.528° N, 152.123° E.
  [NOAA event and station table](https://www.ngdc.noaa.gov/hazard/dart/2011honshu_dart.html).
- Spherical linear interpolation on the shorter great-circle arc uses
  radius 6,371 km. Every profile contains 20,001 equally spaced points,
  endpoints included. Elevation is interpolated bilinearly in angle
  coordinates before changing sign to depth. No station depth correction
  is imposed on the gridded elevations.
- `profile_21418.csv` and `profile_21413.csv` hold distance in km and
  water depth in m. Their sampling intervals of 27.61 m and 62.21 m are
  integration choices. The underlying relief information still has
  15-arcsecond spacing.
- `bathymetry_checks.csv` evaluates the front travel time by trapezoidal
  integration of reciprocal speed on four independently resampled grids.
  It also records endpoint depths and extrema. Increasing arc samples
  from 20,001 to 100,001 changes both front times by less than 0.001 s.
  This quantifies quadrature sensitivity only. It does not bound relief,
  source or path errors.
- `depth_contributions.csv` separates the first 100 km from the remainder
  by inserting an interpolated depth at the split. The whole-path row uses
  the original unsplit quadrature, so segment sums may differ slightly.
- `depth_bound_21418.csv` uses the maximum depth in the stated rectangle.
  The code checks every interpolation stencil of the 20,001-point profile.
  Both bilinear interpolation and subsequent linear profile interpolation
  use convex weights. Consequently this maximum bounds the depths in the
  specified model. The resulting lower bound on travel time assumes the
  fixed source, arc length and linear long-wave speed law.

## Optional rebuild from the original GeoTIFFs

Only the rebuild needs a network connection or complete local tiles.
It requires SciPy and Pillow with libtiff support. The original extraction
was checked with Pillow 13.0.0, NumPy 2.3.5 and SciPy 1.17.0.
From the directory holding `bathymetry.py`, run either command below.

```bash
python data/etopo/rebuild.py
python data/etopo/rebuild.py --tiles /path/to/local/tiles
```

The first option uses a temporary directory. The second reuses files with
their full NOAA names and fetches missing ones. Both regenerate the archive
and checksum in this folder. Compression versions may alter the checksum of
the container. The rebuild checks the original raster hashes, geometry and
registration, then compares every reconstructed depth against
`scipy.ndimage.map_coordinates` with order 1 on the full uncut grid.
The maximum absolute discrepancy at either station's 20,001 route points
was 2.73 × 10⁻¹² m at extraction. This checks subsetting and interpolation
arithmetic using the same arc coordinates. It does not validate the inferred
ocean path.
