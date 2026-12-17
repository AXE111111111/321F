# DART inputs for the Honshu event

The five source files in this directory were retrieved from NOAA/NCEI on 14 December 2026. SHA256SUMS records the bytes received. The experiment can be run offline. Rerunning the supplied code checks the hashes before analysis.

- [Archived event page and station table](https://www.ngdc.noaa.gov/hazard/dart/2011honshu_dart.html)
- [21418 water-column heights, fitted tide and residual](https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/dart21418_20110301to20110320_meter.txt)
- [21413 water-column heights, fitted tide and residual](https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/dart21413_20110301to20110320_meter.txt)
- [21418 harmonic analysis](https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/21418_20090709to20110713_tides.txt)
- [21413 harmonic analysis](https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu/21413_20100615to20120714_tides.txt)

The event page gives the origin at 05:46:23 UTC on 11 March 2011, 38.322° N, 142.369° E. Station positions and catalogue depths follow its event table. The harmonic-analysis files supply processing context. Their deployment metadata can differ slightly from that table.

Both measurement files span 1 March 00:00 to 20 March 00:00 UTC, 2011. The two station files have 5,025 rows (21418) and 4,153 rows (21413). The parser uses year to seconds (columns 2 to 7, one-based), raw height, fitted tide and residual (columns 8 to 10, metres of water column). It ignores fractional day and the unlabelled trailing field. It selects only exact UTC minutes from 05:00 through 08:00 on 11 March. A row with a 9999 fill value is invalid. At 21418 this affects 07:33 UTC, beyond the primary test window. No missing reading is interpolated. Blank processed fields indicate invalid or unavailable observations.

Use the archived residual directly. Subtracting the printed heights gives a useful independent check but can differ slightly from the archived residual. The baseline is the median of the 45 residuals from 05:00 through 05:44 at each station. Only measured, consecutive minutes enter the detector. The primary window is inclusive from 06:00 to 06:40. The separate extended calculation ends at 08:00. Sensitivity calculations downsample without filtering to expose possible aliasing. They retain two successive samples, so the persistence time also changes.

The empirical threshold, search window and three-minute tolerance are specific to this retrospective experiment. The datum being dated is the start of a sustained positive water-column rise. There is no claim about operational tsunami warnings.

Do not use an editor or Git settings that rewrite line endings on the archived files. For an independent download, use the five links above and compare hashes before substituting a changed source.

NOAA (2005). Deep-Ocean Assessment and Reporting of Tsunamis. [Collection DOI](https://doi.org/10.7289/V5F18WNS). [NOAA terms](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc:G10068) provide unrestricted access without warranty.
