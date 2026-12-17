# Data provenance and terms

The two products were accessed on 14 December 2026. Their original data, the subsets and the derived results have separate roles.

## Water column records

National Oceanic and Atmospheric Administration (2005). *Deep-Ocean Assessment and Reporting of Tsunamis (DART®).* NOAA National Centers for Environmental Information. [Collection DOI 10.7289/V5F18WNS](https://doi.org/10.7289/V5F18WNS). The [NCEI collection record](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc:G10068) specifies unrestricted access and disclaims warranty. Our files come from the [11 March 2011 event archive](https://www.ngdc.noaa.gov/hazard/dart/2011honshu_dart.html). See [dart/README.md](dart/README.md) for the individual URLs, station record lengths, processing and missing observations. The archived web page is retained as a record of metadata. The calculation reads local files and requires no web scripts.

## Elevation cells

NOAA National Centers for Environmental Information (2022). *ETOPO 2022 15 Arc-Second Global Relief Model.* NOAA National Centers for Environmental Information. [DOI 10.25921/fd45-gt74](https://doi.org/10.25921/fd45-gt74). The [NCEI product record](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ngdc.mgg.dem:etopo_2022/html) specifies [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) and places responsibility for suitability on the user. See [etopo/README.md](etopo/README.md) for both tile links, original SHA-256 digests, subsetting, registration, interpolation and verification. The optional full tiles are unnecessary for the offline study.

The separate map raster covers 30–41° N and 135–155° E. Each entry is the nearest integer metre to a mean over 8 by 8 native cells. Only the locator map uses this raster. To rebuild it after obtaining the two tiles, run `python code/sitemap.py --tiles DIR` from the archive root, replacing DIR with their directory. Route calculations always use native elevations.

The extracted profiles, maps, detectors and simulations are derived for this course project. NOAA provides no warranty for either data product. No endorsement of the analysis is implied. This study is unsuitable for operational use.
