# Ridgeline: third-party notices

Ridgeline is Copyright (c) 2026 Gerad Smith. All rights reserved. It may be used free of charge only for personal, non-commercial and teaching purposes; see LICENSE. Ridgeline was developed by Gerad Smith and Marco Sugamiele for the Ancestors in Photo Negative project; Marco Sugamiele is credited as co-developer and has agreed to this copyright and licensing arrangement. Versions released before 3 December 2026 were published under the MIT licence.

This file lists the third-party material that Ridgeline includes, installs or uses, and the terms that apply to it.

## 1. Included in the program folder

### Leaflet 1.9.4 (assets/leaflet.js, assets/leaflet.css)

Map library, included unchanged. BSD 2-Clause licence; the full text is in assets/leaflet_LICENSE.txt and below.

```
BSD 2-Clause License

Copyright (c) 2010-2023, Volodymyr Agafonkin
Copyright (c) 2010-2011, CloudMade
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Skyline model (assets/sky_model.npz)

The small neural network that helps trace hazy skylines (skynet-5-open) is Ridgeline's own work, made with the scripts in the training folder. It holds network weights only, no images. It was trained on computer-made views rendered from AWS Terrain Tiles elevation data (see section 3), with ground colours taken only from openly licensed satellite imagery:

> Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0

The 2016 layer is used because later years of Sentinel-2 cloudless are licensed CC BY-NC-SA. No Esri imagery was used to train this model; the earlier model (skynet-4), which was trained with Esri World Imagery, has been replaced. The training scripts refuse Esri sources (training/openimagery.py).

## Features adapted from Batch Photo Geolocator

Collections, recorded decisions, site sensitivity and public versions, GeoPackage and geotagged JPEG exports, the local gazetteer with other names, the offline switch and network etiquette, scanned-print border trimming and the offline test suite (files collections in records.py, gpkg.py, localnames.py, network.py, panels.py, the border functions in skyline.py, and the tests folder) were adapted from Batch Photo Geolocator, Copyright (c) 2026 Gerad Smith, developed by Gerad Smith and Martin Gutoski. They are included in Ridgeline under Ridgeline's own terms (see LICENSE) by the same copyright holder.

Place-name files that you import into the local gazetteer are not part of Ridgeline. They keep their own terms: USGS GNIS is in the public domain; GeoNames is CC BY 4.0 and must be credited when results that use it are shared. Local and Indigenous place names are used only with the permission of their knowledge holders, which Ridgeline records with them.

## 2. Python packages installed during setup

Ridgeline does not include these packages. The first-time setup downloads them from the Python Package Index (PyPI) into the program's .venv folder, at the exact versions in requirements.txt, checked against their published checksums. Each package keeps its own licence; its licence file is installed with it in .venv\Lib\site-packages\<package>.dist-info. Licences below are as each package declares them.

| Package | Version | Licence |
|---|---|---|
| altair | 6.3.0 | BSD-3-Clause |
| anyio | 4.16.0 | MIT |
| attrs | 26.1.0 | MIT |
| certifi | 2026.11.20 | MPL-2.0 |
| charset-normalizer | 3.5.2 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| contourpy | 1.4.0 | BSD-3-Clause |
| cycler | 0.12.1 | BSD-3-Clause |
| fonttools | 4.68.0 | MIT |
| geonamescache | 3.0.2 | MIT (bundled GeoNames data CC BY 4.0) |
| h11 | 0.16.0 | MIT |
| idna | 3.20 | BSD-3-Clause |
| itsdangerous | 2.2.0 | BSD-3-Clause |
| jinja2 | 3.1.6 | BSD-3-Clause |
| jsonschema | 4.26.0 | MIT |
| jsonschema-specifications | 2025.9.1 | MIT |
| kiwisolver | 1.5.1 | BSD-3-Clause |
| markupsafe | 3.0.4 | BSD-3-Clause |
| matplotlib | 3.11.2 | Matplotlib License (PSF-based, permissive) |
| narwhals | 2.29.0 | MIT |
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause |
| pandas | 3.1.1 | BSD-3-Clause |
| pillow | 13.0.0 | MIT-CMU |
| pillow-heif | 1.8.1 | BSD-3-Clause source; Windows binary wheel GPL-2.0 (bundles x265 GPL-2.0, libheif and libde265 LGPL-3.0) |
| protobuf | 7.36.2 | BSD-3-Clause |
| pyarrow | 26.0.1 | Apache-2.0 |
| pydeck | 0.9.3 | Apache-2.0 |
| pyparsing | 3.3.3 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| python-multipart | 0.0.34 | Apache-2.0 |
| referencing | 0.37.0 | MIT |
| requests | 2.34.2 | Apache-2.0 |
| rpds-py | 2026.9.1 | MIT |
| scipy | 1.18.1 | BSD-3-Clause (wheel also bundles OpenBLAS BSD-3 and libgfortran GPL-3.0 with runtime exception) |
| starlette | 1.10.0 | BSD-3-Clause |
| streamlit | 1.67.0 | Apache-2.0 |
| typing-extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026.6 | Apache-2.0 (IANA tz data public domain) |
| urllib3 | 2.8.0 | MIT |
| uvicorn | 0.54.0 | BSD-3-Clause |
| watchdog | 7.1.1 | Apache-2.0 |
| websockets | 17.4 | BSD-3-Clause |

Notes:
- certifi is under the Mozilla Public License 2.0 and is used unchanged. Its source is available from PyPI.
- pillow-heif (used to open HEIC photos): its Python code is under the BSD 3-Clause licence, but its Windows binary wheel includes libheif and libde265 (GNU LGPL 3.0) and the x265 encoder (GNU GPL 2.0), so the wheel as a whole is distributed under the GNU GPL 2.0. Ridgeline does not include it; the setup downloads it unchanged from PyPI, where its source code is also available. Its licence texts are installed with it (pillow_heif-1.8.1.dist-info).
- scipy's wheel includes OpenBLAS (BSD 3-Clause) and the GCC Fortran runtime library (GNU GPL 3.0 with the GCC Runtime Library Exception).
- geonamescache contains place data from GeoNames (geonames.org), licensed under Creative Commons Attribution 4.0.
- tzdata contains the IANA time zone database, which is in the public domain.
- scikit-learn (BSD 3-Clause) was used only to train the skyline model (training/train.py). It is not installed by Ridgeline.

## 3. Online services used while the app runs

Ridgeline downloads elevation data, maps and place names while it runs, and can open photos from Google Drive. Each service has its own terms; some allow non-commercial use only, which matches Ridgeline's licence. Anyone using Ridgeline must keep to these terms.

| Service | Used for | Terms and credit |
|---|---|---|
| AWS Terrain Tiles (Mapzen/Tilezen, AWS Registry of Open Data) | Elevation for the skyline search, the 3-D view and the skyline model training | Merged from SRTM, USGS 3DEP (formerly NED), GMTED2010, ETOPO1 and national elevation models. Some sources require the attribution reproduced below; see also registry.opendata.aws/terrain-tiles and the Tilezen documentation (github.com/tilezen/joerd, docs/attribution.md). |
| Esri World Imagery (server.arcgisonline.com) | Satellite photo layer on the results map, the downloadable map image and the 3-D view (not used for the skyline model) | Esri Master License Agreement and Esri's terms of use. Credit: "Powered by Esri. Source: Esri, Vantor, Earthstar Geographics, and the GIS User Community". Esri states the layer is not intended for exporting tiles for offline use. |
| EOX Sentinel-2 cloudless 2016 (tiles.maps.eox.at) | Ground colours for retraining the skyline model (training folder only; not used while the app runs) | CC BY 4.0. Credit: "Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016 & 2017)". |
| Esri World Topographic Map and World Street Map | Topographic and street backgrounds for the downloadable map image and the 3-D view | Esri Master License Agreement and Esri's terms of use. Credit: "Powered by Esri", with the data sources shown on each picture. |
| OpenStreetMap standard tiles (tile.openstreetmap.org) | Street map layer on the results map | Data © OpenStreetMap contributors, Open Database License (openstreetmap.org/copyright). Use must follow the OpenStreetMap Foundation's Tile Usage Policy (visible credit, no bulk or offline downloading, access may be blocked if usage harms the service). |
| OpenTopoMap | Topographic layer on the results map | Map data © OpenStreetMap contributors, SRTM; map style © OpenTopoMap (CC BY-SA). |
| Open-Meteo geocoding API | Place search | Free API for non-commercial use only. Commercial use needs an Open-Meteo subscription. Place data from GeoNames, CC BY 4.0. Credit: "Open-Meteo / GeoNames". |
| Google Drive | Opening photos from a shared folder or file link | Google's Terms of Service. Without an API key, Ridgeline reads Google's public folder view and download addresses for items shared as "Anyone with the link"; with an API key it uses the Google Drive API v3. |

Notes on Esri: Esri's terms require an ArcGIS account for the use of its location services, the "Powered by Esri" credit on maps that use its basemaps. They limit the storage of basemap tiles outside Esri's software, and allow static map pictures to be passed on to others only on a non-commercial basis. Ridgeline requests the tiles without an ArcGIS account, keeps them in a local cache to speed up repeat searches, and draws them into map pictures that can be downloaded. Since August 2025 Esri's Master Agreement also does not allow its data to be used outside Esri's software to train machine-learning models; for that reason the skyline model in section 1 is trained on open imagery only.

### AWS Terrain Tiles: required attribution

Reproduced from the Tilezen documentation (docs/attribution.md):

```
* ArcticDEM terrain data DEM(s) were created from DigitalGlobe, Inc., imagery and
  funded under National Science Foundation awards 1043681, 1559691, and 1542736;
* Australia terrain data © Commonwealth of Australia (Geoscience Australia) 2017;
* Austria terrain data © offene Daten Österreichs – Digitales Geländemodell (DGM)
  Österreich;
* Canada terrain data contains information licensed under the Open Government
  Licence – Canada;
* Europe terrain data produced using Copernicus data and information funded by the
  European Union - EU-DEM layers;
* Global ETOPO1 terrain data U.S. National Oceanic and Atmospheric Administration
* Mexico terrain data source: INEGI, Continental relief, 2016;
* New Zealand terrain data Copyright 2011 Crown copyright (c) Land Information New
  Zealand and the New Zealand Government (All rights reserved);
* Norway terrain data © Kartverket;
* United Kingdom terrain data © Environment Agency copyright and/or database right
  2015. All rights reserved;
* United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data
  courtesy of the U.S. Geological Survey.
```

## 4. Trademarks

Esri and ArcGIS, AWS, EOX, Copernicus, OpenStreetMap, OpenTopoMap, Open-Meteo, GeoNames, Google, Google Drive and Photo Sphere, and DJI are trademarks or names of their owners. Ridgeline is not affiliated with or endorsed by any of them. Ridgeline reads the panorama metadata written by Google cameras and the flight data written by DJI drones into photo files; these are public metadata keys.
