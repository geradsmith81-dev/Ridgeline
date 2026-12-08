# Copyright (c) 2026 Gerad Smith. All rights reserved.
# Personal, non-commercial and teaching use only. See LICENSE.
"""
Open satellite imagery for Ridgeline's training views.

The first sky model (skynet-4) was trained on views draped with Esri World Imagery.  Esri's terms
forbid using its services to train AI tools, so the training views are now draped with
Sentinel-2 cloudless 2016 by EOX, which is licensed CC BY 4.0 (commercial and non-commercial use,
derivatives allowed, attribution required).  Only the 2016 layer has that licence: the 2018-2025
layers are CC BY-NC-SA 4.0, so do not swap in a later year.

Importing this module registers the source with mapimage under OPEN_BASE.  It is not shown in the
app's own map menus; it is used only by the training scripts.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))        # the ridgeline package folder
import mapimage as mi                               # noqa: E402

OPEN_BASE = 'Open satellite (Sentinel-2 cloudless 2016)'
URL = 'https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg'
LICENSE = 'CC BY 4.0'
ATTRIBUTION = ('Sentinel-2 cloudless - https://s2maps.eu by EOX IT Services GmbH '
               '(Contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0')
NATIVE_Z = 14          # 10 m Sentinel-2 pixels; finer zooms would only be resampled

mi.TILES[OPEN_BASE] = URL
mi.ATTRIBUTION[OPEN_BASE] = ATTRIBUTION
mi.MAX_Z[OPEN_BASE] = NATIVE_Z

# Sources that must never be used to make training data (terms forbid AI training).
FORBIDDEN_HOSTS = ('arcgisonline.com', 'arcgis.com', 'esri.com')


def check_allowed(base):
    """Raise if a basemap name points at a source whose terms forbid training."""
    url = mi.TILES.get(base, '')
    if base != OPEN_BASE or any(h in url for h in FORBIDDEN_HOSTS):
        raise RuntimeError(f'Training imagery must be {OPEN_BASE!r}; {base!r} ({url}) is not allowed '
                           'for training (Esri terms forbid AI training on their services).')
    return url
