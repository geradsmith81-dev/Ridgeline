# Ridgeline

Find where a landscape photo was taken: Ridgeline reads the skyline in a colour or black-and-white
photo and compares it with the skylines computed from open elevation data around a place you
suggest. It shows the best-fitting places on a map with the camera direction, tilt and lens angle,
and draws the model skyline over your photo. Normal photos, stitched panoramas (cylindrical or
equirectangular, with Google GPano data read automatically), 360° photos and DJI drone originals are
supported. Results can be saved as a CSV list, a map picture (PNG), a 3-D oblique view, a geotagged
JPEG and a GeoPackage for ArcGIS Pro or QGIS.

Developed by Gerad Smith and Marco Sugamiele for the Ancestors in Photo Negative project.
Made in the style of [Afterglow](https://github.com/geradsmith81-dev/afterglow-planner).

## What's new in v16 (December 2026)
* **Sky model retrained on open imagery.** The hazy-skyline helper (`skynet-5-open`) is now trained
  only on Sentinel-2 cloudless 2016 by EOX (CC BY 4.0); the earlier model used Esri World Imagery,
  whose terms forbid AI training. On 96 held-out views it traces 71 % of skyline columns correctly,
  the same as before (55 % without the helper).
* **Sharper skyline line.** After tracing at 900 px, each column is re-measured on the full-size
  photo to a fraction of a pixel. On 54 full-size held-out photos the mean line error fell from
  3.1 to 1.7 px, and wrongly kept columns from 14 % to 12 %. In 36 end-to-end test searches, 9
  (was 7) landed within 200 m and none got worse.
* **Search radius up to 60 km** (was 30; default still 10). Larger areas hold more lookalike
  skylines: in testing a view found to 12 m at a 4.5 km radius was matched to a lookalike 18 km
  away at 15-30 km and 72 km away at 60 km. Use the smallest radius you can, especially online.

## Run on your computer
    pip install --require-hashes --only-binary :all: -r requirements.txt
    RIDGELINE_KEEP_DATA=1 streamlit run app.py --server.address 127.0.0.1

(On Windows PowerShell: `$env:RIDGELINE_KEEP_DATA=1` before `streamlit run`.) With
`RIDGELINE_KEEP_DATA=1`, collections and the local gazetteer are kept between visits in your user
data folder; without it they last only for the browser session, as on the online copy.

`requirements.txt` pins every component, including indirect ones, to an exact tested version
with its published SHA-256 checksums, so pip refuses anything that differs. The readable list of
direct requirements is `requirements.in`. To update, edit `requirements.in` and regenerate:

    uv pip compile requirements.in --universal --python-version 3.12 --generate-hashes --only-binary :all: -o requirements.txt

Tested with Python 3.15 on Windows and 3.13 on Linux. An offline test suite is in `tests/`
(`python -m pytest tests`).

The Windows desktop package (a separate zip) adds a windowless launcher, a Quit button, automatic
shutdown when the window closes, a check of the program files at every start, an optional
password-protected "share on this network" mode, and a "Clear stored map data" button.
`desktop.py` holds that behaviour; it is inert here because only the desktop launcher sets
`RIDGELINE_DESKTOP=1`.

## Deploy on Streamlit Community Cloud
1. Upload all files to a new GitHub repository (e.g. `ridgeline`).
2. On github.com choose *Add file > Create new file*, type `.streamlit/config.toml` as the name and
   paste the **contents** of `config.toml for GitHub (paste).txt`.
3. On share.streamlit.io choose *Create app*, pick the repository, branch `main`, file `app.py`.

The online version is slower than a PC (Community Cloud gives one shared CPU and limited memory). A
60 km search at Alaskan latitude tests about 20,000 places and peaks near 2.5 GB of memory, which
can exceed a free Community Cloud app; keep online searches to about 10-15 km.

## Collections, decisions and site sensitivity
Under "Collection, privacy and place names" a collection keeps, for each photo, the search
settings, verdict, five best places and your decision (placed or not, accepted place, confidence,
precision radius, evidence and a required reason). Photos are never stored, only their names and
a fingerprint. Exports: CSV (lon, lat), GeoPackage (camera places, view cones, skyline ridges),
a geotagged JPEG and a README.

Results are **RESTRICTED** by default, because a photo's location can identify a culturally
sensitive place: restricted downloads are labelled, and a public version leaves restricted places
out or blurs them to grid cells. Decide with the communities concerned what may be shared.

**On the online copy, collections and imported place names are kept for the browser session only**,
in a private folder no other visitor can list or open. Download an export before closing the page.

## Security and privacy notes
* Pictures over 200 megapixels are refused, and larger accepted pictures are reduced to 6,000
  pixels on the long side as they are read, so one very large upload cannot exhaust the server's
  memory.
* Text from users and from Google Drive is HTML-escaped wherever the page renders HTML. Google
  Drive links are reduced to a file ID and sent only to Google's own addresses; downloads are capped
  at 60 MB and uploads at 80 MB. Streamlit usage statistics are off.
* Ridgeline names itself honestly in its User-Agent and reports a refusal (e.g. "too many
  requests") plainly instead of retrying in disguise. "Offline" mode stops all downloading.
* Elevation and map tile requests tell the tile servers which areas are being searched, and the
  server's tile cache records the same. On Community Cloud that cache lives on the app's server.

## Accuracy
In testing every "Strong" result lay within 0.33 km of the true camera position (7 of 8 within
15 m); a real iPhone photo from Yosemite's Tunnel View was located 46-49 m from its GPS position.
"Possible" results were right about half the time. Photos whose skyline is close (valleys, gentle
hills) or formed by trees are harder, and the app says "Unsure" when several places fit about
equally. Read the green "fits almost as well" region on the map as the answer, and use "Check the
answer from other starting points" when in doubt.

### Hazy and faint skylines (trained model)
The skyline finder includes a small neural network (`skymodel.py`, weights in
`assets/sky_model.npz`, plain numpy at run time) that tells sky from land pixel by pixel using
haze-tolerant measures. Its map is blended with the photo's own sky/land classifier, and the
line-finding step follows the place where the learned map drops from sky to land rather than the
strongest raw edge. Turn it off under "Skyline finder settings".

Training views (1,232 images, 32 training and 4 held-out areas: Great Smoky Mountains, Tatra,
Caucasus, central Taiwan) were rendered from AWS Terrain Tiles and coloured only with Sentinel-2
cloudless 2016 by EOX, in clear air, haze, overcast, sunset, dusk, black-and-white, cloud and
valley haze. Held-out pixel accuracy is 94.0 %. To rebuild it, run
`python training/retrain_open.py --fresh` (needs s3.amazonaws.com and tiles.maps.eox.at);
`training/openimagery.py` refuses Esri sources. Do not switch to a later EOX year (CC BY-NC-SA).

### Forested skylines: a negative result
Adding a uniform canopy height to the elevation model (`search.locate(canopy_try=[0, 10, 20])`, off
by default) made matters worse on 9 geotagged Interior Alaska photographs: median error rose from
706 m to 2,130 m and every search still graded "Unsure". In forest the skyline is formed by nearby
trees whose angular height depends on their distance, which a bare-earth model cannot reproduce.

## Credits and licence
Elevation: AWS Terrain Tiles. Maps: OpenTopoMap, OpenStreetMap, Esri. Place search: Open-Meteo
(GeoNames). Skyline model training imagery: Sentinel-2 cloudless - https://s2maps.eu by EOX IT
Services GmbH (Contains modified Copernicus Sentinel data 2016 & 2017), CC BY 4.0. Leaflet
(BSD-2) is bundled in `assets/`. Full credits and terms: `THIRD_PARTY_NOTICES.md`.

Copyright (c) 2026 Gerad Smith. Free for personal, non-commercial and teaching use; any other use
needs written permission. See `LICENSE`. Versions released before 3 December 2026 were MIT-licensed.
